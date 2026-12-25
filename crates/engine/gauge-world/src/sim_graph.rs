//! Houdini-style declarative DOP (Dynamics Operator) simulation pipeline (`gauge scene` op `"sim"`).
//!
//! Bridges Phase 1's procedural SOP/VDB/Voronoi [`GeoGraphSpec`] directly into Phase 2's
//! deterministic physics solvers ([`gauge_sim::fracture::FractureWorld`] and
//! [`gauge_sim::ipc::step_surface_ipc`]) and Phase 3's OpenUSD ASCII (`.usda`) animation exporter
//! (`xformOp:transform.timeSamples`), turning a single declarative JSON/Python graph into
//! film-ready simulated assets.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gauge_geom::geo::GeoTable;
use gauge_geom::lie::{Se3, Twist};
use gauge_geom::sop::FractureResult;
use gauge_interchange::exr::write_exr;
use gauge_interchange::urdf::read_urdf;
use gauge_interchange::usd::{
    write_usda, UsdCurves, UsdMaterial, UsdMesh, UsdPrim, UsdSkelAnimation, UsdSkelRoot,
    UsdSkeleton, UsdStage, UsdTransform, UsdVolume, UsdXform,
};
use gauge_kernel::program::{
    pack_field_points, CompiledProgram, FieldSamplePoint, ProgramUniforms, StageParams,
    SURFACE_WORKGROUP_SIZE,
};
use gauge_media::error::{EngineError, Result};
use gauge_model::time::FLICKS_PER_SECOND;
use gauge_model::Time;
use gauge_sim::accel::{
    default_physics_optimizer, physics_accelerator, OptimizeConfig, SolveContext, SolverBackendKind,
};
use gauge_sim::articulation::{ArticulationConfig, ArticulationState};
use gauge_sim::coupling::{
    CoupledMultiphysicsWorld, DynamicSolid, NamedDomain, SolidGeometry, SolidOwner,
};
use gauge_sim::fluid::{FluidConfig, FluidEmitter, FluidGrid};
use gauge_sim::fracture::{FractureSimConfig, FractureWorld};
use gauge_sim::ipc::{step_surface_ipc, IpcConfig, IpcObstacle};
use gauge_sim::mpm::{MpmConfig, MpmMaterial, MpmSolver};
use gauge_sim::port_hamiltonian::{CoupledPhsWorld, CouplingPort, PhsRigidBody, PortEndpoint};
use gauge_sim::rod::{CosseratRod, CosseratRodConfig};
use gauge_sim::surface::{SurfaceMeshSpec, SurfaceState};
use gauge_sim::world::{Collider, RigidBody};
use serde::{Deserialize, Serialize};

use crate::backend::{
    build_cloth_optimizer_from_gmdl_with_loader, check_fluid_budget, sim_gpu_backend,
    AvbdSurfaceConfig, PointWrangleRequest, VbdSurfaceRequest,
};
use crate::geo_graph::{eval_geo_graph, GeoGraphSpec};
use crate::volume::{render_sparse_volume_exr, VolumeRenderConfig, VolumeRenderStats};

mod coupled;
pub(crate) use coupled::{
    deserialize_clock_strata, deserialize_dirac_ports, serialize_clock_strata,
    serialize_dirac_ports, Continua, Wave2Telemetry,
};
pub use coupled::{
    seed_capsule_mesh, seed_cup_mesh, CoupledAcousticBodySpec, CoupledAcousticCavitySpec,
    CoupledChipSpec, CoupledCircuitSpec, CoupledClothSpec, CoupledFractureSpec, CoupledRodSpec,
    CoupledTetFemSpec, FluidAdvectionSpec, FluidMultiphaseSpec, FluidTurbulenceSpec,
    LoopConstraintSpec, TetFemSpec,
};

/// The flicks one of a frame's `substeps` takes at `fps`: the whole number of them nearest to
/// it, and never none. Every solver that steps on the flick grid, and an environment's coupled
/// world, takes its step from here.
pub(crate) fn substep_flicks(fps: f64, substeps: usize) -> i64 {
    ((FLICKS_PER_SECOND as f64) / (fps * substeps as f64))
        .round()
        .max(1.0) as i64
}

/// Pre-compiled [`gauge_kernel::program::CompiledProgram`] in [`gauge_kernel::program::KernelDomain::Field`]
/// shared across DOP solvers (`Mpm`, `SmokeFluid`) and closed-loop `SimEnv` worlds.
///
/// Dispatches batched [`FieldSamplePoint`] slices onto `gauge-gpu`'s cached `fused_field` WGSL
/// compute pipeline via [`sim_gpu_backend`] when a GPU is available, falling back seamlessly to
/// Rayon-parallel CPU bytecode evaluation (`eval_field_slice`).
#[derive(Clone)]
pub struct CompiledFieldKernel {
    code: String,
    program: Arc<CompiledProgram>,
}

impl std::fmt::Debug for CompiledFieldKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledFieldKernel")
            .field("code", &self.code)
            .finish()
    }
}

impl CompiledFieldKernel {
    pub fn compile(code: &str) -> Result<Self> {
        let program = CompiledProgram::compile_field(code)
            .map_err(|e| EngineError::msg(format!("compiling field_wrangle: {e}")))?;
        Ok(Self {
            code: code.to_owned(),
            program: Arc::new(program),
        })
    }

    /// Access the underlying compiled `KernelDomain::Field` program (e.g. for WGSL / CPU parity).
    pub fn program(&self) -> &CompiledProgram {
        &self.program
    }

    #[inline]
    fn uniforms(params: [f32; 8], time_sec: f32) -> ProgramUniforms {
        ProgramUniforms {
            time: time_sec,
            progress: 0.0,
            mix: 1.0,
            stages: vec![StageParams {
                p: params,
                c0: [1.0; 4],
                c1: [0.0; 4],
            }],
            ..Default::default()
        }
    }

    /// Evaluate `points` through `gauge-gpu`'s cached `fused_field` WGSL compute pipeline when
    /// available, transparently falling back to Rayon CPU bytecode (`eval_field_slice`).
    pub fn eval_batch(
        &self,
        points: &[FieldSamplePoint],
        params: [f32; 8],
        time_sec: f32,
    ) -> Vec<[f32; 4]> {
        if points.is_empty() {
            return Vec::new();
        }
        let u = Self::uniforms(params, time_sec);
        if let Some(backend) = sim_gpu_backend()
            && backend.has_gpu()
        {
            let shader = self.program.wgsl_cached();
            let packed_pts = pack_field_points(points);
            let packed_u = u.pack_padded();
            if let Some(out) = backend.eval_point_wrangle(
                PointWrangleRequest {
                    fingerprint: self.program.fingerprint(),
                    wgsl: &shader.wgsl,
                    entry_point: shader.entry_point,
                    workgroup_size: SURFACE_WORKGROUP_SIZE,
                },
                &packed_u,
                &packed_pts,
                points.len(),
            ) {
                return out;
            }
        }
        self.program.eval_field_slice(points, &u)
    }

    pub fn apply_to_mpm(&self, solver: &mut MpmSolver, params: [f32; 8], time_sec: f32, dt: f64) {
        let particles = solver.particles_mut();
        if particles.is_empty() {
            return;
        }
        let total = particles.len().max(1) as f32;
        let samples: Vec<FieldSamplePoint> = particles
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let rho = if p.vol0 > 0.0 {
                    (p.mass / p.vol0) as f32
                } else {
                    1000.0
                };
                FieldSamplePoint {
                    pos: [p.pos[0] as f32, p.pos[1] as f32, p.pos[2] as f32],
                    vel: [p.vel[0] as f32, p.vel[1] as f32, p.vel[2] as f32],
                    density: rho,
                    temperature: 293.15,
                    ptnum: i as f32,
                    numpt: total,
                    ..Default::default()
                }
            })
            .collect();
        let outputs = self.eval_batch(&samples, params, time_sec);
        for (p, out) in particles.iter_mut().zip(outputs.iter()) {
            for axis in 0..3 {
                if out[axis].is_finite() {
                    p.vel[axis] += f64::from(out[axis]) * dt;
                }
            }
        }
    }

    pub fn apply_to_fluid(&self, grid: &mut FluidGrid, params: [f32; 8], time_sec: f32, dt: f32) {
        grid.apply_field_force_batch(dt, |raw_cells| {
            let total = raw_cells.len().max(1) as f32;
            let samples: Vec<FieldSamplePoint> = raw_cells
                .iter()
                .enumerate()
                .map(
                    |(idx, &(pos, vel, density, temperature))| FieldSamplePoint {
                        pos,
                        vel,
                        density,
                        temperature,
                        ptnum: idx as f32,
                        numpt: total,
                        ..Default::default()
                    },
                )
                .collect();
            self.eval_batch(&samples, params, time_sec)
        });
    }

    pub fn apply_to_rigids(
        &self,
        bodies: &mut [RigidBody],
        params: [f32; 8],
        time_sec: f32,
        dt: f64,
    ) {
        let total = bodies.len().max(1) as f32;
        let mut dynamic_indices = Vec::new();
        let mut samples = Vec::new();
        for (i, body) in bodies.iter().enumerate() {
            if !body.is_dynamic() {
                continue;
            }
            let mass = if body.inv_mass > 0.0 {
                (1.0 / body.inv_mass) as f32
            } else {
                0.0
            };
            dynamic_indices.push(i);
            samples.push(FieldSamplePoint {
                pos: [
                    body.pose.trans[0] as f32,
                    body.pose.trans[1] as f32,
                    body.pose.trans[2] as f32,
                ],
                vel: [
                    body.twist.v[0] as f32,
                    body.twist.v[1] as f32,
                    body.twist.v[2] as f32,
                ],
                density: mass,
                temperature: 293.15,
                ptnum: i as f32,
                numpt: total,
                ..Default::default()
            });
        }
        let outputs = self.eval_batch(&samples, params, time_sec);
        for (idx, out) in dynamic_indices.into_iter().zip(outputs.iter()) {
            let body = &mut bodies[idx];
            for axis in 0..3 {
                if out[axis].is_finite() {
                    body.twist.v[axis] += f64::from(out[axis]) * dt;
                }
            }
        }
    }
}

fn default_frames() -> usize {
    24
}

fn default_fps() -> f64 {
    24.0
}

fn default_substeps() -> usize {
    4
}

fn default_density() -> f64 {
    2400.0
}

fn default_gravity() -> [f64; 3] {
    [0.0, -9.81, 0.0]
}

fn default_restitution() -> f64 {
    0.25
}

fn default_friction() -> f64 {
    0.5
}

fn default_glue_strength() -> f64 {
    1200.0
}

fn default_sim_name() -> String {
    "sim".to_owned()
}

fn default_d_hat() -> f64 {
    0.04
}

fn default_kappa() -> f64 {
    500.0
}

fn default_stretch() -> f64 {
    12.0
}

fn default_bend() -> f64 {
    0.25
}

fn default_damping() -> f64 {
    0.25
}

fn default_true() -> bool {
    true
}

/// Localized shockwave/projectile impulse fired during an RBD fracture simulation.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ShardImpulseSpec {
    /// Frame index at which the impulse fires (`0..frames`).
    #[serde(default)]
    pub frame: usize,
    /// World-space impact point `[x, y, z]`.
    pub point: [f64; 3],
    /// Influence radius around `point`.
    pub radius: f64,
    /// Linear impulse vector `[jx, jy, jz]` (N·s).
    pub impulse: [f64; 3],
}

/// Static rigid obstacle for IPC deformable cloth/soft-body simulation.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum IpcObstacleSpec {
    Plane { point: [f64; 3], normal: [f64; 3] },
    Sphere { center: [f64; 3], radius: f64 },
}

/// Declarative DOP simulation request (`gauge scene`, `op: "sim"`).
#[derive(Clone, Debug, Deserialize)]
pub struct SimRequest {
    /// Root stage / asset name.
    #[serde(default = "default_sim_name")]
    pub name: String,
    /// Optional animated or deformed OpenUSD (`.usda`) output path.
    #[serde(default)]
    pub usd_out: Option<PathBuf>,
    /// Solver configuration and input geometry DAG.
    #[serde(flatten)]
    pub solver: SimSolverSpec,
}

/// Tagged DOP solver specification.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "solver", rename_all = "snake_case")]
pub enum SimSolverSpec {
    /// Houdini-style RBD Voronoi fracture with breakable XPBD glue constraint network and
    /// animated `xformOp:transform.timeSamples` OpenUSD export.
    RbdFracture {
        graph: GeoGraphSpec,
        #[serde(default = "default_frames")]
        frames: usize,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default = "default_substeps")]
        substeps: usize,
        #[serde(default = "default_density")]
        density: f64,
        #[serde(default = "default_gravity")]
        gravity: [f64; 3],
        #[serde(default)]
        ground_y: Option<f64>,
        #[serde(default = "default_restitution")]
        restitution: f64,
        #[serde(default = "default_friction")]
        friction: f64,
        #[serde(default = "default_glue_strength")]
        glue_strength: f64,
        #[serde(default)]
        pinned_pieces: Vec<usize>,
        #[serde(default)]
        impulses: Vec<ShardImpulseSpec>,
    },
    /// Intersection-free Incremental Potential Contact (IPC) deformable cloth/soft-body solver
    /// over a DEC surface mesh with strict CCD step guards.
    IpcCloth {
        graph: GeoGraphSpec,
        #[serde(default = "default_frames")]
        frames: usize,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default = "default_substeps")]
        substeps: usize,
        #[serde(default = "default_gravity")]
        gravity: [f64; 3],
        #[serde(default = "default_stretch")]
        stretch_stiffness: f64,
        #[serde(default = "default_bend")]
        bending_stiffness: f64,
        #[serde(default = "default_damping")]
        linear_damping: f64,
        #[serde(default = "default_d_hat")]
        d_hat: f64,
        #[serde(default = "default_kappa")]
        kappa: f64,
        #[serde(default = "default_true")]
        enable_self_collision: bool,
        #[serde(default)]
        pinned_vertices: Vec<usize>,
        #[serde(default)]
        obstacles: Vec<IpcObstacleSpec>,
        /// When true and a GPU backend is registered, solve cloth via Graph-Colored VBD on GPU
        /// (`vbd.wgsl`) with transparent fallback to CPU IPC when unavailable.
        #[serde(default)]
        use_gpu_vbd: bool,
        #[serde(default)]
        use_avbd: bool,
        #[serde(default)]
        use_planar_dat: bool,
        #[serde(default)]
        gmdl_path: Option<PathBuf>,
        #[serde(default = "default_vbd_iters")]
        vbd_iterations: u32,
    },
    /// Eulerian 3D MAC staggered-grid Pyro/Smoke fluid solver with MacCormack / Covector Flow-Map
    /// advection, Vorticity Confinement / Wave-Packet SGS, Red–Black SOR / MG Hodge–Helmholtz
    /// projection, sparse $8^3$ pruning, `UsdVolVolume` export, and optional EXR plate render.
    SmokeFluid {
        #[serde(default = "default_fluid_dims")]
        dims: [usize; 3],
        #[serde(default = "default_fluid_voxel_size")]
        voxel_size: f32,
        #[serde(default = "default_fluid_origin")]
        origin: [f32; 3],
        #[serde(default = "default_frames")]
        frames: usize,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default = "default_fluid_substeps")]
        substeps: usize,
        #[serde(default = "default_buoyancy_beta")]
        buoyancy_beta: f32,
        #[serde(default = "default_vorticity")]
        vorticity_confinement: f32,
        #[serde(default = "default_dissipation")]
        density_dissipation: f32,
        #[serde(default = "default_cooling")]
        temperature_cooling: f32,
        #[serde(default = "default_true")]
        open_top: bool,
        #[serde(default)]
        emitters: Vec<FluidEmitterSpec>,
        /// Optional volumetric ACEScg multi-AOV `.exr` output path.
        #[serde(default)]
        exr_out: Option<PathBuf>,
        /// Optional camera/scattering/blackbody parameters for volumetric `.exr` rendering.
        #[serde(default)]
        render: Option<VolumeRenderConfig>,
        /// Optional `KernelDomain::Field` expression returning `vec4(ax, ay, az, density_rate)`
        /// applied across 3D MAC cells every substep.
        #[serde(default)]
        field_wrangle: Option<String>,
        /// Optional uniform parameters `p0..p7` passed to `field_wrangle`.
        #[serde(default)]
        field_params: [f32; 8],
        #[serde(default)]
        advection: FluidAdvectionSpec,
        #[serde(default)]
        turbulence: FluidTurbulenceSpec,
        #[serde(default)]
        max_vram_bytes: Option<u64>,
    },
    /// Unified MLS-MPM / APIC continuum solver (Liquid, Neo-Hookean elastic, or Snow/Granular)
    /// seeded from any procedural `GeoGraphSpec`, reconstructing watertight Surface Nets `.usda`
    /// meshes and optional sparse `.gvdb` density volumes.
    Mpm {
        graph: GeoGraphSpec,
        #[serde(default)]
        material: MpmMaterialSpec,
        #[serde(default = "default_mpm_dims")]
        dims: [usize; 3],
        #[serde(default = "default_mpm_voxel_size")]
        voxel_size: f64,
        #[serde(default = "default_mpm_origin")]
        origin: [f64; 3],
        #[serde(default = "default_mpm_particle_spacing")]
        particle_spacing: f64,
        #[serde(default = "default_mpm_density")]
        density: f64,
        #[serde(default)]
        initial_velocity: [f64; 3],
        #[serde(default = "default_frames")]
        frames: usize,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default = "default_gravity")]
        gravity: [f64; 3],
        #[serde(default = "default_mpm_friction")]
        boundary_friction: f64,
        #[serde(default)]
        surface_voxel_size: Option<f64>,
        #[serde(default)]
        particle_radius: Option<f64>,
        /// Optional sibling sparse `.gvdb` density volume output path.
        #[serde(default)]
        gvdb_out: Option<PathBuf>,
        /// Optional `KernelDomain::Field` expression returning `vec4(ax, ay, az, _)` applied to
        /// MPM particle velocities every frame.
        #[serde(default)]
        field_wrangle: Option<String>,
        /// Optional uniform parameters `p0..p7` passed to `field_wrangle`.
        #[serde(default)]
        field_params: [f32; 8],
        /// Time integration scheme (`explicit_apic` default, or `implicit_cg` with GEODE SPD PCG).
        #[serde(default)]
        integrator: MpmIntegratorSpec,
        /// Narrow-band FLIP-APIC velocity blend ratio in `[0.0, 1.0]` (`0.0` = pure APIC).
        #[serde(default)]
        flip_ratio: f64,
    },
    /// Unified $O(n)$ Featherstone ABA multi-body articulation & Active Ragdoll solver driven by
    /// either an inline [`gauge_geom::skel::Skeleton`] or URDF XML, exporting OpenUSD `UsdSkel`
    /// (`SkelRoot` + `Skeleton` + `SkelAnimation`) `.usda`.
    Articulation {
        #[serde(default)]
        skeleton: Option<gauge_geom::skel::Skeleton>,
        #[serde(default)]
        urdf_xml: Option<String>,
        #[serde(default)]
        graph: Option<GeoGraphSpec>,
        #[serde(default)]
        initial_q: Vec<f64>,
        #[serde(default)]
        target_q: Vec<f64>,
        #[serde(default = "default_pd_kp")]
        kp: f64,
        #[serde(default = "default_pd_kd")]
        kd: f64,
        #[serde(default = "default_pd_effort")]
        max_effort: f64,
        #[serde(default = "default_frames")]
        frames: usize,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default = "default_articulation_substeps")]
        substeps: usize,
        #[serde(default = "default_gravity")]
        gravity: [f64; 3],
        #[serde(default)]
        ground_y: Option<f64>,
    },
    /// 1D Cosserat Elastic Rod (stretch, shear, bend, twist) for cables, ropes, wires, and hair,
    /// exporting `UsdGeomBasisCurves` `.usda`.
    CosseratRod {
        #[serde(default)]
        points: Vec<[f64; 3]>,
        #[serde(default = "default_rod_start")]
        start: [f64; 3],
        #[serde(default = "default_rod_end")]
        end: [f64; 3],
        #[serde(default = "default_rod_segments")]
        segments: usize,
        #[serde(default = "default_rod_radius")]
        radius: f64,
        #[serde(default = "default_rod_density")]
        density: f64,
        #[serde(default = "default_rod_stretch")]
        stretch_compliance: f64,
        #[serde(default = "default_rod_bend")]
        bend_compliance: f64,
        #[serde(default = "default_rod_twist")]
        twist_compliance: f64,
        #[serde(default)]
        pinned_nodes: Vec<usize>,
        #[serde(default)]
        pinned_orientations: Vec<usize>,
        #[serde(default = "default_frames")]
        frames: usize,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default = "default_articulation_substeps")]
        substeps: usize,
        #[serde(default = "default_gravity")]
        gravity: [f64; 3],
        #[serde(default)]
        ground_y: Option<f64>,
    },
    /// Unified two-way multiphysics coupling (rigid bodies / cups / URDF articulation ↔ MPM,
    /// Eulerian fluid/pyro, deformable cloth, and 1D Cosserat rods) via shared dynamic SDFs.
    Coupled {
        #[serde(default)]
        solids: Vec<CoupledSolidSpec>,
        #[serde(default)]
        urdf_xml: Option<String>,
        #[serde(default)]
        mpm: Option<Box<CoupledMpmSpec>>,
        #[serde(default)]
        fluid: Option<Box<CoupledFluidSpec>>,
        #[serde(default)]
        cloth: Option<Box<CoupledClothSpec>>,
        #[serde(default)]
        rods: Vec<CoupledRodSpec>,
        #[serde(default)]
        phs_ports: Vec<PhsPortSpec>,
        #[serde(default = "default_frames")]
        frames: usize,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default = "default_substeps")]
        substeps: usize,
        #[serde(default = "default_gravity")]
        gravity: [f64; 3],
        #[serde(default)]
        ground_y: Option<f64>,
    },
    /// Energy-preserving Port-Hamiltonian multiphysics coupling (rigid bodies ↔ DEC soft surface
    /// via skew-symmetric power-conserving Dirac ports and Implicit Midpoint symplectic integration).
    PortHamiltonian {
        graph: GeoGraphSpec,
        #[serde(default)]
        bodies: Vec<PhsBodySpec>,
        #[serde(default)]
        ports: Vec<PhsPortSpec>,
        #[serde(default = "default_stretch")]
        stretch_stiffness: f64,
        #[serde(default = "default_bend")]
        bending_stiffness: f64,
        #[serde(default)]
        surface_damping: f64,
        #[serde(default)]
        pinned_vertices: Vec<usize>,
        #[serde(default = "default_frames")]
        frames: usize,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default = "default_substeps")]
        substeps: usize,
        #[serde(default = "default_gravity")]
        gravity: [f64; 3],
    },
    /// 3D volumetric Stable Neo-Hookean tetrahedral FEM continuum solver with optional IPC contact.
    TetFem(TetFemSpec),
}

fn default_vbd_iters() -> u32 {
    12
}

/// Translational rigid body participating in [`SimSolverSpec::PortHamiltonian`].
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PhsBodySpec {
    #[serde(default)]
    pub name: String,
    pub position: [f64; 3],
    #[serde(default)]
    pub velocity: [f64; 3],
    #[serde(default = "default_coupled_mass")]
    pub mass: f64,
    #[serde(default)]
    pub damping: f64,
}

/// Endpoint of a power-conserving Dirac coupling port in [`SimSolverSpec::PortHamiltonian`].
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PhsEndpointSpec {
    RigidBody { index: usize },
    SurfaceVertex { index: usize },
}

/// Declarative skew-symmetric Dirac coupling port with spring storage `stiffness` and Rayleigh
/// damper `damping`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PhsPortSpec {
    pub a: PhsEndpointSpec,
    pub b: PhsEndpointSpec,
    #[serde(default)]
    pub rest_offset: Option<[f64; 3]>,
    #[serde(default = "default_phs_stiffness")]
    pub stiffness: f64,
    #[serde(default)]
    pub damping: f64,
}

fn default_phs_stiffness() -> f64 {
    200.0
}

/// Rigid or kinematic solid boundary participating in [`SimSolverSpec::Coupled`].
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CoupledSolidSpec {
    #[serde(default)]
    pub name: String,
    pub shape: CoupledShapeSpec,
    #[serde(default)]
    pub position: [f64; 3],
    #[serde(default)]
    pub linear_velocity: [f64; 3],
    #[serde(default)]
    pub angular_velocity: [f64; 3],
    /// Mass in kg (`0.0` or `kinematic = true` creates a kinematic solid whose velocity is prescribed).
    #[serde(default = "default_coupled_mass")]
    pub mass: f64,
    #[serde(default)]
    pub kinematic: bool,
    #[serde(default = "default_friction")]
    pub friction: f64,
}

fn default_coupled_mass() -> f64 {
    1.0
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CoupledShapeSpec {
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
    Cup {
        outer_radius: f64,
        inner_radius: f64,
        height: f64,
        bottom_thickness: f64,
    },
}

pub use coupled::{CoupledFluidSpec, CoupledMpmSpec, MpmIntegratorSpec};

fn default_pd_kp() -> f64 {
    120.0
}
fn default_pd_kd() -> f64 {
    18.0
}
fn default_pd_effort() -> f64 {
    200.0
}
fn default_articulation_substeps() -> usize {
    8
}
fn default_rod_start() -> [f64; 3] {
    [0.0, 1.0, 0.0]
}
fn default_rod_end() -> [f64; 3] {
    [1.0, 1.0, 0.0]
}
fn default_rod_segments() -> usize {
    12
}
fn default_rod_radius() -> f64 {
    0.015
}
fn default_rod_density() -> f64 {
    0.4
}
fn default_rod_stretch() -> f64 {
    1e-6
}
fn default_rod_bend() -> f64 {
    2e-3
}
fn default_rod_twist() -> f64 {
    4e-3
}

pub use coupled::MpmMaterialSpec;

fn default_mpm_dims() -> [usize; 3] {
    [24, 24, 24]
}

fn default_mpm_voxel_size() -> f64 {
    0.1
}

fn default_mpm_origin() -> [f64; 3] {
    [-1.2, 0.0, -1.2]
}

fn default_mpm_particle_spacing() -> f64 {
    0.065
}

fn default_mpm_density() -> f64 {
    1000.0
}

fn default_mpm_friction() -> f64 {
    0.25
}

fn default_fluid_dims() -> [usize; 3] {
    [24, 32, 24]
}

fn default_fluid_voxel_size() -> f32 {
    0.08
}

fn default_fluid_origin() -> [f32; 3] {
    [-0.96, 0.0, -0.96]
}

fn default_fluid_substeps() -> usize {
    2
}

fn default_buoyancy_beta() -> f32 {
    0.012
}

fn default_vorticity() -> f32 {
    1.5
}

fn default_dissipation() -> f32 {
    0.15
}

fn default_cooling() -> f32 {
    0.8
}

fn default_emitter_temp() -> f32 {
    1800.0
}

fn default_emitter_density() -> f32 {
    4.0
}

/// Spherical smoke/fire/velocity emitter specification for `SmokeFluid`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FluidEmitterSpec {
    pub center: [f32; 3],
    pub radius: f32,
    #[serde(default = "default_emitter_density")]
    pub density_rate: f32,
    #[serde(default = "default_emitter_temp")]
    pub temperature: f32,
    #[serde(default)]
    pub fuel_rate: f32,
    #[serde(default)]
    pub velocity: [f32; 3],
}

/// Serializable record of one broken glue bond event.
#[derive(Clone, Debug, Serialize)]
pub struct BreakEventRecord {
    pub time_sec: f64,
    pub piece_a: i64,
    pub piece_b: i64,
    pub anchor: [f64; 3],
    pub impulse: f64,
}

/// JSON report returned by `gauge scene` (`op: "sim"`).
#[derive(Clone, Debug, Default, Serialize)]
pub struct SimReport {
    pub solver: String,
    pub frames: usize,
    pub fps: f64,
    pub piece_count: usize,
    pub initial_bonds: usize,
    pub intact_bonds: usize,
    pub broken_bonds: usize,
    pub break_events: Vec<BreakEventRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_obstacle_clearance: Option<f64>,
    pub min_y: f64,
    pub max_speed: f64,
    pub final_positions: Vec<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usd_out: Option<PathBuf>,
    pub usd_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exr_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exr_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_volume_blocks: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub volume_stats: Option<VolumeRenderStats>,
    /// True when the simulation offloaded its core compute stages onto `gauge-gpu`.
    #[serde(default)]
    pub gpu_accelerated: bool,
    /// Peak Newton 3rd-law momentum conservation residual across coupled solid–continuum steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub momentum_residual: Option<f64>,
    /// Peak discrete Port-Hamiltonian energy-balance residual `|(H_{n+1} - H_n) + D - W_ext|`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub energy_balance_residual: Option<f64>,
    /// Total cumulative Rayleigh dissipation energy across Port-Hamiltonian steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dissipated_energy: Option<f64>,
}

fn write_usd_file(base_dir: &Path, rel: &Path, stage: &UsdStage) -> Result<(PathBuf, usize)> {
    let path = base_dir.join(rel);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| EngineError::msg(format!("making {}: {e}", parent.display())))?;
    }
    let text = write_usda(stage);
    let len = text.len();
    std::fs::write(&path, text)
        .map_err(|e| EngineError::msg(format!("writing {}: {e}", path.display())))?;
    Ok((path, len))
}

fn shift_geo_to_local(geo: &GeoTable, origin: [f64; 3]) -> GeoTable {
    let mut local = geo.clone();
    for p in &mut local.positions {
        p[0] -= origin[0];
        p[1] -= origin[1];
        p[2] -= origin[2];
    }
    local
}

/// Execute a declarative DOP [`SimRequest`] (`gauge scene`, `op: "sim"`).
pub fn run_sim_request(req: &SimRequest, base_dir: &Path) -> Result<SimReport> {
    run_sim_request_with_loader(req, base_dir, None)
}

fn run_sim_request_with_loader(
    req: &SimRequest,
    base_dir: &Path,
    loader: Option<&dyn gauge_sim::accel::PhysicsAcceleratorLoader>,
) -> Result<SimReport> {
    match &req.solver {
        SimSolverSpec::RbdFracture {
            graph,
            frames,
            fps,
            substeps,
            density,
            gravity,
            ground_y,
            restitution,
            friction,
            glue_strength,
            pinned_pieces,
            impulses,
        } => {
            let frames = (*frames).max(1);
            let fps = if fps.is_finite() && *fps > 0.0 {
                *fps
            } else {
                24.0
            };
            let substeps = (*substeps).clamp(1, 32);
            let eval = eval_geo_graph(graph)?;

            let fracture_res = FractureResult {
                geo: eval.geo.clone(),
                piece_count: eval
                    .geo
                    .split_by_prim_int_attr("piece")
                    .map(|m| m.len())
                    .unwrap_or(1),
                constraints: eval.constraints.clone(),
            };

            let step_flicks = substep_flicks(fps, substeps);
            let cfg = FractureSimConfig {
                density: density.max(1e-3),
                gravity: *gravity,
                glue_strength: glue_strength.max(0.0),
                restitution: restitution.clamp(0.0, 1.0),
                friction: friction.max(0.0),
                step_flicks,
                ..FractureSimConfig::default()
            };

            let mut world = FractureWorld::from_fracture_result(&fracture_res, cfg)
                .ok_or_else(|| {
                    EngineError::msg(
                        "rbd_fracture requires input GeoTable with integer primitive attribute `piece` (e.g. from `voronoi_fracture`)",
                    )
                })?;

            if let Some(gy) = *ground_y {
                world.add_plane([0.0, gy, 0.0], [0.0, 1.0, 0.0]);
            }
            for &idx in pinned_pieces {
                world.pin_piece(idx);
            }

            // Keep COM-local shard geometry for exact animated OpenUSD output.
            let split_shards: BTreeMap<i64, GeoTable> = eval
                .geo
                .split_by_prim_int_attr("piece")
                .map_err(|e| EngineError::msg(format!("splitting fracture shards: {e}")))?;
            let local_shards: Vec<(i64, GeoTable)> = world
                .pieces
                .iter()
                .filter_map(|p| {
                    split_shards
                        .get(&p.piece_id)
                        .map(|g| (p.piece_id, shift_geo_to_local(g, p.pose.trans)))
                })
                .collect();

            let initial_bonds = world.bonds.len();
            let mut trajectories: Vec<Vec<(f64, [[f64; 4]; 4])>> =
                vec![Vec::with_capacity(frames); world.pieces.len()];
            let mut max_speed = 0.0f64;

            for frame in 0..frames {
                for imp in impulses {
                    if imp.frame == frame {
                        world.apply_impact_impulse(imp.point, imp.radius, imp.impulse);
                    }
                }
                for (i, p) in world.pieces.iter().enumerate() {
                    let q = p.pose.rot;
                    let m = UsdTransform::matrix_from_se3(p.pose.trans, [q.x, q.y, q.z, q.w]);
                    trajectories[i].push((frame as f64, m));
                    let spd =
                        (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2]).sqrt();
                    max_speed = max_speed.max(spd);
                }
                if frame + 1 < frames {
                    for _ in 0..substeps {
                        world.step();
                    }
                }
            }

            let intact_bonds = world.intact_bond_count();
            let broken_bonds = initial_bonds.saturating_sub(intact_bonds);
            let final_positions: Vec<[f64; 3]> =
                world.pieces.iter().map(|p| p.pose.trans).collect();
            let min_y = final_positions
                .iter()
                .map(|p| p[1])
                .fold(f64::INFINITY, f64::min);
            let break_events: Vec<BreakEventRecord> = world
                .break_events
                .iter()
                .map(|ev| BreakEventRecord {
                    time_sec: ev.time.seconds(),
                    piece_a: ev.piece_a,
                    piece_b: ev.piece_b,
                    anchor: ev.anchor,
                    impulse: ev.impulse,
                })
                .collect();

            let (usd_out, usd_bytes) = if let Some(rel) = &req.usd_out {
                let mut stage = UsdStage::new("World");
                stage.fps = fps;
                stage.start_frame = Some(0.0);
                stage.end_frame = Some((frames - 1) as f64);
                stage.doc = Some(format!(
                    "Gauge RBD Fracture DOP ({} shards, {} broken bonds)",
                    world.pieces.len(),
                    broken_bonds
                ));
                let mat_name = format!("{}_mat", req.name);
                stage.materials.push(UsdMaterial {
                    name: mat_name.clone(),
                    ..UsdMaterial::default()
                });
                let mat_path = stage.material_path(&mat_name);

                let mut root_xf = UsdXform::new(&req.name);
                for (idx, (piece_id, local_geo)) in local_shards.into_iter().enumerate() {
                    let mut shard_xf = UsdXform::new(format!("Shard_{piece_id}"));
                    shard_xf.transform =
                        UsdTransform::TimeSampledMatrices(std::mem::take(&mut trajectories[idx]));
                    let mut mesh = UsdMesh::from_geo("Geo", local_geo);
                    mesh.material_binding = Some(mat_path.clone());
                    shard_xf.children.push(UsdPrim::Mesh(mesh));
                    root_xf.children.push(UsdPrim::Xform(shard_xf));
                }
                stage.children.push(UsdPrim::Xform(root_xf));
                let (p, n) = write_usd_file(base_dir, rel, &stage)?;
                (Some(p), n)
            } else {
                (None, 0)
            };

            Ok(SimReport {
                solver: "rbd_fracture".to_owned(),
                frames,
                fps,
                piece_count: world.pieces.len(),
                initial_bonds,
                intact_bonds,
                broken_bonds,
                break_events,
                min_obstacle_clearance: None,
                min_y: if min_y.is_finite() { min_y } else { 0.0 },
                max_speed,
                final_positions,
                usd_out,
                usd_bytes,
                exr_out: None,
                exr_bytes: None,
                active_volume_blocks: None,
                volume_stats: None,
                gpu_accelerated: false,
                momentum_residual: None,
                ..SimReport::default()
            })
        }
        SimSolverSpec::IpcCloth {
            graph,
            frames,
            fps,
            substeps,
            gravity,
            stretch_stiffness,
            bending_stiffness,
            linear_damping,
            d_hat,
            kappa,
            enable_self_collision,
            pinned_vertices,
            obstacles,
            use_gpu_vbd,
            use_avbd,
            use_planar_dat,
            gmdl_path,
            vbd_iterations,
        } => {
            let frames = (*frames).max(1);
            let fps = if fps.is_finite() && *fps > 0.0 {
                *fps
            } else {
                24.0
            };
            let substeps = (*substeps).clamp(1, 16);
            let eval = eval_geo_graph(graph)?;
            let tris = eval.geo.triangulate_point_indices();
            if tris.is_empty() {
                return Err(EngineError::msg(
                    "ipc_cloth requires input geometry with at least one polygon",
                ));
            }
            let step_flicks = substep_flicks(fps, substeps);
            let dt = step_flicks as f64 / FLICKS_PER_SECOND as f64;

            let mut spec = SurfaceMeshSpec::try_new(eval.geo.positions.clone(), tris, step_flicks)
                .map_err(|e| EngineError::msg(format!("building DEC surface spec: {e}")))?;
            spec.gravity = *gravity;
            spec.stretch_stiffness = stretch_stiffness.max(0.0);
            spec.bending_stiffness = bending_stiffness.max(0.0);
            spec.linear_damping = linear_damping.max(0.0);
            for &v in pinned_vertices {
                if v < spec.pinned.len() {
                    spec.pinned[v] = true;
                }
            }

            let obs: Vec<IpcObstacle> = obstacles
                .iter()
                .map(|o| match *o {
                    IpcObstacleSpec::Plane { point, normal } => {
                        IpcObstacle::Plane { point, normal }
                    }
                    IpcObstacleSpec::Sphere { center, radius } => {
                        IpcObstacle::Sphere { center, radius }
                    }
                })
                .collect();

            let ipc_cfg = IpcConfig {
                d_hat: *d_hat,
                kappa: *kappa,
                enable_self_collision: *enable_self_collision,
                ccd_eta: 0.8,
                ..IpcConfig::default()
            };
            let fallback_opt = default_physics_optimizer(None);
            let cloth_opt = build_cloth_optimizer_from_gmdl_with_loader(
                base_dir,
                gmdl_path.as_deref(),
                *use_planar_dat,
                &spec,
                &obs,
                fallback_opt,
                loader,
            )?;
            let opt_cfg = OptimizeConfig {
                max_iters: 60,
                grad_tol: 1e-4,
                ..OptimizeConfig::default()
            };
            let ctx = SolveContext::default();

            let mut state = SurfaceState {
                time: Time::ZERO,
                step: 0,
                positions: eval.geo.positions.clone(),
                velocities: vec![[0.0; 3]; eval.geo.positions.len()],
            };

            let plane_obs: Vec<([f32; 3], f32)> = obs
                .iter()
                .filter_map(|o| match o {
                    IpcObstacle::Plane { point, normal } => {
                        let len =
                            (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
                                .sqrt()
                                .max(1e-12);
                        let n = [
                            (normal[0] / len) as f32,
                            (normal[1] / len) as f32,
                            (normal[2] / len) as f32,
                        ];
                        let off =
                            ((point[0] * normal[0] + point[1] * normal[1] + point[2] * normal[2])
                                / len) as f32;
                        Some((n, off))
                    }
                    _ => None,
                })
                .collect();
            let vbd_plane = plane_obs
                .first()
                .map(|&(n, off)| (n, off, *kappa as f32, *d_hat as f32));
            let mut extra_planes = [([0.0f32, 1.0, 0.0], 0.0f32); 3];
            let extra_plane_count = plane_obs.len().saturating_sub(1).min(3);
            for (dst, &src) in extra_planes
                .iter_mut()
                .zip(plane_obs.iter().skip(1).take(3))
            {
                *dst = src;
            }
            let vbd_eligible = (*use_gpu_vbd || *use_avbd)
                && gmdl_path.is_none()
                && cloth_opt.descriptor().kind == SolverBackendKind::ZeroModel
                && !*enable_self_collision
                && plane_obs.len() == obs.len()
                && plane_obs.len() <= 4
                && spec.bending_stiffness <= 0.0
                && matches!(spec.elastic, gauge_sim::SurfaceElasticModel::Linearized);
            let vbd_req = VbdSurfaceRequest {
                dt: dt as f32,
                stretch_k: spec.stretch_stiffness as f32,
                iterations: (*vbd_iterations).max(1),
                plane: vbd_plane,
                extra_planes,
                extra_plane_count: extra_plane_count as u8,
            };

            let mut max_speed = 0.0f64;
            let mut gpu_accelerated = false;
            let avbd_cfg = AvbdSurfaceConfig::default();
            for _frame in 0..frames {
                for _sub in 0..substeps {
                    if vbd_eligible
                        && let Some(backend) = sim_gpu_backend()
                        && if *use_avbd {
                            backend.step_surface_avbd(&spec, &mut state, &vbd_req, &avbd_cfg)
                        } else {
                            backend.step_surface_vbd(&spec, &mut state, &vbd_req)
                        }
                        .is_some()
                    {
                        gpu_accelerated = true;
                        continue;
                    }
                    let (next, _out) = step_surface_ipc(
                        &spec,
                        &state,
                        dt,
                        &obs,
                        ipc_cfg,
                        cloth_opt.as_ref(),
                        &opt_cfg,
                        &ctx,
                    )
                    .map_err(|e| EngineError::msg(format!("IPC step failed: {e}")))?;
                    state = next;
                }
                for v in &state.velocities {
                    max_speed = max_speed.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
                }
            }

            let mut min_clearance = f64::INFINITY;
            for &p in &state.positions {
                for o in &obs {
                    let d = match *o {
                        IpcObstacle::Plane { point, normal } => {
                            let len = (normal[0] * normal[0]
                                + normal[1] * normal[1]
                                + normal[2] * normal[2])
                                .sqrt()
                                .max(1e-12);
                            ((p[0] - point[0]) * normal[0]
                                + (p[1] - point[1]) * normal[1]
                                + (p[2] - point[2]) * normal[2])
                                / len
                        }
                        IpcObstacle::Sphere { center, radius } => {
                            let dx = p[0] - center[0];
                            let dy = p[1] - center[1];
                            let dz = p[2] - center[2];
                            (dx * dx + dy * dy + dz * dz).sqrt() - radius
                        }
                        IpcObstacle::Triangle { .. } => f64::INFINITY,
                    };
                    min_clearance = min_clearance.min(d);
                }
            }

            let mut final_geo = eval.geo;
            final_geo.positions = state.positions.clone();
            final_geo
                .compute_normals()
                .map_err(|e| EngineError::msg(format!("recomputing deformed normals: {e}")))?;

            let (usd_out, usd_bytes) = if let Some(rel) = &req.usd_out {
                let mut stage = UsdStage::new("World");
                stage.fps = fps;
                stage.doc = Some("Gauge IPC Deformable Cloth DOP output".to_owned());
                let mat_name = format!("{}_mat", req.name);
                stage.materials.push(UsdMaterial {
                    name: mat_name.clone(),
                    ..UsdMaterial::default()
                });
                let mut mesh = UsdMesh::from_geo(&req.name, final_geo);
                mesh.material_binding = Some(stage.material_path(&mat_name));
                stage.children.push(UsdPrim::Mesh(mesh));
                let (p, n) = write_usd_file(base_dir, rel, &stage)?;
                (Some(p), n)
            } else {
                (None, 0)
            };

            let min_y = state
                .positions
                .iter()
                .map(|p| p[1])
                .fold(f64::INFINITY, f64::min);

            Ok(SimReport {
                solver: "ipc_cloth".to_owned(),
                frames,
                fps,
                piece_count: 1,
                min_obstacle_clearance: min_clearance.is_finite().then_some(min_clearance),
                min_y: if min_y.is_finite() { min_y } else { 0.0 },
                max_speed,
                final_positions: state.positions,
                usd_out,
                usd_bytes,
                gpu_accelerated,
                ..SimReport::default()
            })
        }
        SimSolverSpec::SmokeFluid {
            dims,
            voxel_size,
            origin,
            frames,
            fps,
            substeps,
            buoyancy_beta,
            vorticity_confinement,
            density_dissipation,
            temperature_cooling,
            open_top,
            emitters,
            exr_out,
            render,
            field_wrangle,
            field_params,
            advection,
            turbulence,
            max_vram_bytes,
        } => {
            check_fluid_budget(*dims, *max_vram_bytes)?;
            let frames = (*frames).max(1);
            let fps = if fps.is_finite() && *fps > 0.0 {
                *fps
            } else {
                24.0
            };
            let substeps = (*substeps).clamp(1, 16);
            let dt = (1.0 / (fps * substeps as f64)) as f32;
            let field_kernel = match field_wrangle.as_deref().map(str::trim) {
                Some(code) if !code.is_empty() => Some(CompiledFieldKernel::compile(code)?),
                _ => None,
            };

            let cfg = FluidConfig {
                dims: *dims,
                voxel_size: *voxel_size,
                origin: *origin,
                buoyancy_beta: *buoyancy_beta,
                vorticity_confinement: *vorticity_confinement,
                density_dissipation: *density_dissipation,
                temperature_cooling: *temperature_cooling,
                open_top: *open_top,
                advection_scheme: advection.to_sim(),
                turbulence_model: turbulence.to_sim(),
                ..FluidConfig::default()
            };
            let mut grid = FluidGrid::new(cfg).map_err(EngineError::msg)?;
            let sim_emitters: Vec<FluidEmitter> = emitters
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

            let (mut max_speed, mut last_centroid_y, mut gpu_accelerated) =
                (0.0f64, origin[1] as f64, false);
            let accel = physics_accelerator();
            for frame in 0..frames {
                for sub in 0..substeps {
                    if let Some(ref kernel) = field_kernel {
                        let t_sec = (frame as f32 / fps as f32) + sub as f32 * dt;
                        kernel.apply_to_fluid(&mut grid, *field_params, t_sec, dt);
                    }
                    let st = if let Some(gpu_st) =
                        sim_gpu_backend().and_then(|b| b.step_fluid(&mut grid, &sim_emitters, dt))
                    {
                        gpu_accelerated = true;
                        gpu_st
                    } else {
                        grid.step_with_accelerator(&sim_emitters, dt, accel.as_ref())
                    };
                    max_speed = max_speed.max(st.max_speed as f64);
                    last_centroid_y = st.density_centroid_y as f64;
                }
            }

            let (sparse_rho, sparse_temp) = grid.extract_sparse_volumes(1e-3);
            let active_blocks = sparse_rho.active_block_count();
            let (lo, hi) = sparse_rho.world_bounds();

            let (exr_path, exr_bytes, volume_stats) = if let Some(rel) = exr_out {
                let rcfg = render.clone().unwrap_or_default();
                let (img, stats) = render_sparse_volume_exr(&sparse_rho, Some(&sparse_temp), &rcfg);
                let bytes = write_exr(&img)
                    .map_err(|e| EngineError::msg(format!("encoding volumetric EXR: {e}")))?;
                let path = base_dir.join(rel);
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| {
                        EngineError::msg(format!("making {}: {e}", parent.display()))
                    })?;
                }
                let nbytes = bytes.len();
                std::fs::write(&path, bytes)
                    .map_err(|e| EngineError::msg(format!("writing {}: {e}", path.display())))?;
                (Some(path), Some(nbytes), Some(stats))
            } else {
                (None, None, None)
            };

            let (usd_out, usd_bytes) = if let Some(rel) = &req.usd_out {
                // Write a real lossless binary `.gvdb` sparse volume next to the `.usda` stage so
                // `gauge-compose` and downstream tools load the exact simulated 8^3 blocks.
                let gvdb_filename = format!("{}.gvdb", req.name);
                let usd_abs = base_dir.join(rel);
                if let Some(parent) = usd_abs.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| {
                        EngineError::msg(format!("making {}: {e}", parent.display()))
                    })?;
                }
                let gvdb_abs = usd_abs.parent().unwrap_or(base_dir).join(&gvdb_filename);
                let mut archive = gauge_interchange::gvdb::GvdbArchive::new();
                archive.insert("density", sparse_rho);
                archive.insert("temperature", sparse_temp);
                let gvdb_bytes = gauge_interchange::gvdb::write_gvdb(&archive)
                    .map_err(|e| EngineError::msg(format!("encoding gvdb: {e}")))?;
                std::fs::write(&gvdb_abs, gvdb_bytes).map_err(|e| {
                    EngineError::msg(format!("writing {}: {e}", gvdb_abs.display()))
                })?;

                let mut stage = UsdStage::new("World");
                stage.fps = fps;
                stage.doc =
                    Some("Gauge Eulerian Sparse-8^3 Pyro/Smoke Fluid DOP output".to_owned());
                let extent = [
                    [lo[0] as f64, lo[1] as f64, lo[2] as f64],
                    [hi[0] as f64, hi[1] as f64, hi[2] as f64],
                ];
                stage.children.push(UsdPrim::Volume(UsdVolume {
                    name: format!("{}_density", req.name),
                    file_path: gvdb_filename.clone(),
                    file_path_time_samples: Vec::new(),
                    grid_name: "density".to_owned(),
                    voxel_size: *voxel_size as f64,
                    extent,
                    transform: UsdTransform::Identity,
                }));
                stage.children.push(UsdPrim::Volume(UsdVolume {
                    name: format!("{}_temperature", req.name),
                    file_path: gvdb_filename,
                    file_path_time_samples: Vec::new(),
                    grid_name: "temperature".to_owned(),
                    voxel_size: *voxel_size as f64,
                    extent,
                    transform: UsdTransform::Identity,
                }));
                let (p, n) = write_usd_file(base_dir, rel, &stage)?;
                (Some(p), n)
            } else {
                (None, 0)
            };

            let center_x = 0.5 * (lo[0] as f64 + hi[0] as f64);
            let center_z = 0.5 * (lo[2] as f64 + hi[2] as f64);
            Ok(SimReport {
                solver: "smoke_fluid".to_owned(),
                frames,
                fps,
                piece_count: active_blocks,
                min_y: lo[1] as f64,
                max_speed,
                final_positions: vec![[center_x, last_centroid_y, center_z]],
                usd_out,
                usd_bytes,
                exr_out: exr_path,
                exr_bytes,
                active_volume_blocks: Some(active_blocks),
                volume_stats,
                gpu_accelerated,
                ..SimReport::default()
            })
        }
        SimSolverSpec::Mpm {
            graph,
            material,
            dims,
            voxel_size,
            origin,
            particle_spacing,
            density,
            initial_velocity,
            frames,
            fps,
            gravity,
            boundary_friction,
            surface_voxel_size,
            particle_radius,
            gvdb_out,
            field_wrangle,
            field_params,
            integrator,
            flip_ratio,
        } => {
            let frames = (*frames).max(1);
            let fps = if fps.is_finite() && *fps > 0.0 {
                *fps
            } else {
                24.0
            };
            let dt = 1.0 / fps;
            let field_kernel = match field_wrangle.as_deref().map(str::trim) {
                Some(code) if !code.is_empty() => Some(CompiledFieldKernel::compile(code)?),
                _ => None,
            };
            let eval = eval_geo_graph(graph)
                .map_err(|e| EngineError::msg(format!("evaluating mpm input geo: {e}")))?;

            let mut solver = MpmSolver::new(MpmConfig {
                dims: *dims,
                voxel_size: *voxel_size,
                origin: *origin,
                gravity: *gravity,
                material: MpmMaterial::from(material),
                boundary_friction: *boundary_friction,
                integrator: integrator.to_sim(),
                flip_ratio: flip_ratio.clamp(0.0, 1.0),
                ..MpmConfig::default()
            })
            .map_err(|e| EngineError::msg(format!("initializing mpm solver: {e}")))?;

            let seeded = solver
                .seed_from_geo(&eval.geo, *particle_spacing, *density, *initial_velocity)
                .map_err(|e| EngineError::msg(format!("seeding mpm particles: {e}")))?;
            if seeded == 0 {
                return Err(EngineError::msg(
                    "mpm solver seeded 0 particles inside grid domain (check geometry vs origin/dims)",
                ));
            }

            let mut max_speed = 0.0f64;
            let mut last_stats = solver.stats(0);
            let mut gpu_accelerated = false;

            // Prefer persistent VRAM-resident `GpuMpmSession` (1 upload, F fused G2P2G dispatches,
            // 1 download — eliminating per-frame PCIe particle copies) when no per-frame CPU
            // `field_wrangle` force field is active.
            if field_kernel.is_none()
                && let Some(mut session) =
                    sim_gpu_backend().and_then(|b| b.create_mpm_session(&solver))
            {
                let substeps = solver.compute_cfl_substeps(dt);
                let sub_dt = (dt / substeps as f64) as f32;
                let mut ok = true;
                for _frame in 0..frames {
                    if !session.step(substeps as u32, sub_dt) {
                        ok = false;
                        break;
                    }
                }
                if ok && session.download_into(&mut solver) {
                    gpu_accelerated = true;
                    last_stats = solver.stats(substeps);
                    max_speed = last_stats.max_speed;
                }
            }

            if !gpu_accelerated {
                for frame in 0..frames {
                    if let Some(ref kernel) = field_kernel {
                        let t_sec = (frame as f64 * dt) as f32;
                        kernel.apply_to_mpm(&mut solver, *field_params, t_sec, dt);
                    }
                    last_stats = if let Some(gpu_st) =
                        sim_gpu_backend().and_then(|b| b.step_mpm_one(&mut solver, dt))
                    {
                        gpu_accelerated = true;
                        gpu_st
                    } else {
                        solver
                            .step(dt)
                            .map_err(|e| EngineError::msg(format!("mpm step failed: {e}")))?
                    };
                    max_speed = max_speed.max(last_stats.max_speed);
                }
            }

            let sparse_vol = solver.extract_density_volume();
            let active_blocks = sparse_vol.active_block_count();

            if let Some(rel) = gvdb_out {
                let gvdb_abs = base_dir.join(rel);
                if let Some(parent) = gvdb_abs.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| {
                        EngineError::msg(format!("making {}: {e}", parent.display()))
                    })?;
                }
                let mut archive = gauge_interchange::gvdb::GvdbArchive::new();
                archive.insert("density", sparse_vol);
                let bytes = gauge_interchange::gvdb::write_gvdb(&archive)
                    .map_err(|e| EngineError::msg(format!("encoding mpm gvdb: {e}")))?;
                std::fs::write(&gvdb_abs, bytes).map_err(|e| {
                    EngineError::msg(format!("writing {}: {e}", gvdb_abs.display()))
                })?;
            }

            let (usd_out, usd_bytes) = if let Some(rel) = &req.usd_out {
                let surf_vox = surface_voxel_size.unwrap_or((*voxel_size * 0.85).max(0.02));
                let p_rad = particle_radius.unwrap_or((*particle_spacing * 1.25).max(surf_vox));
                let surface_geo = solver
                    .reconstruct_surface_geo(surf_vox, p_rad)
                    .map_err(|e| EngineError::msg(format!("reconstructing mpm surface: {e}")))?;
                let mut stage = UsdStage::new("World");
                stage.fps = fps;
                stage.doc = Some("Gauge Unified MLS-MPM / APIC Continuum DOP output".to_owned());
                let mat_name = format!("{}_mat", req.name);
                stage.materials.push(UsdMaterial {
                    name: mat_name.clone(),
                    diffuse_color: match material {
                        MpmMaterialSpec::Liquid { .. } => [0.12, 0.45, 0.82],
                        MpmMaterialSpec::NeoHookean { .. } => [0.85, 0.25, 0.35],
                        MpmMaterialSpec::Snow { .. } => [0.92, 0.95, 0.98],
                        MpmMaterialSpec::Sand { .. } => [0.84, 0.72, 0.46],
                        MpmMaterialSpec::Metal { .. } => [0.74, 0.76, 0.80],
                    },
                    roughness: match material {
                        MpmMaterialSpec::Liquid { .. } => 0.08,
                        MpmMaterialSpec::NeoHookean { .. } => 0.3,
                        MpmMaterialSpec::Snow { .. } => 0.78,
                        MpmMaterialSpec::Sand { .. } => 0.85,
                        MpmMaterialSpec::Metal { .. } => 0.25,
                    },
                    metallic: if matches!(material, MpmMaterialSpec::Metal { .. }) {
                        0.85
                    } else {
                        0.0
                    },
                    ..UsdMaterial::default()
                });
                let mut mesh = UsdMesh::from_geo(&req.name, surface_geo);
                mesh.material_binding = Some(stage.material_path(&mat_name));
                stage.children.push(UsdPrim::Mesh(mesh));
                let (p, n) = write_usd_file(base_dir, rel, &stage)?;
                (Some(p), n)
            } else {
                (None, 0)
            };

            Ok(SimReport {
                solver: "mpm".to_owned(),
                frames,
                fps,
                piece_count: last_stats.particle_count,
                initial_bonds: 0,
                intact_bonds: 0,
                broken_bonds: 0,
                break_events: Vec::new(),
                min_obstacle_clearance: None,
                min_y: last_stats.min_y,
                max_speed,
                final_positions: vec![last_stats.center_of_mass],
                usd_out,
                usd_bytes,
                exr_out: None,
                exr_bytes: None,
                active_volume_blocks: Some(active_blocks),
                volume_stats: None,
                gpu_accelerated,
                momentum_residual: None,
                ..SimReport::default()
            })
        }
        SimSolverSpec::Articulation {
            skeleton,
            urdf_xml,
            graph,
            initial_q,
            target_q,
            kp,
            kd,
            max_effort,
            frames,
            fps,
            substeps,
            gravity,
            ground_y,
        } => {
            let frames = (*frames).max(1);
            let fps = if fps.is_finite() && *fps > 0.0 {
                *fps
            } else {
                24.0
            };
            let substeps = (*substeps).max(1);
            let dt = 1.0 / (fps * substeps as f64);

            let (skel, mut bound_geo) = if let Some(xml) = urdf_xml {
                let robot = read_urdf(xml)
                    .map_err(|e| EngineError::msg(format!("parsing articulation URDF: {e}")))?;
                (robot.skeleton, Some(robot.visual_geo))
            } else if let Some(s) = skeleton {
                s.validate()
                    .map_err(|e| EngineError::msg(format!("invalid articulation skeleton: {e}")))?;
                (s.clone(), None)
            } else {
                return Err(EngineError::msg(
                    "articulation solver requires either `skeleton` or `urdf_xml`",
                ));
            };

            if let Some(g) = graph {
                let eval = eval_geo_graph(g)
                    .map_err(|e| EngineError::msg(format!("evaluating articulation geo: {e}")))?;
                bound_geo = Some(eval.geo);
            }

            let mut state = ArticulationState::new(
                skel,
                ArticulationConfig {
                    gravity: *gravity,
                    ..ArticulationConfig::default()
                },
            );
            for (i, &val) in initial_q.iter().enumerate() {
                if i < state.q.len() {
                    state.q[i] = val;
                }
            }
            if !target_q.is_empty() {
                state.set_pd_targets(target_q, *kp, *kd, *max_effort);
            }
            state.refresh_kinematics();

            let mut colliders = Vec::new();
            if let Some(gy) = ground_y {
                colliders.push(Collider::Plane {
                    normal: [0.0, 1.0, 0.0],
                    offset: *gy,
                });
            }

            let mut trajectory: Vec<(f64, Vec<f64>)> = Vec::with_capacity(frames);
            let mut max_speed = 0.0f64;
            let mut min_y = f64::INFINITY;
            let mut empty_bodies = [];

            for f in 0..frames {
                trajectory.push((f as f64, state.q.clone()));
                for p in state.link_poses() {
                    min_y = min_y.min(p.trans[1]);
                }
                for t in state.link_twists() {
                    let s = (t.v[0] * t.v[0] + t.v[1] * t.v[1] + t.v[2] * t.v[2]).sqrt();
                    max_speed = max_speed.max(s);
                }
                if f + 1 < frames {
                    for _ in 0..substeps {
                        state.step(dt, &colliders, &mut empty_bodies);
                    }
                }
            }

            let final_positions: Vec<[f64; 3]> =
                state.link_poses().iter().map(|p| p.trans).collect();
            if !min_y.is_finite() {
                min_y = 0.0;
            }

            let (usd_out, usd_bytes) = if let Some(rel) = &req.usd_out {
                let mut stage = UsdStage::new("World");
                stage.fps = fps;
                stage.start_frame = Some(0.0);
                stage.end_frame = Some((frames.saturating_sub(1)) as f64);
                stage.doc = Some("Gauge Unified Featherstone ABA / UsdSkel output".to_owned());
                let anim = UsdSkelAnimation::from_trajectory(
                    format!("{}_anim", req.name),
                    &state.skeleton,
                    &trajectory,
                );
                let meshes = match bound_geo {
                    Some(g) if g.point_count() > 0 => {
                        vec![UsdMesh::from_geo(format!("{}_mesh", req.name), g)]
                    }
                    _ => Vec::new(),
                };
                stage.children.push(UsdPrim::SkelRoot(UsdSkelRoot {
                    name: req.name.clone(),
                    transform: UsdTransform::Identity,
                    skeleton: UsdSkeleton::from_skeleton(&state.skeleton),
                    animation: Some(anim),
                    meshes,
                }));
                let (p, n) = write_usd_file(base_dir, rel, &stage)?;
                (Some(p), n)
            } else {
                (None, 0)
            };

            Ok(SimReport {
                solver: "articulation".to_owned(),
                frames,
                fps,
                piece_count: state.skeleton.joints.len(),
                initial_bonds: state.skeleton.dof_count(),
                intact_bonds: state.skeleton.dof_count(),
                broken_bonds: 0,
                break_events: Vec::new(),
                min_obstacle_clearance: None,
                min_y,
                max_speed,
                final_positions,
                usd_out,
                usd_bytes,
                exr_out: None,
                exr_bytes: None,
                active_volume_blocks: None,
                volume_stats: None,
                gpu_accelerated: false,
                momentum_residual: None,
                ..SimReport::default()
            })
        }
        SimSolverSpec::CosseratRod {
            points,
            start,
            end,
            segments,
            radius,
            density,
            stretch_compliance,
            bend_compliance,
            twist_compliance,
            pinned_nodes,
            pinned_orientations,
            frames,
            fps,
            substeps,
            gravity,
            ground_y,
        } => {
            let frames = (*frames).max(1);
            let fps = if fps.is_finite() && *fps > 0.0 {
                *fps
            } else {
                24.0
            };
            let substeps = (*substeps).max(1);
            let dt = 1.0 / (fps * substeps as f64);

            let cfg = CosseratRodConfig {
                gravity: *gravity,
                radius: *radius,
                density: *density,
                stretch_compliance: *stretch_compliance,
                bend_compliance: *bend_compliance,
                twist_compliance: *twist_compliance,
                ..CosseratRodConfig::default()
            };
            let mut rod = if points.len() >= 2 {
                CosseratRod::from_points(points.clone(), cfg)
            } else {
                CosseratRod::straight(*start, *end, *segments, cfg)
            };
            for &idx in pinned_nodes {
                rod.pin_node(idx, None);
            }
            for &idx in pinned_orientations {
                rod.pin_orientation(idx, None);
            }

            let mut colliders = Vec::new();
            if let Some(gy) = ground_y {
                colliders.push(Collider::Plane {
                    normal: [0.0, 1.0, 0.0],
                    offset: *gy,
                });
            }

            let accel = physics_accelerator();
            let mut max_speed = 0.0f64;
            let mut min_y = f64::INFINITY;
            for f in 0..frames {
                for p in &rod.positions {
                    min_y = min_y.min(p[1]);
                }
                for v in &rod.velocities {
                    let s = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                    max_speed = max_speed.max(s);
                }
                if f + 1 < frames {
                    for _ in 0..substeps {
                        let _ = rod.step_with_accelerator(dt, &colliders, accel.as_ref());
                    }
                }
            }
            if !min_y.is_finite() {
                min_y = 0.0;
            }

            let (usd_out, usd_bytes) = if let Some(rel) = &req.usd_out {
                let geo = rod
                    .to_geo_table()
                    .map_err(|e| EngineError::msg(format!("building rod curve geo: {e}")))?;
                let mut stage = UsdStage::new("World");
                stage.fps = fps;
                stage.doc = Some("Gauge 1D Cosserat Elastic Rod output".to_owned());
                stage
                    .children
                    .push(UsdPrim::Curves(UsdCurves::from_geo(&req.name, geo)));
                let (p, n) = write_usd_file(base_dir, rel, &stage)?;
                (Some(p), n)
            } else {
                (None, 0)
            };

            Ok(SimReport {
                solver: "cosserat_rod".to_owned(),
                frames,
                fps,
                piece_count: rod.positions.len(),
                initial_bonds: rod.orientations.len(),
                intact_bonds: rod.orientations.len(),
                min_y,
                max_speed,
                final_positions: rod.positions,
                usd_out,
                usd_bytes,
                ..SimReport::default()
            })
        }
        SimSolverSpec::Coupled {
            solids,
            urdf_xml,
            mpm,
            fluid,
            cloth,
            rods,
            phs_ports,
            frames,
            fps,
            substeps,
            gravity,
            ground_y,
        } => {
            let frames = (*frames).max(1);
            let fps = if fps.is_finite() && *fps > 0.0 {
                *fps
            } else {
                24.0
            };
            let substeps = (*substeps).clamp(1, 32);
            let dt = 1.0 / (fps * substeps as f64);

            let mut world = CoupledMultiphysicsWorld {
                gravity: *gravity,
                ..CoupledMultiphysicsWorld::default()
            };
            if let Some(gy) = ground_y {
                world.static_colliders.push(Collider::Plane {
                    normal: [0.0, 1.0, 0.0],
                    offset: *gy,
                });
            }

            let mut solid_names = Vec::new();
            let mut rb_names: Vec<String> = Vec::new();
            let mut rb_shapes: Vec<CoupledShapeSpec> = Vec::new();
            let mut kin_idx = 0usize;
            for (si, s) in solids.iter().enumerate() {
                let name = if s.name.is_empty() {
                    format!("solid_{si}")
                } else {
                    s.name.clone()
                };
                solid_names.push(name.clone());
                let geom = match s.shape {
                    CoupledShapeSpec::Sphere { radius } => SolidGeometry::Sphere { radius },
                    CoupledShapeSpec::Box { half_extents } => SolidGeometry::Box { half_extents },
                    CoupledShapeSpec::Capsule { radius, length } => {
                        SolidGeometry::Capsule { radius, length }
                    }
                    CoupledShapeSpec::Cup {
                        outer_radius,
                        inner_radius,
                        height,
                        bottom_thickness,
                    } => SolidGeometry::Cup {
                        outer_radius,
                        inner_radius,
                        height,
                        bottom_thickness,
                    },
                };
                let is_kin = s.kinematic || s.mass <= 0.0;
                if is_kin {
                    world.extra_solids.push(DynamicSolid {
                        owner: SolidOwner::Kinematic(kin_idx),
                        pose: Se3::from_translation(s.position),
                        twist: Twist::new(s.angular_velocity, s.linear_velocity),
                        geometry: geom,
                        friction: s.friction,
                        drag_coeff: 1.0,
                    });
                    kin_idx += 1;
                } else {
                    let mut rb = match s.shape {
                        CoupledShapeSpec::Sphere { radius } => {
                            RigidBody::dynamic_sphere(s.position, s.linear_velocity, radius, s.mass)
                        }
                        CoupledShapeSpec::Box { half_extents } => RigidBody::dynamic_box(
                            s.position,
                            s.linear_velocity,
                            half_extents,
                            s.mass,
                        ),
                        CoupledShapeSpec::Capsule { radius, length } => RigidBody::dynamic_capsule(
                            s.position,
                            s.linear_velocity,
                            radius,
                            length,
                            s.mass,
                        ),
                        CoupledShapeSpec::Cup {
                            outer_radius,
                            inner_radius,
                            height,
                            bottom_thickness,
                        } => RigidBody::dynamic_cup(
                            s.position,
                            s.linear_velocity,
                            outer_radius,
                            inner_radius,
                            height,
                            bottom_thickness,
                            s.mass,
                        ),
                    };
                    rb.friction = s.friction;
                    rb.twist.omega = s.angular_velocity;
                    world.add_rigid_body_named(name.clone(), rb);
                    rb_names.push(name);
                    rb_shapes.push(s.shape.clone());
                }
            }

            if let Some(xml) = urdf_xml {
                let loaded = read_urdf(xml)
                    .map_err(|e| EngineError::msg(format!("parsing coupled URDF: {e}")))?;
                let art = ArticulationState::new(
                    loaded.skeleton,
                    ArticulationConfig {
                        gravity: *gravity,
                        ..ArticulationConfig::default()
                    },
                );
                world
                    .articulations
                    .push(NamedDomain::new("articulation_0", art));
            }

            let step_flicks = substep_flicks(fps, substeps);
            let mpm_v: Vec<_> = mpm
                .as_deref()
                .map(|m| NamedDomain::new("mpm_0", m.clone()))
                .into_iter()
                .collect();
            let fluid_v: Vec<_> = fluid
                .as_deref()
                .map(|f| NamedDomain::new("fluid_0", f.clone()))
                .into_iter()
                .collect();
            let cloth_v: Vec<_> = cloth
                .as_deref()
                .map(|c| NamedDomain::new("cloth_0", c.clone()))
                .into_iter()
                .collect();
            let rod_v: Vec<_> = rods
                .iter()
                .enumerate()
                .map(|(i, r)| NamedDomain::new(format!("rod_{i}"), r.clone()))
                .collect();
            let built = Continua {
                mpms: &mpm_v,
                fluids: &fluid_v,
                cloths: &cloth_v,
                rods: &rod_v,
                fractures: &[],
                tet_fems: &[],
                chip_fields: &[],
                acoustic_cavities: &[],
                acoustic_bodies: &[],
                analog_circuits: &[],
                annotations: &[],
            }
            .put_into(&mut world, step_flicks, "coupled")?;
            let cloth_base_geo = built.cloth_rests.into_iter().next();
            if !phs_ports.is_empty()
                && let Some(c0) = world.cloths.first()
            {
                let body_pos: Vec<[f64; 3]> =
                    world.rigid_bodies.iter().map(|b| b.pose.trans).collect();
                world.phs_ports =
                    build_coupling_ports(phs_ports, &body_pos, &c0.domain.state.positions)?;
            }

            let mut max_speed = 0.0f64;
            let mut min_y = f64::INFINITY;
            let mut max_residual = 0.0f64;
            let mut rb_tracks: Vec<Vec<(f64, [[f64; 4]; 4])>> =
                vec![Vec::with_capacity(frames); world.rigid_bodies.len()];
            type MatrixTrack = Vec<(f64, [[f64; 4]; 4])>;
            let mut art_tracks: Vec<Vec<MatrixTrack>> = world
                .articulations
                .iter()
                .map(|art| vec![Vec::with_capacity(frames); art.domain.skeleton.joints.len()])
                .collect();

            for f in 0..frames {
                for (bi, rb) in world.rigid_bodies.iter().enumerate() {
                    min_y = min_y.min(rb.pose.trans[1]);
                    let v = rb.twist.v;
                    max_speed = max_speed.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
                    let q = rb.pose.rot;
                    rb_tracks[bi].push((
                        f as f64,
                        UsdTransform::matrix_from_se3(rb.pose.trans, [q.x, q.y, q.z, q.w]),
                    ));
                }
                for (ai, art_named) in world.articulations.iter().enumerate() {
                    for (li, pose) in art_named.domain.link_poses().iter().enumerate() {
                        min_y = min_y.min(pose.trans[1]);
                        let q = pose.rot;
                        art_tracks[ai][li].push((
                            f as f64,
                            UsdTransform::matrix_from_se3(pose.trans, [q.x, q.y, q.z, q.w]),
                        ));
                    }
                }
                for cloth_named in &world.cloths {
                    let cloth_st = &cloth_named.domain.state;
                    for (p, v) in cloth_st.positions.iter().zip(&cloth_st.velocities) {
                        min_y = min_y.min(p[1]);
                        max_speed = max_speed.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
                    }
                }
                for mpm_named in &world.mpms {
                    for p in mpm_named.domain.particles() {
                        min_y = min_y.min(p.pos[1]);
                        let s = (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2])
                            .sqrt();
                        max_speed = max_speed.max(s);
                    }
                }
                for rod_named in &world.rods {
                    for p in &rod_named.domain.positions {
                        min_y = min_y.min(p[1]);
                    }
                }
                if f + 1 < frames {
                    for _ in 0..substeps {
                        let rep = world.step(dt).map_err(EngineError::msg)?;
                        max_residual = max_residual.max(rep.mpm_momentum_residual);
                    }
                }
            }
            if !min_y.is_finite() {
                min_y = 0.0;
            }

            let mut final_positions: Vec<[f64; 3]> =
                world.rigid_bodies.iter().map(|b| b.pose.trans).collect();
            for cloth_named in &world.cloths {
                let cloth_st = &cloth_named.domain.state;
                if !cloth_st.positions.is_empty() {
                    let inv_n = 1.0 / cloth_st.positions.len() as f64;
                    let mut com = [0.0; 3];
                    for p in &cloth_st.positions {
                        com[0] += p[0] * inv_n;
                        com[1] += p[1] * inv_n;
                        com[2] += p[2] * inv_n;
                    }
                    final_positions.push(com);
                }
            }
            for mpm_named in &world.mpms {
                final_positions.push(mpm_named.domain.stats(0).center_of_mass);
            }
            for rod_named in &world.rods {
                if let Some(&tip) = rod_named.domain.positions.last() {
                    final_positions.push(tip);
                }
            }

            let active_volume_blocks = world
                .fluids
                .first()
                .map(|g| {
                    g.domain
                        .grid
                        .extract_sparse_volumes(1e-3)
                        .0
                        .active_block_count()
                })
                .or_else(|| {
                    world
                        .mpms
                        .first()
                        .map(|m| m.domain.extract_density_volume().active_block_count())
                });

            let (usd_out, usd_bytes) = if let Some(rel) = &req.usd_out {
                let mut stage = UsdStage::new("World");
                stage.fps = fps;
                stage.doc = Some("Gauge Unified Two-Way Coupled Multiphysics output".to_owned());
                for (bi, track) in rb_tracks.into_iter().enumerate() {
                    let raw_name = rb_names.get(bi).map(String::as_str).unwrap_or("rigid_body");
                    let prim_name = sanitize_usd_name(raw_name, &format!("rigid_body_{bi}"));
                    let mut xform = UsdXform::new(prim_name);
                    xform.transform = UsdTransform::TimeSampledMatrices(track);
                    if let Some(shape) = rb_shapes.get(bi)
                        && let Ok(geo) = coupled_shape_proxy_geo(shape)
                    {
                        xform
                            .children
                            .push(UsdPrim::Mesh(UsdMesh::from_geo("mesh", geo)));
                    }
                    stage.children.push(UsdPrim::Xform(xform));
                }
                for (ai, links) in art_tracks.into_iter().enumerate() {
                    let mut art_xform = UsdXform::new(format!("articulation_{ai}"));
                    for (li, track) in links.into_iter().enumerate() {
                        let mut link_xform = UsdXform::new(format!("link_{li}"));
                        link_xform.transform = UsdTransform::TimeSampledMatrices(track);
                        if let Some(col) =
                            world.articulations[ai].domain.skeleton.joints[li].collider
                        {
                            let proxy = match col.shape {
                                gauge_geom::skel::LinkShape::Sphere { radius } => {
                                    gauge_geom::sop::seed_sphere(radius.max(1e-3), 1)
                                }
                                gauge_geom::skel::LinkShape::Box { half_extents } => {
                                    gauge_geom::sop::seed_box(
                                        [
                                            (half_extents[0] * 2.0).max(1e-3),
                                            (half_extents[1] * 2.0).max(1e-3),
                                            (half_extents[2] * 2.0).max(1e-3),
                                        ],
                                        [1, 1, 1],
                                    )
                                }
                                gauge_geom::skel::LinkShape::Capsule { radius, length } => {
                                    seed_capsule_mesh(radius, length)
                                }
                            };
                            if let Ok(geo) = proxy {
                                link_xform
                                    .children
                                    .push(UsdPrim::Mesh(UsdMesh::from_geo("collider", geo)));
                            }
                        }
                        art_xform.children.push(UsdPrim::Xform(link_xform));
                    }
                    stage.children.push(UsdPrim::Xform(art_xform));
                }
                if let (Some(mut cgeo), Some(c0)) = (cloth_base_geo, world.cloths.first()) {
                    cgeo.positions = c0.domain.state.positions.clone();
                    let _ = cgeo.compute_normals();
                    stage
                        .children
                        .push(UsdPrim::Mesh(UsdMesh::from_geo("cloth_surface", cgeo)));
                }
                for (mi, mpm_named) in world.mpms.iter().enumerate() {
                    let mpm_ref = &mpm_named.domain;
                    if !mpm_ref.particles().is_empty() {
                        let vox = (mpm_ref.config().voxel_size * 0.9).max(0.02);
                        let rad = (vox * 1.35).max(0.025);
                        if let Ok(surf) = mpm_ref.reconstruct_surface_geo(vox, rad) {
                            let mname = if mi == 0 {
                                "mpm_surface".to_owned()
                            } else {
                                format!("mpm_surface_{mi}")
                            };
                            stage
                                .children
                                .push(UsdPrim::Mesh(UsdMesh::from_geo(mname, surf)));
                        }
                    }
                }
                for (ri, rod_named) in world.rods.iter().enumerate() {
                    if let Ok(geo) = rod_named.domain.to_geo_table() {
                        stage.children.push(UsdPrim::Curves(UsdCurves::from_geo(
                            format!("rod_{ri}"),
                            geo,
                        )));
                    }
                }
                let (p, n) = write_usd_file(base_dir, rel, &stage)?;
                (Some(p), n)
            } else {
                (None, 0)
            };

            let piece_count = world.rigid_bodies.len()
                + world.extra_solids.len()
                + world.articulations.len()
                + world.cloths.len()
                + world
                    .mpms
                    .iter()
                    .map(|m| m.domain.particles().len())
                    .sum::<usize>()
                + world.rods.len();

            Ok(SimReport {
                solver: "coupled".to_owned(),
                frames,
                fps,
                piece_count,
                initial_bonds: solid_names.len(),
                intact_bonds: solid_names.len(),
                broken_bonds: 0,
                break_events: Vec::new(),
                min_obstacle_clearance: None,
                min_y,
                max_speed,
                final_positions,
                usd_out,
                usd_bytes,
                exr_out: None,
                exr_bytes: None,
                active_volume_blocks,
                volume_stats: None,
                gpu_accelerated: false,
                momentum_residual: Some(max_residual),
                ..SimReport::default()
            })
        }
        SimSolverSpec::PortHamiltonian {
            graph,
            bodies,
            ports,
            stretch_stiffness,
            bending_stiffness,
            surface_damping,
            pinned_vertices,
            frames,
            fps,
            substeps,
            gravity,
        } => {
            let frames = (*frames).max(1);
            let fps = if fps.is_finite() && *fps > 0.0 {
                *fps
            } else {
                24.0
            };
            let substeps = (*substeps).clamp(1, 32);
            let eval = eval_geo_graph(graph)?;
            let tris = eval.geo.triangulate_point_indices();
            if tris.is_empty() {
                return Err(EngineError::msg(
                    "port_hamiltonian requires input surface geometry with at least one polygon",
                ));
            }
            let step_flicks = substep_flicks(fps, substeps);
            let dt = step_flicks as f64 / FLICKS_PER_SECOND as f64;

            let mut spec = SurfaceMeshSpec::try_new(eval.geo.positions.clone(), tris, step_flicks)
                .map_err(|e| EngineError::msg(format!("building PHS DEC surface spec: {e}")))?;
            spec.gravity = *gravity;
            spec.stretch_stiffness = stretch_stiffness.max(0.0);
            spec.bending_stiffness = bending_stiffness.max(0.0);
            spec.linear_damping = 0.0;
            for &v in pinned_vertices {
                if v < spec.pinned.len() {
                    spec.pinned[v] = true;
                }
            }
            let state = spec.initial_state();

            let phs_bodies: Vec<PhsRigidBody> = bodies
                .iter()
                .map(|b| PhsRigidBody {
                    position: b.position,
                    velocity: b.velocity,
                    mass: b.mass.max(0.0),
                    damping: b.damping.max(0.0),
                })
                .collect();

            let body_pos: Vec<[f64; 3]> = phs_bodies.iter().map(|b| b.position).collect();
            let phs_ports = build_coupling_ports(ports, &body_pos, &state.positions)?;

            let mut world = CoupledPhsWorld::new(phs_bodies, spec, state, phs_ports)
                .map_err(|e| EngineError::msg(format!("initializing CoupledPhsWorld: {e}")))?;
            world.surface_rayleigh_damping = surface_damping.max(0.0);
            world.gravity = *gravity;

            let (mut max_speed, mut min_y, mut max_balance_residual, mut total_dissipated) =
                (0.0f64, f64::INFINITY, 0.0f64, 0.0f64);
            let mut body_tracks: Vec<Vec<(f64, [[f64; 4]; 4])>> =
                vec![Vec::with_capacity(frames); world.bodies.len()];
            let phs_accel = physics_accelerator();
            let use_dirac_schur = !world.ports.is_empty() && !world.bodies.is_empty();
            let mut phs_cache = gauge_sim::accel::AmortizedDeflationCache::default();
            let phs_precond: Option<Box<dyn gauge_sim::accel::SpdOperator>> = (!use_dirac_schur
                && frames > 1
                && phs_accel.is_active())
            .then(|| {
                let spec = world.build_operator_spec(dt).ok()?;
                let v_null = world.rigid_body_nullspace();
                let basis = phs_cache
                    .get_or_build(&spec, phs_accel.as_ref(), &v_null)?
                    .clone();
                Some(Box::new(gauge_sim::accel::OwnedBnnDeflatedOperator::new(
                    spec, basis, None, true,
                )) as Box<dyn gauge_sim::accel::SpdOperator>)
            })
            .flatten();

            for frame in 0..frames {
                for (bi, b) in world.bodies.iter().enumerate() {
                    body_tracks[bi].push((
                        frame as f64,
                        UsdTransform::matrix_from_se3(b.position, [0.0, 0.0, 0.0, 1.0]),
                    ));
                    min_y = min_y.min(b.position[1]);
                    let v = b.velocity;
                    max_speed = max_speed.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
                }
                for (p, v) in world
                    .surface_state
                    .positions
                    .iter()
                    .zip(&world.surface_state.velocities)
                {
                    min_y = min_y.min(p[1]);
                    max_speed = max_speed.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
                }
                if frame + 1 < frames {
                    for _sub in 0..substeps {
                        let rep = if use_dirac_schur {
                            world
                                .step_dirac_schur(
                                    dt,
                                    phs_accel.as_ref(),
                                    gauge_sim::accel::DiracSchurConfig::default(),
                                    400,
                                    1e-10,
                                )
                                .map(|(e, _)| e)
                        } else {
                            world.step_with_preconditioner(dt, 400, 1e-10, phs_precond.as_deref())
                        }
                        .map_err(|e| EngineError::msg(format!("PHS step failed: {e}")))?;
                        max_balance_residual = max_balance_residual.max(rep.balance_residual);
                        total_dissipated += rep.dissipated;
                    }
                }
            }

            let mut final_geo = eval.geo;
            final_geo.positions = world.surface_state.positions.clone();
            final_geo
                .compute_normals()
                .map_err(|e| EngineError::msg(format!("recomputing PHS normals: {e}")))?;

            let (usd_out, usd_bytes) = if let Some(rel) = &req.usd_out {
                let mut stage = UsdStage::new("World");
                stage.fps = fps;
                stage.doc =
                    Some("Gauge Energy-Preserving Port-Hamiltonian Coupled DOP output".to_owned());
                stage
                    .children
                    .push(UsdPrim::Mesh(UsdMesh::from_geo(&req.name, final_geo)));
                for (bi, track) in body_tracks.into_iter().enumerate() {
                    let raw = bodies.get(bi).map(|b| b.name.as_str()).unwrap_or("");
                    let name = sanitize_usd_name(raw, &format!("phs_body_{bi}"));
                    let mut xform = UsdXform::new(name);
                    xform.transform = UsdTransform::TimeSampledMatrices(track);
                    if let Ok(sphere_geo) = gauge_geom::sop::seed_sphere(0.08, 1) {
                        xform
                            .children
                            .push(UsdPrim::Mesh(UsdMesh::from_geo("proxy", sphere_geo)));
                    }
                    stage.children.push(UsdPrim::Xform(xform));
                }
                let (p, n) = write_usd_file(base_dir, rel, &stage)?;
                (Some(p), n)
            } else {
                (None, 0)
            };

            let final_positions: Vec<[f64; 3]> = world
                .bodies
                .iter()
                .map(|b| b.position)
                .chain(world.surface_state.positions.iter().copied())
                .collect();

            Ok(SimReport {
                solver: "port_hamiltonian".to_owned(),
                frames,
                fps,
                piece_count: world.bodies.len() + 1,
                initial_bonds: world.ports.len(),
                intact_bonds: world.ports.len(),
                min_y: if min_y.is_finite() { min_y } else { 0.0 },
                max_speed,
                final_positions,
                usd_out,
                usd_bytes,
                energy_balance_residual: Some(max_balance_residual),
                dissipated_energy: Some(total_dissipated),
                ..SimReport::default()
            })
        }
        SimSolverSpec::TetFem(spec) => {
            coupled::run_tet_fem_sim(spec, &req.name, req.usd_out.as_deref(), base_dir)
        }
    }
}

fn build_coupling_ports(
    ports: &[PhsPortSpec],
    body_pos: &[[f64; 3]],
    vert_pos: &[[f64; 3]],
) -> Result<Vec<CouplingPort>> {
    let resolve = |ep| match ep {
        PhsEndpointSpec::RigidBody { index } => body_pos
            .get(index)
            .copied()
            .map(|p| (PortEndpoint::RigidBody(index), p))
            .ok_or_else(|| EngineError::msg(format!("PHS port rigid body {index} out of bounds"))),
        PhsEndpointSpec::SurfaceVertex { index } => vert_pos
            .get(index)
            .copied()
            .map(|p| (PortEndpoint::SurfaceVertex(index), p))
            .ok_or_else(|| {
                EngineError::msg(format!("PHS port surface vertex {index} out of bounds"))
            }),
    };
    ports
        .iter()
        .map(|p| {
            let ((a, pa), (b, pb)) = (resolve(p.a)?, resolve(p.b)?);
            let rest_offset =
                p.rest_offset
                    .unwrap_or([pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]]);
            Ok(CouplingPort {
                a,
                b,
                rest_offset,
                stiffness: p.stiffness.max(0.0),
                damping: p.damping.max(0.0),
            })
        })
        .collect()
}

fn sanitize_usd_name(raw: &str, fallback: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return fallback.to_owned();
    }
    let mut out = String::with_capacity(trimmed.len() + 1);
    if trimmed.as_bytes()[0].is_ascii_digit() {
        out.push('_');
    }
    out.extend(trimmed.chars().map(|c| {
        if c.is_ascii_alphanumeric() || c == '_' {
            c
        } else {
            '_'
        }
    }));
    if out.chars().all(|c| c == '_') {
        fallback.to_owned()
    } else {
        out
    }
}

fn coupled_shape_proxy_geo(
    shape: &CoupledShapeSpec,
) -> std::result::Result<GeoTable, gauge_geom::geo::GeoError> {
    match *shape {
        CoupledShapeSpec::Sphere { radius } => gauge_geom::sop::seed_sphere(radius.max(1e-4), 1),
        CoupledShapeSpec::Box { half_extents: h } => gauge_geom::sop::seed_box(
            [
                (h[0] * 2.0).max(1e-4),
                (h[1] * 2.0).max(1e-4),
                (h[2] * 2.0).max(1e-4),
            ],
            [1, 1, 1],
        ),
        CoupledShapeSpec::Capsule { radius, length } => seed_capsule_mesh(radius, length),
        CoupledShapeSpec::Cup {
            outer_radius,
            inner_radius,
            height,
            bottom_thickness,
        } => seed_cup_mesh(outer_radius, inner_radius, height, bottom_thickness),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_hamiltonian_dop_preserves_exact_discrete_energy_balance() {
        let req: SimRequest = serde_json::from_value(serde_json::json!({
            "name": "phs_cloth_pendulum",
            "solver": "port_hamiltonian",
            "graph": {
                "nodes": [
                    { "id": "grid", "op": "seed_grid", "width": 1.0, "depth": 1.0, "rows": 2, "cols": 2 }
                ],
                "output": "grid"
            },
            "bodies": [
                { "name": "weight", "position": [0.0, -0.4, 0.0], "velocity": [0.4, -0.2, 0.0], "mass": 1.5, "damping": 0.05 }
            ],
            "ports": [
                {
                    "a": { "kind": "rigid_body", "index": 0 },
                    "b": { "kind": "surface_vertex", "index": 4 },
                    "stiffness": 150.0,
                    "damping": 0.1
                }
            ],
            "pinned_vertices": [0, 2, 6, 8],
            "stretch_stiffness": 20.0,
            "bending_stiffness": 0.5,
            "surface_damping": 0.02,
            "frames": 6,
            "fps": 24.0,
            "substeps": 4,
            "gravity": [0.0, -9.81, 0.0]
        }))
        .expect("deserialize PHS request");

        let tmp = tempfile::tempdir().unwrap();
        let report = run_sim_request(&req, tmp.path()).expect("PHS run succeeds");
        assert_eq!(report.solver, "port_hamiltonian");
        let residual = report
            .energy_balance_residual
            .expect("energy balance residual reported");
        let dissipated = report.dissipated_energy.expect("dissipation reported");
        assert!(
            residual < 1e-6,
            "Port-Hamiltonian discrete energy balance residual too large: {residual}"
        );
        assert!(
            dissipated > 0.0,
            "positive Rayleigh damping must strictly dissipate energy: {dissipated}"
        );
    }

    #[test]
    fn field_wrangle_drives_mpm_and_smoke_fluid_deterministically() {
        let tmp = tempfile::tempdir().unwrap();
        let mpm_base = |wrangle: Option<&str>, p0: f32| -> SimRequest {
            serde_json::from_value(serde_json::json!({
                "name": "mpm_field",
                "solver": "mpm",
                "graph": {
                    "nodes": [
                        { "id": "b", "op": "seed_box", "size": [0.2, 0.2, 0.2], "divisions": [1, 1, 1] },
                        { "id": "t", "op": "transform", "input": "b", "translate": [0.0, 0.45, 0.0] }
                    ],
                    "output": "t"
                },
                "dims": [12, 12, 12],
                "voxel_size": 0.1,
                "origin": [-0.6, 0.0, -0.6],
                "particle_spacing": 0.06,
                "frames": 5,
                "fps": 24.0,
                "gravity": [0.0, 0.0, 0.0],
                "field_wrangle": wrangle,
                "field_params": [p0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            }))
            .expect("mpm req")
        };
        let r0 = run_sim_request(&mpm_base(None, 0.0), tmp.path()).expect("mpm baseline");
        let r1 = run_sim_request(&mpm_base(Some("vec4(p0, 0.0, 0.0, 0.0)"), 15.0), tmp.path())
            .expect("mpm field_wrangle");
        assert!(
            r1.final_positions[0][0] > r0.final_positions[0][0] + 0.05,
            "expected positive +X field_wrangle acceleration on MPM: base={:?} vs field={:?}",
            r0.final_positions[0],
            r1.final_positions[0]
        );

        let fluid_req = |wrangle: Option<&str>, p1: f32| -> SimRequest {
            serde_json::from_value(serde_json::json!({
                "name": "fluid_field",
                "solver": "smoke_fluid",
                "dims": [8, 8, 8],
                "voxel_size": 0.1,
                "origin": [-0.4, 0.0, -0.4],
                "frames": 8,
                "fps": 24.0,
                "substeps": 1,
                "buoyancy_beta": 0.0,
                "emitters": [{
                    "center": [0.0, 0.25, 0.0],
                    "radius": 0.14,
                    "density_rate": 6.0,
                    "temperature": 293.15,
                    "fuel_rate": 0.0,
                    "velocity": [0.0, 0.0, 0.0]
                }],
                "field_wrangle": wrangle,
                "field_params": [0.0, p1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            }))
            .expect("fluid req")
        };
        let f0 = run_sim_request(&fluid_req(None, 0.0), tmp.path()).expect("fluid baseline");
        let f1 = run_sim_request(
            &fluid_req(Some("vec4(0.0, p1 * rho, 0.0, 0.0)"), 30.0),
            tmp.path(),
        )
        .expect("fluid field_wrangle");
        assert!(
            f1.final_positions[0][1] > f0.final_positions[0][1] + 0.02,
            "expected upward +Y field_wrangle acceleration on SmokeFluid: base={:?} vs field={:?}",
            f0.final_positions[0],
            f1.final_positions[0]
        );
    }

    #[test]
    fn coupled_with_cloth_and_phs_export_full_usd_stages() {
        let tmp = tempfile::tempdir().unwrap();
        let coupled_req: SimRequest = serde_json::from_value(serde_json::json!({
            "name": "coupled_cloth_usd",
            "solver": "coupled",
            "frames": 3,
            "fps": 24.0,
            "substeps": 2,
            "gravity": [0.0, -9.81, 0.0],
            "usd_out": "coupled.usda",
            "solids": [
                {
                    "name": "ball-1",
                    "dynamic": true,
                    "mass": 1.0,
                    "position": [0.0, 0.3, 0.0],
                    "shape": { "kind": "sphere", "radius": 0.12 }
                }
            ],
            "cloth": {
                "graph": {
                    "nodes": [
                        { "id": "g", "op": "seed_grid", "width": 0.6, "depth": 0.6, "rows": 2, "cols": 2 },
                        { "id": "t", "op": "transform", "input": "g", "translate": [0.0, 0.55, 0.0] }
                    ],
                    "output": "t"
                },
                "pinned_vertices": [0, 2]
            }
        }))
        .expect("deserialize coupled cloth request");
        let coupled_rep = run_sim_request(&coupled_req, tmp.path()).expect("coupled run");
        assert!(coupled_rep.usd_bytes > 0);
        let coupled_usda = std::fs::read_to_string(tmp.path().join("coupled.usda")).unwrap();
        assert!(
            coupled_usda.contains("ball_1"),
            "missing sanitized rigid xform"
        );
        assert!(
            coupled_usda.contains("cloth_surface"),
            "missing cloth_surface prim"
        );

        let phs_req: SimRequest = serde_json::from_value(serde_json::json!({
            "name": "phs_usd",
            "solver": "port_hamiltonian",
            "graph": {
                "nodes": [
                    { "id": "grid", "op": "seed_grid", "width": 0.8, "depth": 0.8, "rows": 2, "cols": 2 }
                ],
                "output": "grid"
            },
            "bodies": [
                { "name": "1weight", "position": [0.0, -0.3, 0.0], "mass": 1.0 }
            ],
            "ports": [
                { "a": { "kind": "rigid_body", "index": 0 }, "b": { "kind": "surface_vertex", "index": 4 }, "stiffness": 80.0 }
            ],
            "pinned_vertices": [0, 2, 6, 8],
            "frames": 3,
            "fps": 24.0,
            "substeps": 2,
            "usd_out": "phs.usda"
        }))
        .expect("deserialize phs usd request");
        let phs_rep = run_sim_request(&phs_req, tmp.path()).expect("phs usd run");
        assert!(phs_rep.usd_bytes > 0);
        let phs_usda = std::fs::read_to_string(tmp.path().join("phs.usda")).unwrap();
        assert!(
            phs_usda.contains("_1weight"),
            "missing sanitized PHS rigid xform"
        );
        assert!(
            phs_usda.contains("phs_usd"),
            "missing PHS surface mesh prim"
        );
    }

    #[test]
    fn phase5_smoke_fluid_covector_wave_packet_sgs_and_budget_guard() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let req: SimRequest = serde_json::from_value(serde_json::json!({
            "name": "sota_plume",
            "solver": "smoke_fluid",
            "dims": [16, 16, 16],
            "voxel_size": 0.1,
            "origin": [-0.8, 0.0, -0.8],
            "frames": 3,
            "fps": 24.0,
            "substeps": 1,
            "advection": { "kind": "covector_flow_map", "reinit_interval": 2 },
            "turbulence": { "kind": "wave_packet_sgs", "strength": 0.18, "viscosity": 0.0002 },
            "emitters": [
                { "center": [0.0, 0.3, 0.0], "radius": 0.25, "density_rate": 2.0, "temperature": 900.0 }
            ]
        }))
        .expect("deserialize sota smoke_fluid request");
        let rep = run_sim_request(&req, tmp.path()).expect("run sota smoke_fluid");
        assert!(rep.max_speed.is_finite() && rep.max_speed > 0.0);
        assert!(rep.active_volume_blocks.unwrap_or(0) > 0);

        // Pre-flight ComputeBudget guard must reject an OOM-sized grid BEFORE allocating memory.
        let oom_req: SimRequest = serde_json::from_value(serde_json::json!({
            "name": "oom_plume",
            "solver": "smoke_fluid",
            "dims": [512, 512, 512],
            "max_vram_bytes": 67_108_864
        }))
        .expect("deserialize oom fluid request");
        let err = run_sim_request(&oom_req, tmp.path())
            .expect_err("512^3 grid must be rejected pre-flight under 64 MB budget")
            .to_string();
        assert!(
            err.contains("BudgetVramExceeded") && err.contains("fix:"),
            "expected structured preflight rejection with fix, got: {err}"
        );
    }

    #[test]
    fn physics_accelerator_hot_swap_and_planar_dat() {
        use gauge_sim::accel::{
            DeflationBasis, DimensionlessOperatorSpec, PhysicsAccelerator,
            PhysicsAcceleratorLoader, SimSolveResult, SolverDescriptor,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct MockClothAccel;
        impl PhysicsAccelerator for MockClothAccel {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: "test.mock_cloth_accel".to_owned(),
                    name: "Mock Cloth GEODE 0006 Accelerator".to_owned(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0006".to_owned(),
                }
            }
            fn build_deflation_basis(
                &self,
                op: &DimensionlessOperatorSpec,
                v_null: &[Vec<f64>],
            ) -> Option<SimSolveResult<DeflationBasis>> {
                let col: Vec<f64> = (0..op.n).map(|i| 1.0 + 0.05 * (i as f64)).collect();
                Some(DeflationBasis::from_raw_columns(
                    op,
                    &[col],
                    v_null,
                    1,
                    2.0 / 3.0,
                ))
            }
        }
        struct MockLoader(Arc<AtomicUsize>);
        impl PhysicsAcceleratorLoader for MockLoader {
            fn load_from_path(
                &self,
                path: &Path,
            ) -> std::result::Result<Arc<dyn PhysicsAccelerator>, String> {
                if !path.is_file() {
                    return Err(format!("missing {}", path.display()));
                }
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(MockClothAccel))
            }
        }

        let loads = Arc::new(AtomicUsize::new(0));
        let mock_loader = MockLoader(Arc::clone(&loads));
        let tmp = tempfile::tempdir().expect("tempdir");
        let gmdl_file = tmp.path().join("mock_accel.gmdl");
        std::fs::write(&gmdl_file, b"GMDL").expect("write mock file");

        let req: SimRequest = serde_json::from_value(serde_json::json!({
            "name": "accel_cloth",
            "solver": "ipc_cloth",
            "graph": {
                "nodes": [
                    { "id": "g", "op": "seed_grid", "width": 0.5, "depth": 0.5, "rows": 2, "cols": 2 },
                    { "id": "t", "op": "transform", "input": "g", "translate": [0.0, 0.08, 0.0] }
                ],
                "output": "t"
            },
            "frames": 2,
            "fps": 24.0,
            "substeps": 1,
            "stretch_stiffness": 150.0,
            "bending_stiffness": 0.0,
            "pinned_vertices": [0, 2],
            "use_planar_dat": true,
            "gmdl_path": "mock_accel.gmdl",
            "obstacles": [
                { "kind": "plane", "point": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0] }
            ]
        }))
        .expect("deserialize accel cloth request");
        let rep = run_sim_request_with_loader(&req, tmp.path(), Some(&mock_loader))
            .expect("run accel + planar_dat cloth");
        assert!(loads.load(Ordering::SeqCst) >= 1, "loader must be invoked");
        assert!(
            rep.min_y > 0.0,
            "expected 0 ground penetrations with accelerator + Planar-DAT, min_y={}",
            rep.min_y
        );
        assert!(
            rep.min_obstacle_clearance.unwrap_or(-1.0) > 0.0,
            "expected positive obstacle clearance"
        );
    }

    #[test]
    fn sim_graph_coupled_phs_ports_and_port_hamiltonian_execute_dirac_schur() {
        let tmp = tempfile::tempdir().unwrap();
        // 1. PortHamiltonian DOP routes through step_dirac_schur with exact energy conservation.
        let phs_req: SimRequest = serde_json::from_value(serde_json::json!({
            "name": "phs_dirac_schur",
            "solver": "port_hamiltonian",
            "graph": {
                "nodes": [
                    { "id": "g", "op": "seed_grid", "width": 0.4, "depth": 0.4, "rows": 2, "cols": 2 }
                ],
                "output": "g"
            },
            "bodies": [
                { "name": "anchor_mass", "position": [0.0, 0.25, 0.0], "velocity": [0.0, -0.5, 0.0], "mass": 1.2 }
            ],
            "ports": [
                { "a": { "kind": "rigid_body", "index": 0 }, "b": { "kind": "surface_vertex", "index": 0 }, "stiffness": 5000.0 }
            ],
            "stretch_stiffness": 150.0,
            "bending_stiffness": 0.0,
            "pinned_vertices": [3],
            "frames": 4,
            "fps": 60.0,
            "substeps": 1,
            "gravity": [0.0, 0.0, 0.0]
        }))
        .expect("deserialize phs_req");
        let phs_rep = run_sim_request(&phs_req, tmp.path()).expect("run phs dirac_schur");
        let res = phs_rep
            .energy_balance_residual
            .expect("energy balance residual reported");
        assert!(
            res < 1e-9,
            "PortHamiltonian Dirac-Schur energy drift too high: {res}"
        );

        // 2. Coupled DOP with phs_ports populates CoupledMultiphysicsWorld::phs_ports -> Dirac-Schur.
        let coupled_req: SimRequest = serde_json::from_value(serde_json::json!({
            "name": "coupled_dirac_schur",
            "solver": "coupled",
            "solids": [
                {
                    "name": "ball",
                    "shape": { "kind": "sphere", "radius": 0.1 },
                    "position": [0.0, 0.3, 0.0],
                    "linear_velocity": [0.0, -0.6, 0.0],
                    "mass": 1.5
                }
            ],
            "cloth": {
                "graph": {
                    "nodes": [
                        { "id": "g", "op": "seed_grid", "width": 0.4, "depth": 0.4, "rows": 2, "cols": 2 }
                    ],
                    "output": "g"
                },
                "stretch_stiffness": 150.0
            },
            "phs_ports": [
                { "a": { "kind": "rigid_body", "index": 0 }, "b": { "kind": "surface_vertex", "index": 0 }, "stiffness": 5000.0 }
            ],
            "frames": 3,
            "fps": 60.0,
            "substeps": 1,
            "gravity": [0.0, 0.0, 0.0]
        }))
        .expect("deserialize coupled_req");
        let coupled_rep = run_sim_request(&coupled_req, tmp.path()).expect("run coupled phs_ports");
        assert!(
            coupled_rep.max_speed > 0.1 && coupled_rep.min_y < 0.0,
            "Coupled phs_ports Dirac-Schur must pull cloth downward: {coupled_rep:?}"
        );
    }
}
