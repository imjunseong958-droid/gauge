//! Trait-based runtime GPU simulation and unified AOV rendering backends injected into
//! `kerf-world` by `kerf-compose` / `kerf-engine`.
//!
//! Keeps `kerf-world` (Engine Row 1) completely free of `wgpu` / `kerf-gpu` / `kerf-compose`
//! compile dependencies while allowing every solver (`Mpm`, `SmokeFluid`, `IpcCloth`, `Coupled`,
//! `SimEnv`) to execute zero-copy GPU-resident compute sessions (`GpuMpmSession`, Graph-Colored
//! VBD cloth, 3D MAC Fluid, and GPU DDA volume raymarching) with transparent deterministic CPU
//! fallback whenever no GPU is present.

use std::sync::{Arc, OnceLock};

use kerf_geom::vdb::SparseVolume;
use kerf_interchange::exr::ExrImage;
use kerf_sim::fluid::{FluidEmitter, FluidGrid, FluidStepStats};
use kerf_sim::mpm::{MpmSolver, MpmStepStats};
use kerf_sim::surface::{SurfaceMeshSpec, SurfaceState};

use crate::volume::{VolumeRenderConfig, VolumeRenderStats};

/// Persistent GPU-resident MLS-MPM simulation session eliminating per-frame host↔device particle
/// copies across multi-frame animations and RL rollouts.
pub trait GpuMpmHandle: Send {
    /// Step the GPU-resident particles by `substeps` fused G2P2G iterations of `sub_dt` with zero
    /// PCIe particle transfer.
    fn step(&mut self, substeps: u32, sub_dt: f32) -> bool;

    /// Download GPU-resident particles back into `solver` (invoked only when exporting geometry,
    /// volumes, or stats).
    fn download_into(&self, solver: &mut MpmSolver) -> bool;
}

/// Parameters for one Graph-Colored Vertex Block Descent (AVBD) surface solve on GPU.
#[derive(Clone, Copy, Debug)]
pub struct VbdSurfaceRequest {
    pub dt: f32,
    pub stretch_k: f32,
    pub iterations: u32,
    /// Optional primary ground/obstacle half-space `(unit_normal, offset, kappa, d_hat)` with IPC barrier.
    pub plane: Option<([f32; 3], f32, f32, f32)>,
    /// Optional additional half-space planes `(unit_normal, offset)` (up to 3 extra, 4 total).
    pub extra_planes: [([f32; 3], f32); 3],
    pub extra_plane_count: u8,
}

/// Parameters for GPU Augmented Vertex Block Descent (AVBD) penalty escalation & friction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AvbdSurfaceConfig {
    pub penalty_growth: f32,
    pub max_kappa: f32,
    pub relax_omega: f32,
    pub friction_mu: f32,
}

impl Default for AvbdSurfaceConfig {
    fn default() -> Self {
        Self {
            penalty_growth: 1.35,
            max_kappa: 1.0e6,
            relax_omega: 1.0,
            friction_mu: 0.35,
        }
    }
}

/// Descriptor for one cached 5-`vec4<f32>` storage-buffer WGSL compute kernel (`fused_geometry`
/// or `fused_field`) executed through `kerf-gpu`'s unified point-kernel pipeline cache.
#[derive(Clone, Copy, Debug)]
pub struct PointWrangleRequest<'a> {
    pub fingerprint: (u64, u64),
    pub wgsl: &'a str,
    pub entry_point: &'a str,
    pub workgroup_size: u32,
}

/// Unified GPU compute backend for `kerf-world` physics solvers and point/field wrangles.
pub trait SimGpuBackend: Send + Sync {
    /// Upload `solver`'s initial particles once into a persistent VRAM-resident session.
    fn create_mpm_session(&self, solver: &MpmSolver) -> Option<Box<dyn GpuMpmHandle>>;

    /// Single-shot GPU MPM step (used for coupled CPU↔GPU ticks when particles exchange momentum
    /// with CPU rigid/articulated bodies).
    fn step_mpm_one(&self, solver: &mut MpmSolver, dt: f64) -> Option<MpmStepStats>;

    /// Batched multi-environment GPU MPM step (`batch_size > 1`) advancing homogeneous solvers in
    /// one command submission. Returns `None` if GPU is unavailable or solvers are heterogeneous.
    fn step_mpm_batch_solvers(
        &self,
        _solvers: &mut [MpmSolver],
        _dt: f64,
    ) -> Option<Vec<MpmStepStats>> {
        None
    }

    /// Single-environment GPU MPM step with two-way analytic solid SDF coupling (`Sphere`/`Box`/`Capsule`).
    fn step_mpm_coupled(
        &self,
        _solver: &mut MpmSolver,
        _dt: f64,
        _solids: &[kerf_sim::coupling::DynamicSolid],
    ) -> Option<(Vec<kerf_sim::coupling::SolidReaction>, MpmStepStats)> {
        None
    }

    /// Batched multi-environment GPU MPM step with per-environment two-way analytic solid SDF coupling.
    fn step_mpm_batch_coupled(
        &self,
        _solvers: &mut [MpmSolver],
        _dt: f64,
        _per_env_solids: &[Vec<kerf_sim::coupling::DynamicSolid>],
    ) -> Option<(
        Vec<Vec<kerf_sim::coupling::SolidReaction>>,
        Vec<MpmStepStats>,
    )> {
        None
    }

    /// Offload 3D MAC Fluid pressure projection and sparse/MacCormack scalar advection onto GPU.
    fn step_fluid(
        &self,
        grid: &mut FluidGrid,
        emitters: &[FluidEmitter],
        dt: f32,
    ) -> Option<FluidStepStats>;

    /// Run Graph-Colored Vertex Block Descent (Chen et al.) for a DEC soft surface on GPU.
    fn step_surface_vbd(
        &self,
        spec: &SurfaceMeshSpec,
        state: &mut SurfaceState,
        req: &VbdSurfaceRequest,
    ) -> Option<()>;

    /// Run Augmented Vertex Block Descent (AVBD: penalty escalation + SOR + plane friction) on GPU.
    fn step_surface_avbd(
        &self,
        spec: &SurfaceMeshSpec,
        state: &mut SurfaceState,
        req: &VbdSurfaceRequest,
        _avbd: &AvbdSurfaceConfig,
    ) -> Option<()> {
        self.step_surface_vbd(spec, state, req)
    }

    /// Execute one Level-A GEODE (`ModelArchitecture::Geode`) descent step on the GPU
    /// using the capsule's SHA-256 VRAM-cached `.kmdl` weight slab.
    fn run_geode_capsule_step(
        &self,
        _capsule: &kerf_oracle::ModelCapsule,
        _budget: &kerf_oracle::ComputeBudget,
        _input: &kerf_oracle::VariationalStepInput<'_>,
        _memory: &mut kerf_oracle::VariationalStepMemory,
    ) -> Option<Vec<f32>> {
        None
    }

    /// Assemble a Level-A GEODE SPD preconditioner operator (`GeodeLinearOperator`) on the GPU
    /// using the capsule's SHA-256 VRAM-cached `.kmdl` weight slab.
    fn build_geode_spd_operator(
        &self,
        _capsule: &kerf_oracle::ModelCapsule,
        _budget: &kerf_oracle::ComputeBudget,
        _input: &kerf_oracle::VariationalStepInput<'_>,
        _memory: &mut kerf_oracle::VariationalStepMemory,
    ) -> Option<kerf_oracle::GeodeLinearOperator> {
        None
    }

    /// Assemble a Level-A GEODE SPD preconditioner directly from a multiphysics [`kerf_oracle::GeodeSheafGraph`]
    /// on the GPU using the capsule's SHA-256 VRAM-cached `.kmdl` weight slab.
    fn build_geode_spd_operator_from_graph(
        &self,
        _capsule: &kerf_oracle::ModelCapsule,
        _budget: &kerf_oracle::ComputeBudget,
        _graph: &kerf_oracle::GeodeSheafGraph,
        _g_phys: &[[f32; 3]],
    ) -> Option<kerf_oracle::GeodeLinearOperator> {
        None
    }

    /// Execute Track 6 GENERIC conservative SGS flux closure (`sgs_flux_head`) on the GPU.
    fn apply_geode_sgs_flux(
        &self,
        _capsule: &kerf_oracle::ModelCapsule,
        _budget: &kerf_oracle::ComputeBudget,
        _u_bricks: &mut [[f32; 3]],
        _edges: &[(u32, u32, [f32; 3], f32)],
        _dt: f32,
        _voxel_size: f32,
    ) -> Option<kerf_oracle::GeodeSgsReport> {
        None
    }

    /// Execute a full multi-layer Level-B [`kerf_oracle::OpGraph`] `.kmdl` capsule on the GPU in
    /// one command submission against its SHA-256 VRAM-cached weight slab.
    fn run_opgraph_capsule(
        &self,
        _capsule: &kerf_oracle::ModelCapsule,
        _budget: &kerf_oracle::ComputeBudget,
        _inputs: &kerf_oracle::TensorF32InputMap<'_>,
    ) -> Option<kerf_oracle::TensorF32Map> {
        None
    }

    /// Cheap O(1) check whether a usable GPU compute device is active behind this backend,
    /// avoiding unnecessary host point packing on CPU-only machines.
    fn has_gpu(&self) -> bool {
        false
    }

    /// Execute a cached 5-`vec4<f32>` storage-buffer WGSL compute kernel (`fused_geometry` or
    /// `fused_field`) on `kerf-gpu`'s unified point-kernel pipeline cache.
    ///
    /// Returns `None` when no GPU device is available so callers seamlessly fall back to
    /// identical Rayon-parallel CPU bytecode evaluation.
    fn eval_point_wrangle(
        &self,
        _req: PointWrangleRequest<'_>,
        _uniforms: &[[f32; 4]],
        _packed_points: &[[f32; 4]],
        _point_count: usize,
    ) -> Option<Vec<[f32; 4]>> {
        None
    }
}

/// Camera parameters for one view of [`MeshAovSceneRequest`].
#[derive(Clone, Copy, Debug)]
pub struct MeshAovCamera {
    pub width: u32,
    pub height: u32,
    pub fov_y_deg: f64,
    pub pose: kerf_geom::lie::Se3,
    pub prev_pose: kerf_geom::lie::Se3,
}

/// Posed scene geometry, lighting, and camera parameters for GPU-accelerated multi-AOV mesh
/// rendering shared between `kerf-compose` (`bin_meshes` + `vis_emit_aovs`) and `kerf-world`
/// (`SimEnv`).
#[derive(Clone, Copy, Debug)]
pub struct MeshAovSceneRequest<'a> {
    pub positions: &'a [[f64; 3]],
    pub prev_positions: &'a [[f64; 3]],
    pub triangles: &'a [[u32; 3]],
    pub tri_normals: &'a [[f64; 3]],
    pub tri_colors: &'a [[f32; 3]],
    pub tri_entity_ids: &'a [u32],
    pub ground_y: f64,
    pub light_dir: [f64; 3],
    pub light_color: [f32; 3],
    pub ambient: [f32; 3],
    pub camera: MeshAovCamera,
}

/// Pixel-aligned linear radiance and geometric AOV buffers emitted by
/// [`AovRenderBackend::render_scene_mesh_aovs`].
#[derive(Clone, Debug)]
pub struct MeshAovFrameOutput {
    pub rgb: Vec<f32>,
    pub depth: Vec<f32>,
    pub normals_cam: Vec<f32>,
    pub motion_bwd: Vec<f32>,
    pub world_xyz: Vec<f32>,
    pub entity_id: Vec<u32>,
}

/// Unified GPU/compositor AOV rendering backend for volumetric & multi-AOV world passes.
pub trait AovRenderBackend: Send + Sync {
    /// Render a sparse $8^3$ density (+ optional Kelvin temperature) volume into a linear ACEScg
    /// multi-AOV [`ExrImage`] using the shared GPU DDA volume raymarcher (`volume.wgsl`).
    fn render_sparse_volume_exr(
        &self,
        density: &SparseVolume,
        temperature: Option<&SparseVolume>,
        cfg: &VolumeRenderConfig,
    ) -> Option<(ExrImage, VolumeRenderStats)>;

    /// Render pixel-aligned multi-AOV buffers (`rgb`, `depth`, `normals_cam`, `motion_bwd`,
    /// `world_xyz`, `entity_id`) for a posed triangle scene using the shared GPU visibility-buffer
    /// rasterizer (`bin_meshes` + `vis_emit_aovs`). Returns `None` if no GPU is available so the
    /// caller transparently uses the deterministic CPU `TriangleBvh` path.
    fn render_scene_mesh_aovs(&self, _req: &MeshAovSceneRequest<'_>) -> Option<MeshAovFrameOutput> {
        None
    }
}

static SIM_GPU_BACKEND: OnceLock<Arc<dyn SimGpuBackend>> = OnceLock::new();
static AOV_RENDER_BACKEND: OnceLock<Arc<dyn AovRenderBackend>> = OnceLock::new();

/// Register the process-wide [`SimGpuBackend`] (idempotent; first registration wins).
pub fn register_sim_gpu_backend(backend: Arc<dyn SimGpuBackend>) {
    let _ = SIM_GPU_BACKEND.set(backend);
}

/// Access the active [`SimGpuBackend`], if registered.
pub fn sim_gpu_backend() -> Option<&'static Arc<dyn SimGpuBackend>> {
    SIM_GPU_BACKEND.get()
}

/// Register the process-wide [`AovRenderBackend`] (idempotent; first registration wins).
pub fn register_aov_render_backend(backend: Arc<dyn AovRenderBackend>) {
    let _ = AOV_RENDER_BACKEND.set(backend);
}

/// Access the active [`AovRenderBackend`], if registered.
pub fn aov_render_backend() -> Option<&'static Arc<dyn AovRenderBackend>> {
    AOV_RENDER_BACKEND.get()
}

/// Minimum node count (`input.q.len() / 3`) at which [`GpuAcceleratedGeodeSlot`] dispatches
/// Level-0 GEODE MLPs to GPU VRAM; smaller meshes stay on CPU to avoid command-buffer + readback
/// synchronization overhead.
pub const GEODE_GPU_MIN_NODES: usize = 384;

/// GPU-accelerated Plane 1 [`kerf_oracle::VariationalStepSlot`] wrapping a validated `Geode`
/// `.kmdl` capsule: dispatches Level-0 EdgeMLP + NodeMLP + GRU through
/// [`SimGpuBackend::run_geode_capsule_step`] / [`SimGpuBackend::build_geode_spd_operator`] in VRAM
/// when `num_nodes >= GEODE_GPU_MIN_NODES` and a GPU device is present, and runs deterministically
/// via [`kerf_oracle::CapsuleGeodeSlot`] on small meshes or CPU-only machines (`KERF_GPU=0`).
pub struct GpuAcceleratedGeodeSlot {
    capsule: Arc<kerf_oracle::ModelCapsule>,
    cpu_fallback: kerf_oracle::CapsuleGeodeSlot,
    budget: kerf_oracle::ComputeBudget,
}

impl GpuAcceleratedGeodeSlot {
    pub const GEODE_GPU_MIN_NODES: usize = GEODE_GPU_MIN_NODES;

    pub fn new(
        capsule: Arc<kerf_oracle::ModelCapsule>,
        budget: kerf_oracle::ComputeBudget,
    ) -> kerf_oracle::OracleResult<Self> {
        let cpu_fallback = kerf_oracle::CapsuleGeodeSlot::new(Arc::clone(&capsule))?;
        Ok(Self {
            capsule,
            cpu_fallback,
            budget,
        })
    }

    /// Expose the underlying CPU [`kerf_oracle::CapsuleGeodeSlot`] for exact SPD preconditioner
    /// construction (`build_spd_operator` for IFT adjoint PCG).
    #[inline]
    pub fn cpu_slot(&self) -> &kerf_oracle::CapsuleGeodeSlot {
        &self.cpu_fallback
    }
}

impl kerf_oracle::VariationalStepSlot for GpuAcceleratedGeodeSlot {
    fn descriptor(&self) -> kerf_oracle::OracleDescriptor {
        self.cpu_fallback.descriptor()
    }

    fn capsule_digest(&self) -> Option<[u8; 32]> {
        self.cpu_fallback.capsule_digest()
    }

    fn history_window(&self) -> usize {
        self.cpu_fallback.history_window()
    }

    fn propose_delta(
        &self,
        input: &kerf_oracle::VariationalStepInput<'_>,
        dq_out: &mut [f32],
    ) -> kerf_oracle::OracleResult<()> {
        let mut mem = kerf_oracle::VariationalStepMemory::default();
        self.propose_delta_with_memory(input, &mut mem, dq_out)
    }

    fn propose_delta_with_memory(
        &self,
        input: &kerf_oracle::VariationalStepInput<'_>,
        memory: &mut kerf_oracle::VariationalStepMemory,
        dq_out: &mut [f32],
    ) -> kerf_oracle::OracleResult<()> {
        let num_nodes = input.q.len() / 3;
        if num_nodes >= GEODE_GPU_MIN_NODES
            && let Some(backend) = sim_gpu_backend()
            && backend.has_gpu()
            && let Some(gpu_dq) =
                backend.run_geode_capsule_step(&self.capsule, &self.budget, input, memory)
            && gpu_dq.len() == dq_out.len()
        {
            dq_out.copy_from_slice(&gpu_dq);
            return Ok(());
        }
        self.cpu_fallback
            .propose_delta_with_memory(input, memory, dq_out)
    }

    fn build_spd_operator_for_step(
        &self,
        input: &kerf_oracle::VariationalStepInput<'_>,
        memory: &mut kerf_oracle::VariationalStepMemory,
    ) -> Option<kerf_oracle::OracleResult<Box<dyn kerf_oracle::SpdOperator>>> {
        let num_nodes = input.q.len() / 3;
        if num_nodes >= GEODE_GPU_MIN_NODES
            && let Some(backend) = sim_gpu_backend()
            && backend.has_gpu()
            && let Some(gpu_op) =
                backend.build_geode_spd_operator(&self.capsule, &self.budget, input, memory)
        {
            return Some(Ok(Box::new(gpu_op)));
        }
        self.cpu_fallback.build_spd_operator_for_step(input, memory)
    }

    fn build_spd_operator_from_graph(
        &self,
        graph: &kerf_oracle::GeodeSheafGraph,
        g_phys: &[[f32; 3]],
    ) -> Option<kerf_oracle::OracleResult<Box<dyn kerf_oracle::SpdOperator>>> {
        if graph.num_nodes >= GEODE_GPU_MIN_NODES
            && let Some(backend) = sim_gpu_backend()
            && backend.has_gpu()
            && let Some(gpu_op) = backend.build_geode_spd_operator_from_graph(
                &self.capsule,
                &self.budget,
                graph,
                g_phys,
            )
        {
            return Some(Ok(Box::new(gpu_op)));
        }
        Some(
            self.cpu_fallback
                .build_spd_operator_from_graph(graph, g_phys)
                .map(|op| Box::new(op) as Box<dyn kerf_oracle::SpdOperator>),
        )
    }

    fn apply_sgs_flux(
        &self,
        u_bricks: &mut [[f32; 3]],
        edges: &[(u32, u32, [f32; 3], f32)],
        dt: f32,
        voxel_size: f32,
    ) -> Option<kerf_oracle::GeodeSgsReport> {
        if edges.len() >= GEODE_GPU_MIN_NODES
            && let Some(backend) = sim_gpu_backend()
            && backend.has_gpu()
            && let Some(rep) = backend.apply_geode_sgs_flux(
                &self.capsule,
                &self.budget,
                u_bricks,
                edges,
                dt,
                voxel_size,
            )
        {
            return Some(rep);
        }
        self.cpu_fallback
            .apply_sgs_flux(u_bricks, edges, dt, voxel_size)
    }
}

/// Load and SHA-256-verify a pure-data `.kmdl` capsule from disk (100% zero-Python).
pub fn load_kmdl_file(
    path: &std::path::Path,
) -> kerf_media::error::Result<kerf_oracle::ModelCapsule> {
    let bytes = std::fs::read(path).map_err(|e| {
        kerf_media::error::EngineError::msg(format!(
            "reading .kmdl capsule `{}`: {e}",
            path.display()
        ))
    })?;
    kerf_oracle::ModelCapsule::from_bytes(&bytes).map_err(|e| {
        kerf_media::error::EngineError::msg(format!(
            "validating .kmdl capsule `{}`: {e}",
            path.display()
        ))
    })
}

/// Pre-flight check, install, and auto-accelerate a `.kmdl` [`kerf_oracle::ModelCapsule`] into
/// `reg`: `Geode` variational capsules are automatically wrapped in [`GpuAcceleratedGeodeSlot`]
/// so plugging a capsule activates VRAM acceleration immediately whenever a GPU backend exists.
pub fn install_kmdl_capsule(
    reg: &mut kerf_oracle::EmbeddedRegistry,
    capsule: kerf_oracle::ModelCapsule,
) -> kerf_media::error::Result<kerf_oracle::OracleDiagnostic> {
    if capsule.manifest.slot == kerf_oracle::EmbeddedSlotKind::VariationalStep
        && capsule.manifest.architecture == kerf_oracle::ModelArchitecture::Geode
    {
        let cap_arc = Arc::new(capsule);
        let gpu_slot =
            GpuAcceleratedGeodeSlot::new(Arc::clone(&cap_arc), reg.budget).map_err(|e| {
                kerf_media::error::EngineError::msg(format!("wrapping GPU GEODE slot: {e}"))
            })?;
        return reg
            .install_prebuilt_variational_capsule(cap_arc, Arc::new(gpu_slot))
            .map_err(|d| {
                kerf_media::error::EngineError::msg(format!(
                    "kmdl preflight rejected [code={:?} path={}]: {} (fix: {})",
                    d.code, d.path, d.message, d.fix
                ))
            });
    }
    reg.install_capsule(capsule).map_err(|d| {
        kerf_media::error::EngineError::msg(format!(
            "kmdl preflight rejected [code={:?} path={}]: {} (fix: {})",
            d.code, d.path, d.message, d.fix
        ))
    })
}

/// Pre-flight memory budget guard checked before allocating a 3D MAC fluid grid, preventing OOM
/// crashes with a structured [`kerf_oracle::OracleDiagnostic`] (`{ok, code, path, message, fix}`).
pub fn preflight_fluid_grid_budget(
    dims: [usize; 3],
    budget: &kerf_oracle::ComputeBudget,
) -> kerf_oracle::OracleDiagnostic {
    let cells = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]) as u64;
    // MAC velocity faces + pressure + rhs + scalars + flow-map/SGS scratch (~64 bytes/voxel).
    let est_bytes = cells.saturating_mul(64);
    let est_us = (cells / 16).max(50);
    let path = format!("sim.fluid.grid_{}x{}x{}", dims[0], dims[1], dims[2]);
    if est_bytes > budget.max_vram_bytes {
        return kerf_oracle::OracleDiagnostic::reject(
            kerf_oracle::DiagnosticCode::BudgetVramExceeded,
            path,
            format!(
                "fluid grid {}x{}x{} estimates {} MB, exceeding budget {} MB",
                dims[0],
                dims[1],
                dims[2],
                est_bytes / (1024 * 1024),
                budget.max_vram_bytes / (1024 * 1024)
            ),
            "reduce dims or raise ComputeBudget.max_vram_bytes before allocating the fluid grid",
            est_bytes,
            est_us,
        );
    }
    kerf_oracle::OracleDiagnostic::ok(path, est_bytes, est_us)
}

/// Enforce [`preflight_fluid_grid_budget`] before allocating a 3D MAC fluid grid, returning a
/// structured actionable error string when `dims` exceeds `budget`.
pub fn check_fluid_budget(
    dims: [usize; 3],
    max_vram_bytes: Option<u64>,
) -> kerf_media::error::Result<()> {
    let mut budget = kerf_oracle::ComputeBudget::default();
    if let Some(cap) = max_vram_bytes {
        budget.max_vram_bytes = cap;
    }
    let diag = preflight_fluid_grid_budget(dims, &budget);
    if !diag.ok {
        return Err(kerf_media::error::EngineError::msg(format!(
            "preflight rejected [code={:?} path={}]: {} (fix: {})",
            diag.code, diag.path, diag.message, diag.fix
        )));
    }
    Ok(())
}

/// Build the cloth variational optimizer for `IpcCloth`: hot-swaps a `.kmdl` GEODE capsule via
/// [`GpuAcceleratedGeodeSlot`] when `kmdl_path` is provided (or reuses an installed process-wide
/// GEODE slot when `use_planar_dat` is true), always preserving deterministic L-BFGS fallback
/// inside [`kerf_oracle::GuardedVariationalDriver`].
pub fn build_cloth_optimizer_from_kmdl(
    base_dir: &std::path::Path,
    kmdl_path: Option<&std::path::Path>,
    use_planar_dat: bool,
    spec: &SurfaceMeshSpec,
    obs: &[kerf_sim::ipc::IpcObstacle],
    fallback: Arc<dyn kerf_oracle::PhysicsOptimizer>,
) -> kerf_media::error::Result<Arc<dyn kerf_oracle::PhysicsOptimizer>> {
    let (slot, driver_fallback) = if let Some(rel) = kmdl_path {
        let full = if rel.is_absolute() {
            rel.to_path_buf()
        } else {
            base_dir.join(rel)
        };
        let capsule = load_kmdl_file(&full)?;
        let mut reg = default_embedded_registry();
        install_kmdl_capsule(&mut reg, capsule)?;
        let slot = reg.variational_step.ok_or_else(|| {
            kerf_media::error::EngineError::msg(format!(
                "kmdl capsule `{}` did not populate VariationalStepSlot",
                full.display()
            ))
        })?;
        let analytical_fallback: Arc<dyn kerf_oracle::PhysicsOptimizer> =
            if fallback.descriptor().kind == kerf_oracle::OracleBackendKind::Composite {
                Arc::new(kerf_oracle::LbfgsPhysicsOptimizer::default())
            } else {
                fallback
            };
        (slot, analytical_fallback)
    } else if use_planar_dat
        && let Some(active_slot) = kerf_oracle::global_oracle_registry()
            .embedded
            .variational_step
            .clone()
    {
        (
            active_slot,
            Arc::new(kerf_oracle::LbfgsPhysicsOptimizer::default())
                as Arc<dyn kerf_oracle::PhysicsOptimizer>,
        )
    } else {
        return Ok(fallback);
    };
    Ok(Arc::new(kerf_sim::ipc::build_surface_ipc_driver(
        spec,
        obs,
        slot,
        driver_fallback,
        use_planar_dat,
    )))
}

/// Construct the default Plane 1 [`kerf_oracle::EmbeddedRegistry`] populated with Kerf's
/// deterministic analytical in-loop physics operators (which also serve as invariant-checked
/// fallbacks when `.kmdl` capsules are installed):
/// - [`kerf_sim::fluid::MgVcyclePreconditioner`] (also acts as automatic SPD fallback whenever a
///   `.kmdl` linear preconditioner capsule is hot-swapped in), and
/// - [`kerf_sim::fluid::WavePacketSgsSlot`] wrapped in [`kerf_oracle::ConservativeClosureGuard`].
pub fn default_embedded_registry() -> kerf_oracle::EmbeddedRegistry {
    let mut reg = kerf_oracle::EmbeddedRegistry::zero_model();
    reg.linear_preconditioner = Some(Arc::new(kerf_sim::fluid::MgVcyclePreconditioner::new()));
    reg.subgrid_closure = Some(Arc::new(kerf_oracle::ConservativeClosureGuard::new(
        Arc::new(kerf_sim::fluid::WavePacketSgsSlot::default()),
    )));
    reg
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_oracle::{
        build_geode_capsule, ComputeBudget, GeodeHyper, VariationalStepInput,
        VariationalStepMemory, VariationalStepSlot,
    };

    #[test]
    fn gpu_accelerated_geode_slot_routes_small_mesh_to_cpu_and_builds_spd_op() {
        assert_eq!(GEODE_GPU_MIN_NODES, 384);
        assert_eq!(GpuAcceleratedGeodeSlot::GEODE_GPU_MIN_NODES, 384);
        let cap = Arc::new(
            build_geode_capsule("kerf.world.geode_slot", GeodeHyper::nano(), true, 53).unwrap(),
        );
        let slot = GpuAcceleratedGeodeSlot::new(cap, ComputeBudget::default()).unwrap();

        // 100v < GEODE_GPU_MIN_NODES (384) must run deterministically on CPU for both step and SPD op.
        let n = 100usize;
        let q: Vec<f32> = (0..n * 3).map(|i| (i as f32) * 0.01).collect();
        let inv_mass = vec![1.0f32; n * 3];
        let grad: Vec<f32> = (0..n * 3).map(|i| ((i as f32) * 0.3).sin()).collect();
        let inp = VariationalStepInput {
            q: &q,
            q_tilde: &q,
            inv_mass: &inv_mass,
            grad: &grad,
            dt: 1.0 / 60.0,
            iteration: 0,
            topology: None,
            grad_history: &[],
            delta_history: &[],
            proposed_delta_history: &[],
            diag_hessian: None,
            fiber_kind: None,
        };
        let mut mem_slot = VariationalStepMemory::default();
        let mut mem_cpu = VariationalStepMemory::default();
        let mut dq_slot = vec![0.0f32; n * 3];
        let mut dq_cpu = vec![0.0f32; n * 3];
        slot.propose_delta_with_memory(&inp, &mut mem_slot, &mut dq_slot)
            .unwrap();
        slot.cpu_slot()
            .propose_delta_with_memory(&inp, &mut mem_cpu, &mut dq_cpu)
            .unwrap();
        assert_eq!(dq_slot, dq_cpu);

        let mut mem_op = VariationalStepMemory::default();
        let op = slot
            .build_spd_operator_for_step(&inp, &mut mem_op)
            .expect("GpuAcceleratedGeodeSlot must implement build_spd_operator_for_step")
            .expect("SPD operator build succeeds");
        let x: Vec<f64> = (0..n * 3).map(|i| ((i as f64) * 0.17).cos()).collect();
        let mut y = vec![0.0f64; n * 3];
        op.apply_spd(&x, &mut y).unwrap();
        let xy: f64 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        assert!(xy > 0.0 && xy.is_finite());

        // Multiphysics graph SPD path through VariationalStepSlot trait also succeeds cleanly.
        let graph = kerf_oracle::GeodeSheafGraph {
            num_nodes: 2,
            fiber_kind: vec![
                kerf_oracle::GEODE_FIBER_RIGID_LINEAR,
                kerf_oracle::GEODE_FIBER_DEFORMABLE,
            ],
            free_mask: vec![true, true],
            d_phys: vec![[3.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 3.0]; 2],
            d_mass: Some(vec![[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]; 2]),
            stiff_ratio: vec![0.66, 0.66],
            edges: vec![kerf_oracle::GeodeSheafEdge {
                src: 0,
                dst: 1,
                stiffness: 50.0,
                rest_len: 0.4,
                edge_dir: [1.0, 0.0, 0.0],
                strain: 0.0,
                edge_kind: kerf_oracle::GEODE_EDGE_COUPLING,
                iso_ratio: 0.5,
            }],
            rigid_pairs: None,
            d_rigid6: None,
            node_pos: None,
            nullspace_zero_mean: None,
        };
        let g_zero = [[0.0f32; 3]; 2];
        let g_op = slot
            .build_spd_operator_from_graph(&graph, &g_zero)
            .expect("GpuAcceleratedGeodeSlot must implement build_spd_operator_from_graph")
            .expect("graph SPD operator build succeeds");
        let gx = [0.5f64, -0.3, 0.2, -0.1, 0.4, -0.6];
        let mut gy = [0.0f64; 6];
        g_op.apply_spd(&gx, &mut gy).unwrap();
        let gxy: f64 = gx.iter().zip(&gy).map(|(a, b)| a * b).sum();
        assert!(gxy > 0.0 && gxy.is_finite());
    }
}
