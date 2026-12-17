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

    /// Offload 3D MAC Fluid pressure projection and MacCormack scalar advection onto GPU.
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

/// Construct the default Plane 1 [`kerf_oracle::EmbeddedRegistry`] populated with Kerf's
/// deterministic zero-model in-loop physics operators:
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
