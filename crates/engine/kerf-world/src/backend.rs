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
    /// Optional ground/obstacle half-space `(unit_normal, offset, kappa, d_hat)` with IPC barrier.
    pub plane: Option<([f32; 3], f32, f32, f32)>,
}

/// Unified GPU compute backend for `kerf-world` physics solvers.
pub trait SimGpuBackend: Send + Sync {
    /// Upload `solver`'s initial particles once into a persistent VRAM-resident session.
    fn create_mpm_session(&self, solver: &MpmSolver) -> Option<Box<dyn GpuMpmHandle>>;

    /// Single-shot GPU MPM step (used for coupled CPU↔GPU ticks when particles exchange momentum
    /// with CPU rigid/articulated bodies).
    fn step_mpm_one(&self, solver: &mut MpmSolver, dt: f64) -> Option<MpmStepStats>;

    /// Offload 3D MAC Fluid Red–Black SOR pressure projection and scalar advection onto GPU.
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
