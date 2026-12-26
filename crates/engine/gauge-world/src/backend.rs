//! Trait-based runtime GPU simulation and unified AOV rendering backends injected into
//! `gauge-world` by `gauge-compose` / `gauge-engine`.
//!
//! Keeps `gauge-world` (Engine Row 1) completely free of `wgpu` / `gauge-gpu` / `gauge-compose`
//! compile dependencies while allowing every solver (`Mpm`, `SmokeFluid`, `IpcCloth`, `Coupled`,
//! `SimEnv`) to execute zero-copy GPU-resident compute sessions (`GpuMpmSession`, Graph-Colored
//! VBD cloth, 3D MAC Fluid, and GPU DDA volume raymarching) with transparent deterministic CPU
//! fallback whenever no GPU is present.

use std::sync::{Arc, OnceLock};

use gauge_geom::vdb::SparseVolume;
use gauge_interchange::exr::ExrImage;
use gauge_sim::fluid::{FluidEmitter, FluidGrid, FluidStepStats};
use gauge_sim::mpm::{MpmSolver, MpmStepStats};
use gauge_sim::surface::{SurfaceMeshSpec, SurfaceState};

pub use crate::transport::{ground_albedo_at, shade_direct_pbr, DirectLightEnv, SurfaceMaterial};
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
/// or `fused_field`) executed through `gauge-gpu`'s unified point-kernel pipeline cache.
#[derive(Clone, Copy, Debug)]
pub struct PointWrangleRequest<'a> {
    pub fingerprint: (u64, u64),
    pub wgsl: &'a str,
    pub entry_point: &'a str,
    pub workgroup_size: u32,
}

/// Unified GPU compute backend for `gauge-world` physics solvers and point/field wrangles.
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
        _solids: &[gauge_sim::coupling::DynamicSolid],
    ) -> Option<(Vec<gauge_sim::coupling::SolidReaction>, MpmStepStats)> {
        None
    }

    /// Batched multi-environment GPU MPM step with per-environment two-way analytic solid SDF coupling.
    fn step_mpm_batch_coupled(
        &self,
        _solvers: &mut [MpmSolver],
        _dt: f64,
        _per_env_solids: &[Vec<gauge_sim::coupling::DynamicSolid>],
    ) -> Option<(
        Vec<Vec<gauge_sim::coupling::SolidReaction>>,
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

    /// Cheap O(1) check whether a usable GPU compute device is active behind this backend,
    /// avoiding unnecessary host point packing on CPU-only machines.
    fn has_gpu(&self) -> bool {
        false
    }

    /// Execute a cached 5-`vec4<f32>` storage-buffer WGSL compute kernel (`fused_geometry` or
    /// `fused_field`) on `gauge-gpu`'s unified point-kernel pipeline cache.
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
    pub pose: gauge_geom::lie::Se3,
    pub prev_pose: gauge_geom::lie::Se3,
}

/// Posed scene geometry, lighting, and camera parameters for GPU-accelerated multi-AOV mesh
/// rendering shared between `gauge-compose` (`bin_meshes` + `vis_emit_aovs`) and `gauge-world`
/// (`SimEnv`).
#[derive(Clone, Copy, Debug)]
pub struct MeshAovSceneRequest<'a> {
    pub positions: &'a [[f64; 3]],
    pub prev_positions: &'a [[f64; 3]],
    pub triangles: &'a [[u32; 3]],
    pub tri_normals: &'a [[f64; 3]],
    pub tri_colors: &'a [[f32; 3]],
    pub tri_surface_materials: Option<&'a [crate::transport::SurfaceMaterial]>,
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
    pub albedo: Option<Vec<f32>>,
    pub pbr: Option<Vec<f32>>,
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

    /// Refine a rendered [`crate::env::CameraAovFrame`] in place using the requested GLINT optical
    /// residual mode (`"auto"`, `"on"`, or an explicit `.gmdl` capsule path; `"off"` is a no-op),
    /// strictly isolated per-environment via `session_id`.
    ///
    /// Implemented by `gauge-compose`'s `WgpuAovRenderBackend` so `gauge-world` stays free of
    /// `gauge-gpu` and `gauge-glint` compile dependencies.
    fn refine_camera_aov(
        &self,
        _session_id: u64,
        _glint_mode: &str,
        _frame: &mut crate::env::CameraAovFrame,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Release all cached GLINT optical residual sessions owned by `session_id` (called on
    /// `SimEnv::reset` and `SimEnv::drop` to prevent temporal cross-contamination and leaks).
    fn clear_camera_aov_sessions(&self, _session_id: u64) {}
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

/// Default VRAM budget (512 MiB) enforced pre-flight before allocating a 3D MAC fluid grid.
pub const DEFAULT_FLUID_MAX_VRAM_BYTES: u64 = 512 * 1024 * 1024;

/// Enforce a pre-flight memory budget guard before allocating a 3D MAC fluid grid, returning an
/// actionable error when `dims` exceeds `max_vram_bytes`.
pub fn check_fluid_budget(
    dims: [usize; 3],
    max_vram_bytes: Option<u64>,
) -> gauge_media::error::Result<()> {
    let cap = max_vram_bytes.unwrap_or(DEFAULT_FLUID_MAX_VRAM_BYTES);
    let cells = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]) as u64;
    // MAC velocity faces + pressure + rhs + scalars + flow-map/SGS scratch (~64 bytes/voxel).
    let est_bytes = cells.saturating_mul(64);
    if est_bytes > cap {
        return Err(gauge_media::error::EngineError::msg(format!(
            "preflight rejected [code=BudgetVramExceeded path=sim.fluid.grid_{}x{}x{}]: \
             fluid grid {}x{}x{} estimates {} MB, exceeding budget {} MB \
             (fix: reduce dims or raise max_vram_bytes before allocating the fluid grid)",
            dims[0],
            dims[1],
            dims[2],
            dims[0],
            dims[1],
            dims[2],
            est_bytes / (1024 * 1024),
            cap / (1024 * 1024)
        )));
    }
    Ok(())
}

/// Build the cloth variational optimizer for `IpcCloth`: hot-swaps a per-clip `.gmdl` accelerator
/// override through [`gauge_sim::accel::load_physics_accelerator_override`] when `gmdl_path` is
/// provided (or reuses the active process-wide [`gauge_sim::accel::PhysicsAccelerator`] when
/// `use_planar_dat` is true), always preserving deterministic L-BFGS fallback inside
/// [`gauge_sim::accel::PreconditionedVariationalDriver`].
pub fn build_cloth_optimizer_from_gmdl(
    base_dir: &std::path::Path,
    gmdl_path: Option<&std::path::Path>,
    use_planar_dat: bool,
    spec: &SurfaceMeshSpec,
    obs: &[gauge_sim::ipc::IpcObstacle],
    fallback: Arc<dyn gauge_sim::accel::PhysicsOptimizer>,
) -> gauge_media::error::Result<Arc<dyn gauge_sim::accel::PhysicsOptimizer>> {
    build_cloth_optimizer_from_gmdl_with_loader(
        base_dir,
        gmdl_path,
        use_planar_dat,
        spec,
        obs,
        fallback,
        None,
    )
}

pub(crate) fn build_cloth_optimizer_from_gmdl_with_loader(
    base_dir: &std::path::Path,
    gmdl_path: Option<&std::path::Path>,
    use_planar_dat: bool,
    spec: &SurfaceMeshSpec,
    obs: &[gauge_sim::ipc::IpcObstacle],
    fallback: Arc<dyn gauge_sim::accel::PhysicsOptimizer>,
    loader: Option<&dyn gauge_sim::accel::PhysicsAcceleratorLoader>,
) -> gauge_media::error::Result<Arc<dyn gauge_sim::accel::PhysicsOptimizer>> {
    use gauge_sim::accel::{
        load_physics_accelerator_override, physics_accelerator, LbfgsPhysicsOptimizer,
        PhysicsOptimizer, SolverBackendKind,
    };

    let (accel, driver_fallback) = if let Some(rel) = gmdl_path {
        let full = if rel.is_absolute() {
            rel.to_path_buf()
        } else {
            base_dir.join(rel)
        };
        let loaded = match loader {
            Some(l) => l.load_from_path(&full),
            None => load_physics_accelerator_override(&full),
        }
        .map_err(|e| {
            gauge_media::error::EngineError::msg(format!(
                "loading physics accelerator `{}`: {e}",
                full.display()
            ))
        })?;
        let analytical_fallback: Arc<dyn PhysicsOptimizer> =
            if fallback.descriptor().kind == SolverBackendKind::Composite {
                Arc::new(LbfgsPhysicsOptimizer::default())
            } else {
                fallback
            };
        (loaded, analytical_fallback)
    } else if use_planar_dat {
        let active = physics_accelerator();
        if active.is_active() {
            (
                active,
                Arc::new(LbfgsPhysicsOptimizer::default()) as Arc<dyn PhysicsOptimizer>,
            )
        } else {
            return Ok(fallback);
        }
    } else {
        return Ok(fallback);
    };
    Ok(Arc::new(gauge_sim::ipc::build_surface_ipc_driver(
        spec,
        obs,
        accel,
        driver_fallback,
        use_planar_dat,
    )))
}

/// Decomposed radiative transport buffers produced by [`crate::env::SimEnv::render_transport_radiance`].
#[derive(Clone, Debug)]
pub struct SimEnvTransportRadiance {
    pub rgb: Vec<f32>,
    pub direct_rgb: Vec<f32>,
    pub indirect_diffuse: Vec<f32>,
    pub indirect_specular: Vec<f32>,
    pub sss_radiance: Vec<f32>,
    pub albedo: Vec<f32>,
    pub pbr: Vec<f32>,
    pub depth: Vec<f32>,
    pub entity_id: Vec<u32>,
}

impl crate::env::SimEnv {
    /// Render unified Layer-1 radiative transport decomposed AOVs (direct, Split-RC GI, indirect
    /// specular, SSS, albedo, PBR, metric depth, entity ID) for an arbitrary camera pose.
    pub fn render_transport_radiance(
        &self,
        cam_pose: gauge_geom::lie::Se3,
        prev_pose: gauge_geom::lie::Se3,
        width: u32,
        height: u32,
        fov_y_deg: f64,
    ) -> Option<SimEnvTransportRadiance> {
        if width == 0 || height == 0 {
            return None;
        }
        let soup = self.build_scene_soup().ok()?;
        let cached_bvh = self.cached_acoustic_bvh_mesh();
        let light_dir = self.active_light_dir();
        let eff_lc = self.active_light_color();
        let eff_li = self.active_light_intensity();
        let light_col = [
            (eff_lc[0] * eff_li) as f32,
            (eff_lc[1] * eff_li) as f32,
            (eff_lc[2] * eff_li) as f32,
        ];
        let amb = [
            self.spec.ambient[0] as f32,
            self.spec.ambient[1] as f32,
            self.spec.ambient[2] as f32,
        ];
        let light_env =
            crate::transport::DirectLightEnv::from_key_and_ambient(light_dir, light_col, amb);
        let mut config = self.spec.transport;
        config.emit_decomposed_aovs = true;
        let out =
            crate::transport::render_scene_transport_aovs(&crate::transport::SceneTransportInput {
                width,
                height,
                fov_y_deg,
                pose: cam_pose,
                prev_pose,
                bvh: &cached_bvh.bvh,
                positions: &soup.positions,
                prev_positions: &soup.prev_positions,
                rest_positions: &soup.rest_positions,
                triangles: &soup.triangles,
                tri_normals: &soup.tri_normals,
                tri_materials: &soup.tri_surface_materials,
                tri_entity_ids: &soup.tri_entity_ids,
                ground_y: self.spec.ground_y,
                light_env,
                config,
            });
        Some(SimEnvTransportRadiance {
            rgb: out.rgb,
            direct_rgb: out.direct_rgb,
            indirect_diffuse: out.indirect_diffuse,
            indirect_specular: out.indirect_specular,
            sss_radiance: out.sss_radiance,
            albedo: out.albedo,
            pbr: out.pbr,
            depth: out.depth,
            entity_id: out.entity_id,
        })
    }

    /// Current and previous metric world poses of every named rigid-body prop in `SimEnv`.
    pub fn prop_world_poses(
        &self,
    ) -> std::collections::HashMap<String, (gauge_geom::lie::Se3, gauge_geom::lie::Se3)> {
        let mut out = std::collections::HashMap::with_capacity(self.props.len());
        for (pi, body) in self.props.iter().enumerate() {
            if let Some(spec) = self.spec.props.get(pi) {
                let prev = self.prev_prop_poses.get(pi).copied().unwrap_or(body.pose);
                out.insert(spec.name.clone(), (body.pose, prev));
            }
        }
        out
    }
}

pub use crate::env::gl_pose_to_opencv_cam;

/// Right-handed camera pose (`+X` right, `+Y` down in image space, `+Z` forward) for Y-up worlds
/// (`world_up = [0, 1, 0]`, so row `py = 0` looks upward toward sky and `py = h - 1` toward ground).
pub(crate) fn look_at_yup(eye: [f64; 3], target: [f64; 3]) -> gauge_geom::lie::Se3 {
    let sub = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
    let norm = |v: [f64; 3], fallback: [f64; 3]| {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if l > 1e-12 {
            [v[0] / l, v[1] / l, v[2] / l]
        } else {
            fallback
        }
    };
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let forward = norm(sub, [0.0, 0.0, -1.0]);
    let right = norm(cross(forward, [0.0, 1.0, 0.0]), [1.0, 0.0, 0.0]);
    let down = norm(cross(forward, right), [0.0, -1.0, 0.0]);
    gauge_geom::lie::Se3::new(gauge_geom::lie::Quat::from_basis(right, down, forward), eye)
}

impl crate::env::EnvSpec {
    /// Whether this environment enables any indirect radiative transport pass (Split-RC GI,
    /// indirect specular reflections, subsurface scattering, or multi-scatter volumes).
    #[inline]
    pub fn has_indirect_transport(&self) -> bool {
        let t = self.transport;
        t.enable_split_rc_gi
            || t.enable_indirect_specular
            || t.enable_sss
            || t.enable_multi_scatter_volume
    }

    /// Deterministic ordered list of canonical renderable entity names declared in this
    /// environment (articulations, props, multiphysics domains, and `"ground"` when enabled).
    pub fn entity_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut push = |name: &str| {
            let trimmed = name.trim();
            if !trimmed.is_empty() && seen.insert(trimmed.to_owned()) {
                names.push(trimmed.to_owned());
            }
        };
        for art in &self.articulations {
            push(&art.id);
        }
        for prop in &self.props {
            push(&prop.name);
        }
        for frac in &self.fractures {
            push(&frac.id);
        }
        for tet in &self.tet_fems {
            push(&tet.id);
        }
        for cloth in &self.cloths {
            push(&cloth.id);
        }
        for rod in &self.rods {
            push(&rod.id);
        }
        for mpm in &self.mpms {
            push(&mpm.id);
        }
        for chip in &self.chip_fields {
            push(&chip.id);
        }
        for fluid in &self.fluids {
            push(&fluid.id);
        }
        if self.ground_y.is_finite() {
            push("ground");
        }
        names
    }

    /// Resolve a runtime `SimEnv` triangle/pixel `entity_id` back to its canonical domain name.
    pub fn entity_name_for_id(&self, entity_id: u32) -> Option<&str> {
        if entity_id == 0 {
            return None;
        }
        if entity_id == 1 {
            return self.ground_y.is_finite().then_some("ground");
        }
        if (2..200).contains(&entity_id) {
            return self.articulations.first().map(|a| a.id.as_str());
        }
        if (200..1000).contains(&entity_id) {
            let ei = ((entity_id - 200) / 64) as usize;
            return self.articulations.get(1 + ei).map(|a| a.id.as_str());
        }
        for (pi, prop) in self.props.iter().enumerate() {
            let eid = if prop.entity_id != 0 {
                prop.entity_id
            } else {
                1000 + pi as u32
            };
            if eid == entity_id {
                return Some(prop.name.as_str());
            }
        }
        match entity_id {
            5000..6000 => self
                .fractures
                .get(((entity_id - 5000) / 100) as usize)
                .map(|f| f.id.as_str()),
            6000..7000 => self
                .tet_fems
                .get((entity_id - 6000) as usize)
                .map(|t| t.id.as_str()),
            7000..7500 => self
                .cloths
                .get((entity_id - 7000) as usize)
                .map(|c| c.id.as_str()),
            7500..8000 => self
                .rods
                .get((entity_id - 7500) as usize)
                .map(|r| r.id.as_str()),
            8000..8500 => self
                .mpms
                .get((entity_id - 8000) as usize)
                .map(|m| m.id.as_str()),
            8500..9000 => self
                .chip_fields
                .get((entity_id - 8500) as usize)
                .map(|c| c.id.as_str()),
            9000..9500 => self
                .fluids
                .get((entity_id - 9000) as usize)
                .map(|f| f.id.as_str()),
            _ => None,
        }
    }
}
