//! Closed-loop interactive physical environment (`SimEnv`) and headless Rayon-parallel
//! domain-randomized multi-AOV dataset exporter (`export_dataset_batch`).
//!
//! Bridges Gauge's unified $SE(3)$ Featherstone ABA articulation & rigid-body physics with:
//! - Interactive policy feedback (`reset(seed, randomization) -> obs`, `step(action) -> (obs, metrics, done)`).
//! - Deterministic `SplitMix64` domain randomization (mass, friction, stiffness, lighting,
//!   camera pose jitter, prop placement, initial joint noise).
//! - Pixel-aligned multi-AOV rendering via [`TriangleBvh`] (`RGB`, `Depth`, `Normals`,
//!   `Motion/Optical Flow`, `Instance ID`) exported to Academy ACEScg `.exr`
//!   ([`gauge_interchange::exr`]) and canonical Posterior v2 `.gpb2` containers
//!   ([`gauge_generate_api::gpb2`]) with diffusion prompt & reference metadata.
//! - Timestamp-aligned LeRobot / RLDS-compatible JSONL state/action trajectories + `meta/info.json`.

mod from_world;
mod gpb2_export;
mod holdout;
pub use from_world::{prop_shape_mesh, EnvArticulationSpec, PlaneColliderSpec};
pub use gpb2_export::{
    bake_sim_env_to_usd, encode_episode_gpb2, encode_episode_gpb2_with_holdout,
    export_dataset_batch, export_dataset_batch_with_oracles, run_real2sim_woodbury_update,
    BatchPolicySpec, DatasetExportReport, DatasetExportRequest, EpisodeExportSummary,
    WorldBakeDomainCounts, WorldBakeReport,
};
pub use holdout::EpisodeHoldoutSpec;

use gauge_color::Gamut;
use gauge_generate_api::posterior::{AudioSource, Twist as PosteriorTwist, VisibleEntity};
use gauge_geom::bvh::{TriangleBvh, UnifiedLBVH};
use gauge_geom::geo::GeoTable;
use gauge_geom::lie::{Quat, Se3};
use gauge_geom::skel::Skeleton;
use gauge_interchange::exr::{write_exr, ExrImage};
use gauge_media::error::{EngineError, Result};
use gauge_sim::articulation::{ArticulationConfig, ArticulationState};
use gauge_sim::coupling::{CoupledMultiphysicsWorld, NamedDomain};
use gauge_sim::world::RigidBody;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::geo_graph::eval_geo_graph;
use crate::sensors_foley::{sync_env_arena_snapshot, SensorSuiteSpec};
use crate::sim_graph::{
    CoupledAcousticBodySpec, CoupledAcousticCavitySpec, CoupledChipSpec, CoupledCircuitSpec,
    CoupledClothSpec, CoupledFluidSpec, CoupledFractureSpec, CoupledMpmSpec, CoupledRodSpec,
    CoupledTetFemSpec, LoopConstraintSpec,
};

/// Deterministic SplitMix64 PRNG for bit-identical domain randomization across threads/platforms.
#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    fn uniform01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform in `[lo, hi]`.
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        if (hi - lo).abs() <= 1e-15 {
            lo
        } else {
            lo + self.uniform01() * (hi - lo)
        }
    }

    /// Symmetric uniform in `[-amp, +amp]`.
    fn sym(&mut self, amp: f64) -> f64 {
        self.range(-amp.abs(), amp.abs())
    }
}

fn default_fps() -> f64 {
    24.0
}
fn default_substeps() -> usize {
    6
}
fn default_max_steps() -> usize {
    120
}
fn default_gravity() -> [f64; 3] {
    [0.0, -9.81, 0.0]
}
fn default_ground_y() -> f64 {
    0.0
}
fn default_light_dir() -> [f64; 3] {
    [0.45, 0.82, 0.35]
}
fn default_light_color() -> [f64; 3] {
    [1.0, 0.98, 0.94]
}
fn default_ambient() -> [f64; 3] {
    [0.14, 0.16, 0.20]
}
fn default_cam_w() -> u32 {
    64
}
fn default_cam_h() -> u32 {
    64
}
fn default_fov() -> f64 {
    50.0
}
fn default_unit_range() -> [f64; 2] {
    [1.0, 1.0]
}
fn default_prop_friction() -> f64 {
    0.5
}
fn default_prop_restitution() -> f64 {
    0.2
}
fn default_prop_color() -> [f64; 3] {
    [0.75, 0.35, 0.22]
}
fn default_true() -> bool {
    true
}

/// Dynamic rigid prop shape placed inside a [`SimEnv`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PropShapeSpec {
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
}

/// Dynamic rigid prop specification inside a [`SimEnv`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnvPropSpec {
    pub name: String,
    /// Stable instance ID emitted in `entity_id` AOV (defaults to `1000 + index` when `0`).
    #[serde(default)]
    pub entity_id: u32,
    pub shape: PropShapeSpec,
    pub mass: f64,
    pub initial_pos: [f64; 3],
    #[serde(default)]
    pub initial_rot: Quat,
    #[serde(default)]
    pub initial_linear_vel: [f64; 3],
    #[serde(default)]
    pub initial_angular_vel: [f64; 3],
    #[serde(default = "default_prop_color")]
    pub color: [f64; 3],
    #[serde(default = "default_prop_friction")]
    pub friction: f64,
    #[serde(default = "default_prop_restitution")]
    pub restitution: f64,
    /// Acoustic surface material preset (`concrete`, `wood`, `glass`, `metal`, `drywall`, `fabric`, `anechoic`).
    #[serde(default = "default_foley_material")]
    pub acoustic_material: String,
    /// GGX microfacet perceptual roughness (`[0.04, 1.0]`, defaults to `0.45`).
    #[serde(default = "default_prop_roughness")]
    pub roughness: f32,
    /// Metallic blend factor (`0.0` dielectric, `1.0` conductor).
    #[serde(default)]
    pub metallic: f32,
    /// Dielectric transmission weight (`0.0` opaque, `1.0` transmissive glass/water).
    #[serde(default)]
    pub transmission: f32,
    /// Index of refraction (defaults to `1.5`).
    #[serde(default = "default_prop_ior")]
    pub ior: f32,
    /// Per-channel RGB subsurface scattering mean free path in metres (zero disables SSS).
    #[serde(default)]
    pub sss_mfp: [f32; 3],
}

fn default_prop_roughness() -> f32 {
    0.45
}

fn default_prop_ior() -> f32 {
    1.5
}

/// Optional 3D acoustic emitter placed inside a [`SimEnv`] (e.g. alarm, machine hum, speaker)
/// evaluated through the scene's shared [`TriangleBvh`] acoustic transfer operator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnvAcousticEmitterSpec {
    pub id: String,
    pub position: [f64; 3],
    #[serde(default)]
    pub velocity: [f64; 3],
    #[serde(default = "default_emitter_gain")]
    pub gain: f64,
    #[serde(default)]
    pub directivity: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freq_hz: Option<f64>,
}

fn default_emitter_gain() -> f64 {
    0.85
}

/// Virtual camera specification for multi-view AOV capture (static or mounted on a robot link).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnvCameraSpec {
    pub name: String,
    #[serde(default = "default_cam_w")]
    pub width: u32,
    #[serde(default = "default_cam_h")]
    pub height: u32,
    #[serde(default = "default_fov")]
    pub fov_y_deg: f64,
    pub eye: [f64; 3],
    pub target: [f64; 3],
    /// Optional articulation index (`0` = primary, `1..` = extra) when `mount_link` is `Some`.
    #[serde(default)]
    pub mount_articulation: usize,
    /// Optional robot link index to rigidly mount this camera onto (e.g. wrist camera).
    #[serde(default)]
    pub mount_link: Option<usize>,
    /// Local pose offset relative to `mount_link` when mounted.
    #[serde(default)]
    pub mount_offset: Se3,
}

/// Control interface for [`SimEnv::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ActionMode {
    /// Policy outputs target joint positions tracked by PD actuators.
    PdTarget { kp: f64, kd: f64, max_effort: f64 },
    /// Policy outputs raw joint torques/forces directly.
    Torque { max_effort: f64 },
}

impl Default for ActionMode {
    fn default() -> Self {
        Self::PdTarget {
            kp: 120.0,
            kd: 18.0,
            max_effort: 150.0,
        }
    }
}

/// Diffusion realization guide metadata carried into `.gpb2` manifests and `meta/episodes.jsonl`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DiffusionMetadata {
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: String,
    #[serde(default)]
    pub reference_images: Vec<String>,
    #[serde(default)]
    pub style_notes: String,
}

/// Complete declarative specification of a closed-loop multi-domain [`SimEnv`].
///
/// Backwards-compatible JSON deserialization via [`from_world::EnvSpecWire`] merges legacy
/// single-field keys (`urdf_xml`, `skeleton`, `mpm`, `fluid`, `cloth`, bare `rods`) into the
/// canonical `Vec<NamedDomain<T>>` domain lists.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(from = "from_world::EnvSpecWire")]
pub struct EnvSpec {
    pub name: String,
    #[serde(default)]
    pub articulations: Vec<NamedDomain<EnvArticulationSpec>>,
    #[serde(default)]
    pub props: Vec<EnvPropSpec>,
    #[serde(default)]
    pub static_planes: Vec<NamedDomain<PlaneColliderSpec>>,
    #[serde(default = "default_ground_y")]
    pub ground_y: f64,
    #[serde(default = "default_gravity")]
    pub gravity: [f64; 3],
    #[serde(default = "default_fps")]
    pub fps: f64,
    #[serde(default = "default_substeps")]
    pub substeps: usize,
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
    #[serde(default)]
    pub action_mode: ActionMode,
    #[serde(default)]
    pub cameras: Vec<EnvCameraSpec>,
    #[serde(default = "default_light_dir")]
    pub light_dir: [f64; 3],
    #[serde(default = "default_light_color")]
    pub light_color: [f64; 3],
    #[serde(default = "default_ambient")]
    pub ambient: [f64; 3],
    /// Optional 3D world goal position for computing end-effector `goal_distance` metric.
    #[serde(default)]
    pub goal_pos: Option<[f64; 3]>,
    #[serde(default)]
    pub diffusion: DiffusionMetadata,
    /// Optional non-visual Physical AI sensor suite (6-axis F/T, tactile, IMU, BVH LiDAR).
    #[serde(default)]
    pub sensors: crate::sensors_foley::SensorSuiteSpec,
    /// When true, record contact patches as physics-synchronized 48 kHz stereo modal foley audio.
    #[serde(default)]
    pub record_foley: bool,
    /// Modal foley acoustic material (`concrete`, `metal`, `wood`, `glass`, `ceramic`).
    #[serde(default = "default_foley_material")]
    pub foley_material: String,
    /// Multi-instance two-way coupled MLS-MPM continuum substrates.
    #[serde(default)]
    pub mpms: Vec<NamedDomain<CoupledMpmSpec>>,
    /// Multi-instance two-way coupled 3D MAC Eulerian fluid/smoke substrates.
    #[serde(default)]
    pub fluids: Vec<NamedDomain<CoupledFluidSpec>>,
    /// Multi-instance two-way coupled deformable DEC cloth substrates.
    #[serde(default)]
    pub cloths: Vec<NamedDomain<CoupledClothSpec>>,
    /// Multi-instance two-way coupled 1D Cosserat elastic rods (cables, ropes, wires).
    #[serde(default)]
    pub rods: Vec<NamedDomain<CoupledRodSpec>>,
    /// Multi-instance Voronoi RBD fracture substrates.
    #[serde(default)]
    pub fractures: Vec<NamedDomain<CoupledFractureSpec>>,
    /// Multi-instance 3D volumetric Stable Neo-Hookean Tet FEM substrates.
    #[serde(default)]
    pub tet_fems: Vec<NamedDomain<CoupledTetFemSpec>>,
    /// Multi-instance DEC Chip / EM / Thermal / Thermo-Elastic cochain fields.
    #[serde(default)]
    pub chip_fields: Vec<NamedDomain<CoupledChipSpec>>,
    /// Multi-instance 3D solid-carved DEC acoustic cavities (`CoupledAcousticCavity`).
    #[serde(default)]
    pub acoustic_cavities: Vec<NamedDomain<CoupledAcousticCavitySpec>>,
    /// Multi-instance 5-Atom Exterior-GENERIC sounding bodies (`PhysicsDomainSpec::AcousticBody`).
    #[serde(default)]
    pub acoustic_bodies: Vec<NamedDomain<CoupledAcousticBodySpec>>,
    /// Multi-instance 5-Atom Exterior-GENERIC nonlinear analog circuits (`PhysicsDomainSpec::AnalogCircuit`).
    #[serde(default)]
    pub analog_circuits: Vec<NamedDomain<CoupledCircuitSpec>>,
    /// Unified Flicks-indexed spatiotemporal [`gauge_model::world::ControlAnnotation`] streams.
    #[serde(
        default,
        serialize_with = "crate::sensors_foley::serialize_annotations",
        deserialize_with = "crate::sensors_foley::deserialize_annotations"
    )]
    pub annotations: Vec<gauge_model::world::ControlAnnotation>,
    /// Declarative Exterior-GENERIC Dirac coupling ports resolved across named domains.
    #[serde(
        default,
        serialize_with = "crate::sim_graph::serialize_dirac_ports",
        deserialize_with = "crate::sim_graph::deserialize_dirac_ports"
    )]
    pub dirac_ports: Vec<gauge_model::world::DiracPortDecl>,
    /// Integer Flicks multirate clock strata (optical / macro / acoustic / optional micro).
    #[serde(
        default,
        serialize_with = "crate::sim_graph::serialize_clock_strata",
        deserialize_with = "crate::sim_graph::deserialize_clock_strata"
    )]
    pub clock_strata: gauge_model::world::MultirateClockStrata,
    /// Optional `KernelDomain::Field` expression (`vec4(ax, ay, az, density_rate)`) injecting a
    /// programmable 3D spacetime acceleration/source field across props, MPM, and fluid.
    #[serde(default)]
    pub field_wrangle: Option<String>,
    /// Optional uniform parameters `p0..p7` passed to `field_wrangle`.
    #[serde(default)]
    pub field_params: [f32; 8],
    /// Optional 3D acoustic emitters (e.g. off-camera alarms, speakers, machines behind walls).
    #[serde(default)]
    pub acoustic_emitters: Vec<EnvAcousticEmitterSpec>,
    /// Unified Layer-1 radiative transport settings (PBR, BVH shadows, Split RC GI, specular, SSS, volumes).
    #[serde(default)]
    pub transport: crate::transport::TransportConfig,
}

fn default_foley_material() -> String {
    "concrete".to_owned()
}

fn parse_foley_material(name: &str) -> gauge_sim::acoustics::ModalMaterial {
    match name.trim().to_ascii_lowercase().as_str() {
        "metal" => gauge_sim::acoustics::ModalMaterial::Metal,
        "wood" => gauge_sim::acoustics::ModalMaterial::Wood,
        "glass" => gauge_sim::acoustics::ModalMaterial::Glass,
        "ceramic" => gauge_sim::acoustics::ModalMaterial::Ceramic,
        _ => gauge_sim::acoustics::ModalMaterial::Concrete,
    }
}

/// Deterministic domain randomization ranges sampled on [`SimEnv::reset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomainRandomizationSpec {
    #[serde(default = "default_unit_range")]
    pub mass_scale: [f64; 2],
    #[serde(default = "default_unit_range")]
    pub friction_scale: [f64; 2],
    #[serde(default = "default_unit_range")]
    pub stiffness_scale: [f64; 2],
    #[serde(default)]
    pub light_azimuth_jitter_deg: f64,
    #[serde(default = "default_unit_range")]
    pub light_intensity_scale: [f64; 2],
    #[serde(default)]
    pub camera_pos_jitter: [f64; 3],
    #[serde(default)]
    pub prop_pos_jitter: [f64; 3],
    #[serde(default)]
    pub initial_q_noise: f64,
}

impl Default for DomainRandomizationSpec {
    fn default() -> Self {
        Self {
            mass_scale: [1.0, 1.0],
            friction_scale: [1.0, 1.0],
            stiffness_scale: [1.0, 1.0],
            light_azimuth_jitter_deg: 0.0,
            light_intensity_scale: [1.0, 1.0],
            camera_pos_jitter: [0.0; 3],
            prop_pos_jitter: [0.0; 3],
            initial_q_noise: 0.0,
        }
    }
}

/// Realized domain-randomization draw recorded per episode for exact reproducibility.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SampledRandomization {
    pub seed: u64,
    pub mass_scale: f64,
    pub friction_scale: f64,
    pub stiffness_scale: f64,
    pub light_dir: [f64; 3],
    pub light_intensity: f64,
    pub camera_offsets: Vec<[f64; 3]>,
}

/// Policy action passed to [`SimEnv::step`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EnvAction {
    /// Target joint positions (in `PdTarget` mode) or direct joint torques (in `Torque` mode).
    pub values: Vec<f64>,
}

/// 6-DoF pose `[x, y, z]` + quaternion `[w, x, y, z]` + linear/angular velocities.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pose6D {
    pub pos: [f64; 3],
    pub quat_wxyz: [f64; 4],
    pub vel: [f64; 3],
    pub omega: [f64; 3],
}

/// Named dynamic object 6-DoF state in an [`EnvObservation`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObjectState6D {
    pub name: String,
    pub entity_id: u32,
    pub pose: Pose6D,
}

/// Compact multi-AOV statistics returned in JSON observations (full pixels go to EXR / `.gpb2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraSummary {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub mean_rgb: [f32; 3],
    pub min_depth: f32,
    pub foreground_pixels: usize,
    pub max_flow_px: f32,
}

/// Compact multiphysics continuum/fluid/rod/chip/cavity/multirate state summary embedded in [`EnvObservation`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiphysicsSummary {
    pub mpm_particle_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mpm_center_of_mass: Option<[f64; 3]>,
    pub fluid_active_blocks: usize,
    pub rod_tip_positions: Vec<[f64; 3]>,
    pub last_momentum_residual: f64,
    #[serde(default)]
    pub current_flicks: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chip_peak_temp_k: Option<f64>,
    #[serde(default)]
    pub chip_joule_heat_w: f64,
    #[serde(default)]
    pub chip_maxwell_residual: f64,
    #[serde(default)]
    pub acoustic_cavity_count: usize,
    #[serde(default)]
    pub multirate_audit_count: usize,
    #[serde(default)]
    pub multirate_max_balance_residual: f64,
    #[serde(default = "default_true")]
    pub multirate_all_passive: bool,
    #[serde(default)]
    pub etg_island_count: usize,
}

/// Structured observation returned by [`SimEnv::reset`] and [`SimEnv::step`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnvObservation {
    pub step: usize,
    pub time_sec: f64,
    #[serde(default)]
    pub current_flicks: i64,
    pub q: Vec<f64>,
    pub qd: Vec<f64>,
    pub link_poses: Vec<Pose6D>,
    pub objects: Vec<ObjectState6D>,
    pub contacts_count: usize,
    pub cameras: Vec<CameraSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensors: Option<crate::sensors_foley::SensorSuiteReading>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multiphysics: Option<MultiphysicsSummary>,
}

/// Scalar diagnostic & reward-shaping metrics returned by [`SimEnv::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnvMetrics {
    pub min_prop_y: f64,
    pub max_link_speed: f64,
    pub mechanical_energy: f64,
    pub action_l2: f64,
    pub contact_force_norm: f64,
    pub goal_distance: Option<f64>,
}

/// Output of one closed-loop [`SimEnv::step`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnvStepResult {
    pub obs: EnvObservation,
    pub metrics: EnvMetrics,
    pub done: bool,
}

/// Pixel-aligned multi-AOV frame buffers rendered for one camera at one timestamp.
#[derive(Clone, Debug)]
pub struct CameraAovFrame {
    pub camera_name: String,
    pub width: u32,
    pub height: u32,
    /// Camera-to-world pose at this frame's timestamp.
    pub camera_pose: Se3,
    /// Vertical field of view in degrees.
    pub fov_y_deg: f64,
    /// Simulation timestamp in seconds.
    pub time_s: f64,
    /// Directional light direction in world frame.
    pub light_dir: [f64; 3],
    /// Directional light linear radiance (color * intensity).
    pub light_radiance: [f32; 3],
    /// Linear scene-referred RGB (`len == w * h * 3`).
    pub rgb: Vec<f32>,
    /// Linear depth along camera `+Z` in meters (`+inf` on sky, `len == w * h`).
    pub depth: Vec<f32>,
    /// Camera-frame unit normals (`len == w * h * 3`).
    pub normals_cam: Vec<f32>,
    /// Backward 2D optical flow `(dx, dy)` in pixels to previous frame (`len == w * h * 2`).
    pub motion_bwd: Vec<f32>,
    /// World-space surface position (`NaN` on sky, `len == w * h * 3`).
    pub world_xyz: Vec<f32>,
    /// Canonical rest-frame entity position (`NaN` on sky, `len == w * h * 3`).
    pub canonical_xyz: Vec<f32>,
    /// Instance ID per pixel (`0` = background, `1` = ground, `2+` = robot link, `1000+` = prop,
    /// `7000` = cloth, `7500+` = rod, `8000` = MPM, `9000` = fluid volume).
    pub entity_id: Vec<u32>,
    /// Entities active in the scene with world-frame $se(3)$ twists for Posterior v2 `StreamC`.
    pub visible_entities: Vec<VisibleEntity>,
    /// 3D acoustic sources active during this frame for Posterior v2 `StreamC::audio_window`.
    pub audio_sources: Vec<AudioSource>,
    /// Optional decomposed Stream A linear radiance passes (`len == w * h * 3`).
    pub direct_rgb: Option<Vec<f32>>,
    pub indirect_diffuse: Option<Vec<f32>>,
    pub indirect_specular: Option<Vec<f32>>,
    pub volume_radiance: Option<Vec<f32>>,
    pub sss_radiance: Option<Vec<f32>>,
    /// Optional linear surface albedo (`len == w * h * 3`).
    pub albedo: Option<Vec<f32>>,
    /// Optional Stream B PBR material channels (`roughness, metallic, ao, emissive`, `len == w * h * 4`).
    pub pbr: Option<Vec<f32>>,
}

impl CameraAovFrame {
    pub fn has_decomposed_indirect(&self) -> bool {
        self.indirect_diffuse.is_some()
            || self.indirect_specular.is_some()
            || self.volume_radiance.is_some()
            || self.sss_radiance.is_some()
    }

    pub fn direct_radiance_slice(&self) -> &[f32] {
        if self.has_decomposed_indirect() {
            self.direct_rgb.as_deref().unwrap_or(&self.rgb)
        } else {
            &self.rgb
        }
    }

    /// Summarize pixel statistics for compact JSON telemetry.
    pub fn summary(&self) -> CameraSummary {
        let n_px = (self.width as usize) * (self.height as usize);
        let mut rgb_sum = [0.0f64; 3];
        let mut min_depth = f32::INFINITY;
        let mut fg = 0usize;
        let mut max_flow = 0.0f32;
        for i in 0..n_px {
            rgb_sum[0] += self.rgb[3 * i] as f64;
            rgb_sum[1] += self.rgb[3 * i + 1] as f64;
            rgb_sum[2] += self.rgb[3 * i + 2] as f64;
            let d = self.depth[i];
            if d.is_finite() {
                min_depth = min_depth.min(d);
            }
            if self.entity_id[i] > 1 {
                fg += 1;
            }
            let fx = self.motion_bwd[2 * i];
            let fy = self.motion_bwd[2 * i + 1];
            let fm = (fx * fx + fy * fy).sqrt();
            if fm.is_finite() {
                max_flow = max_flow.max(fm);
            }
        }
        let inv = if n_px > 0 { 1.0 / n_px as f64 } else { 0.0 };
        CameraSummary {
            name: self.camera_name.clone(),
            width: self.width,
            height: self.height,
            mean_rgb: [
                (rgb_sum[0] * inv) as f32,
                (rgb_sum[1] * inv) as f32,
                (rgb_sum[2] * inv) as f32,
            ],
            min_depth: if min_depth.is_finite() {
                min_depth
            } else {
                0.0
            },
            foreground_pixels: fg,
            max_flow_px: max_flow,
        }
    }

    /// Encode this frame as an Academy ACEScg multi-channel 32-bit float OpenEXR image.
    pub fn to_exr_bytes(&self) -> Result<Vec<u8>> {
        let n = (self.width as usize) * (self.height as usize);
        let mut img = ExrImage::new(self.width, self.height, Some(Gamut::AcesCg));
        let mut r = Vec::with_capacity(n);
        let mut g = Vec::with_capacity(n);
        let mut b = Vec::with_capacity(n);
        let mut nx = Vec::with_capacity(n);
        let mut ny = Vec::with_capacity(n);
        let mut nz = Vec::with_capacity(n);
        let mut vx = Vec::with_capacity(n);
        let mut vy = Vec::with_capacity(n);
        let mut id_f = Vec::with_capacity(n);
        let fin0 = |v: f32| if v.is_finite() { v } else { 0.0 };
        for i in 0..n {
            r.push(self.rgb[3 * i]);
            g.push(self.rgb[3 * i + 1]);
            b.push(self.rgb[3 * i + 2]);
            nx.push(fin0(self.normals_cam[3 * i]));
            ny.push(fin0(self.normals_cam[3 * i + 1]));
            nz.push(fin0(self.normals_cam[3 * i + 2]));
            vx.push(fin0(self.motion_bwd[2 * i]));
            vy.push(fin0(self.motion_bwd[2 * i + 1]));
            id_f.push(self.entity_id[i] as f32);
        }
        let depth_clean: Vec<f32> = self
            .depth
            .iter()
            .map(|&d| if d.is_finite() { d } else { 1e6 })
            .collect();
        for (ch, data) in [
            ("R", r),
            ("G", g),
            ("B", b),
            ("depth.Z", depth_clean),
            ("normal.X", nx),
            ("normal.Y", ny),
            ("normal.Z", nz),
            ("velocity.X", vx),
            ("velocity.Y", vy),
            ("instance_id", id_f),
        ] {
            img.insert_channel(ch, data)
                .map_err(|e| EngineError::msg(format!("inserting EXR channel `{ch}`: {e}")))?;
        }
        write_exr(&img).map_err(|e| EngineError::msg(format!("encoding EXR frame: {e}")))
    }
}

/// Stateful closed-loop interactive physical environment (`reset` / `step`).
#[derive(Clone, Debug)]
pub struct SimEnv {
    pub spec: EnvSpec,
    pub(crate) primary_articulation_id: String,
    base_skeleton: Skeleton,
    rest_robot_geo: GeoTable,
    extra_base_skeletons: Vec<Skeleton>,
    extra_rest_robot_geos: Vec<GeoTable>,
    prop_meshes: Vec<GeoTable>,
    pub articulation: ArticulationState,
    /// Additional articulated robots beyond the primary [`Self::articulation`] (indices `1..`).
    pub extra_articulations: Vec<NamedDomain<ArticulationState>>,
    pub props: Vec<RigidBody>,
    pub prop_ids: Vec<u32>,
    pub prop_colors: Vec<[f64; 3]>,
    pub step_index: usize,
    pub time_sec: f64,
    pub current_flicks: i64,
    pub sampled: SampledRandomization,
    stiffness_scale: f64,
    pub(crate) light_dir: [f64; 3],
    pub(crate) light_intensity: f64,
    camera_offsets: Vec<[f64; 3]>,
    pub(crate) prev_link_poses: Vec<Se3>,
    extra_prev_link_poses: Vec<Vec<Se3>>,
    prev_prop_poses: Vec<Se3>,
    pub(crate) prev_cam_poses: Vec<Se3>,
    pub(crate) camera_pose_overrides: Vec<Option<Se3>>,
    pub(crate) annotation_overrides: holdout::EnvAnnotationOverrides,
    pub(crate) last_impulse_events: Vec<gauge_sim::ArenaImpulseEvent>,
    pub(crate) sensor_rig: Option<crate::sensors_foley::MultimodalSensorRig>,
    last_sensors: Option<crate::sensors_foley::SensorSuiteReading>,
    /// Optional unified two-way multiphysics continuum/fluid/rod/fracture/tet/chip/cavity world.
    pub multiphysics: Option<CoupledMultiphysicsWorld>,
    pub(crate) fracture_shard_meshes: Vec<Vec<GeoTable>>,
    pub(crate) prev_fracture_break_counts: Vec<usize>,
    last_momentum_residual: f64,
    wave2_telemetry: crate::sim_graph::Wave2Telemetry,
    /// Optional global `KernelDomain::Field` external spacetime force field.
    pub(crate) field_kernel: Option<crate::sim_graph::CompiledFieldKernel>,
    /// Per-MPM-domain compiled `KernelDomain::Field` kernels.
    pub(crate) mpm_field_kernels: Vec<Option<crate::sim_graph::CompiledFieldKernel>>,
    /// Per-Fluid-domain compiled `KernelDomain::Field` kernels.
    pub(crate) fluid_field_kernels: Vec<Option<crate::sim_graph::CompiledFieldKernel>>,
    /// Step-indexed shared `UnifiedLBVH` cache across LiDAR, CPU AOVs, and 4D acoustics.
    bvh_cache: crate::sensors_foley::StepBvhCache,
    /// Amortized `GEODE 0006` BNN deflation basis cache reused across Real2Sim and PDE solves.
    pub(crate) deflation_cache: gauge_sim::accel::AmortizedDeflationCache,
    /// Optional per-environment `GEODE` / `ZeroModel` physics accelerator override (`None` = process default).
    pub(crate) physics_accelerator: Option<gpb2_export::EnvPhysicsHandle>,
    /// Optional per-environment `GLINT` optical residual mode (`None` / `"off"` = disabled).
    pub(crate) glint_mode: Option<String>,
    pub(crate) glint_session: gpb2_export::EnvGlintSessionId,
}

impl Drop for SimEnv {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::aov_render_backend() {
            backend.clear_camera_aov_sessions(self.glint_session.id());
        }
    }
}

impl SimEnv {
    pub(crate) fn flush_glint_session(&mut self) {
        let old = self.glint_session.rotate();
        if let Some(backend) = crate::backend::aov_render_backend() {
            backend.clear_camera_aov_sessions(old);
        }
    }

    /// Read-only access to this environment's amortized `GEODE 0006` deflation cache.
    pub fn deflation_cache(&self) -> &gauge_sim::accel::AmortizedDeflationCache {
        &self.deflation_cache
    }

    /// Mutable access to this environment's amortized `GEODE 0006` deflation cache.
    pub fn deflation_cache_mut(&mut self) -> &mut gauge_sim::accel::AmortizedDeflationCache {
        &mut self.deflation_cache
    }

    /// Access any articulation by index (`0` = primary [`Self::articulation`], `1..` = `extra_articulations`).
    pub fn articulation_at(&self, index: usize) -> Option<&ArticulationState> {
        if index == 0 {
            Some(&self.articulation)
        } else {
            self.extra_articulations.get(index - 1).map(|n| &n.domain)
        }
    }

    /// Construct a new closed-loop environment from `spec` (initialized with default seed `0`).
    pub fn new(spec: EnvSpec) -> Result<Self> {
        let compile_opt =
            |code: Option<&str>| -> Result<Option<crate::sim_graph::CompiledFieldKernel>> {
                match code.map(str::trim) {
                    Some(s) if !s.is_empty() => {
                        Ok(Some(crate::sim_graph::CompiledFieldKernel::compile(s)?))
                    }
                    _ => Ok(None),
                }
            };
        let field_kernel = compile_opt(spec.field_wrangle.as_deref())?;
        let mpm_field_kernels = spec
            .mpms
            .iter()
            .map(|m| compile_opt(m.domain.field_wrangle.as_deref()))
            .collect::<Result<Vec<_>>>()?;
        let fluid_field_kernels = spec
            .fluids
            .iter()
            .map(|f| compile_opt(f.domain.field_wrangle.as_deref()))
            .collect::<Result<Vec<_>>>()?;

        if spec.articulations.is_empty() {
            return Err(EngineError::msg(
                "EnvSpec requires at least one articulation (`articulations`, `skeleton`, or `urdf_xml`)",
            ));
        }
        let primary_articulation_id = spec.articulations[0].id.clone();
        let (base_skeleton, rest_robot_geo) =
            from_world::load_articulation_template(&spec.articulations[0].domain)?;
        let mut extra_base_skeletons =
            Vec::with_capacity(spec.articulations.len().saturating_sub(1));
        let mut extra_rest_robot_geos =
            Vec::with_capacity(spec.articulations.len().saturating_sub(1));
        let mut extra_articulations =
            Vec::with_capacity(spec.articulations.len().saturating_sub(1));
        let mut extra_prev_link_poses =
            Vec::with_capacity(spec.articulations.len().saturating_sub(1));
        for art_named in spec.articulations.iter().skip(1) {
            let (sk, geo) = from_world::load_articulation_template(&art_named.domain)?;
            let n_l = sk.joints.len();
            let st = ArticulationState::new(sk.clone(), ArticulationConfig::default());
            extra_base_skeletons.push(sk);
            extra_rest_robot_geos.push(geo);
            extra_articulations.push(NamedDomain::new(&art_named.id, st));
            extra_prev_link_poses.push(vec![Se3::IDENTITY; n_l]);
        }

        let mut prop_meshes = Vec::with_capacity(spec.props.len());
        let mut prop_ids = Vec::with_capacity(spec.props.len());
        let mut prop_colors = Vec::with_capacity(spec.props.len());
        for (i, p) in spec.props.iter().enumerate() {
            prop_meshes.push(prop_shape_mesh(p.shape)?);
            prop_ids.push(if p.entity_id != 0 {
                p.entity_id
            } else {
                1000 + i as u32
            });
            prop_colors.push(p.color);
        }

        let articulation = ArticulationState::new(
            base_skeleton.clone(),
            ArticulationConfig {
                gravity: spec.gravity,
                ..ArticulationConfig::default()
            },
        );
        let n_links = base_skeleton.joints.len();
        let n_cams = spec.cameras.len();
        let mut env = Self {
            light_dir: normalize_or(spec.light_dir, [0.45, 0.82, 0.35]),
            light_intensity: 1.0,
            camera_offsets: vec![[0.0; 3]; n_cams],
            sampled: SampledRandomization {
                seed: 0,
                mass_scale: 1.0,
                friction_scale: 1.0,
                stiffness_scale: 1.0,
                light_dir: normalize_or(spec.light_dir, [0.45, 0.82, 0.35]),
                light_intensity: 1.0,
                camera_offsets: vec![[0.0; 3]; n_cams],
            },
            stiffness_scale: 1.0,
            prev_link_poses: vec![Se3::IDENTITY; n_links],
            extra_prev_link_poses,
            prev_prop_poses: vec![Se3::IDENTITY; spec.props.len()],
            prev_cam_poses: vec![Se3::IDENTITY; n_cams],
            camera_pose_overrides: vec![None; n_cams],
            annotation_overrides: holdout::EnvAnnotationOverrides::default(),
            last_impulse_events: Vec::new(),
            sensor_rig: None,
            last_sensors: None,
            multiphysics: None,
            fracture_shard_meshes: Vec::new(),
            prev_fracture_break_counts: Vec::new(),
            last_momentum_residual: 0.0,
            wave2_telemetry: crate::sim_graph::Wave2Telemetry {
                multirate_all_passive: true,
                ..Default::default()
            },
            field_kernel,
            mpm_field_kernels,
            fluid_field_kernels,
            bvh_cache: crate::sensors_foley::StepBvhCache::default(),
            deflation_cache: gauge_sim::accel::AmortizedDeflationCache::default(),
            physics_accelerator: None,
            glint_mode: None,
            glint_session: gpb2_export::EnvGlintSessionId::new(),
            spec,
            primary_articulation_id,
            base_skeleton,
            rest_robot_geo,
            extra_base_skeletons,
            extra_rest_robot_geos,
            prop_meshes,
            articulation,
            extra_articulations,
            props: Vec::new(),
            prop_ids,
            prop_colors,
            step_index: 0,
            time_sec: 0.0,
            current_flicks: 0,
        };
        env.reset(0, None)?;
        Ok(env)
    }

    /// Deterministically reset the environment with `seed` and optional domain randomization,
    /// returning the initial [`EnvObservation`].
    pub fn reset(
        &mut self,
        seed: u64,
        rand: Option<&DomainRandomizationSpec>,
    ) -> Result<EnvObservation> {
        let old = self.glint_session.rotate();
        if let Some(backend) = crate::backend::aov_render_backend() {
            backend.clear_camera_aov_sessions(old);
        }
        let mut rng = SplitMix64::new(seed);
        let dr = rand.cloned().unwrap_or_default();

        let mass_scale = rng.range(dr.mass_scale[0], dr.mass_scale[1]).max(0.05);
        let friction_scale = rng
            .range(dr.friction_scale[0], dr.friction_scale[1])
            .max(0.0);
        let stiffness_scale = rng
            .range(dr.stiffness_scale[0], dr.stiffness_scale[1])
            .max(0.05);
        let light_intensity = rng
            .range(dr.light_intensity_scale[0], dr.light_intensity_scale[1])
            .max(0.05);

        let az_rad = rng.sym(dr.light_azimuth_jitter_deg).to_radians();
        let base_l = normalize_or(self.spec.light_dir, [0.45, 0.82, 0.35]);
        let light_dir = normalize_or(
            Quat::from_axis_angle([0.0, 1.0, 0.0], az_rad).rotate_vec(base_l),
            base_l,
        );

        let mut camera_offsets = Vec::with_capacity(self.spec.cameras.len());
        for _ in &self.spec.cameras {
            camera_offsets.push([
                rng.sym(dr.camera_pos_jitter[0]),
                rng.sym(dr.camera_pos_jitter[1]),
                rng.sym(dr.camera_pos_jitter[2]),
            ]);
        }

        // Rebuild primary and all extra articulations with deterministic mass/friction randomization.
        let g = self.spec.gravity;
        let q_noise = dr.initial_q_noise;
        self.articulation = from_world::build_articulation_state(
            &self.base_skeleton,
            &self.spec.articulations[0].domain,
            g,
            mass_scale,
            friction_scale,
            || rng.sym(q_noise),
        );
        self.extra_articulations.clear();
        self.extra_prev_link_poses.clear();
        for (ei, art_named) in self.spec.articulations.iter().skip(1).enumerate() {
            let art = from_world::build_articulation_state(
                &self.extra_base_skeletons[ei],
                &art_named.domain,
                g,
                mass_scale,
                friction_scale,
                || rng.sym(q_noise),
            );
            self.extra_prev_link_poses.push(art.link_poses().to_vec());
            self.extra_articulations
                .push(NamedDomain::new(&art_named.id, art));
        }

        // Build randomized dynamic props (and fixed static obstacles when `p.mass <= 0.0`).
        self.props.clear();
        for p in &self.spec.props {
            let is_static = p.mass <= 0.0;
            let pos = if is_static {
                p.initial_pos
            } else {
                [
                    p.initial_pos[0] + rng.sym(dr.prop_pos_jitter[0]),
                    p.initial_pos[1] + rng.sym(dr.prop_pos_jitter[1]),
                    p.initial_pos[2] + rng.sym(dr.prop_pos_jitter[2]),
                ]
            };
            let m = if is_static {
                1.0
            } else {
                (p.mass * mass_scale).max(1e-4)
            };
            let vel = if is_static {
                [0.0; 3]
            } else {
                p.initial_linear_vel
            };
            let mut body = match p.shape {
                PropShapeSpec::Box { half_extents } => {
                    RigidBody::dynamic_box(pos, vel, half_extents, m)
                }
                PropShapeSpec::Sphere { radius } => RigidBody::dynamic_sphere(pos, vel, radius, m),
                PropShapeSpec::Capsule { radius, length } => {
                    RigidBody::dynamic_capsule(pos, vel, radius, length, m)
                }
                PropShapeSpec::Cup {
                    outer_radius,
                    inner_radius,
                    height,
                    bottom_thickness,
                } => RigidBody::dynamic_cup(
                    pos,
                    vel,
                    outer_radius,
                    inner_radius,
                    height,
                    bottom_thickness,
                    m,
                ),
            };
            body.pose.rot = p.initial_rot.normalized();
            if is_static {
                body.inv_mass = 0.0;
                body.inv_inertia = [0.0; 3];
                body.twist = gauge_geom::lie::Twist::ZERO;
            } else {
                body.twist.omega = p.initial_angular_vel;
            }
            body.friction = p.friction * friction_scale;
            body.restitution = p.restitution;
            self.props.push(body);
        }

        self.step_index = 0;
        self.time_sec = 0.0;
        self.current_flicks = 0;
        self.bvh_cache.invalidate();
        self.stiffness_scale = stiffness_scale;
        self.light_dir = light_dir;
        self.light_intensity = light_intensity;
        self.camera_offsets = camera_offsets.clone();
        self.sampled = SampledRandomization {
            seed,
            mass_scale,
            friction_scale,
            stiffness_scale,
            light_dir,
            light_intensity,
            camera_offsets,
        };

        self.prev_link_poses = self.articulation.link_poses().to_vec();
        self.prev_prop_poses = self.props.iter().map(|b| b.pose).collect();
        self.prev_cam_poses = self.resolved_camera_poses();
        self.last_momentum_residual = 0.0;
        self.last_impulse_events.clear();
        self.wave2_telemetry.reset();

        from_world::init_multiphysics_world(self)?;
        holdout::apply_reset_annotations(self);

        if !self.spec.sensors.is_empty()
            || self.spec.record_foley
            || !self.spec.annotations.is_empty()
            || !self.props.is_empty()
            || self.multiphysics.is_some()
        {
            let mut rig = crate::sensors_foley::MultimodalSensorRig::new(
                self.spec.sensors.clone(),
                seed.wrapping_add(0x517c_c1b7_2722_0a95),
            );
            let dt0 = if self.spec.fps.is_finite() && self.spec.fps > 0.0 {
                1.0 / self.spec.fps
            } else {
                1.0 / 24.0
            };
            let reading = rig.sample(self, dt0, parse_foley_material(&self.spec.foley_material));
            self.last_sensors = if self.spec.sensors.is_empty() {
                None
            } else {
                Some(reading)
            };
            self.sensor_rig = Some(rig);
        } else {
            self.sensor_rig = None;
            self.last_sensors = None;
        }

        Ok(self.build_observation(None))
    }

    /// Advance the closed-loop environment by one frame tick under `action`.
    pub fn step(&mut self, action: &EnvAction) -> Result<EnvStepResult> {
        self.prev_link_poses = self.articulation.link_poses().to_vec();
        self.extra_prev_link_poses = self
            .extra_articulations
            .iter()
            .map(|a| a.domain.link_poses().to_vec())
            .collect();
        self.prev_prop_poses = self.props.iter().map(|b| b.pose).collect();
        self.prev_cam_poses = self.resolved_camera_poses();

        let fps = if self.spec.fps.is_finite() && self.spec.fps > 0.0 {
            self.spec.fps
        } else {
            24.0
        };
        let substeps = self.spec.substeps.max(1);
        let f_sec = gauge_model::time::FLICKS_PER_SECOND;
        let frame_start_flicks = self.current_flicks;
        let next_idx = (self.step_index + 1) as i128;
        let frame_end_flicks = if (fps - fps.round()).abs() < 1e-9 && fps >= 1.0 {
            ((next_idx * i128::from(f_sec)) / (fps.round() as i128)) as i64
        } else {
            ((next_idx as f64 * f_sec as f64) / fps).round() as i64
        };
        let frame_span = (frame_end_flicks - frame_start_flicks).max(substeps as i64);
        let dt_frame = frame_span as f64 / f_sec as f64;
        let sub_flicks_for = |s: usize, prev: i64| -> i64 {
            let end_s = frame_start_flicks
                + (((s as i128 + 1) * i128::from(frame_span)) / (substeps as i128)) as i64;
            (end_s - prev).max(1)
        };

        let action_l2 = holdout::apply_policy_actions(self, action);
        holdout::apply_annotation_controls(self, frame_start_flicks, frame_span);

        let (static_cols, static_mats) = self.build_static_colliders_with_materials();
        let g = self.spec.gravity;
        let field_kernel = self.field_kernel.clone();
        let field_params = self.spec.field_params;
        self.last_impulse_events.clear();
        let mut new_break_events: Vec<(String, gauge_sim::fracture::BreakEvent)> = Vec::new();
        if let Some(mut world) = self.multiphysics.take() {
            let art = std::mem::replace(
                &mut self.articulation,
                ArticulationState::new(self.base_skeleton.clone(), ArticulationConfig::default()),
            );
            let extras = std::mem::take(&mut self.extra_articulations);
            let props = std::mem::take(&mut self.props);
            world.articulations.clear();
            world
                .articulations
                .push(NamedDomain::new(self.primary_articulation_id.clone(), art));
            world.articulations.extend(extras);
            world.rigid_bodies = props;
            world.rigid_body_ids = self.spec.props.iter().map(|p| p.name.clone()).collect();
            world.static_colliders = static_cols;
            world.static_collider_materials = static_mats;
            world.gravity = g;

            let env_accel = self.effective_physics_accelerator();
            let mut step_err: Option<EngineError> = None;
            let mut cursor = frame_start_flicks;
            for sub in 0..substeps {
                let sf = sub_flicks_for(sub, cursor);
                let dt = sf as f64 / f_sec as f64;
                let t_sec = (cursor as f64 / f_sec as f64) as f32;
                cursor += sf;
                if let Some(ref kernel) = field_kernel {
                    kernel.apply_to_rigids(&mut world.rigid_bodies, field_params, t_sec, dt);
                }
                for (mi, mpm_named) in world.mpms.iter_mut().enumerate() {
                    if let Some(k) = self
                        .mpm_field_kernels
                        .get(mi)
                        .and_then(|o| o.as_ref())
                        .or(field_kernel.as_ref())
                    {
                        k.apply_to_mpm(&mut mpm_named.domain, field_params, t_sec, dt);
                    }
                }
                for (fi, fluid_named) in world.fluids.iter_mut().enumerate() {
                    if let Some(k) = self
                        .fluid_field_kernels
                        .get(fi)
                        .and_then(|o| o.as_ref())
                        .or(field_kernel.as_ref())
                    {
                        k.apply_to_fluid(
                            &mut fluid_named.domain.grid,
                            field_params,
                            t_sec,
                            dt as f32,
                        );
                    }
                }
                match world.step_with_flicks(sf, &env_accel) {
                    Ok(rep) => {
                        self.last_momentum_residual =
                            self.last_momentum_residual.max(rep.mpm_momentum_residual);
                        self.last_impulse_events
                            .extend(rep.impulse_events.iter().copied());
                        self.wave2_telemetry.record_report(&rep);
                    }
                    Err(e) => {
                        step_err = Some(EngineError::msg(format!("env multiphysics step: {e}")));
                        break;
                    }
                }
            }
            self.current_flicks = world.current_flicks;
            if step_err.is_none() && self.spec.transport.enable_multi_scatter_volume {
                for fluid_named in &mut world.fluids {
                    let _ = crate::volume::apply_fluid_rhd_step(
                        &mut fluid_named.domain.grid,
                        self.active_light_dir(),
                        self.active_light_color(),
                        self.active_light_intensity(),
                        self.spec.ambient,
                        dt_frame,
                        Some(&env_accel),
                    );
                }
            }
            for (fi, fw_named) in world.fractures.iter().enumerate() {
                let prev = self
                    .prev_fracture_break_counts
                    .get(fi)
                    .copied()
                    .unwrap_or(0);
                let total = fw_named.domain.break_events.len();
                if total > prev {
                    for ev in &fw_named.domain.break_events[prev..total] {
                        new_break_events.push((fw_named.id.clone(), *ev));
                    }
                    if let Some(slot) = self.prev_fracture_break_counts.get_mut(fi) {
                        *slot = total;
                    }
                }
            }
            let mut arts = std::mem::take(&mut world.articulations).into_iter();
            if let Some(primary) = arts.next() {
                self.articulation = primary.domain;
            }
            self.extra_articulations = arts.collect();
            self.props = std::mem::take(&mut world.rigid_bodies);
            self.multiphysics = Some(world);
            if let Some(err) = step_err {
                return Err(err);
            }
        } else {
            let mut cursor = frame_start_flicks;
            for sub in 0..substeps {
                let sf = sub_flicks_for(sub, cursor);
                let dt = sf as f64 / f_sec as f64;
                let t_sec = (cursor as f64 / f_sec as f64) as f32;
                cursor += sf;
                self.articulation.step(dt, &static_cols, &mut self.props);
                self.last_impulse_events
                    .extend_from_slice(self.articulation.rigid_impulse_events());
                for extra in &mut self.extra_articulations {
                    extra.domain.step(dt, &static_cols, &mut self.props);
                    self.last_impulse_events
                        .extend_from_slice(extra.domain.rigid_impulse_events());
                }
                if let Some(ref kernel) = field_kernel {
                    kernel.apply_to_rigids(&mut self.props, field_params, t_sec, dt);
                }
                let imp = gauge_sim::step_rigid_bodies_xpbd_with_materials(
                    &mut self.props,
                    &static_cols,
                    &static_mats,
                    g,
                    dt,
                    2,
                );
                self.last_impulse_events.extend(imp);
            }
            self.current_flicks = cursor;
        }
        if let Some(mic_pose) = self.resolved_mic_poses().first().copied()
            && let Some(mp) = self.multiphysics.as_mut()
        {
            for cav in &mut mp.acoustic_cavities {
                cav.domain
                    .set_emitter_and_mic(cav.domain.default_emitter_pos, mic_pose.trans);
            }
        }

        self.step_index += 1;
        self.time_sec = self.current_flicks as f64 / f_sec as f64;
        self.bvh_cache.invalidate();

        let min_prop_y = self
            .props
            .iter()
            .map(|b| b.pose.trans[1])
            .fold(f64::INFINITY, f64::min);
        let fallback_y = if self.spec.ground_y.is_finite() {
            self.spec.ground_y
        } else {
            0.0
        };
        let min_prop_y = if min_prop_y.is_finite() {
            min_prop_y
        } else {
            fallback_y
        };
        let max_link_speed = self
            .articulation
            .link_twists()
            .iter()
            .map(|t| len3(t.v))
            .fold(0.0f64, f64::max);
        let contact_force_norm: f64 = self
            .articulation
            .contacts()
            .iter()
            .map(|c| len3(add3(c.normal_force, c.friction_force)))
            .sum();
        let goal_distance = self.spec.goal_pos.and_then(|goal| {
            self.articulation
                .link_poses()
                .last()
                .map(|ee| len3(sub3(ee.trans, goal)))
        });

        let metrics = EnvMetrics {
            min_prop_y,
            max_link_speed,
            mechanical_energy: self.articulation.mechanical_energy(),
            action_l2,
            contact_force_norm,
            goal_distance,
        };
        let done = self.step_index >= self.spec.max_steps.max(1);
        if let Some(mut rig) = self.sensor_rig.take() {
            let mat = parse_foley_material(&self.spec.foley_material);
            rig.record_fracture_breaks_named(&new_break_events, mat);
            let reading = rig.sample(self, dt_frame, mat);
            self.last_sensors = if self.spec.sensors.is_empty() {
                None
            } else {
                Some(reading)
            };
            self.sensor_rig = Some(rig);
        }
        let obs = self.build_observation(None);

        Ok(EnvStepResult { obs, metrics, done })
    }

    /// Recorded physics-synchronized [`gauge_sim::acoustics::FoleyEvent`] stream for this episode.
    pub fn foley_events(&self) -> &[gauge_sim::acoustics::FoleyEvent] {
        self.sensor_rig
            .as_ref()
            .map_or(&[], crate::sensors_foley::MultimodalSensorRig::foley_events)
    }

    /// Auto-recorded Layer-P physical events (impacts, fractures, acoustic peaks) in exact Flicks.
    pub fn recorded_annotations(&self) -> Option<&gauge_model::world::AnnotationTable> {
        self.sensor_rig
            .as_ref()
            .map(crate::sensors_foley::MultimodalSensorRig::recorded_annotations)
    }

    /// World-space `Se3` poses of all declared `SensorKind::AcousticMic` microphones.
    pub fn resolved_mic_poses(&self) -> Vec<Se3> {
        crate::sensors_foley::resolved_mic_poses(self)
    }

    /// Serialize accumulated contact foley events as a JSON array ready to bind directly onto
    /// a `.gauge` timeline `gen=audio.foley@1` clip (`events="..."` or JSON sidecar).
    pub fn export_foley_events_json(&self) -> Result<String> {
        serde_json::to_string(self.foley_events())
            .map_err(|e| EngineError::msg(format!("serializing env foley events: {e}")))
    }

    /// Synthesize unified Layer-P 48 kHz interleaved stereo PCM (`AcousticBody` + `AnalogCircuit`
    /// + `AcousticCavity` + collider foley captured at the active `AcousticMic`) over `duration_sec`.
    pub fn render_world_audio_pcm(&self, duration_sec: f64) -> Option<Vec<f32>> {
        let rig = self.sensor_rig.as_ref()?;
        Some(rig.render_atomic_foley_pcm(self, 0, duration_sec.max(0.05)))
    }

    /// Synthesize accumulated physics-synchronized 48 kHz stereo 5-Atom foley audio for the current
    /// episode through the scene's shared [`TriangleBvh`] acoustic transfer operator as 16-bit PCM
    /// WAV bytes (returns `None` when `record_foley` is disabled and no sensors are attached).
    pub fn render_foley_wav(&self) -> Option<Vec<u8>> {
        let rig = self.sensor_rig.as_ref()?;
        let duration = self.time_sec.max(0.25) + 0.35;
        Some(rig.render_atomic_foley_wav(self, 0, duration))
    }

    /// Extract the 4 live observation extras `(ee_xyz, goal_dist, contacts, min_prop_y)` for
    /// zero-copy `VecShm` buffers so `open`, `reset`, and `step` emit identical schemas.
    pub fn shm_obs_extras(&self) -> ([f64; 3], f64, f64, f64) {
        let ee = self
            .articulation
            .link_poses()
            .last()
            .map_or([0.0; 3], |p| p.trans);
        let goal_dist = self.spec.goal_pos.map_or(0.0, |goal| len3(sub3(ee, goal)));
        let contacts = self.articulation.contacts().len() as f64;
        let min_prop_y_raw = self
            .props
            .iter()
            .map(|b| b.pose.trans[1])
            .fold(f64::INFINITY, f64::min);
        let min_prop_y = if min_prop_y_raw.is_finite() {
            min_prop_y_raw
        } else if self.spec.ground_y.is_finite() {
            self.spec.ground_y
        } else {
            0.0
        };
        (ee, goal_dist, contacts, min_prop_y)
    }

    /// Collect ONE canonical posed triangle soup (`positions`, `prev_positions`, `rest_positions`,
    /// `triangles`, `tri_normals`, `tri_colors`, `tri_entity_ids`, `tri_materials`) spanning the
    /// articulated robot, dynamic/static props, coupled cloth, Cosserat rods, and MPM particles.
    ///
    /// Shared identically across optical multi-view AOVs, BVH LiDAR, and 4D acoustic transfer.
    pub fn build_scene_soup(&self) -> Result<SceneMeshSoup> {
        let mut soup = SceneMeshSoup::default();
        let fps = if self.spec.fps.is_finite() && self.spec.fps > 0.0 {
            self.spec.fps
        } else {
            24.0
        };
        let dt_frame = 1.0 / fps;

        // 1. Primary and extra articulated robot meshes deformed by current & previous joint poses.
        from_world::append_articulation_mesh_soup(
            &mut soup,
            &self.articulation,
            &self.rest_robot_geo,
            &self.prev_link_poses,
            2,
        )?;
        for (ei, art_named) in self.extra_articulations.iter().enumerate() {
            if let Some(rest_geo) = self.extra_rest_robot_geos.get(ei) {
                let prev = self
                    .extra_prev_link_poses
                    .get(ei)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                from_world::append_articulation_mesh_soup(
                    &mut soup,
                    &art_named.domain,
                    rest_geo,
                    prev,
                    200 + (ei as u32) * 64,
                )?;
            }
        }

        // 2. Props (dynamic objects and static walls/partitions) posed in world space.
        for (pi, (body, mesh)) in self.props.iter().zip(self.prop_meshes.iter()).enumerate() {
            let prev_pose = self.prev_prop_poses.get(pi).copied().unwrap_or(body.pose);
            let base_pt = soup.positions.len() as u32;
            for &p_local in &mesh.positions {
                soup.positions.push(body.pose.apply_point(p_local));
                soup.prev_positions.push(prev_pose.apply_point(p_local));
                soup.rest_positions.push(p_local);
            }
            let rgb = self
                .prop_colors
                .get(pi)
                .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
                .unwrap_or([0.75, 0.35, 0.22]);
            let eid = self.prop_ids.get(pi).copied().unwrap_or(1000 + pi as u32);
            let prop_spec = self.spec.props.get(pi);
            let mat = prop_spec
                .map(|p| gauge_geom::acoustics::AcousticMaterial::from_name(&p.acoustic_material))
                .unwrap_or(gauge_geom::acoustics::AcousticMaterial::CONCRETE);
            let surf_mat = prop_spec
                .map(|p| crate::transport::SurfaceMaterial {
                    albedo: rgb,
                    roughness: p.roughness,
                    metallic: p.metallic,
                    transmission: p.transmission,
                    ior: p.ior,
                    sss_mfp: p.sss_mfp,
                })
                .unwrap_or_else(|| crate::transport::SurfaceMaterial::from_albedo(rgb));
            for tri in mesh.triangulate_point_indices() {
                let p0 = soup.positions[base_pt as usize + tri[0] as usize];
                let p1 = soup.positions[base_pt as usize + tri[1] as usize];
                let p2 = soup.positions[base_pt as usize + tri[2] as usize];
                let n = normalize_or(cross3(sub3(p1, p0), sub3(p2, p0)), [0.0, 1.0, 0.0]);
                soup.triangles
                    .push([base_pt + tri[0], base_pt + tri[1], base_pt + tri[2]]);
                soup.tri_normals.push(n);
                soup.tri_colors.push(rgb);
                soup.tri_entity_ids.push(eid);
                soup.tri_materials.push(mat);
                soup.tri_surface_materials.push(surf_mat);
            }
        }

        // 3. Coupled continuum, volumetric FEM, fracture shard, slender & DEC chip substrates.
        if let Some(ref mp) = self.multiphysics {
            from_world::append_multiphysics_soup(
                &mut soup,
                mp,
                &self.fracture_shard_meshes,
                dt_frame,
            );
            for (ci, chip_named) in mp.chip_fields.iter().enumerate() {
                let mesh = chip_named.domain.surface_mesh_with_thermal_colors();
                if mesh.triangles.is_empty() {
                    continue;
                }
                let eid = 8500 + ci as u32;
                let base = soup.positions.len() as u32;
                for (p, r) in mesh.positions.into_iter().zip(mesh.rest_positions) {
                    soup.positions.push(p);
                    soup.prev_positions.push(p);
                    soup.rest_positions.push(r);
                }
                for (t, color) in mesh.triangles.into_iter().zip(mesh.tri_colors) {
                    let tri = [base + t[0], base + t[1], base + t[2]];
                    let p0 = soup.positions[tri[0] as usize];
                    let p1 = soup.positions[tri[1] as usize];
                    let p2 = soup.positions[tri[2] as usize];
                    let n = normalize_or(cross3(sub3(p1, p0), sub3(p2, p0)), [0.0, 0.0, 1.0]);
                    soup.push_tri_pbr(
                        tri,
                        n,
                        eid,
                        gauge_geom::acoustics::AcousticMaterial::GLASS,
                        (color, [0.28, 0.72, 0.0, 1.5], [0.0; 3]),
                    );
                }
            }
        }

        Ok(soup)
    }

    /// Unified posed scene [`UnifiedLBVH`] with per-triangle normals, acoustic materials, and
    /// entity IDs shared between optical AOV rendering, LiDAR, and 4D acoustics.
    pub fn build_acoustic_bvh_mesh(&self) -> AcousticBvhMesh {
        let soup = self.build_scene_soup().unwrap_or_default();
        let bvh = UnifiedLBVH::build_lbvh(&soup.positions, &soup.triangles);
        let diffracting_edges = gauge_geom::acoustics::extract_diffracting_edges(
            &soup.positions,
            &soup.triangles,
            &soup.tri_normals,
        );
        AcousticBvhMesh {
            bvh,
            normals: soup.tri_normals,
            materials: soup.tri_materials,
            entity_ids: soup.tri_entity_ids,
            diffracting_edges,
        }
    }

    /// Return the step-cached [`AcousticBvhMesh`] (building ONE `UnifiedLBVH` per step and
    /// sharing it across LiDAR, CPU AOV raycasting, spatial foley, and 4D acoustics).
    pub fn cached_acoustic_bvh_mesh(&self) -> std::sync::Arc<AcousticBvhMesh> {
        self.bvh_cache
            .get_or_build(self.step_index, || self.build_acoustic_bvh_mesh())
    }

    /// Total number of [`UnifiedLBVH`] builds performed by [`Self::cached_acoustic_bvh_mesh`].
    pub fn bvh_cache_builds(&self) -> u64 {
        self.bvh_cache.build_count()
    }

    /// Solve 4D BVH [`gauge_geom::acoustics::AcousticTransfer`] packets (occlusion, low-pass cutoff,
    /// Doppler, deterministic ARC early reflections, Eyring RT60) for every source heard by `camera_idx`.
    pub fn solve_acoustic_transfers(
        &self,
        camera_idx: usize,
    ) -> Vec<gauge_geom::acoustics::AcousticTransfer> {
        crate::sensors_foley::solve_acoustic_frame_transfers(self, camera_idx).2
    }

    /// Build a 4D [`gauge_sim::acoustics::AcousticFrameRequest`] coupling the active `AcousticMic`
    /// (or camera `camera_idx`) `Se3` listener pose and the scene's shared [`TriangleBvh`] transfers.
    pub fn spatial_audio_request(
        &self,
        camera_idx: usize,
        sample_rate: u32,
        num_samples: usize,
    ) -> gauge_sim::acoustics::AcousticFrameRequest {
        let (listener, sources, transfers) =
            crate::sensors_foley::solve_acoustic_frame_transfers(self, camera_idx);
        gauge_sim::acoustics::AcousticFrameRequest {
            time_secs: self.time_sec,
            sample_rate: sample_rate.max(8_000),
            num_samples,
            listener_pose: listener.pose,
            listener_velocity: listener.velocity,
            sources,
            transfers,
            dry_signals: Vec::new(),
        }
    }

    /// Render a 4D mic/camera-coupled stereo acoustic frame using `oracle` (defaulting to the
    /// deterministic zero-model [`gauge_sim::acoustics::SpatialFoleyAudioOracle`]) with full scene
    /// [`TriangleBvh`] occlusion, early reflections, Eyring reverb, 3D cavities, and 5-Atom boxes.
    pub fn render_spatial_audio(
        &self,
        camera_idx: usize,
        sample_rate: u32,
        num_samples: usize,
        oracle: Option<&dyn gauge_sim::acoustics::AudioOracle>,
    ) -> Result<gauge_sim::acoustics::AcousticFrame> {
        let req = self.spatial_audio_request(camera_idx, sample_rate, num_samples);
        let ctx = gauge_sim::acoustics::AudioContext::default();
        let fallback_oracle;
        let active: &dyn gauge_sim::acoustics::AudioOracle = match oracle {
            Some(o) => o,
            None => {
                fallback_oracle = gauge_sim::acoustics::SpatialFoleyAudioOracle::new();
                &fallback_oracle
            }
        };
        let mut frame = active
            .render_spatial_audio(&req, &ctx)
            .map_err(|e| EngineError::msg(format!("spatial audio renderer failed: {e}")))?;
        if let Some(mp) = self.multiphysics.as_ref() {
            let mic_pos = req.listener_pose.trans;
            for cav_named in &mp.acoustic_cavities {
                let stereo = cav_named.domain.sample_latest_at_mic(mic_pos, num_samples);
                for (dst, src) in frame.interleaved_f32.iter_mut().zip(&stereo) {
                    *dst += *src;
                }
            }
            crate::sensors_foley::append_atomic_box_audio(
                mp,
                req.listener_pose,
                num_samples,
                &mut frame.interleaved_f32,
            );
        }
        Ok(frame)
    }

    /// Drain and render `num_samples` stereo frames (`2 * num_samples` interleaved `f32`) from all
    /// active 3D DEC [`gauge_sim::CoupledAcousticCavity`] domains at microphone `mic_pos`.
    pub fn render_acoustic_cavity_audio(
        &mut self,
        mic_pos: [f64; 3],
        num_samples: usize,
    ) -> Vec<f32> {
        let mut mix = vec![0.0f32; num_samples * 2];
        if let Some(mp) = self.multiphysics.as_mut() {
            for cav_named in &mut mp.acoustic_cavities {
                let stereo = cav_named.domain.render_at_mic(mic_pos, num_samples);
                for (dst, src) in mix.iter_mut().zip(&stereo) {
                    *dst += *src;
                }
            }
        }
        mix
    }

    /// Resolve world-space camera poses (applying `ControlAnnotation` `se3_pose` overrides,
    /// mount link transform, and domain randomization jitter).
    pub fn resolved_camera_poses(&self) -> Vec<Se3> {
        self.spec
            .cameras
            .iter()
            .enumerate()
            .map(|(i, cam)| {
                if let Some(ov) = self.camera_pose_overrides.get(i).copied().flatten() {
                    return ov;
                }
                let jitter = self.camera_offsets.get(i).copied().unwrap_or([0.0; 3]);
                if let Some(link_idx) = cam.mount_link
                    && let Some(link_pose) = self
                        .articulation_at(cam.mount_articulation)
                        .and_then(|art| art.link_poses().get(link_idx))
                {
                    let mounted = link_pose.compose(&cam.mount_offset);
                    Se3::new(mounted.rot, add3(mounted.trans, jitter))
                } else {
                    let eye = add3(cam.eye, jitter);
                    look_at_yup(eye, cam.target)
                }
            })
            .collect()
    }

    /// Render pixel-aligned multi-AOV frames (`RGB`, `Depth`, `Normals`, `Motion/Optical Flow`,
    /// `World XYZ`, `Canonical XYZ`, `Instance ID`) for all configured cameras from ONE shared
    /// [`SceneMeshSoup`] + [`UnifiedLBVH`] covering robot links, props, cloth, Cosserat rods, MPM,
    /// and volumetric fluid.
    pub fn render_multiview_aovs(&self) -> Result<Vec<CameraAovFrame>> {
        if self.spec.cameras.is_empty() {
            return Ok(Vec::new());
        }

        let soup = self.build_scene_soup()?;
        let SceneMeshSoup {
            positions,
            prev_positions,
            rest_positions,
            triangles,
            tri_normals,
            tri_colors,
            tri_surface_materials,
            tri_entity_ids,
            ..
        } = soup;

        let mut cached_bvh: Option<std::sync::Arc<AcousticBvhMesh>> = None;
        let cam_poses = self.resolved_camera_poses();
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
        let tcfg = self.spec.transport;
        let needs_ray_transport = tcfg.enable_shadows
            || tcfg.enable_split_rc_gi
            || tcfg.enable_indirect_specular
            || tcfg.enable_sss;

        // Collect Posterior v2 StreamC entity velocities once for all cameras in this frame.
        let mut visible_entities: Vec<VisibleEntity> =
            Vec::with_capacity(self.articulation.link_twists().len() + self.props.len() + 1);
        visible_entities.push(VisibleEntity {
            inst_id: 1,
            velocity: PosteriorTwist::default(),
            dirty: false,
            ref_hash: None,
        });
        for (li, twist) in self.articulation.link_twists().iter().enumerate() {
            visible_entities.push(VisibleEntity {
                inst_id: 2 + li as u32,
                velocity: PosteriorTwist {
                    angular: twist.omega,
                    linear: twist.v,
                },
                dirty: false,
                ref_hash: None,
            });
        }
        for (ei, extra) in self.extra_articulations.iter().enumerate() {
            for (li, twist) in extra.domain.link_twists().iter().enumerate() {
                visible_entities.push(VisibleEntity {
                    inst_id: 200 + (ei as u32) * 64 + li as u32,
                    velocity: PosteriorTwist {
                        angular: twist.omega,
                        linear: twist.v,
                    },
                    dirty: false,
                    ref_hash: None,
                });
            }
        }
        for (pi, body) in self.props.iter().enumerate() {
            let eid = self.prop_ids.get(pi).copied().unwrap_or(1000 + pi as u32);
            visible_entities.push(VisibleEntity {
                inst_id: eid,
                velocity: PosteriorTwist {
                    angular: body.twist.omega,
                    linear: body.twist.v,
                },
                dirty: false,
                ref_hash: None,
            });
        }

        let fluid_volumes: Vec<(
            usize,
            gauge_geom::vdb::SparseVolume,
            gauge_geom::vdb::SparseVolume,
        )> = self
            .multiphysics
            .as_ref()
            .map(|mp| {
                mp.fluids
                    .iter()
                    .enumerate()
                    .filter_map(|(fi, f)| {
                        let (rho, temp) = f.domain.grid.extract_sparse_volumes(1e-3);
                        (rho.active_block_count() > 0 || temp.active_block_count() > 0)
                            .then_some((fi, rho, temp))
                    })
                    .collect()
            })
            .unwrap_or_default();

        let mut frames = Vec::with_capacity(self.spec.cameras.len());
        for (ci, cam) in self.spec.cameras.iter().enumerate() {
            let w = cam.width.max(1);
            let h = cam.height.max(1);
            let n_px = (w as usize) * (h as usize);
            let pose = cam_poses[ci];
            let prev_pose = self.prev_cam_poses.get(ci).copied().unwrap_or(pose);
            let prev_inv = prev_pose.inverse();
            let fov_y_deg = self.annotation_overrides.camera_fov(ci, cam.fov_y_deg);
            let fov_rad = fov_y_deg.clamp(5.0, 160.0).to_radians();
            let fy = 0.5 * (h as f64) / (0.5 * fov_rad).tan();
            let fx = fy;
            let cx = 0.5 * (w as f64);
            let cy = 0.5 * (h as f64);

            let mesh_req = crate::backend::MeshAovSceneRequest {
                positions: &positions,
                prev_positions: &prev_positions,
                triangles: &triangles,
                tri_normals: &tri_normals,
                tri_colors: &tri_colors,
                tri_surface_materials: Some(&tri_surface_materials),
                tri_entity_ids: &tri_entity_ids,
                ground_y: self.spec.ground_y,
                light_dir,
                light_color: light_col,
                ambient: amb,
                camera: crate::backend::MeshAovCamera {
                    width: w,
                    height: h,
                    fov_y_deg,
                    pose,
                    prev_pose,
                },
            };

            let (
                mut rgb,
                mut direct_rgb,
                mut depth,
                mut normals_cam,
                mut motion_bwd,
                mut world_xyz,
                mut canonical_xyz,
                mut entity_id,
                albedo,
                pbr,
                mut indirect_diffuse,
                mut indirect_specular,
                mut sss_radiance,
            ) = if !needs_ray_transport
                && let Some(gpu_out) = crate::backend::aov_render_backend()
                    .and_then(|backend| backend.render_scene_mesh_aovs(&mesh_req))
            {
                let mut canonical = vec![f32::NAN; n_px * 3];
                let mut normals = gpu_out.normals_cam;
                let mut flow = gpu_out.motion_bwd;
                for idx in 0..n_px {
                    let id = gpu_out.entity_id[idx];
                    if id == 0 {
                        normals[3 * idx] = f32::NAN;
                        normals[3 * idx + 1] = f32::NAN;
                        normals[3 * idx + 2] = f32::NAN;
                        flow[2 * idx] = f32::NAN;
                        flow[2 * idx + 1] = f32::NAN;
                        continue;
                    }
                    let pw = [
                        gpu_out.world_xyz[3 * idx] as f64,
                        gpu_out.world_xyz[3 * idx + 1] as f64,
                        gpu_out.world_xyz[3 * idx + 2] as f64,
                    ];
                    let pc = self.world_to_canonical_for_entity(id, pw);
                    canonical[3 * idx] = pc[0] as f32;
                    canonical[3 * idx + 1] = pc[1] as f32;
                    canonical[3 * idx + 2] = pc[2] as f32;
                }
                (
                    gpu_out.rgb,
                    None,
                    gpu_out.depth,
                    normals,
                    flow,
                    gpu_out.world_xyz,
                    canonical,
                    gpu_out.entity_id,
                    gpu_out.albedo,
                    gpu_out.pbr,
                    None,
                    None,
                    None,
                )
            } else {
                let bvh_ref = &cached_bvh
                    .get_or_insert_with(|| self.cached_acoustic_bvh_mesh())
                    .bvh;
                let out = crate::transport::render_scene_transport_aovs(
                    &crate::transport::SceneTransportInput {
                        width: w,
                        height: h,
                        fov_y_deg,
                        pose,
                        prev_pose,
                        bvh: bvh_ref,
                        positions: &positions,
                        prev_positions: &prev_positions,
                        rest_positions: &rest_positions,
                        triangles: &triangles,
                        tri_normals: &tri_normals,
                        tri_materials: &tri_surface_materials,
                        tri_entity_ids: &tri_entity_ids,
                        ground_y: self.spec.ground_y,
                        light_env,
                        config: tcfg,
                    },
                );
                let (ind_d, ind_s, sss_r) = if tcfg.emit_decomposed_aovs {
                    (
                        Some(out.indirect_diffuse),
                        Some(out.indirect_specular),
                        Some(out.sss_radiance),
                    )
                } else {
                    (None, None, None)
                };
                (
                    out.rgb,
                    Some(out.direct_rgb),
                    out.depth,
                    out.normals_cam,
                    out.motion_bwd,
                    out.world_xyz,
                    out.canonical_xyz,
                    out.entity_id,
                    Some(out.albedo),
                    Some(out.pbr),
                    ind_d,
                    ind_s,
                    sss_r,
                )
            };

            let mut volume_radiance: Option<Vec<f32>> = None;
            let env_accel = self.effective_physics_accelerator();

            // Z-composite ALL active sparse volumetric fluid/smoke/fire domains over the camera AOV.
            for (fi, rho, temp) in &fluid_volumes {
                let vol_exr = crate::volume::render_camera_fluid_volume(
                    &crate::volume::EnvFluidVolumeInput {
                        rho,
                        temp,
                        fluid: self
                            .multiphysics
                            .as_ref()
                            .and_then(|mp| mp.fluids.get(*fi))
                            .map(|f| &f.domain.grid),
                        width: w,
                        height: h,
                        pose,
                        fov_y_deg,
                        light_dir,
                        light_col,
                        ambient: amb,
                        multi_scatter: tcfg.enable_multi_scatter_volume,
                        accel: Some(&env_accel),
                    },
                );
                if let (Some(vr), Some(vg), Some(vb), Some(va), Some(vz)) = (
                    vol_exr.channels.get("R"),
                    vol_exr.channels.get("G"),
                    vol_exr.channels.get("B"),
                    vol_exr.channels.get("A"),
                    vol_exr.channels.get("depth.Z"),
                ) {
                    if tcfg.emit_decomposed_aovs && volume_radiance.is_none() {
                        volume_radiance = Some(vec![0.0f32; n_px * 3]);
                    }
                    for idx in 0..n_px {
                        let alpha = va[idx].clamp(0.0, 1.0);
                        let has_rad = vr[idx] > 1e-4 || vg[idx] > 1e-4 || vb[idx] > 1e-4;
                        let vz_i = vz[idx];
                        let visible = vz_i > 0.0 && vz_i < depth[idx];
                        if (alpha > 1e-3 || has_rad) && (visible || !depth[idx].is_finite()) {
                            let inv_a = 1.0 - alpha;
                            rgb[3 * idx] = vr[idx] + rgb[3 * idx] * inv_a;
                            rgb[3 * idx + 1] = vg[idx] + rgb[3 * idx + 1] * inv_a;
                            rgb[3 * idx + 2] = vb[idx] + rgb[3 * idx + 2] * inv_a;
                            if let Some(ref mut vb_out) = volume_radiance {
                                vb_out[3 * idx] = vr[idx] + vb_out[3 * idx] * inv_a;
                                vb_out[3 * idx + 1] = vg[idx] + vb_out[3 * idx + 1] * inv_a;
                                vb_out[3 * idx + 2] = vb[idx] + vb_out[3 * idx + 2] * inv_a;
                                for buf in [
                                    direct_rgb.as_deref_mut(),
                                    indirect_diffuse.as_deref_mut(),
                                    indirect_specular.as_deref_mut(),
                                    sss_radiance.as_deref_mut(),
                                ]
                                .into_iter()
                                .flatten()
                                {
                                    buf[3 * idx] *= inv_a;
                                    buf[3 * idx + 1] *= inv_a;
                                    buf[3 * idx + 2] *= inv_a;
                                }
                            }
                            if alpha > 0.5 && visible {
                                depth[idx] = vz_i;
                                entity_id[idx] = 9000 + *fi as u32;
                                let py = (idx / (w as usize)) as f64;
                                let px = (idx % (w as usize)) as f64;
                                let u = (px + 0.5 - cx) / fx;
                                let v = (py + 0.5 - cy) / fy;
                                let z = f64::from(vz_i);
                                let p_world = pose.apply_point([u * z, v * z, z]);
                                world_xyz[3 * idx] = p_world[0] as f32;
                                world_xyz[3 * idx + 1] = p_world[1] as f32;
                                world_xyz[3 * idx + 2] = p_world[2] as f32;
                                canonical_xyz[3 * idx] = p_world[0] as f32;
                                canonical_xyz[3 * idx + 1] = p_world[1] as f32;
                                canonical_xyz[3 * idx + 2] = p_world[2] as f32;
                                normals_cam[3 * idx] = 0.0;
                                normals_cam[3 * idx + 1] = 0.0;
                                normals_cam[3 * idx + 2] = -1.0;
                                let p_prev_cam = prev_inv.apply_point(p_world);
                                if p_prev_cam[2] > 1e-4 {
                                    let prev_x = cx + fx * (p_prev_cam[0] / p_prev_cam[2]);
                                    let prev_y = cy + fy * (p_prev_cam[1] / p_prev_cam[2]);
                                    motion_bwd[2 * idx] = (prev_x - (px + 0.5)) as f32;
                                    motion_bwd[2 * idx + 1] = (prev_y - (py + 0.5)) as f32;
                                } else {
                                    motion_bwd[2 * idx] = 0.0;
                                    motion_bwd[2 * idx + 1] = 0.0;
                                }
                            }
                        }
                    }
                }
            }

            let (_, raw_sources) =
                crate::sensors_foley::resolved_acoustic_sources_and_listener(self, ci);
            let audio_sources: Vec<AudioSource> = raw_sources
                .into_iter()
                .map(|(src, inst_id)| AudioSource {
                    inst_id,
                    position_m: src.position,
                })
                .collect();

            let mut frame = CameraAovFrame {
                camera_name: cam.name.clone(),
                width: w,
                height: h,
                camera_pose: pose,
                fov_y_deg,
                time_s: self.time_sec,
                light_dir,
                light_radiance: light_col,
                rgb,
                depth,
                normals_cam,
                motion_bwd,
                world_xyz,
                canonical_xyz,
                entity_id,
                visible_entities: visible_entities.clone(),
                audio_sources,
                direct_rgb,
                indirect_diffuse,
                indirect_specular,
                volume_radiance,
                sss_radiance,
                albedo,
                pbr,
            };
            self.annotation_overrides
                .apply_camera_exposure(ci, &mut frame);
            if let Some(mode) = self.active_glint_mode()
                && let Some(backend) = crate::backend::aov_render_backend()
            {
                backend
                    .refine_camera_aov(self.glint_session.id(), mode, &mut frame)
                    .map_err(|e| {
                        EngineError::msg(format!("GLINT camera AOV refine ({mode}): {e}"))
                    })?;
            }
            frames.push(frame);
        }
        Ok(frames)
    }

    pub(crate) fn build_observation(&self, rendered: Option<&[CameraAovFrame]>) -> EnvObservation {
        let link_poses: Vec<Pose6D> = self
            .articulation
            .link_poses()
            .iter()
            .zip(self.articulation.link_twists().iter())
            .map(|(p, t)| Pose6D {
                pos: p.trans,
                quat_wxyz: [p.rot.w, p.rot.x, p.rot.y, p.rot.z],
                vel: t.v,
                omega: t.omega,
            })
            .collect();
        let objects: Vec<ObjectState6D> = self
            .props
            .iter()
            .enumerate()
            .map(|(i, b)| ObjectState6D {
                name: self.spec.props[i].name.clone(),
                entity_id: self.prop_ids[i],
                pose: Pose6D {
                    pos: b.pose.trans,
                    quat_wxyz: [b.pose.rot.w, b.pose.rot.x, b.pose.rot.y, b.pose.rot.z],
                    vel: b.twist.v,
                    omega: b.twist.omega,
                },
            })
            .collect();
        let cameras = match rendered {
            Some(frames) => frames.iter().map(CameraAovFrame::summary).collect(),
            None => Vec::new(),
        };
        let multiphysics = self.multiphysics.as_ref().map(|world| {
            from_world::summarize_multiphysics(
                world,
                self.last_momentum_residual,
                self.current_flicks,
                &self.wave2_telemetry,
            )
        });
        EnvObservation {
            step: self.step_index,
            time_sec: self.time_sec,
            current_flicks: self.current_flicks,
            q: self.articulation.q.clone(),
            qd: self.articulation.qd.clone(),
            link_poses,
            objects,
            contacts_count: self.articulation.contacts().len(),
            cameras,
            sensors: self.last_sensors.clone(),
            multiphysics,
        }
    }
}

/// Canonical posed triangle soup produced once by [`SimEnv::build_scene_soup`] and shared
/// across optical multi-view AOVs, BVH LiDAR, 4D acoustics, and `gauge-compose` rendering.
#[derive(Clone, Debug, Default)]
pub struct SceneMeshSoup {
    pub positions: Vec<[f64; 3]>,
    pub prev_positions: Vec<[f64; 3]>,
    pub rest_positions: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub tri_normals: Vec<[f64; 3]>,
    pub tri_colors: Vec<[f32; 3]>,
    pub tri_surface_materials: Vec<crate::transport::SurfaceMaterial>,
    pub tri_entity_ids: Vec<u32>,
    pub tri_materials: Vec<gauge_geom::acoustics::AcousticMaterial>,
}

impl SceneMeshSoup {
    pub(crate) fn push_tri_pbr(
        &mut self,
        tri: [u32; 3],
        normal: [f64; 3],
        entity_id: u32,
        acoustic: gauge_geom::acoustics::AcousticMaterial,
        (albedo, pbr, sss_mfp): ([f32; 3], [f32; 4], [f32; 3]),
    ) {
        self.triangles.push(tri);
        self.tri_normals.push(normal);
        self.tri_colors.push(albedo);
        self.tri_entity_ids.push(entity_id);
        self.tri_materials.push(acoustic);
        self.tri_surface_materials
            .push(crate::transport::SurfaceMaterial {
                albedo,
                roughness: pbr[0],
                metallic: pbr[1],
                transmission: pbr[2],
                ior: pbr[3],
                sss_mfp,
            });
    }
}

/// Shared posed [`UnifiedLBVH`] geometry + acoustic material metadata built once per scene frame
/// for optical rendering, LiDAR, and 4D acoustics.
#[derive(Clone, Debug)]
pub struct AcousticBvhMesh {
    pub bvh: TriangleBvh,
    pub normals: Vec<[f64; 3]>,
    pub materials: Vec<gauge_geom::acoustics::AcousticMaterial>,
    pub entity_ids: Vec<u32>,
    pub diffracting_edges: Vec<gauge_geom::acoustics::DiffractingEdge>,
}

/// Rayon-parallel batched `WorldStateArena` running $B$ independent [`SimEnv`] instances
/// concurrently for vectorized reinforcement learning and domain-randomized data generation.
#[derive(Clone, Debug)]
pub struct VecSimEnv {
    envs: Vec<SimEnv>,
}

impl VecSimEnv {
    /// Construct `batch_size` independent environments from `spec` (`batch_size >= 1`).
    pub fn new(spec: EnvSpec, batch_size: usize) -> Result<Self> {
        let count = batch_size.max(1);
        let template = SimEnv::new(spec)?;
        let mut envs = Vec::with_capacity(count);
        for i in 0..count {
            let mut e = template.clone();
            e.reset(i as u64, None)?;
            envs.push(e);
        }
        Ok(Self { envs })
    }

    pub fn len(&self) -> usize {
        self.envs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.envs.is_empty()
    }

    pub fn envs(&self) -> &[SimEnv] {
        &self.envs
    }

    pub fn envs_mut(&mut self) -> &mut [SimEnv] {
        &mut self.envs
    }

    /// Deterministically reset every environment in parallel using per-env `seeds`.
    pub fn reset_all(
        &mut self,
        seeds: &[u64],
        rand: Option<&DomainRandomizationSpec>,
    ) -> Result<Vec<EnvObservation>> {
        self.envs
            .par_iter_mut()
            .enumerate()
            .map(|(i, env)| {
                let seed = seeds.get(i).copied().unwrap_or(i as u64);
                env.reset(seed, rand)
            })
            .collect()
    }

    /// Advance all $B$ environments in parallel by one frame tick under per-env `actions`.
    ///
    /// When `B > 1`, a [`crate::backend::SimGpuBackend`] is registered, and every environment runs
    /// an active MPM continuum without custom per-particle CPU wrangles, all $B$ MPM solvers are
    /// dispatched in ONE two-way solid-coupled GPU batch via
    /// [`crate::backend::SimGpuBackend::step_mpm_batch_coupled`] while articulations, props, and
    /// sensors step in parallel.
    pub fn step_all(&mut self, actions: &[EnvAction]) -> Result<Vec<EnvStepResult>> {
        if self.envs.len() > 1
            && let Some(backend) = crate::backend::sim_gpu_backend()
            && let Some(res) = crate::sensors_foley::step_vec_env_mpm_coupled_batch(
                &mut self.envs,
                actions,
                |batch, dt, solids| {
                    backend
                        .step_mpm_batch_coupled(batch, dt, solids)
                        .map(|(r, _)| r)
                },
                |batch, dt| backend.step_mpm_batch_solvers(batch, dt).is_some(),
            )
        {
            return res;
        }
        let default_action = EnvAction::default();
        self.envs
            .par_iter_mut()
            .enumerate()
            .map(|(i, env)| {
                let act = actions.get(i).unwrap_or(&default_action);
                env.step(act)
            })
            .collect()
    }

    /// Synchronize all $B$ environments into unified 6-buffer [`gauge_sim::WorldArena`]s in
    /// parallel so downstream GPU/diffusion/logging consumers read one homogeneous state layout.
    pub fn step_arenas_batched(&self) -> Vec<gauge_sim::WorldArena> {
        self.envs
            .par_iter()
            .map(crate::sensors_foley::sync_env_arena_snapshot)
            .collect()
    }

    /// Render 4D BVH-occluded spatial audio frames across all $B$ environments in parallel.
    pub fn render_spatial_audio_all(
        &self,
        camera_idx: usize,
        sample_rate: u32,
        num_samples: usize,
    ) -> Result<Vec<gauge_sim::acoustics::AcousticFrame>> {
        self.envs
            .par_iter()
            .map(|env| env.render_spatial_audio(camera_idx, sample_rate, num_samples, None))
            .collect()
    }
}

/// Interactive single-request closed-loop rollout spec (`gauge scene`, `op: "env_rollout"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EnvRolloutRequest {
    pub env: EnvSpec,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub randomization: Option<DomainRandomizationSpec>,
    /// Sequence of policy actions to apply step-by-step.
    pub actions: Vec<EnvAction>,
    #[serde(default)]
    pub render_aovs: bool,
}

/// Output of [`run_env_rollout`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EnvRolloutReport {
    pub initial_obs: EnvObservation,
    pub steps: Vec<EnvStepResult>,
    pub sampled_randomization: SampledRandomization,
}

/// Execute a closed-loop action sequence on a [`SimEnv`] and return full step-by-step telemetry.
pub fn run_env_rollout(req: &EnvRolloutRequest) -> Result<EnvRolloutReport> {
    let mut env = SimEnv::new(req.env.clone())?;
    let mut initial_obs = env.reset(req.seed, req.randomization.as_ref())?;
    if req.render_aovs && !env.spec.cameras.is_empty() {
        let frames = env.render_multiview_aovs()?;
        initial_obs.cameras = frames.iter().map(CameraAovFrame::summary).collect();
    }
    let mut steps = Vec::with_capacity(req.actions.len());
    for act in &req.actions {
        let mut res = env.step(act)?;
        if req.render_aovs && !env.spec.cameras.is_empty() {
            let frames = env.render_multiview_aovs()?;
            res.obs.cameras = frames.iter().map(CameraAovFrame::summary).collect();
        }
        let done = res.done;
        steps.push(res);
        if done {
            break;
        }
    }
    Ok(EnvRolloutReport {
        initial_obs,
        steps,
        sampled_randomization: env.sampled.clone(),
    })
}

/// Stateful newline-delimited JSON RPC command for interactive closed-loop sessions
/// (`gpy.env.GaugeEnv` persistent process or in-process Rust loop).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum EnvSessionCommand {
    Reset {
        seed: u64,
        #[serde(default)]
        randomization: Option<DomainRandomizationSpec>,
        #[serde(default)]
        render_aovs: bool,
    },
    Step {
        action: EnvAction,
        #[serde(default)]
        render_aovs: bool,
    },
}

/// Stateful closed-loop session handler for `reset` / `step` RPC calls.
pub struct EnvSession {
    pub env: SimEnv,
}

impl EnvSession {
    pub fn new(spec: EnvSpec) -> Result<Self> {
        Ok(Self {
            env: SimEnv::new(spec)?,
        })
    }

    pub fn handle(&mut self, cmd: &EnvSessionCommand) -> Result<Value> {
        match cmd {
            EnvSessionCommand::Reset {
                seed,
                randomization,
                render_aovs,
            } => {
                let mut obs = self.env.reset(*seed, randomization.as_ref())?;
                if *render_aovs && !self.env.spec.cameras.is_empty() {
                    let frames = self.env.render_multiview_aovs()?;
                    obs.cameras = frames.iter().map(CameraAovFrame::summary).collect();
                }
                serde_json::to_value(obs)
                    .map_err(|e| EngineError::msg(format!("serializing reset obs: {e}")))
            }
            EnvSessionCommand::Step {
                action,
                render_aovs,
            } => {
                let mut res = self.env.step(action)?;
                if *render_aovs && !self.env.spec.cameras.is_empty() {
                    let frames = self.env.render_multiview_aovs()?;
                    res.obs.cameras = frames.iter().map(CameraAovFrame::summary).collect();
                }
                serde_json::to_value(res)
                    .map_err(|e| EngineError::msg(format!("serializing step result: {e}")))
            }
        }
    }
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize_or(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let l = len3(v);
    if l > 1e-12 && l.is_finite() {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        fallback
    }
}

/// Right-handed camera pose (`+X` right, `+Y` down in image space, `+Z` forward) for Y-up worlds
/// (`world_up = [0, 1, 0]`, so row `py = 0` looks upward toward sky and `py = h - 1` toward ground).
fn look_at_yup(eye: [f64; 3], target: [f64; 3]) -> Se3 {
    let forward = normalize_or(sub3(target, eye), [0.0, 0.0, -1.0]);
    let world_up = [0.0, 1.0, 0.0];
    let right = normalize_or(cross3(forward, world_up), [1.0, 0.0, 0.0]);
    let down = normalize_or(cross3(forward, right), [0.0, -1.0, 0.0]);
    Se3::new(Quat::from_basis(right, down, forward), eye)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim_graph::{MpmIntegratorSpec, MpmMaterialSpec};
    use gauge_generate_api::gpb2::{self, Gpb2Manifest, Kind};
    use gauge_generate_api::posterior::Continuity;
    use std::path::PathBuf;

    const TEST_ARM_URDF: &str = r#"<?xml version="1.0"?>
<robot name="policy_arm">
  <link name="base">
    <inertial><mass value="5.0"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
    <visual><geometry><box size="0.3 0.2 0.3"/></geometry></visual>
  </link>
  <link name="link1">
    <inertial><origin xyz="0.4 0 0"/><mass value="1.5"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.08" iyz="0" izz="0.08"/></inertial>
    <visual><origin xyz="0.4 0 0"/><geometry><box size="0.8 0.1 0.1"/></geometry></visual>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="link1"/>
    <origin xyz="0 0.25 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="150" velocity="8"/>
  </joint>
</robot>"#;

    fn sample_env_spec() -> EnvSpec {
        EnvSpec {
            name: "policy_arm".into(),
            articulations: vec![NamedDomain::new(
                "policy_arm",
                EnvArticulationSpec {
                    urdf_xml: Some(TEST_ARM_URDF.into()),
                    initial_q: vec![0.0],
                    ..Default::default()
                },
            )],
            props: vec![EnvPropSpec {
                name: "cube".into(),
                entity_id: 1001,
                shape: PropShapeSpec::Box {
                    half_extents: [0.1, 0.1, 0.1],
                },
                mass: 0.5,
                initial_pos: [0.5, 0.3, 0.0],
                initial_rot: Quat::IDENTITY,
                initial_linear_vel: [0.0; 3],
                initial_angular_vel: [0.0; 3],
                color: [0.85, 0.2, 0.2],
                friction: 0.5,
                restitution: 0.2,
                acoustic_material: "concrete".into(),
                roughness: 0.45,
                metallic: 0.0,
                transmission: 0.0,
                ior: 1.5,
                sss_mfp: [0.0; 3],
            }],
            static_planes: Vec::new(),
            ground_y: 0.0,
            gravity: [0.0, -9.81, 0.0],
            fps: 24.0,
            substeps: 6,
            max_steps: 20,
            action_mode: ActionMode::PdTarget {
                kp: 150.0,
                kd: 20.0,
                max_effort: 150.0,
            },
            cameras: vec![EnvCameraSpec {
                name: "front".into(),
                width: 48,
                height: 36,
                fov_y_deg: 50.0,
                eye: [0.4, 0.65, 1.5],
                target: [0.3, 0.3, 0.0],
                mount_articulation: 0,
                mount_link: None,
                mount_offset: Se3::IDENTITY,
            }],
            light_dir: [0.4, 0.8, 0.4],
            light_color: [1.0, 0.98, 0.94],
            ambient: [0.15, 0.15, 0.18],
            goal_pos: Some([0.4, 0.6, 0.0]),
            diffusion: DiffusionMetadata {
                prompt: "photoreal industrial robot arm manipulating red cube in clean lab".into(),
                negative_prompt: "cartoon, lowpoly".into(),
                reference_images: vec!["refs/lab_01.png".into()],
                style_notes: "neutral tungsten lighting".into(),
            },
            sensors: crate::sensors_foley::SensorSuiteSpec {
                imus: vec![gauge_sim::sensors::ImuSpec {
                    name: "arm_imu".into(),
                    articulation_index: 0,
                    link_index: 1,
                    local_pose: Se3::IDENTITY,
                    accel_noise_std: 0.01,
                    gyro_noise_std: 0.005,
                    accel_bias_walk: 0.0,
                    gyro_bias_walk: 0.0,
                }],
                ..Default::default()
            },
            record_foley: true,
            foley_material: "metal".into(),
            mpms: Vec::new(),
            fluids: Vec::new(),
            cloths: Vec::new(),
            rods: Vec::new(),
            fractures: Vec::new(),
            tet_fems: Vec::new(),
            chip_fields: Vec::new(),
            acoustic_cavities: Vec::new(),
            acoustic_bodies: Vec::new(),
            analog_circuits: Vec::new(),
            annotations: Vec::new(),
            dirac_ports: Vec::new(),
            clock_strata: Default::default(),
            field_wrangle: None,
            field_params: [0.0; 8],
            acoustic_emitters: Vec::new(),
            transport: crate::transport::TransportConfig::default(),
        }
    }

    #[test]
    fn sim_env_hydroelastic_and_closed_loop_kkt_integration() {
        let mut spec = sample_env_spec();
        spec.articulations[0].domain.use_hydroelastic = true;
        spec.articulations[0].domain.loop_constraints = vec![LoopConstraintSpec::Ball {
            link_a: 1,
            local_a: [0.0, 0.0, 0.0],
            link_b: None,
            local_b: [0.0, 0.2, 0.0],
            compliance: 0.0,
        }];
        let mut env = SimEnv::new(spec).expect("build hydroelastic KKT SimEnv");
        let obs0 = env.reset(11, None).expect("reset hydroelastic KKT env");
        assert!(env.articulation.config.use_hydroelastic);
        assert_eq!(env.articulation.loop_constraints.len(), 1);
        assert!(obs0.q.iter().all(|v| v.is_finite()));
        let step_out = env
            .step(&EnvAction { values: vec![0.25] })
            .expect("step hydroelastic KKT env");
        assert!(step_out.obs.q.iter().all(|v| v.is_finite()));
        assert!(step_out.obs.qd.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn closed_loop_env_is_deterministic_and_responds_to_policy_actions() {
        let spec = sample_env_spec();
        let dr = DomainRandomizationSpec {
            mass_scale: [0.8, 1.2],
            friction_scale: [0.6, 1.4],
            stiffness_scale: [0.85, 1.15],
            light_azimuth_jitter_deg: 25.0,
            light_intensity_scale: [0.8, 1.2],
            camera_pos_jitter: [0.05, 0.05, 0.05],
            prop_pos_jitter: [0.05, 0.0, 0.05],
            initial_q_noise: 0.1,
        };

        let mut env_a = SimEnv::new(spec.clone()).unwrap();
        let mut env_b = SimEnv::new(spec).unwrap();
        let obs_a0 = env_a.reset(12345, Some(&dr)).unwrap();
        let obs_b0 = env_b.reset(12345, Some(&dr)).unwrap();
        assert_eq!(obs_a0, obs_b0);
        assert!(
            obs_a0.sensors.as_ref().is_some_and(|s| s.imus.len() == 1),
            "configured IMU sensor must be sampled automatically on reset"
        );

        // Policy commands +0.8 rad: arm should move toward +0.8 identically across runs.
        for _ in 0..10 {
            let r_a = env_a.step(&EnvAction { values: vec![0.8] }).unwrap();
            let r_b = env_b.step(&EnvAction { values: vec![0.8] }).unwrap();
            assert_eq!(r_a, r_b);
        }
        assert!(
            env_a.articulation.q[0] > 0.35,
            "closed-loop PD action should drive arm: q={}",
            env_a.articulation.q[0]
        );

        let aovs = env_a.render_multiview_aovs().unwrap();
        assert_eq!(aovs.len(), 1);
        let summary = aovs[0].summary();
        assert!(
            summary.foreground_pixels > 20,
            "robot & cube should be visible"
        );
        assert!(
            summary.max_flow_px > 0.0,
            "moving robot/cube must produce optical flow"
        );
    }

    #[test]
    fn headless_rayon_batch_dataset_exports_valid_exr_gpb2_and_jsonl() {
        let tmp = tempfile::tempdir().unwrap();
        let req = DatasetExportRequest {
            env: sample_env_spec(),
            randomization: DomainRandomizationSpec {
                mass_scale: [0.85, 1.15],
                friction_scale: [0.7, 1.3],
                stiffness_scale: [0.9, 1.1],
                light_azimuth_jitter_deg: 20.0,
                light_intensity_scale: [0.9, 1.1],
                camera_pos_jitter: [0.03, 0.03, 0.03],
                prop_pos_jitter: [0.04, 0.0, 0.04],
                initial_q_noise: 0.05,
            },
            episodes: 3,
            steps_per_episode: 4,
            base_seed: 99,
            policy: BatchPolicySpec::SinusoidalWave {
                amplitude: 0.7,
                frequency_hz: 1.5,
            },
            output_dir: PathBuf::from("dataset_out"),
            write_exr: true,
            write_gpb2: true,
            write_foley_wav: true,
            holdout: None,
        };

        let report = export_dataset_batch(&req, tmp.path()).unwrap();
        assert_eq!(report.episodes, 3);
        assert_eq!(report.total_frames, 12);
        assert!(report.info_path.is_file());
        assert!(report.episodes_meta_path.is_file());

        let ep0 = &report.summaries[0];
        let ep1 = &report.summaries[1];
        assert_ne!(
            ep0.randomization.mass_scale, ep1.randomization.mass_scale,
            "different episode seeds must produce distinct randomized physics"
        );
        let traj = std::fs::read_to_string(report.output_dir.join(&ep0.trajectory_path)).unwrap();
        assert_eq!(traj.lines().count(), 4);
        let first_row: serde_json::Value =
            serde_json::from_str(traj.lines().next().unwrap()).unwrap();
        assert_eq!(
            first_row["observation.sensors"]["imus"][0]["name"],
            "arm_imu"
        );

        let wav_rel = ep0
            .foley_wav_path
            .as_ref()
            .expect("record_foley must emit episode foley WAV");
        let wav_bytes = std::fs::read(report.output_dir.join(wav_rel)).unwrap();
        assert_eq!(&wav_bytes[0..4], b"RIFF");
        assert_eq!(&wav_bytes[8..12], b"WAVE");

        let exr_path = report.output_dir.join("aovs/episode_000000/front_0000.exr");
        let exr_bytes = std::fs::read(exr_path).unwrap();
        let exr = gauge_interchange::exr::read_exr(&exr_bytes).unwrap();
        assert!(exr.channels.contains_key("depth.Z"));
        assert!(exr.channels.contains_key("normal.X"));
        assert!(exr.channels.contains_key("velocity.X"));
        assert!(exr.channels.contains_key("instance_id"));

        let gpb2_path = report.output_dir.join(&ep0.gpb2_paths[0]);
        let gpb2_bytes = std::fs::read(gpb2_path).unwrap();
        let hdr = gpb2::read_header(&gpb2_bytes).unwrap();
        assert_eq!(hdr.kind, Kind::File);
        let parsed_gpb2 = gpb2::Container::parse(&gpb2_bytes, Kind::File).unwrap();
        parsed_gpb2.verify_hashes().unwrap();
        let manifest: Gpb2Manifest = parsed_gpb2
            .manifest_as()
            .expect("robot episode .gpb2 must conform to canonical Posterior v2 Gpb2Manifest");
        assert_eq!(manifest.frames, 4);
        assert_eq!(manifest.size, [48, 36]);
        assert_eq!(manifest.stream_c.len(), 4);
        assert_eq!(manifest.stream_c[0].clock.continuity, Continuity::Cut);
        assert_eq!(
            manifest.stream_c[1].clock.continuity,
            Continuity::Continuous
        );
        assert!(manifest.stream_c[0].clock.dt_flicks > 0);
        assert_eq!(manifest.stream_c[0].camera.intrinsics.width, 48);
        assert_eq!(manifest.stream_c[0].camera.intrinsics.height, 36);
        assert_eq!(manifest.extra["format"], "gauge-env-gpb2");
        assert!(manifest.extra.contains_key("diffusion"));
        assert!(parsed_gpb2.tensor("direct_radiance").is_some());
        assert!(parsed_gpb2.tensor("depth").is_some());
        assert!(parsed_gpb2.tensor("normals_cam").is_some());
        assert!(parsed_gpb2.tensor("motion_bwd").is_some());
        assert!(parsed_gpb2.tensor("entity_id").is_some());
    }

    #[test]
    fn multiphysics_sim_env_couples_robot_mpm_rod_foley_and_vec_arena() {
        let mut spec = sample_env_spec();
        spec.substeps = 2;
        spec.mpms.push(NamedDomain::new(
            "water",
            CoupledMpmSpec {
                graph: serde_json::from_value(serde_json::json!({
                    "nodes": [
                        { "id": "b", "op": "seed_box", "size": [0.16, 0.16, 0.16], "divs": [1, 1, 1] },
                        { "id": "t", "op": "transform", "input": "b", "translate": [0.0, 0.25, 0.0] }
                    ],
                    "output": "t"
                }))
                .unwrap(),
                material: crate::sim_graph::MpmMaterialSpec::Liquid {
                    bulk_modulus: 400.0,
                    gamma: 7.0,
                    viscosity: 0.05,
                },
                dims: [10, 10, 10],
                voxel_size: 0.08,
                origin: [-0.4, 0.0, -0.4],
                particle_spacing: 0.06,
                density: 1000.0,
                initial_velocity: [0.0; 3],
                integrator: crate::sim_graph::MpmIntegratorSpec::ExplicitApic,
                flip_ratio: 0.0,
                boundary_friction: None,
                cfl: None,
                field_wrangle: None,
            },
        ));
        spec.rods.push(NamedDomain::new(
            "rod_0",
            CoupledRodSpec {
                points: Vec::new(),
                start: [0.0, 0.6, 0.2],
                end: [0.4, 0.6, 0.2],
                segments: 6,
                radius: 0.015,
                density: 0.4,
                stretch_compliance: 1e-6,
                bend_compliance: 2e-3,
                twist_compliance: 4e-3,
                linear_damping: 0.05,
                angular_damping: 0.05,
                friction: 0.4,
                enable_self_collision: false,
                pinned_nodes: vec![0],
                pinned_orientations: Vec::new(),
            },
        ));

        let mut env = SimEnv::new(spec).unwrap();
        let obs0 = env.reset(42, None).unwrap();
        let mp0 = obs0.multiphysics.expect("multiphysics summary present");
        assert!(mp0.mpm_particle_count > 0);
        assert_eq!(mp0.rod_tip_positions.len(), 1);
        let tip_y0 = mp0.rod_tip_positions[0][1];

        let mut last = None;
        for _ in 0..4 {
            last = Some(env.step(&EnvAction { values: vec![0.5] }).unwrap());
        }
        let mp1 = last
            .unwrap()
            .obs
            .multiphysics
            .expect("multiphysics summary present after step");
        assert!(
            mp1.rod_tip_positions[0][1] < tip_y0,
            "rod should sag under gravity"
        );
        assert!(mp1.mpm_center_of_mass.unwrap()[1].is_finite());

        let foley_json = env.export_foley_events_json().unwrap();
        let _events: Vec<gauge_audio::foley::FoleyEvent> =
            serde_json::from_str(&foley_json).expect("valid audio.foley JSON");

        let acoustic = env.render_spatial_audio(0, 48_000, 1024, None).unwrap();
        assert_eq!(acoustic.channels, 2);
        assert_eq!(acoustic.interleaved_f32.len(), 2048);
        let peak_audio = acoustic
            .interleaved_f32
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        assert!(
            peak_audio > 1e-3,
            "expected audible 4D spatial acoustics from SimEnv, got peak={peak_audio}"
        );

        let mut field_spec = sample_env_spec();
        field_spec.field_wrangle = Some("vec4(0.0, 0.0, p0, 0.0)".into());
        field_spec.field_params[0] = 20.0;
        let mut base_env = SimEnv::new(sample_env_spec()).unwrap();
        let mut wind_env = SimEnv::new(field_spec).unwrap();
        base_env.reset(1, None).unwrap();
        wind_env.reset(1, None).unwrap();
        for _ in 0..4 {
            base_env.step(&EnvAction { values: vec![0.0] }).unwrap();
            wind_env.step(&EnvAction { values: vec![0.0] }).unwrap();
        }
        assert!(
            wind_env.props[0].pose.trans[2] > base_env.props[0].pose.trans[2] + 0.05,
            "field_wrangle +Z wind must accelerate SimEnv prop: base={} vs wind={}",
            base_env.props[0].pose.trans[2],
            wind_env.props[0].pose.trans[2]
        );

        let mut vec_env = VecSimEnv::new(sample_env_spec(), 3).unwrap();
        let _ = vec_env.reset_all(&[10, 20, 30], None).unwrap();
        let stepped = vec_env
            .step_all(&[
                EnvAction { values: vec![0.4] },
                EnvAction { values: vec![-0.4] },
                EnvAction { values: vec![0.0] },
            ])
            .unwrap();
        assert_eq!(stepped.len(), 3);
        assert!(stepped[0].obs.q[0] > stepped[1].obs.q[0]);
    }

    #[test]
    fn sim_env_bvh_wall_occlusion_and_vec_spatial_audio() {
        let mut clear_spec = sample_env_spec();
        clear_spec.props.clear();
        clear_spec.cameras[0].eye = [1.2, 1.0, 2.0];
        clear_spec.cameras[0].target = [1.2, 1.0, -2.0];
        clear_spec.acoustic_emitters = vec![EnvAcousticEmitterSpec {
            id: "behind_wall_alarm".into(),
            position: [1.2, 1.0, -2.0],
            velocity: [0.0; 3],
            gain: 1.0,
            directivity: 0.0,
            freq_hz: Some(720.0),
        }];

        let mut walled_spec = clear_spec.clone();
        walled_spec.props.push(EnvPropSpec {
            name: "concrete_wall".into(),
            entity_id: 2001,
            shape: PropShapeSpec::Box {
                half_extents: [3.0, 2.0, 0.15],
            },
            mass: 0.0,
            initial_pos: [0.0, 2.0, 0.0],
            initial_rot: Quat::IDENTITY,
            initial_linear_vel: [0.0; 3],
            initial_angular_vel: [0.0; 3],
            color: [0.6, 0.6, 0.6],
            friction: 0.5,
            restitution: 0.1,
            acoustic_material: "concrete".into(),
            roughness: 0.75,
            metallic: 0.0,
            transmission: 0.0,
            ior: 1.5,
            sss_mfp: [0.0; 3],
        });

        let mut env_clear = SimEnv::new(clear_spec).unwrap();
        let mut env_walled = SimEnv::new(walled_spec.clone()).unwrap();
        env_clear.reset(0, None).unwrap();
        env_walled.reset(0, None).unwrap();

        let tr_clear = env_clear.solve_acoustic_transfers(0);
        let tr_walled = env_walled.solve_acoustic_transfers(0);
        let alarm_clear = tr_clear
            .iter()
            .find(|t| t.emitter_id == "behind_wall_alarm")
            .expect("clear alarm transfer");
        let alarm_walled = tr_walled
            .iter()
            .find(|t| t.emitter_id == "behind_wall_alarm")
            .expect("walled alarm transfer");

        assert_eq!(alarm_clear.direct.occluder_count, 0);
        assert!(alarm_walled.direct.occluder_count >= 1);
        assert!(
            alarm_walled.direct.lowpass_cutoff_hz < alarm_clear.direct.lowpass_cutoff_hz * 0.25,
            "concrete wall must muffle alarm behind wall: clear={} walled={}",
            alarm_clear.direct.lowpass_cutoff_hz,
            alarm_walled.direct.lowpass_cutoff_hz
        );
        assert!(
            !alarm_clear.early_reflections.is_empty(),
            "ground plane must contribute deterministic early reflection"
        );

        let f_clear = env_clear
            .render_spatial_audio(0, 48_000, 2048, None)
            .unwrap();
        let f_walled = env_walled
            .render_spatial_audio(0, 48_000, 2048, None)
            .unwrap();
        let rms = |buf: &[f32]| -> f64 {
            (buf.iter()
                .map(|&s| f64::from(s) * f64::from(s))
                .sum::<f64>()
                / buf.len() as f64)
                .sqrt()
        };
        assert!(
            rms(&f_walled.interleaved_f32) < rms(&f_clear.interleaved_f32) * 0.5,
            "walled SimEnv spatial audio must be strongly attenuated vs clear: clear={} walled={}",
            rms(&f_clear.interleaved_f32),
            rms(&f_walled.interleaved_f32)
        );
        assert!(
            rms(&f_walled.interleaved_f32) > 1e-4,
            "robot must still detect muffled acoustic signal behind wall"
        );

        let vec_env = VecSimEnv::new(walled_spec, 2).unwrap();
        let frames = vec_env.render_spatial_audio_all(0, 48_000, 512).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].interleaved_f32.len(), 1024);
    }

    #[test]
    fn unified_scene_lbvh_includes_mpm_rods_and_canonical_gpb2_emits_required_streams() {
        let mut spec = sample_env_spec();
        spec.cameras[0].width = 40;
        spec.cameras[0].height = 30;
        spec.cameras[0].eye = [0.0, 0.7, 1.5];
        spec.cameras[0].target = [0.0, 0.5, 0.0];
        spec.mpms.push(NamedDomain::new(
            "liquid",
            CoupledMpmSpec {
                graph: serde_json::from_value(serde_json::json!({
                    "nodes": [
                        { "id": "b", "op": "seed_box", "size": [0.35, 0.35, 0.35], "divs": [1, 1, 1] },
                        { "id": "t", "op": "transform", "input": "b", "translate": [0.0, 0.45, 0.0] }
                    ],
                    "output": "t"
                }))
                .unwrap(),
                material: MpmMaterialSpec::Liquid {
                    bulk_modulus: 1200.0,
                    gamma: 3.0,
                    viscosity: 0.05,
                },
                dims: [12, 12, 12],
                voxel_size: 0.08,
                origin: [-0.48, 0.0, -0.48],
                particle_spacing: 0.07,
                density: 1000.0,
                initial_velocity: [0.0; 3],
                integrator: MpmIntegratorSpec::ExplicitApic,
                flip_ratio: 0.0,
                boundary_friction: None,
                cfl: None,
                field_wrangle: None,
            },
        ));
        spec.rods.push(NamedDomain::new(
            "rod_0",
            CoupledRodSpec {
                points: Vec::new(),
                start: [-0.35, 0.65, 0.35],
                end: [0.35, 0.65, 0.35],
                segments: 6,
                radius: 0.03,
                density: 0.4,
                stretch_compliance: 1e-6,
                bend_compliance: 2e-3,
                twist_compliance: 4e-3,
                linear_damping: 0.05,
                angular_damping: 0.05,
                friction: 0.4,
                enable_self_collision: false,
                pinned_nodes: vec![0, 6],
                pinned_orientations: Vec::new(),
            },
        ));

        let mut env = SimEnv::new(spec).unwrap();
        env.reset(7, None).unwrap();
        env.step(&EnvAction { values: vec![0.2] }).unwrap();

        let mesh = env.build_acoustic_bvh_mesh();
        assert!(
            mesh.entity_ids.contains(&7500),
            "unified acoustic/LiDAR LBVH must include Cosserat rod geometry (entity 7500)"
        );
        assert!(
            mesh.entity_ids.contains(&8000),
            "unified acoustic/LiDAR LBVH must include MPM continuum proxies (entity 8000)"
        );

        let aovs = env.render_multiview_aovs().unwrap();
        assert_eq!(aovs.len(), 1);
        let f = &aovs[0];
        assert!(
            f.entity_id.contains(&7500) || f.entity_id.contains(&8000),
            "camera AOV render must visibly intersect Cosserat rods or MPM particles"
        );
        assert_eq!(f.canonical_xyz.len(), (f.width * f.height * 3) as usize);
        assert!(
            !f.visible_entities.is_empty(),
            "StreamC visible_entities must be populated"
        );
        assert!(
            !f.audio_sources.is_empty(),
            "StreamC audio_sources must be populated"
        );

        let bytes =
            encode_episode_gpb2(&aovs, env.spec.fps, 0, &env.sampled, &env.spec.diffusion).unwrap();
        let parsed = gpb2::Container::parse(&bytes, Kind::File)
            .expect("canonical GPB2 container parses cleanly");
        assert!(
            parsed.tensor("canonical_xyz").is_some(),
            "canonical GPB2 must include required `canonical_xyz` tensor"
        );
        let manifest: Gpb2Manifest = parsed.manifest_as().expect("valid Gpb2Manifest");
        assert!(!manifest.stream_c[0].entities.is_empty());
        assert!(manifest.stream_c[0].audio_window.is_some());
    }

    #[test]
    fn shared_step_bvh_cache_and_batched_arenas() {
        let mut spec = sample_env_spec();
        spec.substeps = 2;
        spec.cameras[0].width = 16;
        spec.cameras[0].height = 12;

        let mut env = SimEnv::new(spec.clone()).unwrap();
        assert_eq!(env.bvh_cache_builds(), 0);
        let _m1 = env.cached_acoustic_bvh_mesh();
        let _tr = env.solve_acoustic_transfers(0);
        let _req = env.spatial_audio_request(0, 48_000, 256);
        let _aovs = env.render_multiview_aovs().unwrap();
        assert_eq!(
            env.bvh_cache_builds(),
            1,
            "all observers in the same step must share ONE cached UnifiedLBVH build"
        );

        env.step(&EnvAction { values: vec![0.15] }).unwrap();
        let _m2 = env.cached_acoustic_bvh_mesh();
        let _tr2 = env.solve_acoustic_transfers(0);
        assert_eq!(
            env.bvh_cache_builds(),
            2,
            "advancing step must invalidate cache once and reuse across observers"
        );

        let mut vec_env = VecSimEnv::new(spec, 3).unwrap();
        let _ = vec_env
            .step_all(&[
                EnvAction { values: vec![0.1] },
                EnvAction { values: vec![-0.1] },
                EnvAction { values: vec![0.2] },
            ])
            .unwrap();
        let arenas = vec_env.step_arenas_batched();
        assert_eq!(arenas.len(), 3);
        for arena in &arenas {
            assert!(
                arena.bodies.len() >= 2,
                "each synced WorldArena must contain articulation links and dynamic props"
            );
        }
    }

    #[test]
    fn unified_radiative_transport_shadows_gi_specular_sss_and_gpb2_stream_a() {
        let mut spec = sample_env_spec();
        spec.articulations[0].domain.base_pose = Se3::from_translation([0.0, 0.0, -6.0]);
        spec.sensors = crate::sensors_foley::SensorSuiteSpec::default();
        spec.light_dir = [0.25, 0.95, 0.2];
        spec.light_color = [2.4, 2.4, 2.4];
        spec.ambient = [0.08, 0.08, 0.10];
        spec.cameras = vec![EnvCameraSpec {
            name: "main".into(),
            width: 32,
            height: 24,
            fov_y_deg: 55.0,
            eye: [0.0, 0.9, 2.4],
            target: [0.0, 0.45, 0.0],
            mount_articulation: 0,
            mount_link: None,
            mount_offset: Se3::IDENTITY,
        }];
        spec.props = vec![
            EnvPropSpec {
                name: "red_wall".into(),
                entity_id: 1001,
                shape: PropShapeSpec::Box {
                    half_extents: [0.35, 0.45, 0.15],
                },
                mass: 0.0,
                initial_pos: [-0.65, 0.45, 0.0],
                initial_rot: Quat::IDENTITY,
                initial_linear_vel: [0.0; 3],
                initial_angular_vel: [0.0; 3],
                color: [0.95, 0.05, 0.05],
                friction: 0.5,
                restitution: 0.2,
                acoustic_material: "concrete".into(),
                roughness: 0.85,
                metallic: 0.0,
                transmission: 0.0,
                ior: 1.5,
                sss_mfp: [0.0; 3],
            },
            EnvPropSpec {
                name: "chrome_cube".into(),
                entity_id: 1002,
                shape: PropShapeSpec::Box {
                    half_extents: [0.22, 0.22, 0.22],
                },
                mass: 0.0,
                initial_pos: [0.0, 0.22, 0.0],
                initial_rot: Quat::IDENTITY,
                initial_linear_vel: [0.0; 3],
                initial_angular_vel: [0.0; 3],
                color: [0.9, 0.92, 0.95],
                friction: 0.4,
                restitution: 0.2,
                acoustic_material: "metal".into(),
                roughness: 0.08,
                metallic: 0.95,
                transmission: 0.0,
                ior: 1.5,
                sss_mfp: [0.0; 3],
            },
            EnvPropSpec {
                name: "wax_sphere".into(),
                entity_id: 1003,
                shape: PropShapeSpec::Sphere { radius: 0.24 },
                mass: 0.0,
                initial_pos: [0.68, 0.24, 0.0],
                initial_rot: Quat::IDENTITY,
                initial_linear_vel: [0.0; 3],
                initial_angular_vel: [0.0; 3],
                color: [0.92, 0.72, 0.58],
                friction: 0.5,
                restitution: 0.2,
                acoustic_material: "wood".into(),
                roughness: 0.45,
                metallic: 0.0,
                transmission: 0.0,
                ior: 1.4,
                sss_mfp: [0.16, 0.07, 0.03],
            },
        ];

        let mut spec_noshadow = spec.clone();
        spec_noshadow.transport.enable_shadows = false;
        spec_noshadow.transport.enable_split_rc_gi = false;
        let mut env_noshadow = SimEnv::new(spec_noshadow).unwrap();
        env_noshadow.reset(0, None).unwrap();
        let f_noshadow = env_noshadow.render_multiview_aovs().unwrap();

        let mut env = SimEnv::new(spec.clone()).unwrap();
        env.reset(0, None).unwrap();
        let rand_sampled = SampledRandomization {
            seed: 0,
            mass_scale: 1.0,
            friction_scale: 1.0,
            stiffness_scale: 1.0,
            light_dir: spec.light_dir,
            light_intensity: 1.0,
            camera_offsets: vec![[0.0; 3]],
        };
        let f1 = env.render_multiview_aovs().unwrap();
        let f2 = env.render_multiview_aovs().unwrap();

        assert_eq!(f1[0].rgb, f2[0].rgb);
        assert_eq!(f1[0].indirect_diffuse, f2[0].indirect_diffuse);
        assert_eq!(f1[0].indirect_specular, f2[0].indirect_specular);
        assert_eq!(f1[0].sss_radiance, f2[0].sss_radiance);

        let n_px = (f1[0].width as usize) * (f1[0].height as usize);
        let floor_sum = |frame: &CameraAovFrame| -> f64 {
            (0..n_px)
                .filter(|&i| frame.entity_id[i] == 1)
                .map(|i| f64::from(frame.rgb[3 * i] + frame.rgb[3 * i + 1] + frame.rgb[3 * i + 2]))
                .sum()
        };
        assert!(
            floor_sum(&f1[0]) < floor_sum(&f_noshadow[0]),
            "BVH shadows must darken occluded floor pixels"
        );

        let ind_d = f1[0]
            .indirect_diffuse
            .as_ref()
            .expect("indirect_diffuse AOV");
        let max_ind_d = ind_d.iter().copied().fold(0.0f32, f32::max);
        assert!(
            max_ind_d > 0.01,
            "expected non-zero Split RC GI indirect_diffuse, got {max_ind_d}"
        );

        let ind_s = f1[0]
            .indirect_specular
            .as_ref()
            .expect("indirect_specular AOV");
        let chrome_spec_max = (0..n_px)
            .filter(|&i| f1[0].entity_id[i] == 1002)
            .map(|i| ind_s[3 * i].max(ind_s[3 * i + 1]).max(ind_s[3 * i + 2]))
            .fold(0.0f32, f32::max);
        assert!(
            chrome_spec_max > 0.02,
            "chrome cube must emit non-zero indirect_specular, got {chrome_spec_max}"
        );

        let sss_r = f1[0].sss_radiance.as_ref().expect("sss_radiance AOV");
        let mut sss_red = 0.0f32;
        let mut sss_blue = 0.0f32;
        for i in 0..n_px {
            if f1[0].entity_id[i] == 1003 {
                sss_red += sss_r[3 * i];
                sss_blue += sss_r[3 * i + 2];
            }
        }
        assert!(
            sss_red > sss_blue && sss_blue > 0.0,
            "wax sphere must emit warm positive sss_radiance (R={sss_red}, B={sss_blue})"
        );

        let gpb2_bytes = encode_episode_gpb2(&f1, spec.fps, 0, &rand_sampled, &spec.diffusion)
            .expect("gpb2 encoding should succeed");
        let parsed = gauge_generate_api::gpb2::Container::parse(
            &gpb2_bytes,
            gauge_generate_api::gpb2::Kind::File,
        )
        .expect("valid gpb2 file");
        parsed.verify_hashes().expect("valid hashes");
        assert!(parsed.tensor("direct_radiance").is_some());
        assert!(parsed.tensor("indirect_diffuse").is_some());
        assert!(parsed.tensor("indirect_specular").is_some());
        assert!(parsed.tensor("sss_radiance").is_some());
    }

    #[test]
    fn sim_env_two_way_rhd_heats_sunlit_smoke_plume() {
        let mut lit_spec = sample_env_spec();
        lit_spec.sensors = crate::sensors_foley::SensorSuiteSpec::default();
        lit_spec.substeps = 1;
        lit_spec.light_dir = [0.2, 0.95, 0.2];
        lit_spec.light_color = [18.0, 17.0, 16.0];
        lit_spec.ambient = [0.5, 0.5, 0.5];
        lit_spec.transport.enable_multi_scatter_volume = true;
        lit_spec.fluids.push(NamedDomain::new(
            "plume",
            CoupledFluidSpec {
                dims: [12, 12, 12],
                voxel_size: 0.15,
                origin: [-0.9, 0.0, -0.9],
                buoyancy_beta: 0.25,
                vorticity_confinement: 0.2,
                emitters: vec![crate::sim_graph::FluidEmitterSpec {
                    center: [0.0, 0.5, 0.0],
                    radius: 0.35,
                    density_rate: 12.0,
                    temperature: 300.0,
                    fuel_rate: 0.0,
                    velocity: [0.0, 0.1, 0.0],
                }],
                advection: crate::sim_graph::FluidAdvectionSpec::default(),
                turbulence: crate::sim_graph::FluidTurbulenceSpec::default(),
                open_top: true,
                use_mgpcg: true,
                density_dissipation: None,
                temperature_cooling: None,
                multiphase: None,
                field_wrangle: None,
            },
        ));

        let mut dark_spec = lit_spec.clone();
        dark_spec.light_color = [0.0, 0.0, 0.0];
        dark_spec.ambient = [0.0, 0.0, 0.0];

        let mut env_lit = SimEnv::new(lit_spec).unwrap();
        let mut env_dark = SimEnv::new(dark_spec).unwrap();
        let act = EnvAction { values: vec![0.0] };
        for _ in 0..3 {
            env_lit.step(&act).unwrap();
            env_dark.step(&act).unwrap();
        }
        let lit_temps = env_lit
            .multiphysics
            .as_ref()
            .and_then(|mp| mp.fluids.first())
            .expect("lit fluid")
            .domain
            .grid
            .temperature_slice();
        let dark_temps = env_dark
            .multiphysics
            .as_ref()
            .and_then(|mp| mp.fluids.first())
            .expect("dark fluid")
            .domain
            .grid
            .temperature_slice();
        let t_lit: f64 = lit_temps.iter().map(|&t| f64::from(t)).sum();
        let t_dark: f64 = dark_temps.iter().map(|&t| f64::from(t)).sum();
        let max_lit = lit_temps.iter().copied().fold(0.0f32, f32::max);
        let max_dark = dark_temps.iter().copied().fold(0.0f32, f32::max);
        assert!(
            t_lit > t_dark + 0.25 && max_lit > max_dark + 1e-3,
            "two-way RHD must heat sunlit smoke above dark control: sum {t_lit:.2} vs {t_dark:.2}, max {max_lit:.4} vs {max_dark:.4}"
        );
    }

    #[test]
    fn sim_env_holdout_gpb2_decomposed_layer1_base_disocclusion_and_paired_refs() {
        use gauge_generate_api::gpb2::{verify_cross_time_holdout, Container, Gpb2Manifest, Kind};

        let mut env_spec = sample_env_spec();
        env_spec.sensors = crate::sensors_foley::SensorSuiteSpec::default();
        env_spec.substeps = 1;
        env_spec.transport = crate::transport::TransportConfig {
            enable_shadows: true,
            enable_split_rc_gi: true,
            gi_cell_size: 0.35,
            gi_bounces: 1,
            enable_indirect_specular: true,
            max_specular_bounces: 1,
            enable_sss: true,
            enable_multi_scatter_volume: false,
            emit_decomposed_aovs: true,
            ..crate::transport::TransportConfig::default()
        };

        // 1. Verify exact Layer 1+2 radiance conservation (direct_rgb + indirect_* == beauty).
        let env = SimEnv::new(env_spec.clone()).unwrap();
        let aovs = env.render_multiview_aovs().unwrap();
        let f0 = &aovs[0];
        let direct = f0
            .direct_rgb
            .as_ref()
            .expect("direct_rgb must be populated");
        let ind_d = f0
            .indirect_diffuse
            .as_ref()
            .expect("indirect_diffuse must be populated");
        let ind_s = f0
            .indirect_specular
            .as_ref()
            .expect("indirect_specular must be populated");
        let sss = f0
            .sss_radiance
            .as_ref()
            .expect("sss_radiance must be populated");
        assert!(f0.pbr.is_some(), "pbr AOV must be populated");
        let mut max_sum_err = 0.0f32;
        for i in 0..f0.rgb.len() {
            let reconstructed = direct[i] + ind_d[i] + ind_s[i] + sss[i];
            max_sum_err = max_sum_err.max((reconstructed - f0.rgb[i]).abs());
        }
        assert!(
            max_sum_err < 1e-5,
            "Layer 1+2 decomposed passes must sum exactly to beauty without double-counting: max err {max_sum_err}"
        );

        // 2. Run batch dataset export with Phase 3 cross-time holdout enabled.
        let tmp = tempfile::tempdir().unwrap();
        let req = DatasetExportRequest {
            env: env_spec,
            randomization: DomainRandomizationSpec::default(),
            episodes: 1,
            steps_per_episode: 5,
            base_seed: 7,
            policy: BatchPolicySpec::SinusoidalWave {
                amplitude: 0.6,
                frequency_hz: 1.2,
            },
            output_dir: PathBuf::from("holdout_out"),
            write_exr: false,
            write_gpb2: true,
            write_foley_wav: false,
            holdout: Some(EpisodeHoldoutSpec {
                anchor_stride: 2,
                nearest_anchors: 2,
                keep_ratio: 0.75,
                patch: 8,
                micro_detail_strength: 0.20,
                emit_paired_refs: true,
                seed: 42,
            }),
        };
        let report = export_dataset_batch(&req, tmp.path()).unwrap();
        let gpb2_rel = &report.summaries[0].gpb2_paths[0];
        let raw = std::fs::read(report.output_dir.join(gpb2_rel)).unwrap();

        let container = Container::parse(&raw, Kind::File).expect("valid holdout gpb2");
        container.verify_hashes().expect("valid tensor hashes");
        let hrep = verify_cross_time_holdout(&container)
            .expect("SimEnv holdout gpb2 must pass verify_cross_time_holdout");
        assert_eq!(
            hrep.targets, 2,
            "5 frames with anchor_stride=2 -> 2 target frames (1, 3)"
        );
        assert!(
            hrep.observed > 0,
            "must have cross-time observed target pixels"
        );
        assert!(
            hrep.unobserved > 0,
            "must have held-out/unobserved target pixels"
        );

        for name in [
            "direct_radiance",
            "indirect_diffuse",
            "indirect_specular",
            "sss_radiance",
            "pbr",
            "disocclusion",
            "motion_bwd",
            "footage_rgb",
            "footage_alpha",
            "precision",
            "anisotropy",
            "residual",
            "obs_count",
            "target_rgb",
            "obs_source_frame",
            "exposure_mask",
        ] {
            assert!(
                container.tensor(name).is_some(),
                "expected tensor `{name}` in SimEnv holdout .gpb2"
            );
        }

        // Verify non-zero Layer-1 direct_radiance survives on hidden/unobserved pixels while
        // observation carriers stay strictly 0, and target_rgb has non-zero micro-detail residual.
        let manifest: Gpb2Manifest = container.manifest_as().unwrap();
        assert_eq!(
            manifest.extra["holdout"]["direct_radiance_is_layer1_base"],
            serde_json::json!(true)
        );
        let roles: Vec<&str> = manifest
            .stream_c
            .iter()
            .map(|sc| sc.extra["role"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(roles, ["anchor", "target", "anchor", "target", "anchor"]);

        let [w, h] = manifest.size;
        let n_px = (w as usize) * (h as usize);
        let dir_v = container.tensor("direct_radiance").unwrap();
        let tgt_v = container.tensor("target_rgb").unwrap();
        let exp_v = container.tensor("exposure_mask").unwrap();
        let dis_v = container.tensor("disocclusion").unwrap();
        let mut hidden_nonzero_direct = 0usize;
        let mut max_micro_delta = 0.0f32;
        for px in 0..n_px {
            let at = n_px + px; // frame 1 (target)
            if exp_v.integer(at).unwrap() == 0 {
                let d0 = dir_v.float(at * 3).unwrap();
                if d0 > 1e-4 {
                    hidden_nonzero_direct += 1;
                }
            }
            let diff = (tgt_v.float(at * 3).unwrap() - dir_v.float(at * 3).unwrap()).abs();
            max_micro_delta = max_micro_delta.max(diff);
        }
        assert!(
            hidden_nonzero_direct > 0,
            "Layer-1 direct_radiance must remain active on held-out patches"
        );
        assert!(
            max_micro_delta > 1e-3,
            "target_rgb must carry non-zero canonical micro-detail/Layer-2 residual over direct_radiance"
        );

        // Continuous frame 1 should have mostly non-disoccluded (0.0) pixels compared to cut frame 0.
        let dis_f0: f32 = (0..n_px).map(|i| dis_v.float(i).unwrap()).sum();
        let dis_f1: f32 = (0..n_px).map(|i| dis_v.float(n_px + i).unwrap()).sum();
        assert!(
            dis_f1 < dis_f0,
            "continuous frame 1 disocclusion ({dis_f1}) must be lower than cut frame 0 ({dis_f0})"
        );

        // Verify anchor-only paired_refs round-trip when foreground entities are visible.
        if !manifest.stream_c[0].paired_refs.is_empty() {
            assert!(container.tensor("ref_rgb").is_some());
            assert!(container.tensor("ref_canonical_xyz").is_some());
            assert!(container.tensor("ref_mask").is_some());
        }
    }
}
