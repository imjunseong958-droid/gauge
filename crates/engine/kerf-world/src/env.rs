//! Closed-loop interactive physical environment (`SimEnv`) and headless Rayon-parallel
//! domain-randomized multi-AOV dataset exporter (`export_dataset_batch`).
//!
//! Bridges Kerf's unified $SE(3)$ Featherstone ABA articulation & rigid-body physics with:
//! - Interactive policy feedback (`reset(seed, randomization) -> obs`, `step(action) -> (obs, metrics, done)`).
//! - Deterministic `SplitMix64` domain randomization (mass, friction, stiffness, lighting,
//!   camera pose jitter, prop placement, initial joint noise).
//! - Pixel-aligned multi-AOV rendering via [`TriangleBvh`] (`RGB`, `Depth`, `Normals`,
//!   `Motion/Optical Flow`, `Instance ID`) exported to Academy ACEScg `.exr`
//!   ([`kerf_interchange::exr`]) and canonical Posterior v2 `.kpb2` containers
//!   ([`kerf_generate_api::kpb2`]) with diffusion prompt & reference metadata.
//! - Timestamp-aligned LeRobot / RLDS-compatible JSONL state/action trajectories + `meta/info.json`.

use std::path::{Path, PathBuf};

use kerf_color::Gamut;
use kerf_generate_api::kpb2::{encode_canonical_sequence_kpb2, CanonicalSequenceFrame};
use kerf_generate_api::posterior::{
    AudioSource, AudioWindow, Camera as PosteriorCamera, Clock as PosteriorClock, Continuity,
    Intrinsics, Light, LightKind, Lighting, Pose as PosteriorPose, PosteriorPolicy, StreamC,
    Twist as PosteriorTwist, VisibleEntity,
};
use kerf_geom::bvh::{TriangleBvh, UnifiedLBVH};
use kerf_geom::geo::{AttrColumn, GeoTable};
use kerf_geom::lie::{Quat, Se3};
use kerf_geom::skel::Skeleton;
use kerf_geom::sop::{seed_box, seed_sphere};
use kerf_interchange::exr::{write_exr, ExrImage};
use kerf_interchange::urdf::read_urdf;
use kerf_media::error::{EngineError, Result};
use kerf_sim::articulation::{ArticulationConfig, ArticulationState};
use kerf_sim::coupling::CoupledMultiphysicsWorld;
use kerf_sim::mpm::MpmMaterial;
use kerf_sim::world::{Collider, RigidBody};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::geo_graph::{eval_geo_graph, GeoGraphSpec};
use crate::sim_graph::{
    substep_flicks, Continua, CoupledClothSpec, CoupledFluidSpec, CoupledMpmSpec, CoupledRodSpec,
    LoopConstraintSpec,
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
    Box { half_extents: [f64; 3] },
    Sphere { radius: f64 },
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

/// Diffusion realization guide metadata carried into `.kpb2` manifests and `meta/episodes.jsonl`.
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

/// Complete declarative specification of a closed-loop [`SimEnv`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EnvSpec {
    pub name: String,
    #[serde(default)]
    pub skeleton: Option<Skeleton>,
    #[serde(default)]
    pub urdf_xml: Option<String>,
    #[serde(default)]
    pub mesh_graph: Option<GeoGraphSpec>,
    #[serde(default)]
    pub base_pose: Se3,
    #[serde(default)]
    pub initial_q: Vec<f64>,
    #[serde(default)]
    pub props: Vec<EnvPropSpec>,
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
    /// Optional two-way coupled MLS-MPM continuum substrate (liquid, snow, soft elastic) interacting
    /// bidirectionally with the articulated robot and dynamic props.
    #[serde(default)]
    pub mpm: Option<CoupledMpmSpec>,
    /// Optional two-way coupled 3D MAC Eulerian fluid/smoke substrate.
    #[serde(default)]
    pub fluid: Option<CoupledFluidSpec>,
    /// Optional two-way coupled deformable DEC cloth substrate.
    #[serde(default)]
    pub cloth: Option<CoupledClothSpec>,
    /// Optional two-way coupled 1D Cosserat elastic rods (cables, ropes, wires).
    #[serde(default)]
    pub rods: Vec<CoupledRodSpec>,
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
    /// Enable $C^1$-smooth analytical parabolic hydroelastic contact on articulated links.
    #[serde(default)]
    pub use_hydroelastic: bool,
    /// Optional bilateral closed-loop KKT kinematic constraints (4-bar linkages, parallel grippers).
    #[serde(default)]
    pub loop_constraints: Vec<LoopConstraintSpec>,
    /// Unified Layer-1 radiative transport settings (PBR, BVH shadows, Split RC GI, specular, SSS, volumes).
    #[serde(default)]
    pub transport: crate::transport::TransportConfig,
}

fn default_foley_material() -> String {
    "concrete".to_owned()
}

fn parse_foley_material(name: &str) -> kerf_audio::foley::ModalMaterial {
    match name.trim().to_ascii_lowercase().as_str() {
        "metal" => kerf_audio::foley::ModalMaterial::Metal,
        "wood" => kerf_audio::foley::ModalMaterial::Wood,
        "glass" => kerf_audio::foley::ModalMaterial::Glass,
        "ceramic" => kerf_audio::foley::ModalMaterial::Ceramic,
        _ => kerf_audio::foley::ModalMaterial::Concrete,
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

/// Compact multi-AOV statistics returned in JSON observations (full pixels go to EXR / `.kpb2`).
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

/// Compact multiphysics continuum/fluid/rod state summary embedded in [`EnvObservation`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiphysicsSummary {
    pub mpm_particle_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mpm_center_of_mass: Option<[f64; 3]>,
    pub fluid_active_blocks: usize,
    pub rod_tip_positions: Vec<[f64; 3]>,
    pub last_momentum_residual: f64,
}

/// Structured observation returned by [`SimEnv::reset`] and [`SimEnv::step`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnvObservation {
    pub step: usize,
    pub time_sec: f64,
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
    pub indirect_diffuse: Option<Vec<f32>>,
    pub indirect_specular: Option<Vec<f32>>,
    pub volume_radiance: Option<Vec<f32>>,
    pub sss_radiance: Option<Vec<f32>>,
}

impl CameraAovFrame {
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

/// Encode a sequence of multi-AOV frames for one camera through the single canonical Posterior v2
/// encoder ([`encode_canonical_sequence_kpb2`]), emitting `direct_radiance`, `depth`, `world_xyz`,
/// `canonical_xyz`, `normals_cam`, `motion_bwd`, `entity_id`, populated `StreamC::entities`, and
/// `StreamC::audio_window`.
pub fn encode_episode_kpb2(
    frames: &[CameraAovFrame],
    fps: f64,
    episode_index: usize,
    randomization: &SampledRandomization,
    diffusion: &DiffusionMetadata,
) -> Result<Vec<u8>> {
    if frames.is_empty() {
        return Err(EngineError::msg(
            "cannot encode empty frame sequence to kpb2",
        ));
    }

    const FLICKS_PER_SEC: f64 = 705_600_000.0;
    let dt_flicks = (FLICKS_PER_SEC / fps.max(1e-6)).round().max(1.0) as i64;
    let shot_id = format!("ep_{episode_index:06}_{}", frames[0].camera_name);

    let canonical_frames: Vec<CanonicalSequenceFrame<'_>> = frames
        .iter()
        .enumerate()
        .map(|(fi, f)| {
            let fov_rad = f.fov_y_deg.clamp(5.0, 160.0).to_radians();
            let fy = 0.5 * (f.height.max(1) as f64) / (0.5 * fov_rad).tan();
            let fx = fy;
            let cx = 0.5 * (f.width.max(1) as f64);
            let cy = 0.5 * (f.height.max(1) as f64);
            let q = f.camera_pose.rot;
            let light_len = (f.light_dir[0] * f.light_dir[0]
                + f.light_dir[1] * f.light_dir[1]
                + f.light_dir[2] * f.light_dir[2])
                .sqrt();
            let dir = if light_len > 1e-12 {
                [
                    f.light_dir[0] / light_len,
                    f.light_dir[1] / light_len,
                    f.light_dir[2] / light_len,
                ]
            } else {
                [0.0, 1.0, 0.0]
            };
            let time_flicks = (f.time_s * FLICKS_PER_SEC).round() as i64;
            let audio_window = (!f.audio_sources.is_empty()).then(|| AudioWindow {
                start_flicks: time_flicks,
                duration_flicks: dt_flicks,
                sample_rate: 48_000,
                channels: 2,
                pcm: None,
                features: None,
                sources: f.audio_sources.clone(),
            });
            CanonicalSequenceFrame {
                width: f.width,
                height: f.height,
                direct_radiance: &f.rgb,
                depth: &f.depth,
                world_xyz: &f.world_xyz,
                canonical_xyz: &f.canonical_xyz,
                normals_cam: &f.normals_cam,
                motion_bwd: &f.motion_bwd,
                entity_id: &f.entity_id,
                stream_c: StreamC {
                    camera: PosteriorCamera {
                        intrinsics: Intrinsics {
                            fx,
                            fy,
                            cx,
                            cy,
                            width: f.width,
                            height: f.height,
                        },
                        world_from_camera: PosteriorPose {
                            rotation_wxyz: [q.w, q.x, q.y, q.z],
                            translation_m: f.camera_pose.trans,
                        },
                        focus_distance_m: None,
                        f_stop: None,
                        shutter_s: Some(0.5 / fps.max(1e-6)),
                    },
                    clock: PosteriorClock {
                        time_flicks,
                        dt_flicks,
                        speed_ratio: 1.0,
                        shot_id: shot_id.clone(),
                        continuity: if fi == 0 {
                            Continuity::Cut
                        } else {
                            Continuity::Continuous
                        },
                        transition_alpha: None,
                    },
                    lighting: Lighting {
                        lights: vec![Light {
                            kind: LightKind::Directional,
                            radiance: f.light_radiance,
                            position_m: None,
                            direction: Some(dir),
                            cone_deg: None,
                            size_m: None,
                            inst_id: None,
                        }],
                        sh: None,
                    },
                    entities: f.visible_entities.clone(),
                    audio_window,
                    paired_refs: Vec::new(),
                    policy: PosteriorPolicy::default(),
                    extra: Map::new(),
                },
                indirect_diffuse: f.indirect_diffuse.as_deref(),
                indirect_specular: f.indirect_specular.as_deref(),
                volume_radiance: f.volume_radiance.as_deref(),
                sss_radiance: f.sss_radiance.as_deref(),
            }
        })
        .collect();

    let mut extra = Map::new();
    extra.insert(
        "format".to_owned(),
        Value::String("kerf-env-kpb2".to_owned()),
    );
    extra.insert("fps".to_owned(), serde_json::json!(fps));
    extra.insert("episode_index".to_owned(), serde_json::json!(episode_index));
    extra.insert(
        "camera".to_owned(),
        Value::String(frames[0].camera_name.clone()),
    );
    extra.insert(
        "randomization".to_owned(),
        serde_json::to_value(randomization)
            .map_err(|e| EngineError::msg(format!("serializing randomization: {e}")))?,
    );
    extra.insert(
        "diffusion".to_owned(),
        serde_json::to_value(diffusion)
            .map_err(|e| EngineError::msg(format!("serializing diffusion metadata: {e}")))?,
    );

    encode_canonical_sequence_kpb2(&canonical_frames, extra)
        .map_err(|e| EngineError::msg(format!("encoding canonical kpb2 container: {e}")))
}

/// Stateful closed-loop interactive physical environment (`reset` / `step`).
#[derive(Clone, Debug)]
pub struct SimEnv {
    pub spec: EnvSpec,
    base_skeleton: Skeleton,
    rest_robot_geo: GeoTable,
    prop_meshes: Vec<GeoTable>,
    pub articulation: ArticulationState,
    pub props: Vec<RigidBody>,
    pub prop_ids: Vec<u32>,
    pub prop_colors: Vec<[f64; 3]>,
    pub step_index: usize,
    pub time_sec: f64,
    pub sampled: SampledRandomization,
    stiffness_scale: f64,
    light_dir: [f64; 3],
    light_intensity: f64,
    camera_offsets: Vec<[f64; 3]>,
    prev_link_poses: Vec<Se3>,
    prev_prop_poses: Vec<Se3>,
    prev_cam_poses: Vec<Se3>,
    sensor_rig: Option<crate::sensors_foley::MultimodalSensorRig>,
    last_sensors: Option<crate::sensors_foley::SensorSuiteReading>,
    /// Optional unified two-way multiphysics continuum/fluid/rod world coupled to `articulation` & `props`.
    pub multiphysics: Option<CoupledMultiphysicsWorld>,
    last_momentum_residual: f64,
    /// Optional compiled `KernelDomain::Field` external spacetime force field.
    pub(crate) field_kernel: Option<crate::sim_graph::CompiledFieldKernel>,
    /// Step-indexed shared `UnifiedLBVH` cache across LiDAR, CPU AOVs, and 4D acoustics.
    bvh_cache: crate::sensors_foley::StepBvhCache,
}

impl SimEnv {
    /// Construct a new closed-loop environment from `spec` (initialized with default seed `0`).
    pub fn new(spec: EnvSpec) -> Result<Self> {
        let field_kernel = match spec.field_wrangle.as_deref().map(str::trim) {
            Some(code) if !code.is_empty() => {
                Some(crate::sim_graph::CompiledFieldKernel::compile(code)?)
            }
            _ => None,
        };
        let (base_skeleton, mut rest_robot_geo) = if let Some(xml) = &spec.urdf_xml {
            let robot =
                read_urdf(xml).map_err(|e| EngineError::msg(format!("parsing env URDF: {e}")))?;
            (robot.skeleton, robot.visual_geo)
        } else if let Some(skel) = &spec.skeleton {
            skel.validate()
                .map_err(|e| EngineError::msg(format!("invalid env skeleton: {e}")))?;
            (skel.clone(), GeoTable::new())
        } else {
            return Err(EngineError::msg(
                "EnvSpec requires either `skeleton` or `urdf_xml`",
            ));
        };

        if let Some(graph) = &spec.mesh_graph {
            rest_robot_geo = eval_geo_graph(graph)?.geo;
        }

        let mut prop_meshes = Vec::with_capacity(spec.props.len());
        let mut prop_ids = Vec::with_capacity(spec.props.len());
        let mut prop_colors = Vec::with_capacity(spec.props.len());
        for (i, p) in spec.props.iter().enumerate() {
            let g = match p.shape {
                PropShapeSpec::Box { half_extents } => seed_box(
                    [
                        2.0 * half_extents[0],
                        2.0 * half_extents[1],
                        2.0 * half_extents[2],
                    ],
                    [1, 1, 1],
                ),
                PropShapeSpec::Sphere { radius } => seed_sphere(radius, 2),
            }
            .map_err(|e| EngineError::msg(format!("building prop `{}` mesh: {e}", p.name)))?;
            prop_meshes.push(g);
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
                use_hydroelastic: spec.use_hydroelastic,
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
            prev_prop_poses: vec![Se3::IDENTITY; spec.props.len()],
            prev_cam_poses: vec![Se3::IDENTITY; n_cams],
            sensor_rig: None,
            last_sensors: None,
            multiphysics: None,
            last_momentum_residual: 0.0,
            field_kernel,
            bvh_cache: crate::sensors_foley::StepBvhCache::default(),
            spec,
            base_skeleton,
            rest_robot_geo,
            prop_meshes,
            articulation,
            props: Vec::new(),
            prop_ids,
            prop_colors,
            step_index: 0,
            time_sec: 0.0,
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

        // Apply mass & friction randomization onto a fresh skeleton clone.
        let mut skel = self.base_skeleton.clone();
        for j in &mut skel.joints {
            j.inertia.mass *= mass_scale;
            for row in &mut j.inertia.inertia {
                for v in row {
                    *v *= mass_scale;
                }
            }
            if let Some(col) = &mut j.collider {
                col.friction *= friction_scale;
            }
            if let Some(lim) = &mut j.limits {
                lim.friction *= friction_scale;
            }
        }

        self.articulation = ArticulationState::new(
            skel,
            ArticulationConfig {
                gravity: self.spec.gravity,
                use_hydroelastic: self.spec.use_hydroelastic,
                ..ArticulationConfig::default()
            },
        );
        for &lc in &self.spec.loop_constraints {
            self.articulation.add_loop_constraint(lc.to_sim());
        }
        self.articulation.base_pose = self.spec.base_pose;
        for i in 0..self.articulation.q.len() {
            let base_q = self.spec.initial_q.get(i).copied().unwrap_or(0.0);
            self.articulation.q[i] = base_q + rng.sym(dr.initial_q_noise);
        }
        self.articulation.skeleton.clamp_q(&mut self.articulation.q);
        self.articulation.refresh_kinematics();

        // Build randomized dynamic props.
        self.props.clear();
        for p in &self.spec.props {
            let pos = [
                p.initial_pos[0] + rng.sym(dr.prop_pos_jitter[0]),
                p.initial_pos[1] + rng.sym(dr.prop_pos_jitter[1]),
                p.initial_pos[2] + rng.sym(dr.prop_pos_jitter[2]),
            ];
            let m = (p.mass * mass_scale).max(1e-4);
            let mut body = match p.shape {
                PropShapeSpec::Box { half_extents } => {
                    RigidBody::dynamic_box(pos, [0.0; 3], half_extents, m)
                }
                PropShapeSpec::Sphere { radius } => {
                    RigidBody::dynamic_sphere(pos, [0.0; 3], radius, m)
                }
            };
            body.friction = p.friction * friction_scale;
            body.restitution = p.restitution;
            self.props.push(body);
        }

        self.step_index = 0;
        self.time_sec = 0.0;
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

        // Initialize unified two-way multiphysics substrates (MPM, Fluid, Cloth, Rods) when requested.
        let continua = Continua {
            mpm: self.spec.mpm.as_ref(),
            fluid: self.spec.fluid.as_ref(),
            cloth: self.spec.cloth.as_ref(),
            rods: &self.spec.rods,
        };
        self.multiphysics = if continua.is_empty() {
            None
        } else {
            let mut world = CoupledMultiphysicsWorld {
                gravity: self.spec.gravity,
                static_colliders: vec![Collider::Plane {
                    normal: [0.0, 1.0, 0.0],
                    offset: self.spec.ground_y,
                }],
                ..CoupledMultiphysicsWorld::default()
            };
            let fps = if self.spec.fps.is_finite() && self.spec.fps > 0.0 {
                self.spec.fps
            } else {
                24.0
            };
            let step_flicks = substep_flicks(fps, self.spec.substeps.max(1));
            continua.put_into(&mut world, step_flicks, "env")?;
            Some(world)
        };

        if !self.spec.sensors.is_empty() || self.spec.record_foley {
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
        self.prev_prop_poses = self.props.iter().map(|b| b.pose).collect();
        self.prev_cam_poses = self.resolved_camera_poses();

        let fps = if self.spec.fps.is_finite() && self.spec.fps > 0.0 {
            self.spec.fps
        } else {
            24.0
        };
        let substeps = self.spec.substeps.max(1);
        let dt_frame = 1.0 / fps;
        let dt = dt_frame / substeps as f64;

        // Configure actuators from policy action.
        let mut action_l2 = 0.0;
        for (i, act) in self.articulation.actuators.iter_mut().enumerate() {
            let cmd = action.values.get(i).copied().unwrap_or(0.0);
            let cmd = if cmd.is_finite() { cmd } else { 0.0 };
            action_l2 += cmd * cmd;
            match self.spec.action_mode {
                ActionMode::PdTarget { kp, kd, max_effort } => {
                    act.kp = kp * self.stiffness_scale;
                    act.kd = kd * self.stiffness_scale.sqrt();
                    act.target_q = cmd;
                    act.target_qd = 0.0;
                    act.feedforward_tau = 0.0;
                    act.max_effort = max_effort;
                }
                ActionMode::Torque { max_effort } => {
                    act.kp = 0.0;
                    act.kd = 0.0;
                    act.target_q = 0.0;
                    act.target_qd = 0.0;
                    act.feedforward_tau = cmd;
                    act.max_effort = max_effort;
                }
            }
        }
        action_l2 = action_l2.sqrt();

        let ground = [Collider::Plane {
            normal: [0.0, 1.0, 0.0],
            offset: self.spec.ground_y,
        }];
        let g = self.spec.gravity;
        let field_kernel = self.field_kernel.clone();
        let field_params = self.spec.field_params;
        if let Some(mut world) = self.multiphysics.take() {
            let art = std::mem::replace(
                &mut self.articulation,
                ArticulationState::new(self.base_skeleton.clone(), ArticulationConfig::default()),
            );
            let props = std::mem::take(&mut self.props);
            world.articulations.clear();
            world.articulations.push(art);
            world.rigid_bodies = props;
            world.gravity = g;

            let mut step_err: Option<EngineError> = None;
            for sub in 0..substeps {
                if let Some(ref kernel) = field_kernel {
                    let t_sec = (self.time_sec + sub as f64 * dt) as f32;
                    kernel.apply_to_rigids(&mut world.rigid_bodies, field_params, t_sec, dt);
                    if let Some(ref mut mpm) = world.mpm {
                        kernel.apply_to_mpm(mpm, field_params, t_sec, dt);
                    }
                    if let Some(ref mut fluid) = world.fluid {
                        kernel.apply_to_fluid(fluid, field_params, t_sec, dt as f32);
                    }
                }
                match world.step(dt) {
                    Ok(rep) => {
                        self.last_momentum_residual =
                            self.last_momentum_residual.max(rep.mpm_momentum_residual);
                    }
                    Err(e) => {
                        step_err = Some(EngineError::msg(format!("env multiphysics step: {e}")));
                        break;
                    }
                }
            }
            if step_err.is_none()
                && self.spec.transport.enable_multi_scatter_volume
                && let Some(ref mut fluid) = world.fluid
            {
                let _ = crate::volume::apply_fluid_rhd_step(
                    fluid,
                    self.light_dir,
                    self.spec.light_color,
                    self.light_intensity,
                    self.spec.ambient,
                    dt_frame,
                );
            }
            if let Some(art_back) = world.articulations.pop() {
                self.articulation = art_back;
            }
            self.props = std::mem::take(&mut world.rigid_bodies);
            self.multiphysics = Some(world);
            if let Some(err) = step_err {
                return Err(err);
            }
        } else {
            for sub in 0..substeps {
                // Advance articulation (two-way contact impulse exchange with `self.props`).
                self.articulation.step(dt, &ground, &mut self.props);

                if let Some(ref kernel) = field_kernel {
                    let t_sec = (self.time_sec + sub as f64 * dt) as f32;
                    kernel.apply_to_rigids(&mut self.props, field_params, t_sec, dt);
                }

                // Full XPBD rigid-body contact + Coulomb friction + rotational dynamics for props.
                let _ = kerf_sim::step_rigid_bodies_xpbd(&mut self.props, &ground, g, dt, 2);
            }
        }

        self.step_index += 1;
        self.time_sec = self.step_index as f64 * dt_frame;
        self.bvh_cache.invalidate();

        let min_prop_y = self
            .props
            .iter()
            .map(|b| b.pose.trans[1])
            .fold(f64::INFINITY, f64::min);
        let min_prop_y = if min_prop_y.is_finite() {
            min_prop_y
        } else {
            self.spec.ground_y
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
            let reading = rig.sample(
                self,
                dt_frame,
                parse_foley_material(&self.spec.foley_material),
            );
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

    /// Recorded physics-synchronized [`kerf_audio::foley::FoleyEvent`] stream for this episode.
    pub fn foley_events(&self) -> &[kerf_audio::foley::FoleyEvent] {
        self.sensor_rig
            .as_ref()
            .map_or(&[], crate::sensors_foley::MultimodalSensorRig::foley_events)
    }

    /// Serialize accumulated contact foley events as a JSON array ready to bind directly onto
    /// a `.kerf` timeline `gen=audio.foley@1` clip (`events="..."` or JSON sidecar).
    pub fn export_foley_events_json(&self) -> Result<String> {
        serde_json::to_string(self.foley_events())
            .map_err(|e| EngineError::msg(format!("serializing env foley events: {e}")))
    }

    /// Synthesize accumulated physics-synchronized 48 kHz stereo modal foley audio for the current
    /// episode through the scene's shared [`TriangleBvh`] acoustic transfer operator as 16-bit PCM
    /// WAV bytes (returns `None` when `record_foley` is disabled and no sensors are attached).
    pub fn render_foley_wav(&self) -> Option<Vec<u8>> {
        let rig = self.sensor_rig.as_ref()?;
        let duration = self.time_sec.max(0.25) + 0.35;
        Some(rig.render_spatial_foley_wav(self, 0, duration))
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
        } else {
            self.spec.ground_y
        };
        (ee, goal_dist, contacts, min_prop_y)
    }

    /// Collect ONE canonical posed triangle soup (`positions`, `prev_positions`, `rest_positions`,
    /// `triangles`, `tri_normals`, `tri_colors`, `tri_entity_ids`, `tri_materials`) spanning the
    /// articulated robot, dynamic/static props, coupled cloth, Cosserat rods, and MPM particles.
    ///
    /// Shared identically across optical multi-view AOVs, BVH LiDAR, and 4D acoustic transfer.
    fn build_scene_soup(&self) -> Result<SceneMeshSoup> {
        let mut soup = SceneMeshSoup::default();
        let fps = if self.spec.fps.is_finite() && self.spec.fps > 0.0 {
            self.spec.fps
        } else {
            24.0
        };
        let dt_frame = 1.0 / fps;

        // 1. Articulated robot mesh deformed by current & previous joint poses.
        if self.rest_robot_geo.point_count() > 0 {
            let cur_robot = self
                .articulation
                .skeleton
                .skin_geo_dqs(&self.rest_robot_geo, &self.articulation.q)
                .map_err(|e| EngineError::msg(format!("skinning env robot geo: {e}")))?;
            let rest_world = self.articulation.skeleton.rest_world_poses();
            let cur_world = self.articulation.link_poses();
            let prev_world = &self.prev_link_poses;
            let joint_attr = match self.rest_robot_geo.point_attrs.get("joint_index") {
                Some(AttrColumn::Int(v)) => Some(v),
                _ => None,
            };
            let color_attr = match self.rest_robot_geo.point_attrs.get("Cd") {
                Some(AttrColumn::Vec3(v)) => Some(v),
                _ => None,
            };

            let base_pt = soup.positions.len() as u32;
            for (pt, &pos) in cur_robot.positions.iter().enumerate() {
                let p_cur = self.articulation.base_pose.apply_point(pos);
                soup.positions.push(p_cur);
                let ji = joint_attr
                    .and_then(|c| c.get(pt).copied())
                    .unwrap_or(0)
                    .max(0) as usize;
                let p_prev =
                    if ji < cur_world.len() && ji < prev_world.len() && ji < rest_world.len() {
                        let p_local = cur_world[ji].inverse().apply_point(p_cur);
                        prev_world[ji].apply_point(p_local)
                    } else {
                        p_cur
                    };
                soup.prev_positions.push(p_prev);
                soup.rest_positions.push(
                    self.rest_robot_geo
                        .positions
                        .get(pt)
                        .copied()
                        .unwrap_or(p_cur),
                );
            }

            for tri in cur_robot.triangulate_point_indices() {
                let a = tri[0] as usize;
                let b = tri[1] as usize;
                let c = tri[2] as usize;
                let p0 = soup.positions[base_pt as usize + a];
                let p1 = soup.positions[base_pt as usize + b];
                let p2 = soup.positions[base_pt as usize + c];
                let n = normalize_or(cross3(sub3(p1, p0), sub3(p2, p0)), [0.0, 1.0, 0.0]);
                let ji = joint_attr
                    .and_then(|col| col.get(a).copied())
                    .unwrap_or(0)
                    .max(0) as u32;
                let rgb = color_attr
                    .and_then(|col| col.get(a).copied())
                    .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
                    .unwrap_or([0.52, 0.58, 0.66]);
                soup.triangles
                    .push([base_pt + tri[0], base_pt + tri[1], base_pt + tri[2]]);
                soup.tri_normals.push(n);
                soup.tri_colors.push(rgb);
                soup.tri_entity_ids.push(2 + ji);
                soup.tri_materials
                    .push(kerf_geom::acoustics::AcousticMaterial::METAL);
                let mut sm = crate::transport::SurfaceMaterial::from_albedo(rgb);
                sm.roughness = 0.32;
                sm.metallic = 0.65;
                soup.tri_surface_materials.push(sm);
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
                .map(|p| kerf_geom::acoustics::AcousticMaterial::from_name(&p.acoustic_material))
                .unwrap_or(kerf_geom::acoustics::AcousticMaterial::CONCRETE);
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

        // 3. Coupled continuum & slender substrates (Cloth, Cosserat rods, MPM particles).
        if let Some(ref mp) = self.multiphysics {
            // 3a. Coupled DEC cloth mesh (`entity_id = 7000`).
            if let Some((ref spec, ref state)) = mp.cloth {
                let base_pt = soup.positions.len() as u32;
                let rest = spec.rest_positions();
                for (vi, (&p, &v)) in state
                    .positions
                    .iter()
                    .zip(state.velocities.iter())
                    .enumerate()
                {
                    soup.positions.push(p);
                    soup.prev_positions.push(sub3(p, mul3(v, dt_frame)));
                    soup.rest_positions.push(rest.get(vi).copied().unwrap_or(p));
                }
                let mut cloth_mat =
                    crate::transport::SurfaceMaterial::from_albedo([0.82, 0.76, 0.68]);
                cloth_mat.roughness = 0.85;
                for &tri in spec.triangles() {
                    let p0 = soup.positions[base_pt as usize + tri[0] as usize];
                    let p1 = soup.positions[base_pt as usize + tri[1] as usize];
                    let p2 = soup.positions[base_pt as usize + tri[2] as usize];
                    let n = normalize_or(cross3(sub3(p1, p0), sub3(p2, p0)), [0.0, 1.0, 0.0]);
                    soup.triangles
                        .push([base_pt + tri[0], base_pt + tri[1], base_pt + tri[2]]);
                    soup.tri_normals.push(n);
                    soup.tri_colors.push([0.82, 0.76, 0.68]);
                    soup.tri_entity_ids.push(7000);
                    soup.tri_materials
                        .push(kerf_geom::acoustics::AcousticMaterial::FABRIC);
                    soup.tri_surface_materials.push(cloth_mat);
                }
            }

            // 3b. Cosserat rods (`entity_id = 7500 + ri`) tessellated into closed 4-sided tubes.
            for (ri, rod) in mp.rods.iter().enumerate() {
                let rad = rod.config.radius.max(0.008);
                let eid = 7500 + ri as u32;
                let color = [0.88f32, 0.62, 0.24];
                let mut rod_mat = crate::transport::SurfaceMaterial::from_albedo(color);
                rod_mat.roughness = 0.55;
                for seg in 0..rod.positions.len().saturating_sub(1) {
                    let a = rod.positions[seg];
                    let b = rod.positions[seg + 1];
                    let va = rod.velocities.get(seg).copied().unwrap_or([0.0; 3]);
                    let vb = rod.velocities.get(seg + 1).copied().unwrap_or([0.0; 3]);
                    let a_prev = sub3(a, mul3(va, dt_frame));
                    let b_prev = sub3(b, mul3(vb, dt_frame));
                    let tangent = normalize_or(sub3(b, a), [0.0, 1.0, 0.0]);
                    let ref_up = if tangent[1].abs() < 0.9 {
                        [0.0, 1.0, 0.0]
                    } else {
                        [1.0, 0.0, 0.0]
                    };
                    let u_ax = normalize_or(cross3(tangent, ref_up), [1.0, 0.0, 0.0]);
                    let v_ax = cross3(tangent, u_ax);
                    let ring_offs = [
                        mul3(u_ax, rad),
                        mul3(v_ax, rad),
                        mul3(u_ax, -rad),
                        mul3(v_ax, -rad),
                    ];
                    let base = soup.positions.len() as u32;
                    let s0 = seg as f64 * rad * 2.0;
                    let s1 = (seg + 1) as f64 * rad * 2.0;
                    for (k, &off) in ring_offs.iter().enumerate() {
                        let ang = (k as f64) * std::f64::consts::FRAC_PI_2;
                        soup.positions.push(add3(a, off));
                        soup.prev_positions.push(add3(a_prev, off));
                        soup.rest_positions
                            .push([rad * ang.cos(), s0, rad * ang.sin()]);
                    }
                    for (k, &off) in ring_offs.iter().enumerate() {
                        let ang = (k as f64) * std::f64::consts::FRAC_PI_2;
                        soup.positions.push(add3(b, off));
                        soup.prev_positions.push(add3(b_prev, off));
                        soup.rest_positions
                            .push([rad * ang.cos(), s1, rad * ang.sin()]);
                    }
                    for k in 0..4u32 {
                        let kn = (k + 1) & 3;
                        let q = [
                            [base + k, base + kn, base + 4 + kn],
                            [base + k, base + 4 + kn, base + 4 + k],
                        ];
                        for tri in q {
                            let p0 = soup.positions[tri[0] as usize];
                            let p1 = soup.positions[tri[1] as usize];
                            let p2 = soup.positions[tri[2] as usize];
                            let n =
                                normalize_or(cross3(sub3(p1, p0), sub3(p2, p0)), [0.0, 1.0, 0.0]);
                            soup.triangles.push(tri);
                            soup.tri_normals.push(n);
                            soup.tri_colors.push(color);
                            soup.tri_entity_ids.push(eid);
                            soup.tri_materials
                                .push(kerf_geom::acoustics::AcousticMaterial::FABRIC);
                            soup.tri_surface_materials.push(rod_mat);
                        }
                    }
                }
            }

            // 3c. MPM continuum particles (`entity_id = 8000`) tessellated as octahedral surface proxies.
            if let Some(ref mpm) = mp.mpm {
                let particles = mpm.particles();
                if !particles.is_empty() {
                    let stride = (particles.len() / 2048).max(1);
                    let r = (mpm.config().voxel_size * 0.45).max(0.015);
                    let color = match mpm.config().material {
                        MpmMaterial::Liquid { .. } => [0.22f32, 0.54, 0.86],
                        MpmMaterial::Snow { .. } => [0.92f32, 0.94, 0.97],
                        MpmMaterial::NeoHookean { .. } => [0.82f32, 0.34, 0.48],
                        MpmMaterial::Sand { .. } => [0.84f32, 0.72, 0.46],
                        MpmMaterial::Metal { .. } => [0.74f32, 0.76, 0.80],
                    };
                    let mat = match mpm.config().material {
                        MpmMaterial::Liquid { .. } => kerf_geom::acoustics::AcousticMaterial::GLASS,
                        _ => kerf_geom::acoustics::AcousticMaterial::WOOD,
                    };
                    let mut mpm_surf = crate::transport::SurfaceMaterial::from_albedo(color);
                    match mpm.config().material {
                        MpmMaterial::Liquid { .. } => {
                            mpm_surf.roughness = 0.08;
                            mpm_surf.transmission = 0.75;
                            mpm_surf.ior = 1.333;
                        }
                        MpmMaterial::Metal { .. } => {
                            mpm_surf.roughness = 0.22;
                            mpm_surf.metallic = 0.9;
                        }
                        MpmMaterial::Snow { .. } => {
                            mpm_surf.roughness = 0.85;
                            mpm_surf.sss_mfp = [0.025, 0.028, 0.032];
                        }
                        _ => {
                            mpm_surf.roughness = 0.55;
                        }
                    }
                    const OCT_VERTS: [[f64; 3]; 6] = [
                        [1.0, 0.0, 0.0],
                        [-1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, -1.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, 0.0, -1.0],
                    ];
                    const OCT_FACES: [[u32; 3]; 8] = [
                        [2, 4, 0],
                        [2, 1, 4],
                        [2, 5, 1],
                        [2, 0, 5],
                        [3, 0, 4],
                        [3, 4, 1],
                        [3, 1, 5],
                        [3, 5, 0],
                    ];
                    for p in particles.iter().step_by(stride) {
                        let p_prev = sub3(p.pos, mul3(p.vel, dt_frame));
                        let base = soup.positions.len() as u32;
                        for v in OCT_VERTS {
                            let off = mul3(v, r);
                            soup.positions.push(add3(p.pos, off));
                            soup.prev_positions.push(add3(p_prev, off));
                            soup.rest_positions.push(off);
                        }
                        for [a, b, c] in OCT_FACES {
                            let tri = [base + a, base + b, base + c];
                            let p0 = soup.positions[tri[0] as usize];
                            let p1 = soup.positions[tri[1] as usize];
                            let p2 = soup.positions[tri[2] as usize];
                            let n =
                                normalize_or(cross3(sub3(p1, p0), sub3(p2, p0)), [0.0, 1.0, 0.0]);
                            soup.triangles.push(tri);
                            soup.tri_normals.push(n);
                            soup.tri_colors.push(color);
                            soup.tri_entity_ids.push(8000);
                            soup.tri_materials.push(mat);
                            soup.tri_surface_materials.push(mpm_surf);
                        }
                    }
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
        AcousticBvhMesh {
            bvh,
            normals: soup.tri_normals,
            materials: soup.tri_materials,
            entity_ids: soup.tri_entity_ids,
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

    fn resolved_acoustic_sources_and_listener(
        &self,
        camera_idx: usize,
    ) -> (
        kerf_geom::acoustics::AcousticListener,
        Vec<(kerf_audio::SpatialAudioSource, Option<u32>)>,
    ) {
        let cam_poses = self.resolved_camera_poses();
        let listener_pose = cam_poses.get(camera_idx).copied().unwrap_or(Se3::IDENTITY);
        let prev_cam_pose = self
            .prev_cam_poses
            .get(camera_idx)
            .copied()
            .unwrap_or(listener_pose);
        let fps = if self.spec.fps.is_finite() && self.spec.fps > 0.0 {
            self.spec.fps
        } else {
            24.0
        };
        let listener_vel = mul3(sub3(listener_pose.trans, prev_cam_pose.trans), fps);
        let listener = kerf_geom::acoustics::AcousticListener::new(listener_pose, listener_vel);

        let mut sources =
            Vec::with_capacity(self.spec.acoustic_emitters.len() + self.props.len() + 1);
        // 1. Explicit 3D acoustic emitters (alarms, speakers, off-camera machines behind walls).
        for em in &self.spec.acoustic_emitters {
            sources.push((
                kerf_audio::SpatialAudioSource {
                    id: em.id.clone(),
                    position: em.position,
                    velocity: em.velocity,
                    gain: em.gain.clamp(0.0, 4.0) as f32,
                    directivity: em.directivity.clamp(0.0, 1.0) as f32,
                    freq_hz: em.freq_hz,
                },
                None,
            ));
        }
        // 2. Dynamic props only (static zero-inverse-mass walls/obstacles act purely as acoustic
        //    occluders/reflectors, not sound emitters; skip each prop's own entity_id so its shell
        //    does not self-occlude).
        for (i, body) in self.props.iter().enumerate() {
            if body.inv_mass <= 0.0 {
                continue;
            }
            let speed = len3(body.twist.v);
            let name = self
                .spec
                .props
                .get(i)
                .map_or_else(|| format!("prop_{i}"), |p| p.name.clone());
            let eid = self.prop_ids.get(i).copied().unwrap_or(1000 + i as u32);
            sources.push((
                kerf_audio::SpatialAudioSource {
                    id: name,
                    position: body.pose.trans,
                    velocity: body.twist.v,
                    gain: (0.15 + 0.35 * speed).min(1.0) as f32,
                    directivity: 0.25,
                    freq_hz: None,
                },
                Some(eid),
            ));
        }
        // 3. Robot end-effector (skipping its own link entity_id).
        if let Some(ee) = self.articulation.link_poses().last() {
            let prev = self.prev_link_poses.last().copied().unwrap_or(*ee);
            let vel = mul3(sub3(ee.trans, prev.trans), fps);
            let speed = len3(vel);
            let ee_eid = 2 + self.articulation.link_poses().len().saturating_sub(1) as u32;
            sources.push((
                kerf_audio::SpatialAudioSource {
                    id: format!("{}_ee", self.spec.name),
                    position: ee.trans,
                    velocity: vel,
                    gain: (0.1 + 0.3 * speed).min(1.0) as f32,
                    directivity: 0.2,
                    freq_hz: None,
                },
                Some(ee_eid),
            ));
        }
        (listener, sources)
    }

    fn solve_acoustic_frame_transfers(
        &self,
        camera_idx: usize,
    ) -> (
        kerf_geom::acoustics::AcousticListener,
        Vec<kerf_audio::SpatialAudioSource>,
        Vec<kerf_geom::acoustics::AcousticTransfer>,
    ) {
        let mesh = self.cached_acoustic_bvh_mesh();
        let mut scene = kerf_geom::acoustics::AcousticScene::new(&mesh.bvh, &mesh.normals);
        if !mesh.materials.is_empty() {
            scene.tri_materials = Some(&mesh.materials);
        }
        if !mesh.entity_ids.is_empty() {
            scene.tri_entity_ids = Some(&mesh.entity_ids);
        }
        scene.ground_y = Some(self.spec.ground_y);

        let arc_cfg = kerf_geom::acoustics::AcousticRadianceCascadeConfig {
            max_taps: 8,
            ..Default::default()
        };
        let (listener, raw_sources) = self.resolved_acoustic_sources_and_listener(camera_idx);
        let mut sources = Vec::with_capacity(raw_sources.len());
        let mut transfers = Vec::with_capacity(raw_sources.len());
        for (src, ignore_eid) in raw_sources {
            let emitter = kerf_geom::acoustics::AcousticEmitter {
                id: src.id.clone(),
                position: src.position,
                velocity: src.velocity,
                forward: [0.0, 0.0, 1.0],
                directivity: f64::from(src.directivity),
                gain: f64::from(src.gain),
                entity_id: ignore_eid,
            };
            let mut tr = kerf_geom::acoustics::solve_acoustic_transfer(&scene, &emitter, &listener);
            if !mesh.normals.is_empty() {
                let arc = kerf_geom::acoustics::solve_acoustic_radiance_cascade(
                    &scene, &emitter, listener, &arc_cfg,
                );
                for tap in arc.early_taps {
                    if tr.early_reflections.len() >= 24 {
                        break;
                    }
                    if !tr
                        .early_reflections
                        .iter()
                        .any(|e| (e.delay_sec - tap.delay_sec).abs() < 1.5e-3)
                    {
                        tr.early_reflections.push(tap);
                    }
                }
                tr.early_reflections
                    .sort_by(|a, b| a.delay_sec.total_cmp(&b.delay_sec));
            }
            transfers.push(tr);
            sources.push(src);
        }
        (listener, sources, transfers)
    }

    /// Solve 4D BVH [`kerf_geom::acoustics::AcousticTransfer`] packets (occlusion, low-pass cutoff,
    /// Doppler, deterministic ARC early reflections, Eyring RT60) for every source heard by `camera_idx`.
    pub fn solve_acoustic_transfers(
        &self,
        camera_idx: usize,
    ) -> Vec<kerf_geom::acoustics::AcousticTransfer> {
        self.solve_acoustic_frame_transfers(camera_idx).2
    }

    /// Build a 4D [`kerf_audio::AcousticFrameRequest`] coupling camera `camera_idx`'s exact `Se3`
    /// listener pose and the scene's shared [`TriangleBvh`] + Track 23 ARC acoustic transfers
    /// to every emitter, dynamic prop, and robot end-effector.
    pub fn spatial_audio_request(
        &self,
        camera_idx: usize,
        sample_rate: u32,
        num_samples: usize,
    ) -> kerf_audio::AcousticFrameRequest {
        let (listener, sources, transfers) = self.solve_acoustic_frame_transfers(camera_idx);
        kerf_audio::AcousticFrameRequest {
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

    /// Render a 4D camera-coupled stereo acoustic frame using `oracle` (defaulting to the
    /// deterministic zero-model [`kerf_audio::SpatialFoleyAudioOracle`]) with full scene
    /// [`TriangleBvh`] occlusion, early reflections, and Eyring reverb.
    pub fn render_spatial_audio(
        &self,
        camera_idx: usize,
        sample_rate: u32,
        num_samples: usize,
        oracle: Option<&dyn kerf_audio::AudioOracle>,
    ) -> Result<kerf_audio::AcousticFrame> {
        let req = self.spatial_audio_request(camera_idx, sample_rate, num_samples);
        let ctx = kerf_audio::AudioContext::default();
        let fallback_oracle;
        let active: &dyn kerf_audio::AudioOracle = match oracle {
            Some(o) => o,
            None => {
                fallback_oracle = kerf_audio::SpatialFoleyAudioOracle::new();
                &fallback_oracle
            }
        };
        active
            .render_spatial_audio(&req, &ctx)
            .map_err(|e| EngineError::msg(format!("spatial audio renderer failed: {e}")))
    }

    /// Resolve world-space camera poses (applying mount link transform + domain randomization jitter).
    pub fn resolved_camera_poses(&self) -> Vec<Se3> {
        self.spec
            .cameras
            .iter()
            .enumerate()
            .map(|(i, cam)| {
                let jitter = self.camera_offsets.get(i).copied().unwrap_or([0.0; 3]);
                if let Some(link_idx) = cam.mount_link
                    && let Some(link_pose) = self.articulation.link_poses().get(link_idx)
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
        let light_dir = self.light_dir;
        let light_col = [
            (self.spec.light_color[0] * self.light_intensity) as f32,
            (self.spec.light_color[1] * self.light_intensity) as f32,
            (self.spec.light_color[2] * self.light_intensity) as f32,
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

        let fluid_volumes = self.multiphysics.as_ref().and_then(|mp| {
            let fluid = mp.fluid.as_ref()?;
            let (rho, temp) = fluid.extract_sparse_volumes(1e-3);
            (rho.active_block_count() > 0 || temp.active_block_count() > 0).then_some((rho, temp))
        });

        let mut frames = Vec::with_capacity(self.spec.cameras.len());
        for (ci, cam) in self.spec.cameras.iter().enumerate() {
            let w = cam.width.max(1);
            let h = cam.height.max(1);
            let n_px = (w as usize) * (h as usize);
            let pose = cam_poses[ci];
            let prev_pose = self.prev_cam_poses.get(ci).copied().unwrap_or(pose);
            let prev_inv = prev_pose.inverse();
            let fov_rad = cam.fov_y_deg.clamp(5.0, 160.0).to_radians();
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
                    fov_y_deg: cam.fov_y_deg,
                    pose,
                    prev_pose,
                },
            };

            let (
                mut rgb,
                mut depth,
                mut normals_cam,
                mut motion_bwd,
                mut world_xyz,
                mut canonical_xyz,
                mut entity_id,
                indirect_diffuse,
                indirect_specular,
                sss_radiance,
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
                    gpu_out.depth,
                    normals,
                    flow,
                    gpu_out.world_xyz,
                    canonical,
                    gpu_out.entity_id,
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
                        fov_y_deg: cam.fov_y_deg,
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
                    out.depth,
                    out.normals_cam,
                    out.motion_bwd,
                    out.world_xyz,
                    out.canonical_xyz,
                    out.entity_id,
                    ind_d,
                    ind_s,
                    sss_r,
                )
            };

            let mut volume_radiance: Option<Vec<f32>> = None;

            // Z-composite unified sparse volumetric fluid/smoke/fire radiance over the camera AOV
            // frame using the same GPU/CPU DDA + Volumetric RC-DSA raymarcher (`render_sparse_volume_exr`).
            if let Some((ref rho, ref temp)) = fluid_volumes {
                let vol_exr = crate::volume::render_camera_fluid_volume(
                    &crate::volume::EnvFluidVolumeInput {
                        rho,
                        temp,
                        fluid: self.multiphysics.as_ref().and_then(|mp| mp.fluid.as_ref()),
                        width: w,
                        height: h,
                        pose,
                        fov_y_deg: cam.fov_y_deg,
                        light_dir,
                        light_col,
                        ambient: amb,
                        multi_scatter: tcfg.enable_multi_scatter_volume,
                    },
                );
                if let (Some(vr), Some(vg), Some(vb), Some(va), Some(vz)) = (
                    vol_exr.channels.get("R"),
                    vol_exr.channels.get("G"),
                    vol_exr.channels.get("B"),
                    vol_exr.channels.get("A"),
                    vol_exr.channels.get("depth.Z"),
                ) {
                    let mut vol_buf = tcfg.emit_decomposed_aovs.then(|| vec![0.0f32; n_px * 3]);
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
                            if let Some(ref mut vb_out) = vol_buf {
                                vb_out[3 * idx] = vr[idx];
                                vb_out[3 * idx + 1] = vg[idx];
                                vb_out[3 * idx + 2] = vb[idx];
                            }
                            if alpha > 0.5 && visible {
                                depth[idx] = vz_i;
                                entity_id[idx] = 9000; // fluid volume entity class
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
                    volume_radiance = vol_buf;
                }
            }

            let (_, raw_sources) = self.resolved_acoustic_sources_and_listener(ci);
            let audio_sources: Vec<AudioSource> = raw_sources
                .into_iter()
                .map(|(src, inst_id)| AudioSource {
                    inst_id,
                    position_m: src.position,
                })
                .collect();

            frames.push(CameraAovFrame {
                camera_name: cam.name.clone(),
                width: w,
                height: h,
                camera_pose: pose,
                fov_y_deg: cam.fov_y_deg,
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
                indirect_diffuse,
                indirect_specular,
                volume_radiance,
                sss_radiance,
            });
        }
        Ok(frames)
    }

    fn world_to_canonical_for_entity(&self, entity_id: u32, p_world: [f64; 3]) -> [f64; 3] {
        if (2..1000).contains(&entity_id) {
            let ji = (entity_id - 2) as usize;
            if let Some(pose) = self.articulation.link_poses().get(ji) {
                return pose.inverse().apply_point(p_world);
            }
        }
        if let Some(pi) = self.prop_ids.iter().position(|&id| id == entity_id)
            && let Some(body) = self.props.get(pi)
        {
            return body.pose.inverse().apply_point(p_world);
        }
        p_world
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
            let (mpm_particle_count, mpm_center_of_mass) = match &world.mpm {
                Some(mpm) if !mpm.particles().is_empty() => {
                    let st = mpm.stats(0);
                    (st.particle_count, Some(st.center_of_mass))
                }
                _ => (0, None),
            };
            let fluid_active_blocks = world
                .fluid
                .as_ref()
                .map_or(0, |f| f.extract_sparse_volumes(1e-3).0.active_block_count());
            let rod_tip_positions = world
                .rods
                .iter()
                .filter_map(|r| r.positions.last().copied())
                .collect();
            MultiphysicsSummary {
                mpm_particle_count,
                mpm_center_of_mass,
                fluid_active_blocks,
                rod_tip_positions,
                last_momentum_residual: self.last_momentum_residual,
            }
        });
        EnvObservation {
            step: self.step_index,
            time_sec: self.time_sec,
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

/// Internal canonical triangle soup produced once by [`SimEnv::build_scene_soup`] and shared
/// across optical multi-view AOVs, BVH LiDAR, and 4D acoustics.
#[derive(Clone, Debug, Default)]
struct SceneMeshSoup {
    positions: Vec<[f64; 3]>,
    prev_positions: Vec<[f64; 3]>,
    rest_positions: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    tri_normals: Vec<[f64; 3]>,
    tri_colors: Vec<[f32; 3]>,
    tri_surface_materials: Vec<crate::transport::SurfaceMaterial>,
    tri_entity_ids: Vec<u32>,
    tri_materials: Vec<kerf_geom::acoustics::AcousticMaterial>,
}

/// Shared posed [`UnifiedLBVH`] geometry + acoustic material metadata built once per scene frame
/// for optical rendering, LiDAR, and 4D acoustics.
#[derive(Clone, Debug)]
pub struct AcousticBvhMesh {
    pub bvh: TriangleBvh,
    pub normals: Vec<[f64; 3]>,
    pub materials: Vec<kerf_geom::acoustics::AcousticMaterial>,
    pub entity_ids: Vec<u32>,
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

    /// Synchronize all $B$ environments into unified 6-buffer [`kerf_sim::WorldArena`]s in
    /// parallel so downstream GPU/diffusion/logging consumers read one homogeneous state layout.
    pub fn step_arenas_batched(&self) -> Vec<kerf_sim::WorldArena> {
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
    ) -> Result<Vec<kerf_audio::AcousticFrame>> {
        self.envs
            .par_iter()
            .map(|env| env.render_spatial_audio(camera_idx, sample_rate, num_samples, None))
            .collect()
    }
}

/// Built-in deterministic rollout policies for headless batch dataset generation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BatchPolicySpec {
    Zero,
    PdTargetTrack { target_q: Vec<f64> },
    SinusoidalWave { amplitude: f64, frequency_hz: f64 },
    Scripted { actions: Vec<Vec<f64>> },
}

/// Declarative headless batch dataset export request (`kerf scene`, `op: "dataset_export"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetExportRequest {
    pub env: EnvSpec,
    #[serde(default)]
    pub randomization: DomainRandomizationSpec,
    pub episodes: usize,
    pub steps_per_episode: usize,
    #[serde(default)]
    pub base_seed: u64,
    pub policy: BatchPolicySpec,
    pub output_dir: PathBuf,
    #[serde(default = "default_true")]
    pub write_exr: bool,
    #[serde(default = "default_true")]
    pub write_kpb2: bool,
    #[serde(default = "default_true")]
    pub write_foley_wav: bool,
}

/// Summary of one exported episode (also written as one line in `meta/episodes.jsonl`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeExportSummary {
    pub episode_index: usize,
    pub seed: u64,
    pub steps: usize,
    pub trajectory_path: String,
    pub kpb2_paths: Vec<String>,
    pub exr_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foley_wav_path: Option<String>,
    pub randomization: SampledRandomization,
    pub diffusion: DiffusionMetadata,
}

/// Summary returned by [`export_dataset_batch`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetExportReport {
    pub output_dir: PathBuf,
    pub episodes: usize,
    pub total_frames: usize,
    pub info_path: PathBuf,
    pub episodes_meta_path: PathBuf,
    pub summaries: Vec<EpisodeExportSummary>,
}

/// Run `req.episodes` domain-randomized rollouts in parallel with Rayon (headless, zero UI),
/// writing LeRobot/RLDS-compatible JSONL trajectories, ACEScg multi-AOV `.exr` frames,
/// Posterior v2 `.kpb2` bundles with diffusion guide metadata, non-visual sensor traces, and
/// physics-synchronized 48 kHz stereo modal foley `.wav` tracks.
pub fn export_dataset_batch(
    req: &DatasetExportRequest,
    base_dir: &Path,
) -> Result<DatasetExportReport> {
    let episodes = req.episodes.max(1);
    let steps = req.steps_per_episode.max(1);
    let out_root = base_dir.join(&req.output_dir);
    std::fs::create_dir_all(out_root.join("meta"))
        .map_err(|e| EngineError::msg(format!("creating dataset meta dir: {e}")))?;
    std::fs::create_dir_all(out_root.join("data"))
        .map_err(|e| EngineError::msg(format!("creating dataset data dir: {e}")))?;
    if req.write_kpb2 {
        std::fs::create_dir_all(out_root.join("kpb2"))
            .map_err(|e| EngineError::msg(format!("creating dataset kpb2 dir: {e}")))?;
    }
    let emit_foley = req.write_foley_wav && (req.env.record_foley || !req.env.sensors.is_empty());
    if emit_foley {
        std::fs::create_dir_all(out_root.join("audio"))
            .map_err(|e| EngineError::msg(format!("creating dataset audio dir: {e}")))?;
    }

    // Validate template env once before fanning out across Rayon worker threads.
    let template_env = SimEnv::new(req.env.clone())?;
    let n_dof = template_env.articulation.q.len();

    let ep_results: Vec<Result<EpisodeExportSummary>> = (0..episodes)
        .into_par_iter()
        .map(|ep| {
            let ep_seed = req
                .base_seed
                .wrapping_add((ep as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut env = template_env.clone();
            env.spec.max_steps = steps;
            let _init_obs = env.reset(ep_seed, Some(&req.randomization))?;

            let n_cams = env.spec.cameras.len();
            let mut cam_histories: Vec<Vec<CameraAovFrame>> =
                (0..n_cams).map(|_| Vec::with_capacity(steps)).collect();
            let mut exr_count = 0usize;
            let ep_aov_dir = out_root.join(format!("aovs/episode_{ep:06}"));
            if req.write_exr && n_cams > 0 {
                std::fs::create_dir_all(&ep_aov_dir)
                    .map_err(|e| EngineError::msg(format!("creating episode aov dir: {e}")))?;
            }

            let mut jsonl_lines = String::with_capacity(steps * 256);

            for step_i in 0..steps {
                let action_vals =
                    eval_batch_policy(&req.policy, n_dof, step_i, env.time_sec, ep_seed);
                let action = EnvAction {
                    values: action_vals,
                };
                let step_res = env.step(&action)?;

                let aovs = if n_cams > 0 && (req.write_exr || req.write_kpb2) {
                    env.render_multiview_aovs()?
                } else {
                    Vec::new()
                };

                let mut exr_rel_paths = Vec::new();
                for (ci, frame) in aovs.iter().enumerate() {
                    if req.write_exr {
                        let rel =
                            format!("aovs/episode_{ep:06}/{}_{step_i:04}.exr", frame.camera_name);
                        let bytes = frame.to_exr_bytes()?;
                        std::fs::write(out_root.join(&rel), bytes)
                            .map_err(|e| EngineError::msg(format!("writing EXR `{rel}`: {e}")))?;
                        exr_rel_paths.push(rel);
                        exr_count += 1;
                    }
                    if req.write_kpb2 {
                        cam_histories[ci].push(frame.clone());
                    }
                }

                // Timestamp-aligned LeRobot / RLDS-compatible JSONL step record.
                let mut state_vec =
                    Vec::with_capacity(step_res.obs.q.len() + step_res.obs.qd.len());
                state_vec.extend_from_slice(&step_res.obs.q);
                state_vec.extend_from_slice(&step_res.obs.qd);
                let row = serde_json::json!({
                    "episode_index": ep,
                    "frame_index": step_i,
                    "timestamp": step_res.obs.time_sec,
                    "observation.state": state_vec,
                    "observation.q": step_res.obs.q,
                    "observation.qd": step_res.obs.qd,
                    "observation.sensors": step_res.obs.sensors,
                    "action": action.values,
                    "link_poses_6dof": step_res.obs.link_poses,
                    "objects_6dof": step_res.obs.objects,
                    "metrics": step_res.metrics,
                    "done": step_res.done,
                    "aov_exr_paths": exr_rel_paths,
                });
                jsonl_lines.push_str(
                    &serde_json::to_string(&row).map_err(|e| {
                        EngineError::msg(format!("serializing trajectory row: {e}"))
                    })?,
                );
                jsonl_lines.push('\n');
            }

            let traj_rel = format!("data/episode_{ep:06}.jsonl");
            std::fs::write(out_root.join(&traj_rel), jsonl_lines)
                .map_err(|e| EngineError::msg(format!("writing `{traj_rel}`: {e}")))?;

            let mut kpb2_paths = Vec::new();
            if req.write_kpb2 {
                for hist in &cam_histories {
                    if hist.is_empty() {
                        continue;
                    }
                    let rel = format!("kpb2/episode_{ep:06}_{}.kpb2", hist[0].camera_name);
                    let bytes = encode_episode_kpb2(
                        hist,
                        env.spec.fps,
                        ep,
                        &env.sampled,
                        &env.spec.diffusion,
                    )?;
                    std::fs::write(out_root.join(&rel), bytes)
                        .map_err(|e| EngineError::msg(format!("writing `{rel}`: {e}")))?;
                    kpb2_paths.push(rel);
                }
            }

            let foley_wav_path = if emit_foley {
                if let Some(wav_bytes) = env.render_foley_wav() {
                    let rel = format!("audio/episode_{ep:06}.wav");
                    std::fs::write(out_root.join(&rel), wav_bytes)
                        .map_err(|e| EngineError::msg(format!("writing `{rel}`: {e}")))?;
                    Some(rel)
                } else {
                    None
                }
            } else {
                None
            };

            Ok(EpisodeExportSummary {
                episode_index: ep,
                seed: ep_seed,
                steps,
                trajectory_path: traj_rel,
                kpb2_paths,
                exr_count,
                foley_wav_path,
                randomization: env.sampled,
                diffusion: env.spec.diffusion,
            })
        })
        .collect();

    let mut summaries = Vec::with_capacity(episodes);
    for r in ep_results {
        summaries.push(r?);
    }
    summaries.sort_by_key(|s| s.episode_index);

    // Write `meta/episodes.jsonl`
    let episodes_meta_path = out_root.join("meta/episodes.jsonl");
    let mut ep_meta_buf = String::new();
    for s in &summaries {
        ep_meta_buf.push_str(
            &serde_json::to_string(s)
                .map_err(|e| EngineError::msg(format!("serializing episode summary: {e}")))?,
        );
        ep_meta_buf.push('\n');
    }
    std::fs::write(&episodes_meta_path, ep_meta_buf)
        .map_err(|e| EngineError::msg(format!("writing episodes.jsonl: {e}")))?;

    // Write LeRobot / RLDS-compatible `meta/info.json`
    let total_frames = episodes * steps;
    let info_path = out_root.join("meta/info.json");
    let info_json = serde_json::json!({
        "codebase_version": "kerf-dataset-v1",
        "compat": ["lerobot-v2", "rlds", "posterior-v2-kpb2"],
        "robot_name": req.env.name,
        "fps": req.env.fps,
        "total_episodes": episodes,
        "total_frames": total_frames,
        "dof_count": n_dof,
        "features": {
            "observation.state": { "dtype": "float64", "shape": [n_dof * 2] },
            "action": { "dtype": "float64", "shape": [n_dof] },
            "aovs": ["direct_radiance", "depth", "world_xyz", "normals_cam", "motion_bwd", "entity_id"],
        },
        "cameras": req.env.cameras.iter().map(|c| serde_json::json!({
            "name": c.name, "width": c.width, "height": c.height, "fov_y_deg": c.fov_y_deg
        })).collect::<Vec<_>>(),
        "diffusion": req.env.diffusion,
    });
    std::fs::write(
        &info_path,
        serde_json::to_string_pretty(&info_json)
            .map_err(|e| EngineError::msg(format!("serializing info.json: {e}")))?,
    )
    .map_err(|e| EngineError::msg(format!("writing info.json: {e}")))?;

    Ok(DatasetExportReport {
        output_dir: out_root,
        episodes,
        total_frames,
        info_path,
        episodes_meta_path,
        summaries,
    })
}

/// Interactive single-request closed-loop rollout spec (`kerf scene`, `op: "env_rollout"`).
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
        sampled_randomization: env.sampled,
    })
}

/// Stateful newline-delimited JSON RPC command for interactive closed-loop sessions
/// (`kpy.env.KerfEnv` persistent process or in-process Rust loop).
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

fn eval_batch_policy(
    policy: &BatchPolicySpec,
    n_dof: usize,
    step_i: usize,
    time_sec: f64,
    ep_seed: u64,
) -> Vec<f64> {
    match policy {
        BatchPolicySpec::Zero => vec![0.0; n_dof],
        BatchPolicySpec::PdTargetTrack { target_q } => (0..n_dof)
            .map(|i| target_q.get(i).copied().unwrap_or(0.0))
            .collect(),
        BatchPolicySpec::SinusoidalWave {
            amplitude,
            frequency_hz,
        } => {
            let phase = (ep_seed & 0xff) as f64 * 0.02;
            (0..n_dof)
                .map(|i| {
                    amplitude
                        * (std::f64::consts::TAU * frequency_hz * time_sec + phase + i as f64 * 0.7)
                            .sin()
                })
                .collect()
        }
        BatchPolicySpec::Scripted { actions } => actions
            .get(step_i)
            .cloned()
            .unwrap_or_else(|| vec![0.0; n_dof]),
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
    use kerf_generate_api::kpb2::{self, Kind, Kpb2Manifest};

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
            skeleton: None,
            urdf_xml: Some(TEST_ARM_URDF.into()),
            mesh_graph: None,
            base_pose: Se3::IDENTITY,
            initial_q: vec![0.0],
            props: vec![EnvPropSpec {
                name: "cube".into(),
                entity_id: 1001,
                shape: PropShapeSpec::Box {
                    half_extents: [0.1, 0.1, 0.1],
                },
                mass: 0.5,
                initial_pos: [0.5, 0.3, 0.0],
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
                imus: vec![kerf_sim::sensors::ImuSpec {
                    name: "arm_imu".into(),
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
            mpm: None,
            fluid: None,
            cloth: None,
            rods: Vec::new(),
            field_wrangle: None,
            field_params: [0.0; 8],
            acoustic_emitters: Vec::new(),
            use_hydroelastic: false,
            loop_constraints: Vec::new(),
            transport: crate::transport::TransportConfig::default(),
        }
    }

    #[test]
    fn sim_env_hydroelastic_and_closed_loop_kkt_integration() {
        let mut spec = sample_env_spec();
        spec.use_hydroelastic = true;
        spec.loop_constraints = vec![LoopConstraintSpec::Ball {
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
    fn headless_rayon_batch_dataset_exports_valid_exr_kpb2_and_jsonl() {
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
            write_kpb2: true,
            write_foley_wav: true,
        };

        let report = export_dataset_batch(&req, tmp.path()).unwrap();
        assert_eq!(report.episodes, 3);
        assert_eq!(report.total_frames, 12);
        assert!(report.info_path.is_file());
        assert!(report.episodes_meta_path.is_file());

        // Verify episode 0 trajectory JSONL (including sensors), foley WAV, EXR, and `.kpb2`!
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
        let exr = kerf_interchange::exr::read_exr(&exr_bytes).unwrap();
        assert!(exr.channels.contains_key("depth.Z"));
        assert!(exr.channels.contains_key("normal.X"));
        assert!(exr.channels.contains_key("velocity.X"));
        assert!(exr.channels.contains_key("instance_id"));

        let kpb2_path = report.output_dir.join(&ep0.kpb2_paths[0]);
        let kpb2_bytes = std::fs::read(kpb2_path).unwrap();
        let hdr = kpb2::read_header(&kpb2_bytes).unwrap();
        assert_eq!(hdr.kind, Kind::File);
        let parsed_kpb2 = kpb2::Container::parse(&kpb2_bytes, Kind::File).unwrap();
        parsed_kpb2.verify_hashes().unwrap();
        let manifest: Kpb2Manifest = parsed_kpb2
            .manifest_as()
            .expect("robot episode .kpb2 must conform to canonical Posterior v2 Kpb2Manifest");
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
        assert_eq!(manifest.extra["format"], "kerf-env-kpb2");
        assert!(manifest.extra.contains_key("diffusion"));
        assert!(parsed_kpb2.tensor("direct_radiance").is_some());
        assert!(parsed_kpb2.tensor("depth").is_some());
        assert!(parsed_kpb2.tensor("normals_cam").is_some());
        assert!(parsed_kpb2.tensor("motion_bwd").is_some());
        assert!(parsed_kpb2.tensor("entity_id").is_some());
    }

    #[test]
    fn multiphysics_sim_env_couples_robot_mpm_rod_foley_and_vec_arena() {
        let mut spec = sample_env_spec();
        spec.substeps = 2;
        spec.mpm = Some(CoupledMpmSpec {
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
        });
        spec.rods = vec![CoupledRodSpec {
            start: [0.0, 0.6, 0.2],
            end: [0.4, 0.6, 0.2],
            segments: 6,
            radius: 0.015,
            pinned_nodes: vec![0],
        }];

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

        // Foley JSON stream must deserialize directly into `Vec<FoleyEvent>` (for `audio.foley`).
        let foley_json = env.export_foley_events_json().unwrap();
        let _events: Vec<kerf_audio::foley::FoleyEvent> =
            serde_json::from_str(&foley_json).expect("valid audio.foley JSON");

        // 4D camera-Se3-coupled spatial audio oracle must emit finite non-silent stereo audio.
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

        // Programmable `field_wrangle` must accelerate dynamic props in SimEnv.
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

        // Batched parallel VecSimEnv arena must execute distinct actions deterministically.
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
        // Place camera at (1.2, 1.0, +2) looking toward -Z and off-camera alarm at (1.2, 1.0, -2)
        // (clear of the robot base at the origin so the ground-plane bounce is unobstructed).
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

        // Add a tall concrete partition wall at z = 0 between camera (+2) and alarm (-2).
        let mut walled_spec = clear_spec.clone();
        walled_spec.props.push(EnvPropSpec {
            name: "concrete_wall".into(),
            entity_id: 2001,
            shape: PropShapeSpec::Box {
                half_extents: [3.0, 2.0, 0.15],
            },
            mass: 0.0,
            initial_pos: [0.0, 2.0, 0.0],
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
        // Even behind the concrete wall, the robot still hears the attenuated/muffled alarm!
        assert!(
            rms(&f_walled.interleaved_f32) > 1e-4,
            "robot must still detect muffled acoustic signal behind wall"
        );

        // Batched VecSimEnv parallel spatial audio rendering.
        let vec_env = VecSimEnv::new(walled_spec, 2).unwrap();
        let frames = vec_env.render_spatial_audio_all(0, 48_000, 512).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].interleaved_f32.len(), 1024);
    }

    #[test]
    fn unified_scene_lbvh_includes_mpm_rods_and_canonical_kpb2_emits_required_streams() {
        let mut spec = sample_env_spec();
        spec.cameras[0].width = 40;
        spec.cameras[0].height = 30;
        spec.cameras[0].eye = [0.0, 0.7, 1.5];
        spec.cameras[0].target = [0.0, 0.5, 0.0];
        spec.mpm = Some(CoupledMpmSpec {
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
        });
        spec.rods = vec![CoupledRodSpec {
            start: [-0.35, 0.65, 0.35],
            end: [0.35, 0.65, 0.35],
            segments: 6,
            radius: 0.03,
            pinned_nodes: vec![0, 6],
        }];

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
            encode_episode_kpb2(&aovs, env.spec.fps, 0, &env.sampled, &env.spec.diffusion).unwrap();
        let parsed = kpb2::Container::parse(&bytes, Kind::File)
            .expect("canonical KPB2 container parses cleanly");
        assert!(
            parsed.tensor("canonical_xyz").is_some(),
            "canonical KPB2 must include required `canonical_xyz` tensor"
        );
        let manifest: Kpb2Manifest = parsed.manifest_as().expect("valid Kpb2Manifest");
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
    fn unified_radiative_transport_shadows_gi_specular_sss_and_kpb2_stream_a() {
        let mut spec = sample_env_spec();
        spec.base_pose = Se3::from_translation([0.0, 0.0, -6.0]);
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
            mount_link: None,
            mount_offset: Se3::IDENTITY,
        }];
        spec.props = vec![
            // Bright red bounce wall casting a BVH shadow and red GI bleed onto floor & neighbor.
            EnvPropSpec {
                name: "red_wall".into(),
                entity_id: 1001,
                shape: PropShapeSpec::Box {
                    half_extents: [0.35, 0.45, 0.15],
                },
                mass: 0.0,
                initial_pos: [-0.65, 0.45, 0.0],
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
            // Chrome/glass glossy prop verifying 1-2 bounce indirect_specular + transmission.
            EnvPropSpec {
                name: "chrome_cube".into(),
                entity_id: 1002,
                shape: PropShapeSpec::Box {
                    half_extents: [0.22, 0.22, 0.22],
                },
                mass: 0.0,
                initial_pos: [0.0, 0.22, 0.0],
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
            // Translucent wax/jade prop verifying 3D Mesh Screened-Poisson SSS.
            EnvPropSpec {
                name: "wax_sphere".into(),
                entity_id: 1003,
                shape: PropShapeSpec::Sphere { radius: 0.24 },
                mass: 0.0,
                initial_pos: [0.68, 0.24, 0.0],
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

        // 1. Compare shadowed vs unshadowed floor luminance directly under the red wall.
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

        // Single-shot Split RC GI + PBR transport must be bit-for-bit deterministic.
        assert_eq!(f1[0].rgb, f2[0].rgb);
        assert_eq!(f1[0].indirect_diffuse, f2[0].indirect_diffuse);
        assert_eq!(f1[0].indirect_specular, f2[0].indirect_specular);
        assert_eq!(f1[0].sss_radiance, f2[0].sss_radiance);

        // Floor pixels exist and BVH shadows darken occluded regions relative to unshadowed.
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

        // Split RC GI emits non-zero indirect_diffuse with red tint near the bright red wall.
        let ind_d = f1[0]
            .indirect_diffuse
            .as_ref()
            .expect("indirect_diffuse AOV");
        let max_ind_d = ind_d.iter().copied().fold(0.0f32, f32::max);
        assert!(
            max_ind_d > 0.01,
            "expected non-zero Split RC GI indirect_diffuse, got {max_ind_d}"
        );

        // Chrome cube emits non-zero indirect_specular reflections.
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

        // Wax sphere emits smooth positive sss_radiance with warmer red than blue.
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

        // Encode into Posterior v2 `.kpb2` and verify all Stream A transport tensors round-trip.
        let kpb2_bytes = encode_episode_kpb2(&f1, spec.fps, 0, &rand_sampled, &spec.diffusion)
            .expect("kpb2 encoding should succeed");
        let parsed = kerf_generate_api::kpb2::Container::parse(
            &kpb2_bytes,
            kerf_generate_api::kpb2::Kind::File,
        )
        .expect("valid kpb2 file");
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
        lit_spec.fluid = Some(CoupledFluidSpec {
            dims: [12, 12, 12],
            voxel_size: 0.15,
            origin: [-0.9, 0.0, -0.9],
            buoyancy_beta: 0.25,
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
        });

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
            .and_then(|mp| mp.fluid.as_ref())
            .expect("lit fluid")
            .temperature_slice();
        let dark_temps = env_dark
            .multiphysics
            .as_ref()
            .and_then(|mp| mp.fluid.as_ref())
            .expect("dark fluid")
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
}
