//! Posterior v2: what Kerf hands a render model frame by frame, and what the model hands back.
//! It names no model: whatever a model needs that is its own goes in an `extra` map, never in
//! a field of its own here.
//!
//! A frame of the engine is one packet in three streams. Stream A is photometric, linear
//! scene-referred HDR in `f16`; Stream B is geometry, correspondence and how well each pixel is
//! known, raw physical values that never pass through 8-bit sRGB or an RGB VAE; Stream C is
//! the frame's world as JSON ([`StreamC`]): camera, clock, lights, the entities in view, the
//! sound under it, the paired references and the [`PosteriorPolicy`]. The tensors of A and B,
//! and the training-only ones beside them, are one table, [`CATALOG`], that `GET
//! /v2/capabilities`, the generation server and `.kpb2` files all read: a tensor is the same
//! dtype, channels and unit live and in a training file.
//!
//! | Method and path | What it does |
//! |---|---|
//! | `GET /v2/capabilities` | the models it serves, their modes, chunk sizes and tensors ([`Capabilities`]) |
//! | `HEAD`, `PUT`, `GET /v2/slabs/{sha256}` | a slab by the SHA-256 of its bytes: sent once, then named |
//! | `POST /v2/sessions` | a session for a model at a size ([`SessionOpen`]); answers [`SessionOpened`] |
//! | `POST /v2/sessions/{id}/stream` | one or more request frames in, as many response frames out ([`crate::kpb2`]) |
//! | `DELETE /v2/sessions/{id}` | the session closed ([`SessionClosed`]) |
//! | `POST /v2/posterior` | a `.kpb2` file in, a `.kpb2` file of what the model made out |
//!
//! Every request carries `Authorization: Bearer <key>` and `X-Kerf-Posterior-Version: 2`
//! ([`VERSION_HEADER`]); a refusal answers a [`crate::ApiError`].
//!
//! Coordinates are Kerf's: a right-handed world in metres, a camera looking down its `+Z` with
//! `+X` right and `+Y` down (as `kerf_geom::Se3::look_at` builds it), rotations as unit
//! quaternions `[w, x, y, z]`, and time in flicks (705,600,000 a second).

use crate::Sha256;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// The version of this protocol: what `X-Kerf-Posterior-Version` says and
/// [`Capabilities::posterior`] answers. One of another is refused, not misread.
pub const POSTERIOR_VERSION: u32 = 2;

/// The header every request and answer of this protocol carries its version in.
pub const VERSION_HEADER: &str = "X-Kerf-Posterior-Version";

/// The content type of a body of frames ([`crate::kpb2::Kind::Request`] or
/// [`crate::kpb2::Kind::Response`]).
pub const FRAMES_CONTENT_TYPE: &str = "application/x-kerf-posterior-frames";

/// The content type of a `.kpb2` file.
pub const KPB2_CONTENT_TYPE: &str = "application/x-kerf-kpb2";

/// The `provider.protocol` of `~/.kerf/generation.json` that says a server speaks this
/// protocol.
pub const PROVIDER_PROTOCOL: &str = "posterior-v2";

/// The paths of this protocol, each under `/v2`.
pub mod path {
    use crate::Sha256;

    /// `GET`: what the server serves ([`super::Capabilities`]).
    pub const CAPABILITIES: &str = "/v2/capabilities";
    /// `POST`: a session opened.
    pub const SESSIONS: &str = "/v2/sessions";
    /// `POST`: a `.kpb2` file in, a `.kpb2` file out.
    pub const POSTERIOR: &str = "/v2/posterior";

    /// `HEAD`, `PUT` and `GET`: the slab of this SHA-256.
    pub fn slab(sha256: &Sha256) -> String {
        format!("/v2/slabs/{sha256}")
    }

    /// `DELETE`: session `id` closed.
    pub fn session(id: &str) -> String {
        format!("{SESSIONS}/{id}")
    }

    /// `POST`: frames of session `id`.
    pub fn stream(id: &str) -> String {
        format!("{SESSIONS}/{id}/stream")
    }
}

/// How a tensor's numbers are stored: little-endian, each element this many bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    F16,
    F32,
    U8,
    U16,
    U32,
    I32,
}

impl Dtype {
    /// Every dtype, in the order [`Capabilities::dtypes`] lists them.
    pub const ALL: [Dtype; 6] = [
        Dtype::F16,
        Dtype::F32,
        Dtype::U8,
        Dtype::U16,
        Dtype::U32,
        Dtype::I32,
    ];

    /// The bytes of one element.
    pub const fn size(self) -> u64 {
        match self {
            Dtype::U8 => 1,
            Dtype::F16 | Dtype::U16 => 2,
            Dtype::F32 | Dtype::U32 | Dtype::I32 => 4,
        }
    }

    /// Its name, as JSON says it.
    pub const fn name(self) -> &'static str {
        match self {
            Dtype::F16 => "f16",
            Dtype::F32 => "f32",
            Dtype::U8 => "u8",
            Dtype::U16 => "u16",
            Dtype::U32 => "u32",
            Dtype::I32 => "i32",
        }
    }
}

/// Which stream a tensor is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamKind {
    /// Stream A: linear scene-referred HDR light.
    Photometric,
    /// Stream B: geometry, correspondence and how well each pixel is known.
    Geometric,
    /// A paired reference's pixels, sent once as a slab and named by [`PairedRef`].
    Reference,
    /// What a training file holds beside a frame and a live frame never carries.
    Supervision,
    /// What a model hands back.
    Output,
}

/// One tensor a packet can carry: its name, stream, dtype, channels and unit, and whether
/// Kerf always sends it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct TensorSpec {
    pub name: &'static str,
    pub stream: StreamKind,
    pub dtype: Dtype,
    pub channels: u32,
    pub unit: &'static str,
    /// Whether every packet of its stream carries it.
    pub required: bool,
    pub about: &'static str,
}

const fn spec(
    name: &'static str,
    stream: StreamKind,
    dtype: Dtype,
    channels: u32,
    unit: &'static str,
    required: bool,
    about: &'static str,
) -> TensorSpec {
    TensorSpec {
        name,
        stream,
        dtype,
        channels,
        unit,
        required,
        about,
    }
}

/// Every tensor of the protocol. A packet's tensor is `[T, H, W, C]`: frames, rows, columns
/// and the channels said here, rows from the top and columns from the left.
pub const CATALOG: &[TensorSpec] = &[
    // Stream A.
    spec(
        "direct_radiance",
        StreamKind::Photometric,
        Dtype::F16,
        3,
        "linear Rec.709 radiance, scene-referred, 1.0 a diffuse white",
        true,
        "what the engine draws of the scene, before tone mapping, LUTs and titles",
    ),
    spec(
        "footage_rgb",
        StreamKind::Photometric,
        Dtype::F16,
        3,
        "linear Rec.709 radiance, scene-referred, 1.0 a diffuse white",
        false,
        "the footage seen at each pixel, linearised",
    ),
    spec(
        "albedo",
        StreamKind::Photometric,
        Dtype::F16,
        3,
        "reflectance, 0 to 1",
        false,
        "diffuse reflectance of the surface seen",
    ),
    spec(
        "footage_alpha",
        StreamKind::Photometric,
        Dtype::F16,
        1,
        "coverage, 0 to 1",
        false,
        "how much of each pixel the footage covers",
    ),
    spec(
        "viewport_cue",
        StreamKind::Photometric,
        Dtype::F16,
        3,
        "linear Rec.709 radiance",
        false,
        "a hint where nothing is drawn: a floor grid or a gradient of empty space",
    ),
    // Stream B.
    spec(
        "depth",
        StreamKind::Geometric,
        Dtype::F32,
        1,
        "metres along the camera's +Z; +inf where no surface",
        true,
        "distance of the surface seen",
    ),
    spec(
        "world_xyz",
        StreamKind::Geometric,
        Dtype::F32,
        3,
        "metres, world frame, at the frame's time",
        true,
        "where the surface seen is now; NaN where no surface",
    ),
    spec(
        "canonical_xyz",
        StreamKind::Geometric,
        Dtype::F32,
        3,
        "metres, the entity's rest frame",
        true,
        "where the surface seen is on its entity at rest: the same point keeps it as it moves",
    ),
    spec(
        "normals_cam",
        StreamKind::Geometric,
        Dtype::F16,
        3,
        "unit vector, camera frame",
        false,
        "the surface normal seen",
    ),
    spec(
        "pbr",
        StreamKind::Geometric,
        Dtype::F16,
        4,
        "roughness, metallic, ambient occlusion (0 to 1), emissive (linear radiance)",
        false,
        "the material seen",
    ),
    spec(
        "motion_bwd",
        StreamKind::Geometric,
        Dtype::F16,
        2,
        "pixels to the previous frame, +x right, +y down",
        false,
        "where each pixel was on the frame before",
    ),
    spec(
        "motion_fwd",
        StreamKind::Geometric,
        Dtype::F16,
        2,
        "pixels to the next frame, +x right, +y down",
        false,
        "where each pixel will be on the frame after",
    ),
    spec(
        "disocclusion",
        StreamKind::Geometric,
        Dtype::F16,
        1,
        "0 to 1",
        false,
        "how newly uncovered each pixel is since the frame before",
    ),
    spec(
        "entity_id",
        StreamKind::Geometric,
        Dtype::U32,
        1,
        "an entity's inst_id; 0 where none",
        true,
        "which entity each pixel shows, as Stream C's entities name them",
    ),
    spec(
        "surface_uv",
        StreamKind::Geometric,
        Dtype::F16,
        2,
        "texture coordinates, 0 to 1",
        false,
        "where on its surface's texture each pixel is",
    ),
    spec(
        "precision",
        StreamKind::Geometric,
        Dtype::F32,
        1,
        "inverse variance of the observed radiance, 1 / radiance^2, finite; 0 where unobserved",
        false,
        "how well each pixel's colour is known from observation",
    ),
    spec(
        "residual",
        StreamKind::Geometric,
        Dtype::F16,
        1,
        "linear radiance",
        false,
        "how far observations of each pixel disagree",
    ),
    spec(
        "anisotropy",
        StreamKind::Geometric,
        Dtype::F16,
        3,
        "metric tensor G of the pullback, the sum over a pixel's observations of w J^T J as (g11, g12, g22): J in observing pixels per pixel of this frame, x then y, and w the observation's share of precision; 0 where unobserved",
        false,
        "how finely, and along which way, each pixel's surface was sampled by what observed it",
    ),
    spec(
        "obs_count",
        StreamKind::Geometric,
        Dtype::U16,
        1,
        "observations",
        false,
        "how many observations each pixel's colour comes from",
    ),
    // Paired references.
    spec(
        "ref_rgb",
        StreamKind::Reference,
        Dtype::F16,
        3,
        "linear Rec.709 radiance",
        true,
        "a reference picture",
    ),
    spec(
        "ref_canonical_xyz",
        StreamKind::Reference,
        Dtype::F32,
        3,
        "metres, the entity's rest frame",
        true,
        "where each reference pixel is on its entity at rest",
    ),
    spec(
        "ref_mask",
        StreamKind::Reference,
        Dtype::U8,
        1,
        "0 or 255",
        false,
        "which reference pixels are the entity",
    ),
    // Training only.
    spec(
        "target_rgb",
        StreamKind::Supervision,
        Dtype::F16,
        3,
        "linear Rec.709 radiance",
        false,
        "what the frame truly looked like, which the model is to make",
    ),
    spec(
        "obs_source_frame",
        StreamKind::Supervision,
        Dtype::I32,
        1,
        "a frame index of the file; -1 where no observation",
        false,
        "which frame weighs most in each pixel's observed colour",
    ),
    spec(
        "exposure_mask",
        StreamKind::Supervision,
        Dtype::U8,
        1,
        "0 hidden, 255 exposed",
        false,
        "which pixels the partial exposure left observed",
    ),
    // What a model hands back.
    spec(
        "hdr_linear_rgb",
        StreamKind::Output,
        Dtype::F16,
        3,
        "linear Rec.709 radiance, scene-referred, 1.0 a diffuse white",
        true,
        "the frame the model made, before tone mapping",
    ),
    spec(
        "confidence",
        StreamKind::Output,
        Dtype::F16,
        1,
        "0 to 1",
        true,
        "how far the model believes each pixel it made",
    ),
];

/// The catalog's tensor of `name`.
pub fn tensor_spec(name: &str) -> Option<&'static TensorSpec> {
    CATALOG.iter().find(|spec| spec.name == name)
}

/// Whether `name` can name a tensor: lowercase letters, digits and `_`, starting with a letter.
pub fn well_formed_name(name: &str) -> bool {
    name.len() <= 64
        && name.starts_with(|letter: char| letter.is_ascii_lowercase())
        && name
            .chars()
            .all(|letter| letter.is_ascii_lowercase() || letter.is_ascii_digit() || letter == '_')
}

/// What kind of jump a frame is from the one before, which says what a model keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Continuity {
    /// The next frame of the same shot: keep everything.
    #[default]
    Continuous,
    /// Another shot: forget the short-term state, keep the long-term reference bank.
    Cut,
    /// Elsewhere in time on the same timeline: as a cut.
    Seek,
    /// The same frame, the document edited: keep the state, redo the frame.
    EditDelta,
    /// A frame of a drag: answer at once, and keep nothing of it.
    DragPreview,
}

impl Continuity {
    pub const ALL: [Continuity; 5] = [
        Continuity::Continuous,
        Continuity::Cut,
        Continuity::Seek,
        Continuity::EditDelta,
        Continuity::DragPreview,
    ];

    /// The byte a frame's header says it in.
    pub const fn code(self) -> u8 {
        match self {
            Continuity::Continuous => 0,
            Continuity::Cut => 1,
            Continuity::Seek => 2,
            Continuity::EditDelta => 3,
            Continuity::DragPreview => 4,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Continuity::Continuous),
            1 => Some(Continuity::Cut),
            2 => Some(Continuity::Seek),
            3 => Some(Continuity::EditDelta),
            4 => Some(Continuity::DragPreview),
            _ => None,
        }
    }

    /// Whether a model forgets its short-term state before this frame.
    pub const fn flushes(self) -> bool {
        matches!(self, Continuity::Cut | Continuity::Seek)
    }
}

/// What a model is asked to do with a packet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Make the frame from what the engine drew.
    #[default]
    Forward,
    /// Take footage apart into albedo, normals, depth, material and light.
    Inverse,
    /// Light the frame again.
    Relight,
    /// Make what was put in the footage look as if it was there.
    Harmonize,
    /// Keep what was observed, and make the rest.
    Complete,
    /// Compose a 4D scene of several references.
    #[serde(rename = "compose_4d")]
    Compose4d,
    /// A mode a later protocol names, which this Kerf never asks for.
    #[serde(other)]
    Unknown,
}

/// The camera's lens on the picture, in pixels of the packet's size.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Intrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub width: u32,
    pub height: u32,
}

/// A rigid pose in SE(3): a point `p` of its own frame is `R p + t` in the frame it is of.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pose {
    /// `R` as a unit quaternion `[w, x, y, z]`.
    pub rotation_wxyz: [f64; 4],
    /// `t` in metres.
    pub translation_m: [f64; 3],
}

impl Pose {
    pub const IDENTITY: Pose = Pose {
        rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
        translation_m: [0.0; 3],
    };
}

/// The camera a frame is seen through.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub intrinsics: Intrinsics,
    /// Where the camera is: camera to world.
    pub world_from_camera: Pose,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_distance_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f_stop: Option<f64>,
    /// How long the shutter is open, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shutter_s: Option<f64>,
}

/// When a frame is, and how it follows the one before.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Clock {
    /// The frame's time on the timeline, in flicks.
    pub time_flicks: i64,
    /// The time to the next frame, in flicks.
    pub dt_flicks: i64,
    /// How fast the shot's own time runs against the timeline's: 1 is as shot.
    pub speed_ratio: f64,
    /// The shot the frame is of: a frame of another follows a cut.
    pub shot_id: String,
    pub continuity: Continuity,
    /// Within a transition, how far it is from the shot before (0) to this one (1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition_alpha: Option<f64>,
}

/// What a light is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightKind {
    Directional,
    Point,
    Spot,
    Area,
}

/// A light of the scene, in the world frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Light {
    pub kind: LightKind,
    /// Linear Rec.709 colour times intensity: watts per square metre per steradian for an
    /// area, watts per steradian for a point or a spot, watts per square metre for a
    /// directional light.
    pub radiance: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position_m: Option<[f64; 3]>,
    /// The way it shines, a unit vector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<[f64; 3]>,
    /// A spot's inner and outer cone half-angles, in degrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cone_deg: Option<[f32; 2]>,
    /// An area light's width and height, in metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_m: Option<[f32; 2]>,
    /// The entity it is part of.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inst_id: Option<u32>,
}

/// The light of a frame: its lights, and what is left as order-2 spherical harmonics of the
/// incoming radiance in the world frame (9 coefficients, each linear Rec.709 RGB).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Lighting {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lights: Vec<Light>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sh: Option<[[f32; 3]; 9]>,
}

impl Lighting {
    fn is_empty(&self) -> bool {
        self.lights.is_empty() && self.sh.is_none()
    }
}

/// A rigid body's velocity, a twist in se(3), in the world frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Twist {
    /// Radians a second about each axis.
    pub angular: [f64; 3],
    /// Metres a second.
    pub linear: [f64; 3],
}

/// An entity in view.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisibleEntity {
    /// Its id, as `entity_id` says it at its pixels; never 0.
    pub inst_id: u32,
    #[serde(default)]
    pub velocity: Twist,
    /// Whether it changed since the frame before in a way its pixels do not show: its
    /// material, its prompt, its references.
    #[serde(default)]
    pub dirty: bool,
    /// The slab of its own reference bank, where it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_hash: Option<Sha256>,
}

/// A source of sound, where it is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioSource {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inst_id: Option<u32>,
    pub position_m: [f64; 3],
}

/// The sound under a frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioWindow {
    pub start_flicks: i64,
    pub duration_flicks: i64,
    pub sample_rate: u32,
    pub channels: u16,
    /// A slab of its samples, `f32` interleaved, where it is sent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pcm: Option<Sha256>,
    /// A slab of features of it, as the model's `extra` says, where they are sent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features: Option<Sha256>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<AudioSource>,
}

/// A reference picture bound to 3D: its pixels, where each is on its entity at rest, and
/// optionally which pixels are the entity and which entity it is. Each is a slab of raw
/// tensor bytes, `[1, H, W, C]` as the catalog says `ref_rgb`, `ref_canonical_xyz` and
/// `ref_mask` are.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PairedRef {
    pub ref_rgb: Sha256,
    pub ref_canonical_xyz: Sha256,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_mask: Option<Sha256>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<u32>,
    /// Width and height of its tensors.
    pub size: [u32; 2],
}

fn default_true() -> bool {
    true
}

/// What a model is asked to do, and how far to hold to what is observed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PosteriorPolicy {
    pub mode: Mode,
    /// Pixels whose `precision` is this or more are held to: the model hands them back as
    /// `footage_rgb` has them. A threshold on the precision as the tensor has it, a finite
    /// inverse variance that is above 0 wherever a pixel is observed at all:
    /// [`crate::kpb2::EVERY_OBSERVED_PIXEL`] holds a model to every observed pixel, and a
    /// greater one only to those known that well. None holds it to nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preserve_observed_min_precision: Option<f64>,
    /// Whether detail finer than a surface's sampling (its `anisotropy`) is left to the model.
    #[serde(default = "default_true")]
    pub use_metric_nyquist_gating: bool,
    /// For a model that works in two stages, how far through its steps it moves from
    /// structure (Stream B and the paired references' XYZ) to appearance (their RGB alone).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structure_switch_ratio: Option<f64>,
    /// What a model reads that is its own, by name.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

impl Default for PosteriorPolicy {
    fn default() -> Self {
        Self {
            mode: Mode::default(),
            preserve_observed_min_precision: None,
            use_metric_nyquist_gating: true,
            structure_switch_ratio: None,
            extra: Map::new(),
        }
    }
}

/// Stream C of a frame: its world, as JSON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamC {
    pub camera: Camera,
    pub clock: Clock,
    #[serde(default, skip_serializing_if = "Lighting::is_empty")]
    pub lighting: Lighting,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entities: Vec<VisibleEntity>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_window: Option<AudioWindow>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paired_refs: Vec<PairedRef>,
    #[serde(default)]
    pub policy: PosteriorPolicy,
    /// What a model reads that is its own, by name.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

/// One model a server serves, and what it takes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub about: Option<String>,
    pub modes: Vec<Mode>,
    /// The frames one stream request may carry at once: 1 for a drag, more to look ahead
    /// while a timeline plays.
    pub supported_chunk_frames: Vec<u32>,
    #[serde(default)]
    pub supports_two_stage_switch: bool,
    /// The largest width and height it makes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_size: Option<[u32; 2]>,
    /// The tensors of Streams A and B it cannot do without.
    pub required: Vec<String>,
    /// Those it reads where they are sent.
    #[serde(default)]
    pub optional: Vec<String>,
    /// The tensors it hands back.
    pub outputs: Vec<String>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

/// A tensor as a server says it reads it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDecl {
    pub name: String,
    pub stream: StreamKind,
    pub dtype: Dtype,
    pub channels: u32,
}

impl From<&TensorSpec> for TensorDecl {
    fn from(spec: &TensorSpec) -> Self {
        TensorDecl {
            name: spec.name.to_owned(),
            stream: spec.stream,
            dtype: spec.dtype,
            channels: spec.channels,
        }
    }
}

/// The transports of a session's frames and a file, as [`Capabilities::transports`] names
/// them.
pub mod transport {
    /// Slabs by `HEAD`, `PUT` and `GET /v2/slabs/{sha256}`.
    pub const HTTP_SLAB: &str = "http_slab";
    /// A session's frames, one `POST /v2/sessions/{id}/stream` a chunk on a kept-alive
    /// connection, its frames back in the answer.
    pub const HTTP_FRAMES: &str = "http_frames";
    /// A `.kpb2` file by `POST /v2/posterior`.
    pub const HTTP_BUNDLE: &str = "http_bundle";
    /// A session's frames as WebSocket binary messages, one frame each. Named for a later
    /// server; the frames are the same.
    pub const WS_STREAM: &str = "ws_stream";
    /// A `.kpb2` file on a disk both can read, named by its path.
    pub const MMAP_LOCAL: &str = "mmap_local";
}

/// What `GET /v2/capabilities` answers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Capabilities {
    /// The version of this protocol it speaks.
    pub posterior: u32,
    pub models: Vec<ModelCapabilities>,
    /// Every tensor it knows, as it reads them.
    pub tensors: Vec<TensorDecl>,
    pub dtypes: Vec<Dtype>,
    pub transports: Vec<String>,
    /// What it can hand back: `kpb2_tensor`, and for a later server `hdr_frame`, `mp4` or
    /// `png`.
    pub output_formats: Vec<String>,
    /// The most bytes one stream request may be.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_request_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

impl Capabilities {
    /// The model of `name`.
    pub fn model(&self, name: &str) -> Option<&ModelCapabilities> {
        self.models.iter().find(|model| model.name == name)
    }

    /// What Kerf and the server read differently, each in a sentence: a version not this
    /// one, a tensor of the catalog the server says another way, a model that asks for a
    /// tensor no one names. None is a server Kerf can speak to.
    pub fn disagreements(&self) -> Vec<String> {
        let mut said = Vec::new();
        if self.posterior != POSTERIOR_VERSION {
            said.push(format!(
                "it speaks Posterior v{} and this Kerf speaks v{POSTERIOR_VERSION}",
                self.posterior
            ));
        }
        for declared in &self.tensors {
            if let Some(spec) = tensor_spec(&declared.name)
                && (spec.dtype != declared.dtype
                    || spec.channels != declared.channels
                    || spec.stream != declared.stream)
            {
                said.push(format!(
                    "it reads `{}` as {}×{} of {:?}, and Kerf sends it as {}×{} of {:?}",
                    declared.name,
                    declared.dtype.name(),
                    declared.channels,
                    declared.stream,
                    spec.dtype.name(),
                    spec.channels,
                    spec.stream
                ));
            }
        }
        for model in &self.models {
            for name in model.required.iter().chain(&model.optional) {
                let known = tensor_spec(name).is_some()
                    || self.tensors.iter().any(|declared| &declared.name == name);
                if !known {
                    said.push(format!(
                        "model `{}` reads `{name}`, which neither Kerf nor the server says what it is",
                        model.name
                    ));
                }
            }
        }
        said
    }
}

/// What `POST /v2/sessions` is sent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionOpen {
    pub model: String,
    /// Width and height of every frame's tensors.
    pub size: [u32; 2],
    /// The most frames one stream request carries.
    pub chunk_frames: u32,
    /// Words that hold for the whole session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// References the model keeps for the whole session, each sent as slabs first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paired_refs: Vec<PairedRef>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

/// What `POST /v2/sessions` answers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionOpened {
    pub session_id: String,
    pub chunk_frames: u32,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

/// What `DELETE /v2/sessions/{id}` answers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionClosed {
    pub closed: String,
    /// The frames it answered.
    pub frames: u64,
}

/// What `PUT /v2/slabs/{sha256}` answers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlabStored {
    pub sha256: Sha256,
}

/// `patch` applied to `target` as an RFC 7386 JSON merge patch: an object's members merged
/// in, `null` taking one away, anything else put in place.
pub fn merge_patch(target: &mut Value, patch: &Value) {
    let Value::Object(members) = patch else {
        *target = patch.clone();
        return;
    };
    if !target.is_object() {
        *target = Value::Object(Map::new());
    }
    let Value::Object(into) = target else {
        return;
    };
    for (name, value) in members {
        if value.is_null() {
            into.remove(name);
        } else {
            merge_patch(into.entry(name.clone()).or_insert(Value::Null), value);
        }
    }
}

/// The merge patch that makes `old` into `new` ([`merge_patch`]): what changed of an object,
/// member by member, `null` for one taken away, and anything else whole. A `new` that holds
/// `null` inside an object cannot be said so, and [`StreamC`] never holds one.
pub fn merge_diff(old: &Value, new: &Value) -> Value {
    match (old, new) {
        (Value::Object(was), Value::Object(now)) => {
            let mut patch = Map::new();
            for (name, value) in now {
                match was.get(name) {
                    Some(before) if before == value => {}
                    Some(before) => {
                        patch.insert(name.clone(), merge_diff(before, value));
                    }
                    None => {
                        patch.insert(name.clone(), value.clone());
                    }
                }
            }
            for name in was.keys() {
                if !now.contains_key(name) {
                    patch.insert(name.clone(), Value::Null);
                }
            }
            Value::Object(patch)
        }
        _ => new.clone(),
    }
}

/// `value` as the nearest IEEE 754 half, ties to even: the bits of an `f16` tensor element.
pub fn f16_from_f32(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        // Infinity, or NaN kept quiet with the top of its payload.
        let nan = if mantissa == 0 {
            0
        } else {
            0x0200 | (mantissa >> 13) as u16
        };
        return sign | 0x7c00 | nan;
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        // A subnormal half: the f32's 24-bit significand shifted down, rounded to even.
        let significand = mantissa | 0x0080_0000;
        let shift = (14 - half_exponent) as u32;
        let kept = significand >> shift;
        let rest = significand & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let rounded = if rest > halfway || (rest == halfway && kept & 1 == 1) {
            kept + 1
        } else {
            kept
        };
        return sign | rounded as u16;
    }
    let kept = ((half_exponent as u32) << 10) | (mantissa >> 13);
    let rest = mantissa & 0x1fff;
    // A carry out of the mantissa moves the exponent up, to infinity at the top: as it should.
    let rounded = if rest > 0x1000 || (rest == 0x1000 && kept & 1 == 1) {
        kept + 1
    } else {
        kept
    };
    sign | rounded as u16
}

/// The `f16` of these bits, exactly, as an `f32`.
pub fn f32_from_f16(half: u16) -> f32 {
    let sign = u32::from(half & 0x8000) << 16;
    let exponent = u32::from((half >> 10) & 0x1f);
    let mantissa = u32::from(half & 0x03ff);
    let magnitude = match exponent {
        0 => (mantissa as f32 * f32::powi(2.0, -24)).to_bits(),
        0x1f if mantissa == 0 => 0x7f80_0000,
        0x1f => 0x7fc0_0000 | (mantissa << 13),
        _ => ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | magnitude)
}
