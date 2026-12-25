//! Posterior v2 tensor and world-state schema for offline `.gpb2` packets and embedded optical
//! inference. It names no model: whatever a model needs that is its own goes in an `extra` map,
//! never in a field of its own here.
//!
//! A frame of the engine is one packet in three streams. Stream A is photometric, linear
//! scene-referred HDR in `f16`; Stream B is geometry, correspondence and how well each pixel is
//! known, raw physical values that never pass through 8-bit sRGB or an RGB VAE; Stream C is
//! the frame's world as JSON ([`StreamC`]): camera, clock, lights, the entities in view, the
//! sound under it, the paired references and the [`PosteriorPolicy`]. The tensors of A and B,
//! and the training-only ones beside them, are one table, [`CATALOG`], that `.gpb2` files and
//! local render models read.
//!
//! Coordinates are Gauge's: a right-handed world in metres, a camera looking down its `+Z` with
//! `+X` right and `+Y` down (as `gauge_geom::Se3::look_at` builds it), rotations as unit
//! quaternions `[w, x, y, z]`, and time in flicks (705,600,000 a second).

use crate::Sha256;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// The Posterior v2 container and tensor schema version.
pub const POSTERIOR_VERSION: u32 = 2;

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
    /// Every dtype, in canonical catalog order.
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
/// Gauge always sends it.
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

mod catalog;

pub use catalog::{tensor_spec, well_formed_name, CATALOG};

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
    /// A mode a later protocol names, which this Gauge never asks for.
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
    /// [`crate::gpb2::EVERY_OBSERVED_PIXEL`] holds a model to every observed pixel, and a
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

/// Offline GPB2 container and tensor catalog contract, as `gauge posterior contract` prints it.
pub fn contract() -> Value {
    use crate::gpb2;
    serde_json::json!({
        "posterior": POSTERIOR_VERSION,
        "container": {
            "format_version": gpb2::FORMAT_VERSION,
            "holdout_observation_version": gpb2::HOLDOUT_OBSERVATION_VERSION,
            "every_observed_pixel": gpb2::EVERY_OBSERVED_PIXEL,
            "header_len": gpb2::HEADER_LEN,
            "align": gpb2::ALIGN,
            "magic": {
                "file": String::from_utf8_lossy(&gpb2::Kind::File.magic()),
                "request": String::from_utf8_lossy(&gpb2::Kind::Request.magic()),
                "response": String::from_utf8_lossy(&gpb2::Kind::Response.magic()),
            },
        },
        "dtypes": Dtype::ALL,
        "continuity": Continuity::ALL,
        "modes": [
            Mode::Forward,
            Mode::Inverse,
            Mode::Relight,
            Mode::Harmonize,
            Mode::Complete,
            Mode::Compose4d,
        ],
        "catalog": CATALOG,
    })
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
