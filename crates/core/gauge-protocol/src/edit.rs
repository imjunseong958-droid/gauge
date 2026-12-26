//! Typed edits for `gauged` (`WIRE_VERSION = 3`): World/Sequence/OutputGraph edits.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A typed edit for `gauged` (`WIRE_VERSION = 3`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "kebab-case", rename_all_fields = "camelCase")]
pub enum EditOp {
    /// Add an empty sequence to the project.
    AddSequence {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        name: String,
        width: u32,
        height: u32,
        rate: RateSpec,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sample_rate: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start: Option<String>,
        /// How many metres a frame height of its world is.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        metres: Option<f64>,
    },
    /// A sequence's name, frame size, frame rate, sample rate, color space, start timecode,
    /// metres to a frame height, and time warp; what is absent stays as it is.
    SetSequence {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        width: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        height: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rate: Option<RateSpec>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sample_rate: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        metres: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        warp: Option<EditWarp>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sequence: Option<String>,
    },
    RemoveSequence {
        sequence: String,
    },
    /// Upsert a Layer-E `ObserverCut` on the active sequence's `World.output` (times in seconds).
    OutputCutSet {
        id: String,
        observer_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layer: Option<i32>,
        out_start: f64,
        duration: f64,
        #[serde(default)]
        world_start: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        time_scale: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        audio_observer_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        audio_offset: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transition: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transition_duration: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        blend: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        opacity: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sequence: Option<String>,
    },
    OutputCutRemove {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sequence: Option<String>,
    },
    /// Upsert a Layer-E optical (`channel="optical"`) or audio (`channel="audio"`) finishing op.
    OutputOpSet {
        channel: String,
        id: String,
        kind: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        kernel_op: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        code: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        asset_path: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        params: BTreeMap<String, f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mix: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        opacity: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        blend: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        enabled: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sequence: Option<String>,
    },
    OutputOpToggle {
        channel: String,
        id: String,
        enabled: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sequence: Option<String>,
    },
    OutputOpRemove {
        channel: String,
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sequence: Option<String>,
    },
    /// Upsert a Layer-E screen-space overlay on the active sequence's `World.output` (times in seconds).
    OutputOverlaySet {
        id: String,
        kind: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stage: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        z_order: Option<i32>,
        start: f64,
        duration: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        asset_path: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rect_norm: Option<[f64; 4]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        opacity: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        blend: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        enabled: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sequence: Option<String>,
    },
    OutputOverlayRemove {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sequence: Option<String>,
    },
}

impl EditOp {
    /// Canonicalize embedded maps in place (no-op: all `EditOp` variants use typed structs and
    /// `BTreeMap`s whose serialized order is already invariant to `serde_json/preserve_order`).
    pub fn canonicalize_json(&mut self) {}
}

fn default_warp_rate() -> f64 {
    1.0
}

/// One knot of a time warp in [`EditWarp::Knots`] (times in seconds).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EditWarpKnot {
    pub obs: f64,
    pub world: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interp: Option<String>,
}

/// Observer-to-world time warp specification on [`EditOp::SetSequence`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EditWarp {
    /// `{"clear": true}` removes the sequence's time warp.
    Clear { clear: bool },
    /// Piecewise knots with boundary rates (`beforeRate`, `afterRate`, default `1.0`).
    Knots {
        knots: Vec<EditWarpKnot>,
        #[serde(default = "default_warp_rate", rename = "beforeRate")]
        before_rate: f64,
        #[serde(default = "default_warp_rate", rename = "afterRate")]
        after_rate: f64,
    },
}

/// A frame rate as the editor gives one: `{"num": 30000, "den": 1001}`,
/// text the language reads (`"29.97"`, `"24000/1001"`), or a number.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RateSpec {
    Fraction { num: u32, den: u32 },
    Text(String),
    Fps(f64),
}
