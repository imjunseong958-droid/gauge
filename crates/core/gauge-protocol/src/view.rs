//! The project view that editor snapshots carry (`WIRE_VERSION = 3`): a read-only picture
//! of the 4D World, Layer-E OutputGraph, sequences, media, and minimal legacy clip summaries.

use gauge_model::{Interp, Rate, Ratio, Rgba, Speed, Time, TimeMap};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

/// A project as snapshots show it: its media, its sequences, its active 4D World + Layer-E
/// OutputGraph, and minimal track/clip summaries for existing sequence documents.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct TimelineView {
    pub name: String,
    pub sources: Vec<ViewSource>,
    pub sequences: Vec<ViewSequence>,
    pub tracks: Vec<ViewTrack>,
    /// The first sequence's id.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sequence: Option<String>,
    pub fps: f64,
    /// The rate as documents write it: `24`, `29.97`, or `num/den`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drop_frame: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// The timecode of its first frame, in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start: Option<f64>,
    /// Where its last clip or world output ends.
    pub duration: f64,
    /// Optional 4D World + Layer-E OutputGraph summary for the active sequence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world: Option<ViewWorld>,
    /// Each media's readable name, by id: filled by a reader that names
    /// media for display (the editor), never read from or written to JSON.
    #[serde(skip)]
    pub media_names: HashMap<String, String>,
}

/// Summary of the active sequence's 4D World and Layer-E OutputGraph.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewWorld {
    pub frame: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    pub domains: usize,
    pub sensors: Vec<String>,
    pub lights: usize,
    pub media_sources: usize,
    pub annotations: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<ViewOutputGraph>,
}

/// Layer-E post-observer view and finishing DAG projected onto the editor.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewOutputGraph {
    pub cuts: Vec<ViewObserverCut>,
    pub optical_ops: Vec<ViewOutputKernelOp>,
    pub audio_ops: Vec<ViewOutputKernelOp>,
    pub overlays: Vec<ViewOutputOverlay>,
    pub annotations: usize,
}

/// One Layer-E observer cut in seconds for UI display and inspection.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewObserverCut {
    pub id: String,
    pub observer_id: String,
    pub layer: i32,
    pub out_start: f64,
    pub duration: f64,
    pub world_start: f64,
    pub time_scale: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_observer_id: Option<String>,
    pub audio_offset: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transition: Option<String>,
    pub transition_duration: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blend: Option<String>,
    pub opacity: f64,
}

/// One Layer-E optical or audio finishing kernel op for UI display and toggling.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewOutputKernelOp {
    pub id: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub op: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asset_path: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, f64>,
    pub mix: f64,
    pub opacity: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blend: Option<String>,
    pub enabled: bool,
}

/// One Layer-E screen-space overlay in seconds for UI display and inspection.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewOutputOverlay {
    pub id: String,
    pub kind: String,
    pub stage: String,
    pub z_order: i32,
    pub start: f64,
    pub duration: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asset_path: Option<String>,
    pub rect_norm: [f64; 4],
    pub opacity: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blend: Option<String>,
    pub enabled: bool,
}

impl TimelineView {
    /// Frames a second: `fps`, or 30 where it is not a positive number.
    pub fn rate(&self) -> f64 {
        if self.fps.is_finite() && self.fps > 0.0 {
            self.fps
        } else {
            30.0
        }
    }

    /// Clip `id` of the first sequence, and the track it is on.
    pub fn clip(&self, id: &str) -> Option<(&ViewTrack, &ViewClip)> {
        self.tracks.iter().find_map(|track| {
            track
                .clips
                .iter()
                .find(|clip| clip.id == id)
                .map(|clip| (track, clip))
        })
    }

    /// Media `id`.
    pub fn source(&self, id: &str) -> Option<&ViewSource> {
        self.sources.iter().find(|source| source.id == id)
    }

    /// Whether the active sequence has a playable Layer-P 4D World or Layer-E OutputGraph.
    pub fn has_world_program(&self) -> bool {
        self.world.as_ref().is_some_and(|w| {
            w.domains > 0
                || !w.sensors.is_empty()
                || w.media_sources > 0
                || w.seconds.is_some_and(|s| s > 0.0)
                || w.output.as_ref().is_some_and(|o| {
                    !o.cuts.is_empty()
                        || !o.optical_ops.is_empty()
                        || !o.audio_ops.is_empty()
                        || !o.overlays.is_empty()
                })
        })
    }

    /// Whether any track of the first sequence has a clip or a 4D World program is active.
    pub fn has_clips(&self) -> bool {
        self.has_world_program() || self.tracks.iter().any(|track| !track.clips.is_empty())
    }

    /// The whole frame nearest `seconds`, at [`TimelineView::rate`].
    pub fn frame_at(&self, seconds: f64) -> i64 {
        (seconds * self.rate()).round() as i64
    }
}

/// A media of the project.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewSource {
    pub id: String,
    /// Its file, as the document names it.
    pub path: String,
    pub duration: f64,
    /// Its picture rate, or the timecode rate of sound-only media, as
    /// documents write it.
    pub rate: String,
    pub fps: f64,
    pub has_audio: bool,
    /// Its picture's size; absent for sound-only media.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// Its sound's channels and sample rate; absent for media without sound.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channels: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    /// The recipe file its steps were written in before the document held them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// How many steps the document has under it: a media those make. Absent
    /// (0) for footage.
    #[serde(skip_serializing_if = "is_zero")]
    pub steps: usize,
    /// The takes its recipe has made, in the order they were made. Only a
    /// snapshot's own timeline has them, not a proposal's.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub takes: Vec<ViewTake>,
    /// The names of the project's cast and styles its recipe names, the cast
    /// first (a name can be in both). Only a snapshot's own timeline has them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub shows: Vec<String>,
}

impl ViewSource {
    /// Made from steps: steps in the document, or the recipe file it names.
    pub fn is_made(&self) -> bool {
        self.steps > 0 || self.recipe.is_some()
    }

    /// Made by steps written under its line in the document.
    pub fn steps_in_document(&self) -> bool {
        self.recipe.as_deref().is_none_or(str::is_empty) && self.steps > 0
    }

    /// Its steps are still in the recipe file it names: they are carried
    /// into the document before it is made.
    pub fn uncarried(&self) -> bool {
        self.recipe
            .as_deref()
            .is_some_and(|recipe| !recipe.is_empty())
            && self.steps == 0
    }

    /// It has a picture (a video or a still), not only sound.
    pub fn is_picture(&self) -> bool {
        self.width.is_some()
    }

    /// The take it is now, by number, when it has takes.
    pub fn chosen_take(&self) -> Option<u32> {
        self.takes
            .iter()
            .find(|take| take.chosen)
            .map(|take| take.number)
    }
}

/// A file a media's recipe has made.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewTake {
    pub number: u32,
    /// Its path as the document would name it.
    pub path: String,
    /// Whether it is the one the media is.
    pub chosen: bool,
}

/// One knot of a non-linear [`ViewWarp`] mapping observer time to world time (seconds).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewWarpKnot {
    pub obs: f64,
    pub world: f64,
    pub interp: String,
}

/// Non-linear observer-to-world time warp on a [`ViewSequence`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewWarp {
    pub knots: Vec<ViewWarpKnot>,
    pub before_rate: f64,
    pub after_rate: f64,
}

/// A sequence of the project.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewSequence {
    pub id: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
    /// Its rate as documents write it.
    pub rate: String,
    pub fps: f64,
    pub drop_frame: bool,
    /// Where its last clip or world output ends.
    pub duration: f64,
    /// What it is finished in: `rec709`, or an HDR signal.
    pub color: String,
    /// How many metres a frame height of its world is, where it says.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metres: Option<f64>,
    /// Observer-to-world time warp (`warp`); absent when unset or identity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warp: Option<ViewWarp>,
}

/// What a track holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ViewTrackKind {
    #[default]
    Video,
    Audio,
    Subtitle,
}

/// Minimal track summary of a sequence.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewTrack {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: ViewTrackKind,
    pub enabled: bool,
    /// Its clips, ordered by start.
    pub clips: Vec<ViewClip>,
    pub transitions: Vec<ViewTransition>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// A clip, at its own span on the sequence.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewClip {
    pub id: String,
    pub timeline_start: f64,
    pub duration: f64,
    pub start_frame: i64,
    pub duration_frames: i64,
    pub enabled: bool,
    /// What it goes by: its own name, else a nested sequence's name (or id),
    /// a generator's static `text` (or its fx id), or a caption's text. Only
    /// a media clip without a name of its own has none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The link group it moves with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub link: Option<String>,
    /// The clip it is placed relative to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    /// The clip it follows in time: it moves when that one moves, and ripple
    /// edits pass under it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub follows: Option<String>,
    /// Where in its source it starts and ends, in seconds; media and nested
    /// sequence clips only, as are `speed` and `speedRatio`.
    #[serde(rename = "in", skip_serializing_if = "Option::is_none")]
    pub source_in: Option<f64>,
    #[serde(rename = "out", skip_serializing_if = "Option::is_none")]
    pub source_out: Option<f64>,
    /// How fast it plays its source on average, without direction.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<f64>,
    /// Its speed as documents write it (`1`, `1/2`, `-2`), or `ramp`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed_ratio: Option<String>,
    /// It plays its source backwards. Absent otherwise.
    #[serde(skip_serializing_if = "is_false")]
    pub reverse: bool,
    /// `media`, `sequence`, `generator`, or `caption`.
    pub kind: String,
    /// The media a media clip plays.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    /// That media's rate; absent when the project has no such media.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_rate: Option<String>,
    /// The sequence a nested sequence clip plays.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sequence_id: Option<String>,
    /// A generator's fx and its version.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fx: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    /// A caption's text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// A signal generator's number along the clip, for an editor to draw as
    /// a curve: 0 to 1 to four places, read every few frames (at most 512
    /// points) and on its last frame.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub signal: Vec<f64>,
    /// The properties it sets, then a generator's parameters, each a
    /// parameter value.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub props: BTreeMap<String, ViewParam>,
    /// Its effect stack, in order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub effects: Vec<ViewEffect>,
    /// Its media's readable name, for a clip of media with a file: filled
    /// by a reader that names media for display (the editor), never read
    /// from or written to JSON.
    #[serde(skip)]
    pub media_name: Option<String>,
}

impl ViewClip {
    /// Where it ends, in seconds.
    pub fn end(&self) -> f64 {
        self.timeline_start + self.duration
    }

    /// The frame after its last.
    pub fn end_frame(&self) -> i64 {
        self.start_frame + self.duration_frames
    }

    /// How it maps the sequence's time onto its source, as gauge-model's `Clip::time_map`
    /// has it.
    pub fn time_map(&self) -> Option<TimeMap<'static>> {
        let source_in = Time::from_seconds(self.source_in?)?;
        let speed = match self.speed_ratio.as_deref() {
            None => Speed::ONE,
            Some(ratio) => Ratio::parse(ratio).ok()?.into(),
        };
        let start = Time::from_seconds(self.timeline_start)?;
        let duration = Time::from_seconds(self.duration)?;
        Some(TimeMap::new(start, duration, source_in, &speed).into_owned())
    }

    /// The second of its source shown `offset` seconds into the clip.
    pub fn source_at(&self, offset: f64) -> Option<f64> {
        let map = self.time_map()?;
        let at = map.start() + Time::from_seconds(offset)?;
        Some(map.source(at).seconds())
    }

    /// Where on the sequence, in seconds, it plays second `source` of its source.
    pub fn played_at(&self, source: f64) -> Option<f64> {
        let map = self.time_map()?;
        Some(map.played_at(Time::from_seconds(source)?).seconds())
    }

    /// The frame of its media shown `offset` seconds into the clip.
    pub fn source_frame_at(&self, offset: f64) -> Option<i64> {
        let rate = Rate::parse(self.source_rate.as_deref()?).ok()?;
        let map = self.time_map()?;
        let at = map.start() + Time::from_seconds(offset)?;
        Some(map.frame(at, rate).max(0))
    }

    /// A second of its media to ask a decoder for, to be given the frame shown `offset`
    /// seconds into the clip ([`Self::source_frame_at`]).
    pub fn source_frame_second_at(&self, offset: f64) -> Option<f64> {
        let rate = Rate::parse(self.source_rate.as_deref()?).ok()?;
        Some(rate.seek_time(self.source_frame_at(offset)?).seconds())
    }
}

/// An effect on a clip.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewEffect {
    pub fx: String,
    pub version: u32,
    pub enabled: bool,
    /// The catalog's description of the fx; null where the catalog of the
    /// process that made the view does not have it.
    pub doc: Option<String>,
    /// The parameters it sets, each a parameter value.
    pub params: BTreeMap<String, ViewParam>,
}

/// A parameter's value as a view gives it: in JSON the value itself, or an
/// array of its keyframes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ViewParam {
    /// Keyframes, in time order.
    Keyed(Vec<ViewKey>),
    /// One value throughout: a number, a bool, a text, or a color as
    /// `#rrggbb[aa]`.
    Value(Value),
}

impl Default for ViewParam {
    fn default() -> Self {
        Self::Value(Value::Null)
    }
}

impl ViewParam {
    /// Its one value; none for keyframes.
    pub fn value(&self) -> Option<&Value> {
        match self {
            Self::Value(value) => Some(value),
            Self::Keyed(_) => None,
        }
    }

    /// Its keyframes; none for one value.
    pub fn keys(&self) -> &[ViewKey] {
        match self {
            Self::Keyed(keys) => keys,
            Self::Value(_) => &[],
        }
    }

    /// What it comes to `at` seconds into its clip, as gauge-model's
    /// `Param::value_at` works it out.
    pub fn value_at(&self, at: f64) -> Value {
        let keys = match self {
            Self::Value(value) => return value.clone(),
            Self::Keyed(keys) => keys,
        };
        let next = keys.partition_point(|key| key.at <= at);
        match (
            next.checked_sub(1).map(|index| &keys[index]),
            keys.get(next),
        ) {
            (None, Some(first)) => first.value.clone(),
            (Some(last), None) => last.value.clone(),
            (Some(left), Some(_))
                if at == left.at
                    && left
                        .value
                        .as_str()
                        .is_some_and(|text| Rgba::parse(text).is_none()) =>
            {
                left.value.clone()
            }
            (Some(left), Some(right)) => {
                let span = right.at - left.at;
                let t = if span > 0.0 {
                    (at - left.at) / span
                } else {
                    1.0
                };
                interpolate(&left.value, &right.value, left.interp.curve(t))
            }
            (None, None) => Value::Null,
        }
    }

    /// [`ViewParam::value_at`] as a number; none where that is not one.
    pub fn number_at(&self, at: f64) -> Option<f64> {
        self.value_at(at).as_f64()
    }
}

impl From<Value> for ViewParam {
    fn from(value: Value) -> Self {
        Self::Value(value)
    }
}

/// `a` `t` of the way to `b`, `t` already eased, by gauge-model's
/// `Value::interpolate`.
fn interpolate(a: &Value, b: &Value, t: f64) -> Value {
    if let (Value::String(from), Value::String(to)) = (a, b)
        && let Some(blended) = gauge_model::handles::blend_keys(from, to, t)
    {
        return Value::String(blended);
    }
    let model = |value: &Value| match value {
        Value::Number(number) => number.as_f64().map(gauge_model::Value::Number),
        Value::String(text) => Rgba::parse(text).map(gauge_model::Value::Color),
        _ => None,
    };
    match (model(a), model(b)) {
        (Some(from), Some(to)) => match from.interpolate(&to, t) {
            gauge_model::Value::Number(number) => Value::from(number),
            gauge_model::Value::Color(color) => Value::String(color.to_string()),
            _ => a.clone(),
        },
        _ => a.clone(),
    }
}

/// A keyframe of a [`ViewParam`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ViewKey {
    /// Seconds from its clip's first frame.
    pub at: f64,
    /// The same offset in whole frames of the sequence's rate.
    pub frame: i64,
    pub value: Value,
    /// How its curve takes the value to the next key's: a name, or a
    /// curve's handles `x1,y1,x2,y2`. One this build cannot read eases
    /// linearly.
    #[serde(with = "interp_name")]
    pub interp: Interp,
}

/// An [`Interp`] as the language writes it.
mod interp_name {
    use super::*;

    pub fn serialize<S: Serializer>(interp: &Interp, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&interp.name())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Interp, D::Error> {
        Ok(Value::deserialize(deserializer)?
            .as_str()
            .and_then(Interp::parse)
            .unwrap_or_default())
    }
}

/// A transition across the cut at the end of its `from` clip.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewTransition {
    pub id: String,
    pub from: String,
    pub to: String,
    pub fx: String,
    pub version: u32,
    /// Where it sits on the cut: `center`, `start`, or `end`.
    pub align: String,
    /// The region it covers, in seconds.
    pub start: f64,
    pub end: f64,
    pub duration: f64,
}

fn is_zero(count: &usize) -> bool {
    *count == 0
}

fn is_false(flag: &bool) -> bool {
    !flag
}
