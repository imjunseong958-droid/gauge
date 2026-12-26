//! The Gauge editing kernel.
//!
//! Exact time, the typed project model, the feature catalog, validation, and
//! the NLE edit operations. Every surface (editor, agent, MCP, render) reads
//! and writes projects through this crate; text and wire formats live outside.

pub mod catalog;
pub mod clock;
pub mod diag;
pub mod expr;
mod features;
pub mod handles;
pub mod id;
pub mod kernel_stdlib;
pub mod making;
pub mod merkle;
pub mod model;
pub mod ops;
mod path;
pub mod program;
pub mod speed;
pub mod time_map;
pub mod validate;
pub mod value;
pub mod world;
pub use gauge_spacetime::{physics, recent, time, time_warp};

pub use catalog::{Area, Catalog, Domain, Engine, FxDef, FxKind, ParamDef, ParamType};
pub use clock::{
    continuity, Affine, ClockMorphism, ClockReading, Continuity, FrameAsk, PastEnd, TimeChain,
};
pub use diag::{Diagnostic, Missing, MissingKind, Severity, Span};
pub use expr::{AudioBand, AudioTable, AudioTrackCurve};
pub use features::parse_features;
pub use gauge_color::ColorSpace;
pub use gauge_geom::geo::GeoSpreadsheet;
pub use gauge_geom::graph::{GeoGraphSpec, GeoNode, GeoOp, VdbBoolMode};
pub use id::{Id, IdGen, InvalidId};
pub use making::Pass;
pub use merkle::{
    catalog_digest, file_stamps_digest, referenced_files, MerkleHash, ProjectMerkle,
    SequenceMerkle, TrackMerkle,
};
pub use model::{
    track_role, Align, AudioInfo, Clip, ClipAt, Content, Effect, Marker, MarkerColor, Mask,
    MaskMode, MaskShape, Media, OutlineKey, Params, Project, Retime, Sequence, Synced, Track,
    TrackKind, Transition, VideoInfo, TRACK_ROLES,
};
pub use ops::{
    apply, ChannelFx, ClipChange, Edge, MarkerChange, NewClip, Op, Rejected, Report,
    SequenceChange, Steps, TrackChange, TrackRoleChange,
};
pub use path::{parse_moves, parse_path_points, parse_points, MotionPath, PathPoint};
pub use recent::Recent;
pub use speed::{Ramp, RampKey, Speed};
pub use time::{Rate, Ratio, Time, TimeError};
pub use time_map::TimeMap;
pub use time_warp::{Preimage, Stratum, StratumKind, TimeWarp, WarpInterp, WarpKnot};
pub use validate::validate;
pub use world::{
    EntityRole, ObserverCut, OutputEdit, OutputGraph, OutputKernelOp, OutputOverlay, OverlayKind,
    OverlayStage, Physics, World,
};

/// The effect that gives a `gen=shape` clip another outline. It draws no pass of its own: the shape
/// reads it where it draws.
pub const SHAPE_OUTLINE: &str = "shape.outline";

/// The generator that draws nothing and holds a number over time for a model: a recipe's
/// `generate … signal=<clip>` hands it what [`SIGNAL_VALUE`] comes to on each frame.
pub const SIGNAL: &str = "signal";

/// The parameter of a [`SIGNAL`] clip that is the signal: 0 to 1, keyframed.
pub const SIGNAL_VALUE: &str = "value";

/// The axes of a variable font a title can set, by the tags fonts name them with.
pub const TITLE_AXES: [[u8; 4]; 5] = [*b"wght", *b"wdth", *b"slnt", *b"opsz", *b"ital"];

/// The style a title's face is asked for by, from its `style` and `weight`: the style name, with
/// the weight in front of it where one is set (above 0), which then holds over a weight the name
/// gives ("900 italic", "300 Black").
pub fn title_face(style: &str, weight: f64) -> String {
    let style = style.trim();
    if weight > 0.0 && weight.is_finite() {
        format!("{} {style}", weight.round() as u32)
            .trim_end()
            .to_owned()
    } else {
        style.to_owned()
    }
}
pub use value::{Bezier, Interp, Keyframe, Param, Rgba, Value};
