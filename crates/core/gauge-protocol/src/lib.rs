//! What gauged and its clients say to each other.
//!
//! gauged is the only owner of a project; the editor, the terminal agent and the MCP server
//! reach it through the same requests and read the same answers. This crate is those words
//! and nothing that carries them out: a client that only needs to say or read them takes
//! this crate, and need not take gauged with it.
//!
//! A [`RuntimeRequest`] asks, in a [`RequestEnvelope`]; a [`RuntimeResponse`] or a
//! [`RuntimeError`] answers. What a client is shown of the project is a [`StateSnapshot`],
//! with its [`TimelineView`] and its proposals; what an editor's gesture changes is an
//! [`EditOp`]. A parameter's value is a [`ViewParam`] as a view shows it, and an
//! [`EditParam`] as an op sets it. The values gauged writes as names ([`ErrorCode`], the statuses, a render's
//! quality and codec, an author's kind) are enums that keep a name this build does not know.

mod author;
mod canonical;
mod edit;
mod error;
mod named;
pub mod permissions;
mod render;
mod request;
mod state;
mod status;
mod view;

/// The canonical code-first agent tool names exposed by Gauge's harness and MCP server:
/// `observe` reads state/frames/measures/catalog, `python` runs sandboxed `gpy` authoring &
/// solver scripts with automatic CAS proposal collection, and `produce` makes deliverables
/// and media.
pub const TOOL_NAMES: &[&str] = &["observe", "python", "produce"];

/// Names the harness still answers to for legacy chats and internal in-process callers,
/// though MCP `tools/list` and external `tools/call` expose none of them.
pub const FORMER_TOOL_NAMES: &[&str] = &[
    "look", "edit", "render", "make", "run", "solve", "tx", "script",
];

pub use author::{Author, AuthorKind};
pub use canonical::{canonical_json, canonicalize_json, to_canonical_json_string};
pub use edit::{
    EditKey, EditOp, EditParam, EditWarp, EditWarpKnot, GeneratorSpec, MaskOutline, RateSpec,
    SpeedKeySpec, TrimSide,
};
pub use error::{ErrorCode, RuntimeError};
/// A keyframe's ease ([`ViewKey::interp`], [`EditKey::interp`]), the model's own.
pub use gauge_model::Interp;
pub use named::Unnamed;
pub use render::{RenderJob, RenderRange, StartRenderOptions, MAX_RENDER_RANGE_SECONDS};
pub use request::{validate_actor, RequestEnvelope, RuntimeRequest, RuntimeResponse};
pub use state::{
    FileChange, PendingProposal, Preimage, ProposalEntry, ProposalFreshness, ProposalVersion,
    StateSnapshot, MAX_PROPOSALS, SOURCE_VERSION,
};
pub use status::{ProjectionStatus, ProposalStatus, RenderCodec, RenderQuality, RenderStatus};
pub use view::{
    TimelineView, ViewClip, ViewEffect, ViewKey, ViewMarker, ViewMask, ViewObserverCut,
    ViewOutline, ViewOutlineKey, ViewOutputGraph, ViewOutputKernelOp, ViewOutputOverlay, ViewParam,
    ViewParamDef, ViewSequence, ViewSource, ViewSpeedKey, ViewTake, ViewTrack, ViewTrackKind,
    ViewTransition, ViewWarp, ViewWarpKnot, ViewWorld,
};
