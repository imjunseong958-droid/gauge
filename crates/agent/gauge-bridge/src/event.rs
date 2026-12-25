//! The events [`Bridge::poll`](crate::Bridge::poll) gives, one at a time: [`Event`], and
//! the payloads its variants carry.
//!
//! On the wire an event is one JSON object whose `type` names it, then its fields
//! (`{"type": "clock", "position": 2.5, "duration": 60.0, "dropped": 0}`). A field this
//! page marks as left out when empty or `None` is absent from that object then; one typed
//! `Option` without such a note is written as `null`. Numbers keep their kind: a float
//! field is written with its decimal point (`0.0`), and a float that is not finite as
//! `null`.
//!
//! Reading one back is lenient: an absent field reads as its default; an event without a
//! `type`, or of a `type` this build does not know, reads as [`Event::Unknown`], and an
//! agent update of a `kind` it does not know as [`AgentUpdate::Other`], so what a newer Gauge
//! wrote still reads. A snapshot's timelines that do not read are empty, and its proposals that do not
//! read are left out. What only a reader takes ([`AgentUpdate::Other`],
//! [`PreviewStatus::Other`]) is never sent.

use crate::CommandName;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub use gauge_mcp::harness::ListedModel;

pub use gauge_model::GeoSpreadsheet;
pub use gauge_runtime::{
    Author, AuthorKind, EditOp, EditParam, EditTempo, EditWarp, EditWarpKnot, ErrorCode, Interp,
    PendingProposal, ProjectionStatus, ProposalEntry, ProposalFreshness, ProposalStatus,
    ProposalVersion, RenderCodec, RenderQuality, RenderStatus, TimelineView, ViewBus, ViewClip,
    ViewEffect, ViewKey, ViewMarker, ViewMask, ViewOutline, ViewOutlineKey, ViewParam,
    ViewParamDef, ViewSend, ViewSequence, ViewSource, ViewSpeedKey, ViewTake, ViewTempo,
    ViewTempoPoint, ViewTrack, ViewTrackKind, ViewTransition, ViewWarp, ViewWarpKnot,
};

/// An event from the bridge. Each [`Command`](crate::Command) says which events answer it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    remote = "Self",
    tag = "type",
    rename_all = "snake_case",
    rename_all_fields = "camelCase"
)]
pub enum Event {
    // ------------------------------------------------------------ project
    /// The project as gauged has it (see [`Snapshot`]): on connecting, after every change
    /// and every command that answers with the state, and on `refresh` even when nothing
    /// changed.
    State {
        #[serde(default)]
        snapshot: Box<Snapshot>,
    },
    /// How the bridge's connection to gauged stands: `connecting`, then `ready`, or
    /// `disconnected` with why (gauged could not be reached or started, or went away).
    Connection {
        #[serde(default)]
        status: ConnectionStatus,
        #[serde(skip_serializing_if = "Option::is_none")]
        message: Option<String>,
    },
    /// Something refused or went wrong. `command` (with `code` from gauged, and `jobId`,
    /// `media`, `clip`, `of` or `format`) names a refused command; without one it is about
    /// the project, playback or the agent.
    Error(ErrorEvent),

    // ------------------------------------------------------------ agent
    /// The agent's stream: its words as they come, its status, each tool call as it starts
    /// and ends, and its answer.
    Agent(AgentUpdate),
    /// Whether an agent turn (or a request's versions) is running.
    AgentBusy {
        #[serde(default)]
        busy: bool,
    },
    /// Where the agent's turn stands; `failed` with why, which an `error {command: agent}`
    /// follows.
    AgentState {
        state: AgentState,
        #[serde(skip_serializing_if = "Option::is_none")]
        message: Option<String>,
    },
    /// Next steps to offer as buttons (one to three): the words on each and what pressing
    /// it asks.
    AgentNext {
        #[serde(default, deserialize_with = "steps")]
        steps: Vec<NextStep>,
    },
    /// Where a tool call is working, for the timeline and picture to follow: the positions
    /// on the program it looks at (as written: `4.5s`, `12f`, timecode) and the clips. Sent
    /// only when it names one of them.
    AgentFocus {
        #[serde(default)]
        tool: String,
        #[serde(default, deserialize_with = "times")]
        times: Vec<String>,
        #[serde(default, deserialize_with = "texts")]
        clips: Vec<String>,
    },
    /// How full the agent's context is: `used` of `limit`, in `units` (Gauge's own measure of
    /// its input allowance) or `tokens` (Claude Code's), for the turn's conversation.
    AgentContext {
        #[serde(default)]
        used: u64,
        #[serde(default)]
        limit: u64,
        #[serde(default)]
        unit: String,
        conversation: Option<String>,
    },
    /// The person's models a recipe's `generate` can name, from the providers of their own
    /// generation file (`file`, and whether it `exists`), each as `look` lists it; `error`
    /// when the file does not read.
    Models {
        #[serde(default)]
        file: String,
        #[serde(default)]
        exists: bool,
        #[serde(default)]
        models: Vec<ListedModel>,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    /// The conversations kept beside the project, newest first.
    Conversations {
        #[serde(default)]
        items: Vec<ConversationSummary>,
    },
    /// One conversation whole: after it is opened or changed, and as each agent turn in it
    /// begins and ends.
    Conversation(Conversation),

    // ------------------------------------------------------------ viewer
    /// Where the program is: its playhead and length in seconds, and the frames the
    /// presenter skipped as late since the program was opened or moved.
    Clock {
        #[serde(default)]
        position: f64,
        #[serde(default)]
        duration: f64,
        #[serde(default)]
        dropped: u64,
    },
    /// Whether the program is playing.
    Playback {
        #[serde(default)]
        playing: bool,
    },
    /// The captions on screen at the playhead, a line each (`""` for none).
    Caption {
        #[serde(default)]
        text: String,
    },
    /// The program's level about 20 times a second while it plays, and once with every
    /// value `null` when playback stops (a pause or the end of the program).
    Meter(MeterReading),
    /// The viewer's picture is of another program or preview now: drop the frame shown.
    ViewerReset,
    /// How the viewer's picture stands, and a viewer preview's render.
    Preview(Preview),
    /// How an effect, or a generator, looks on a clip: one per entry of `effect_previews`
    /// that has a picture.
    EffectPreview(EffectPreview),

    // ------------------------------------------------------------ finishing
    /// A render of the queue, or a captions file.
    Export(Export),
    /// gauged's render jobs, oldest first: the queued, the running and the newest finished
    /// (it keeps the newest 50), from any client, without the viewer's own previews. Sent
    /// on `render_queue` and after every change of status.
    RenderQueue {
        #[serde(default)]
        jobs: Vec<QueuedRender>,
    },

    // ------------------------------------------------------------ media
    /// Media that cannot play as the project names them, or that collaborators do not
    /// get. Sent when it changes.
    MediaStatus(MediaStatus),
    /// A making under way, the agent's or another program's: first with an empty
    /// `line` to say that the take began, then with each line its steps say.
    MediaMaking {
        #[serde(default)]
        media: String,
        #[serde(default = "first_take", deserialize_with = "take")]
        take: u32,
        #[serde(default)]
        line: String,
    },
    /// A making ended with `take`, which the media now is (the state follows).
    MediaMade {
        #[serde(default)]
        media: String,
        #[serde(default = "first_take", deserialize_with = "take")]
        take: u32,
    },
    /// A making stopped, with no take and the media as it was.
    MediaMakeCancelled {
        #[serde(default)]
        media: String,
    },
    /// Spatiotemporal interaction markers (3D contacts, screen overlaps, and Z-order swaps)
    /// extracted for the active project revision so the viewer can overlay them on the picture.
    Interactions {
        #[serde(default)]
        revision: u64,
        #[serde(default)]
        markers: Vec<InteractionMarker>,
    },
    /// 4-class Geometry Spreadsheet (`Detail`/`Primitive`/`Point`/`Vertex`) summaries for
    /// procedural `gen=mesh@1` clips at the requested sequence time.
    GeoSpreadsheet {
        #[serde(default)]
        revision: u64,
        #[serde(default)]
        clips: BTreeMap<String, GeoSpreadsheet>,
    },

    /// An event of a type this build does not know, or without one. It is never sent;
    /// one read from JSON is this, so what a newer Gauge wrote still reads.
    #[serde(other)]
    Unknown,
}

/// Kind of spatiotemporal interaction marker drawn over the viewer picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InteractionKind {
    Contact3d,
    ZSwap,
    ScreenOverlap,
}

/// One spatiotemporal interaction pin (with normalized `[u, v]` picture coordinates).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InteractionMarker {
    pub kind: InteractionKind,
    pub start_sec: f64,
    pub end_sec: f64,
    pub peak_sec: f64,
    #[serde(default)]
    pub clips: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_xy: Option<[f64; 2]>,
    #[serde(default)]
    pub penetrates: bool,
    #[serde(default)]
    pub note: String,
}

impl Serialize for Event {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Event::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for Event {
    /// An object without a text `type` is [`Event::Unknown`], as one of a type this build
    /// does not know is.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        if !value.get("type").is_some_and(Value::is_string) {
            return Ok(Event::Unknown);
        }
        Event::deserialize(value).map_err(serde::de::Error::custom)
    }
}

// ---------------------------------------------------------------- state

/// The project as gauged has it, beside the timelines of its open proposals.
///
/// `pendingProposal` is the first open proposal, else the newest settled one;
/// `proposalTimeline` is its timeline, while it is open. `proposals` lists every proposal
/// gauged keeps (at most 8), newest first; `proposalTimelines` has every open proposal's
/// timeline, and its earlier versions' made on this revision, by proposal id.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Snapshot {
    /// The canonical `.gauge` document.
    pub document: String,
    #[serde(deserialize_with = "timeline")]
    pub timeline: TimelineView,
    pub revision: u64,
    pub can_undo: bool,
    pub can_redo: bool,
    /// The first sequence's length, in seconds.
    pub duration: f64,
    pub pending_proposal: Option<PendingProposal>,
    /// 3 for the canonical `.gauge` document.
    pub source_version: u8,
    /// How `project.gauge` on disk stands against the project.
    pub projection_status: ProjectionStatus,
    /// What opening the project changed or left behind. Left out when empty.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub import_warnings: Vec<String>,
    #[serde(deserialize_with = "proposals")]
    pub proposals: Vec<ProposalEntry>,
    /// When the current revision was made, ISO 8601. Left out when gauged did not say.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision_time: Option<String>,
    /// The pending proposal's timeline, while it is open. Left out otherwise.
    #[serde(
        alias = "pendingTimeline",
        deserialize_with = "some_timeline",
        skip_serializing_if = "Option::is_none"
    )]
    pub proposal_timeline: Option<TimelineView>,
    #[serde(deserialize_with = "timelines")]
    pub proposal_timelines: BTreeMap<String, TimelineView>,
}

impl Snapshot {
    /// The newest open proposal.
    pub fn pending(&self) -> Option<&ProposalEntry> {
        self.proposals.iter().find(|proposal| proposal.is_pending())
    }

    /// The timeline `proposal` would leave: the version `shown` names when it is one of
    /// its versions and has a timeline here, else its own; the pending proposal's
    /// `proposal_timeline` when nothing else has one.
    pub fn timeline_of(
        &self,
        proposal: &ProposalEntry,
        shown: Option<&str>,
    ) -> Option<&TimelineView> {
        let version = shown.filter(|shown| {
            proposal.proposal_id == *shown
                || proposal
                    .versions
                    .iter()
                    .any(|version| version.proposal_id == *shown)
        });
        version
            .and_then(|id| self.proposal_timelines.get(id))
            .or_else(|| self.proposal_timelines.get(&proposal.proposal_id))
            .or_else(|| {
                self.pending()
                    .filter(|pending| pending.proposal_id == proposal.proposal_id)
                    .and(self.proposal_timeline.as_ref())
            })
    }
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            document: String::new(),
            timeline: TimelineView::default(),
            revision: 0,
            can_undo: false,
            can_redo: false,
            duration: 0.0,
            pending_proposal: None,
            source_version: 3,
            projection_status: ProjectionStatus::Current,
            import_warnings: Vec::new(),
            proposals: Vec::new(),
            revision_time: None,
            proposal_timeline: None,
            proposal_timelines: BTreeMap::new(),
        }
    }
}

/// How the connection to gauged stands. Read back, `connected` is `ready`, `failed` and
/// `error` are `disconnected`, and anything else is `connecting`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConnectionStatus {
    #[serde(alias = "connected")]
    Ready,
    #[serde(alias = "failed", alias = "error")]
    Disconnected,
    #[default]
    #[serde(other)]
    Connecting,
}

/// An `error`: what went wrong, and which command it refused, with what it was about.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ErrorEvent {
    pub message: String,
    /// Why, without what was refused, where the message says both: of `cannot make m1: it is
    /// being made already`, `it is being made already`, for a window that names the media
    /// itself. Show this rather than cut the message's words.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
    /// Which refusal it is, where it has a code: gauged's (`INVALID_RENDER_OUTPUT`,
    /// `REVISION_CONFLICT`, ...), or the bridge's own for steps still in a recipe file
    /// (`STEPS_NOT_CARRIED`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<ErrorCode>,
    /// The command refused, by its `type` (`export`, `forward`, ...), or what it is about
    /// (`agent`, `conversation`, `media_make`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<CommandName>,
    /// The render job that failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media: Option<String>,
    /// The captions format asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

// ---------------------------------------------------------------- agent

/// The agent's stream, by `kind`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    remote = "Self",
    tag = "kind",
    rename_all = "snake_case",
    rename_all_fields = "camelCase"
)]
pub enum AgentUpdate {
    /// More of the agent's words.
    Delta {
        #[serde(default)]
        text: String,
    },
    /// Reasoning streamed by the model while working.
    Thinking {
        #[serde(default)]
        text: String,
    },
    /// A follow-up message injected into the running turn.
    Steered {
        #[serde(default)]
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<f64>,
    },
    /// What the agent is doing: planning its next step, an MCP server connected or
    /// skipped, stopped.
    Status {
        #[serde(default)]
        text: String,
    },
    /// A tool call, said as it starts (`running`) and again in its place once it ends.
    /// `rendered` comes with its end: whether the cut itself was rendered, which is what
    /// Gauge was asked to make.
    Tool {
        #[serde(default)]
        id: String,
        #[serde(default)]
        state: ToolState,
        #[serde(default)]
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        rendered: Option<bool>,
    },
    /// The agent's answer.
    Done {
        #[serde(default)]
        text: String,
    },
    /// An update of a `kind` this build does not know (or without one), with its words.
    /// Only a reader makes it; it is never sent.
    #[serde(skip)]
    Other { kind: String, text: String },
}

impl Serialize for AgentUpdate {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            AgentUpdate::Other { kind, text } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("kind", kind)?;
                map.serialize_entry("text", text)?;
                map.end()
            }
            update => AgentUpdate::serialize(update, serializer),
        }
    }
}

impl<'de> Deserialize<'de> for AgentUpdate {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        let text = |key: &str| value[key].as_str().unwrap_or_default().to_owned();
        match value["kind"].as_str() {
            Some("delta" | "thinking" | "steered" | "status" | "tool" | "done") => {
                AgentUpdate::deserialize(value).map_err(serde::de::Error::custom)
            }
            _ => Ok(AgentUpdate::Other {
                kind: text("kind"),
                text: text("text"),
            }),
        }
    }
}

/// Where a tool call is. Read back, a state this build does not know is `running`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolState {
    Done,
    Failed,
    #[default]
    #[serde(other)]
    Running,
}

/// Where an agent turn stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentState {
    Running,
    /// It staged a proposal for review.
    AwaitingReview,
    Aborted,
    Completed,
    Failed,
}

impl AgentState {
    /// As the wire writes it: `running`, `awaiting_review`, `aborted`, `completed`,
    /// `failed`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::AwaitingReview => "awaiting_review",
            Self::Aborted => "aborted",
            Self::Completed => "completed",
            Self::Failed => "failed",
        }
    }
}

/// A next step to offer: the words on its button, and what pressing it asks.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NextStep {
    pub label: String,
    pub request: String,
}

/// A conversation as the sidebar lists it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ConversationSummary {
    pub id: String,
    pub title: String,
    /// ISO 8601.
    pub created: String,
    pub updated: String,
    pub archived: bool,
    /// How many items it has.
    pub count: usize,
}

/// One conversation whole, as its file holds it, kept in `.gauge/conversations/<id>.json`
/// beside the project.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Conversation {
    pub id: String,
    pub title: String,
    pub created: String,
    pub updated: String,
    pub archived: bool,
    pub items: Vec<ConversationItem>,
}

/// One line of a conversation: the person's request (`you`) or Gauge's answer (`gauge`),
/// with what Gauge did on the way.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ConversationItem {
    pub id: String,
    /// `you` or `gauge`.
    pub kind: String,
    pub text: String,
    /// When it was said, ISO 8601.
    pub at: String,
    /// Where the playhead was when it was asked, in seconds of the program. Left out when
    /// `None`, as are the empty, false and `None` fields after it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timecode: Option<f64>,
    /// Gauge's finished tool calls and statuses, one line each.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<String>,
    /// Indices into `steps` of tool calls that failed.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub failed_steps: Vec<usize>,
    /// Reasoning streamed by the model during this turn, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    /// How long the model spent thinking in this turn, in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thought_seconds: Option<f64>,
    /// How long Gauge worked, in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub error: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub stopped: bool,
    /// The proposal the turn staged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proposal: Option<String>,
    /// The makings Gauge asked the person to run, each a card with Make.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub asks: Vec<ConversationAsk>,
    /// The files Gauge made in the turn for the person to take: the cut rendered whole, a
    /// timeline for another editor, captions. Each is a path, from the project's folder
    /// where it is inside it. Offer to open each and to show where it is; one may be gone.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
}

/// A making an agent asked for and the person has to say yes to: the media, how many
/// takes (one unless said), the first of them, and the plan as the person is asked about
/// it: `text`, the words the agent was answered with, and `why`, `steps` and `notes`, the
/// parts gauge-mcp wrote them from. Show the parts; the words are the agent's, and change as
/// it needs. An ask kept before the parts were carried has only its words.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ConversationAsk {
    pub media: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rolls: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub take: Option<u32>,
    pub text: String,
    /// What the making is for, as the agent said it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
    /// Each step as it would run, in order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<String>,
    /// What its model has said it does not take.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

// ---------------------------------------------------------------- viewer

/// A meter reading: peak and RMS of left and right in dBFS (at least -120), BS.1770
/// momentary and short-term loudness in LUFS (`null` until 400 ms or 3 s were heard), and
/// the program time it reaches. Every value is `null` in the reading that says playback
/// stopped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct MeterReading {
    pub peak: Option<[f64; 2]>,
    pub rms: Option<[f64; 2]>,
    pub momentary: Option<f64>,
    pub short_term: Option<f64>,
    pub at: Option<f64>,
}

/// How the viewer's picture stands. The program shows `ready` (natively) or `live` (drawn
/// by the compositor, with a note of what it does not match yet in `message`), or needs a
/// rendered preview (`required`, or `unavailable` when none can be made, with why). A
/// viewer preview's render is `running` with its `progress` (0..1), then `ready` once it
/// plays with `proposalId` the proposal it shows; or `failed`, `stopped` (answering a
/// `preview_stop`) or `exited` (answering a `preview_exit`). A proposal previewed live
/// (`preview_live`) plays as the program does, `ready` or `live`, with `proposalId` and
/// `side`, the one of its two sides the viewer shows; `exited` with its `proposalId` once it
/// is no longer previewed. Fields are left out when `None`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Preview {
    pub status: PreviewStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proposal_id: Option<String>,
    /// Of a proposal previewed live: which side the viewer shows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub side: Option<PreviewSide>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// The two sides of a proposal previewed live: the project as it is, and what accepting the
/// proposal makes of it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreviewSide {
    Committed,
    #[default]
    Proposed,
    /// A side this build does not know. Only a reader makes it; it is never sent.
    #[serde(other)]
    Other,
}

/// See [`Preview`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreviewStatus {
    #[default]
    Ready,
    Live,
    Required,
    Unavailable,
    Running,
    /// A render finished as an output rather than played. No viewer preview ends so.
    Completed,
    Failed,
    Stopped,
    Exited,
    /// A status this build does not know. Only a reader makes it; it is never sent.
    #[serde(other)]
    Other,
}

impl PreviewStatus {
    /// As the wire writes it (`ready`, `live`, `required`, ...); empty for a status this
    /// build does not know.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Live => "live",
            Self::Required => "required",
            Self::Unavailable => "unavailable",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Stopped => "stopped",
            Self::Exited => "exited",
            Self::Other => "",
        }
    }
}

/// How an effect looks: `width` by `height` RGBA pixels, base64 (padded), and the entry's
/// key, else the request's (left out when neither has one).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct EffectPreview {
    pub clip: String,
    pub fx: String,
    pub width: u32,
    pub height: u32,
    pub rgba: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
}

// ---------------------------------------------------------------- finishing

/// An `export`: a captions file (which has `kind`), or a render of the queue.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Export {
    Captions(CaptionsExport),
    Render(RenderExport),
}

/// A render of the queue: `queued` (with `progress` 0), `running` with its progress
/// (0..1), then `completed` (progress 1), `failed` (with why in `message`, which an `error
/// {command: export, jobId}` follows) or `cancelled`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderExport {
    pub status: ExportStatus,
    #[serde(default)]
    pub job_id: String,
    /// The job's name, or what it renders (Master, Review copy, Full render, Preview).
    #[serde(default)]
    pub name: String,
    /// The file it writes: a folder takes the next free name ("Master 2.mov").
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub progress: f64,
    #[serde(default)]
    pub quality: Option<RenderQuality>,
    #[serde(default)]
    pub codec: Option<RenderCodec>,
    /// The sequence rendered; left out for the first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// A captions file written (`completed`, with `path` and `progress` 1) or not (`failed`,
/// with `message`). `kind` is `captions`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptionsExport {
    pub status: ExportStatus,
    pub kind: String,
    /// `srt` or `vtt`.
    #[serde(default)]
    pub format: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// Where an export stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

/// An export stands as its render job does: the two have the same names.
impl From<ExportStatus> for RenderStatus {
    fn from(status: ExportStatus) -> Self {
        match status {
            ExportStatus::Queued => Self::Queued,
            ExportStatus::Running => Self::Running,
            ExportStatus::Completed => Self::Completed,
            ExportStatus::Failed => Self::Failed,
            ExportStatus::Cancelled => Self::Cancelled,
        }
    }
}

impl ExportStatus {
    /// As the wire writes it: `queued`, `running`, `completed`, `failed`, `cancelled`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// One job of the render queue. `status` is gauged's, except that the job this bridge renders
/// reads as running with its progress (0..1) as soon as it starts.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct QueuedRender {
    pub job_id: String,
    pub name: String,
    /// Null for a job gauged recorded before renders kept it; absent reads as empty.
    #[serde(default = "absent_is_empty")]
    pub quality: Option<RenderQuality>,
    /// Null for a job gauged recorded before renders kept it; absent reads as empty.
    #[serde(default = "absent_is_empty")]
    pub codec: Option<RenderCodec>,
    pub sequence: Option<String>,
    pub status: RenderStatus,
    pub progress: f64,
    #[serde(default = "absent_is_empty")]
    pub output_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// A [`QueuedRender`] field left out reads as an empty value, and only one written as null
/// as none: the editor leaves out of its queue the jobs an older gauged recorded without them.
fn absent_is_empty<T: Default>() -> Option<T> {
    Some(T::default())
}

// ---------------------------------------------------------------- presets

/// A preset's media slot: how long, which streams, and how many of its clips use it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PresetSlot {
    pub id: String,
    pub seconds: f64,
    pub video: bool,
    pub audio: bool,
    pub clips: usize,
}

/// A media a preset makes from the steps under its line: the slot it is of frame for frame
/// where it is one's (else `null`), its steps as the document writes them, and how many of
/// the preset's clips use it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PresetMade {
    pub id: String,
    pub of: Option<String>,
    pub steps: Vec<String>,
    pub clips: usize,
}

// ---------------------------------------------------------------- media

/// Media that cannot play as the project names them, or that collaborators do not get:
/// offline (no file), Git LFS pointers (the file was not downloaded), and external files
/// (outside the project folder, or ignored by Git). Each media id is in at most one list,
/// in that order.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MediaStatus {
    pub missing: Vec<String>,
    pub pointers: Vec<String>,
    pub external: Vec<String>,
}

// ---------------------------------------------------------------- lenient reading

/// A making's take where none is said: its first.
fn first_take() -> u32 {
    1
}

/// A making's take: a whole number (held to 32 bits), else its first.
fn take<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u32, D::Error> {
    Ok(Value::deserialize(deserializer)?.as_u64().unwrap_or(1) as u32)
}

/// Next steps: each `{label, request}`, or plain words as both; anything else is left out.
fn steps<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<NextStep>, D::Error> {
    let value = Value::deserialize(deserializer)?;
    let text = |step: &Value, key: &str| step[key].as_str().unwrap_or_default().to_owned();
    Ok(value
        .as_array()
        .map(|steps| {
            steps
                .iter()
                .filter_map(|step| match step {
                    Value::String(words) => Some(NextStep {
                        label: words.clone(),
                        request: words.clone(),
                    }),
                    Value::Object(_) => Some(NextStep {
                        label: text(step, "label"),
                        request: text(step, "request"),
                    }),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default())
}

/// Times as written: each text, a number as its digits; anything else is left out.
fn times<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    let value = Value::deserialize(deserializer)?;
    Ok(value
        .as_array()
        .map(|times| {
            times
                .iter()
                .filter_map(|time| match time {
                    Value::String(text) => Some(text.clone()),
                    Value::Number(number) => Some(number.to_string()),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default())
}

/// Texts; anything else is left out.
fn texts<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    let value = Value::deserialize(deserializer)?;
    Ok(value
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default())
}

/// A timeline that does not read as one is empty, as the bridge reads gauged's.
fn timeline_of_value(value: Value) -> TimelineView {
    serde_json::from_value(value).unwrap_or_default()
}

fn timeline<'de, D: Deserializer<'de>>(deserializer: D) -> Result<TimelineView, D::Error> {
    Ok(timeline_of_value(Value::deserialize(deserializer)?))
}

/// The pending proposal's timeline: one that is not an object is none.
fn some_timeline<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<TimelineView>, D::Error> {
    let value = Value::deserialize(deserializer)?;
    Ok(value.is_object().then(|| timeline_of_value(value)))
}

/// Proposals' timelines by id; an entry that is not an object is left out.
fn timelines<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, TimelineView>, D::Error> {
    let value = Value::deserialize(deserializer)?;
    let Value::Object(timelines) = value else {
        return Ok(BTreeMap::new());
    };
    Ok(timelines
        .into_iter()
        .filter(|(_, timeline)| timeline.is_object())
        .map(|(id, timeline)| (id, timeline_of_value(timeline)))
        .collect())
}

/// Proposals, each (and each of its versions) with what it leaves out at its default (by
/// Gauge, current, version 0); one that still does not read is left out.
fn proposals<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<ProposalEntry>, D::Error> {
    let value = Value::deserialize(deserializer)?;
    let Value::Array(items) = value else {
        return Ok(Vec::new());
    };
    let text = || Value::from("");
    let number = || Value::from(0);
    let fill = |item: &mut Value, defaults: &[(&str, Value)]| {
        if let Some(fields) = item.as_object_mut() {
            for (key, default) in defaults {
                fields
                    .entry(key.to_string())
                    .or_insert_with(|| default.clone());
            }
        }
    };
    let version_defaults = [
        ("version", number()),
        ("proposalId", text()),
        ("baseRevision", number()),
        ("script", text()),
        ("documentDiff", text()),
    ];
    let defaults = [
        ("proposalId", text()),
        ("status", text()),
        ("freshness", Value::from("current")),
        ("baseRevision", number()),
        ("script", text()),
        ("documentDiff", text()),
        (
            "author",
            serde_json::json!({"kind": "gauge", "name": "Gauge"}),
        ),
        ("version", number()),
    ];
    Ok(items
        .into_iter()
        .filter_map(|mut item| {
            if !item.is_object() {
                return None;
            }
            fill(&mut item, &defaults);
            if let Some(versions) = item.get_mut("versions").and_then(Value::as_array_mut) {
                for version in versions {
                    fill(version, &version_defaults);
                }
            }
            serde_json::from_value(item).ok()
        })
        .collect())
}
