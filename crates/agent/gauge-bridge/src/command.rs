//! The commands [`Bridge::send`](crate::Bridge::send) takes: one JSON object each, whose
//! `type` names it (`{"type": "seek", "position": 2.5}`), as [`Command`] reads and writes it.
//! Each variant says what it does, what answers it, and when it is refused.

use crate::{conversations, paperwork, previews, queue};
use gauge_mcp::permissions::Mode;
use gauge_providers::{OpenAiApiMode, ProviderName};
use serde::{Deserialize, Serialize};

/// The agent's settings an `agent` command carries beside its own fields. They are
/// request-scoped, so switching providers never changes the project or leaks credentials
/// into its state.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentSettings {
    /// Who answers; none picks one from the environment (`GAUGE_PROVIDER`, else the key
    /// given, else Anthropic).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<ChatProvider>,
    #[serde(rename = "apiMode", default, skip_serializing_if = "Option::is_none")]
    pub api_mode: Option<OpenAiApiMode>,
    #[serde(rename = "apiKey", default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(rename = "baseUrl", default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(rename = "mcpEnabled", default)]
    pub mcp_enabled: bool,
    #[serde(rename = "mcpConfigVersion", default)]
    pub mcp_config_version: u64,
}

/// Who answers in Gauge chat: a model API with a key, or the person's own
/// Claude Code, signed in to their Claude account.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ChatProvider {
    Anthropic,
    Openai,
    /// The installed Claude Code, signed in on its own, with this project's gauge-mcp and
    /// the tools of its own the chat's mode allows; it needs no key.
    ClaudeCode,
    /// The installed Codex, signed in on its own, with this project's gauge-mcp and its
    /// own tools held to the chat's mode by its sandbox; it needs no key.
    Codex,
}

impl ChatProvider {
    pub(crate) fn api(self) -> Option<ProviderName> {
        match self {
            Self::Anthropic => Some(ProviderName::Anthropic),
            Self::Openai => Some(ProviderName::Openai),
            Self::ClaudeCode | Self::Codex => None,
        }
    }
}

/// A command for the bridge. [`Bridge::send`](crate::Bridge::send) returns `false` when
/// it refuses one: it does not read as one, it cannot be taken as it is (a seek before 0,
/// an agent turn while one runs), or its bounded queue is full.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Command {
    /// Ask gauged for the project and send its `state` even when nothing changed.
    Refresh,
    /// Reach gauged again, starting it when none runs for the project: `connection`, then
    /// `state`.
    Reconnect,
    /// Render a preview of the program, or of what the pending proposal `proposalId` would
    /// make of it, over `start..start + duration` seconds when given (both or neither, at
    /// most 120 s), and play it in place of the program: `preview {status: running,
    /// progress}`, then `ready` once it plays. One viewer preview renders at a time; one
    /// sent meanwhile is an `error`, and so is a range with only one of its ends. It is not
    /// an output and never shows in the render queue. A proposal previewed live ends as it is
    /// sent: `preview {status: exited, proposalId}`.
    Preview {
        #[serde(
            rename = "proposalId",
            default,
            skip_serializing_if = "Option::is_none"
        )]
        proposal_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration: Option<f64>,
    },
    /// Preview the open proposal version `proposalId` live, or leave the one previewed live
    /// with none: what accepting it would make of the project, worked out in memory as gauged
    /// accepts it and played by the viewer's own compositor in place of the program at once,
    /// with no render and nothing written to the project folder. It plays as the program does:
    /// `preview {status: ready | live, proposalId, side: proposed}` (or `required` and why,
    /// where the compositor cannot draw it yet); leaving it is `preview {status: exited,
    /// proposalId}`, and so is its end once it is accepted, rejected or made out of date, once
    /// the project no longer reads, once a rendered preview or `preview_stop` is sent, and
    /// once another version replaces it. Only a version made on the revision the project is
    /// at is previewed; another is refused with `error {command: preview_live}`. Rendered
    /// previews sent before it stop and say nothing more (with none, they answer `stopped`,
    /// as for `preview_stop`); and a leave sent after it, before it starts, keeps it from
    /// starting.
    PreviewLive {
        #[serde(
            rename = "proposalId",
            default,
            skip_serializing_if = "Option::is_none"
        )]
        proposal_id: Option<String>,
    },
    /// Show `side` of the proposal previewed live: `committed`, the program as it is, or
    /// `proposed`, what the proposal makes of it, swapped in place at the playhead, for the
    /// person to see one against the other. `preview {status, proposalId, side}` follows.
    /// Refused while no proposal is previewed live.
    PreviewSide {
        side: crate::event::PreviewSide,
    },
    /// Stop every preview sent before it, the one rendering and one not begun alike: each
    /// answers `preview {status: stopped}`, and with none to stop the stop answers so at
    /// once. A proposal previewed live ends too: `preview {status: exited, proposalId}`.
    PreviewStop,
    /// Stop the previews as `preview_stop` does and play the program again: `preview
    /// {status: exited}`, then `viewer_reset` and the program's own preview status when a
    /// preview was showing.
    PreviewExit,
    /// Bring a file into the project. A project with a `media/` folder gets a copy there
    /// first (`<stem>-<8 hex of its SHA-256>.<ext>`, so every collaborator's copy of one file
    /// has one name), and the path is stored relative to the project. A file that does not
    /// read as media, or cannot be copied, is an `error`; else the `state` follows.
    Import {
        path: String,
        /// Add it to the project's media without cutting it into the program.
        #[serde(
            default,
            rename = "mediaOnly",
            skip_serializing_if = "std::ops::Not::not"
        )]
        media_only: bool,
    },
    /// Take back the last edit made on `revision`: the `state`, or an `error`.
    Undo {
        revision: u64,
    },
    /// Make again the last edit undone on `revision`: the `state`, or an `error`.
    Redo {
        revision: u64,
    },
    /// Accept a pending proposal on `revision`, which makes the others stale; an earlier
    /// version's id accepts that version: the `state`, or an `error`.
    Accept {
        #[serde(rename = "proposalId")]
        proposal_id: String,
        revision: u64,
    },
    /// Reject a pending proposal on `revision`: the `state`, or an `error`.
    Reject {
        #[serde(rename = "proposalId")]
        proposal_id: String,
        revision: u64,
    },
    /// Bring a stale proposal onto the project as it is, as its next version (a new
    /// `proposalId`, freshness current) to be reviewed again: its operations run again
    /// with each place they name moved with the clips that held it. Where a clip a line
    /// names, or a place was on, has been cut, moved or removed since, it is `error
    /// {command: forward, code, message}` naming the clip, and the proposal is left as it
    /// was.
    Forward {
        #[serde(rename = "proposalId")]
        proposal_id: String,
        revision: u64,
    },
    /// A request to Gauge's agent. Its stream follows as `agent_busy`, `agent_state`,
    /// `agent`, `agent_focus`, `agent_context` and `agent_next` events, and
    /// the turn is kept in its conversation (`conversation`, `conversations`). One turn runs
    /// at a time: one sent while another runs, or with empty text, is refused.
    Agent {
        text: String,
        /// The clip, range, or playhead the request is about, in sequence frames.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        focus: Option<gauge_providers::Focus>,
        /// The conversation the turn goes on in; none starts a new one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        conversation: Option<String>,
        /// Where the playhead was when it was asked, in seconds.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<f64>,
        /// What Gauge may do without asking, as chosen in the editor: `ask`,
        /// `accept-edits` or `auto`. None is the person's own file's say; a name that is
        /// none of them asks.
        #[serde(default, skip_serializing_if = "Option::is_none", with = "mode_named")]
        permissions: Option<Mode>,
        #[serde(flatten)]
        settings: AgentSettings,
    },
    /// Steer the running agent turn with a follow-up message. Accepted only while
    /// a single-agent turn is running and `text` is non-empty; delivered immediately
    /// into the active session (or run right after it if the turn finished at the
    /// same instant).
    AgentSteer {
        text: String,
        /// The clip, range, or playhead the follow-up is about, in sequence frames.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        focus: Option<gauge_providers::Focus>,
        /// Where the playhead was when it was sent, in seconds.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<f64>,
    },
    /// Stop the agent's turn. Refused only when the turn's
    /// stop cannot be reached at that moment.
    Abort,
    Play,
    Pause,
    /// Move the playhead to `position` seconds; one before 0, or not finite, is refused.
    /// No event answers it but the clock.
    Seek {
        position: f64,
        /// The pointer is still moving: the nearest picture shows at once, and a later
        /// seek without this flag is exact.
        #[serde(default)]
        scrub: bool,
    },
    /// The program's volume while it plays.
    Volume {
        value: f32,
    },
    /// Queue a render with gauged at once: `export {status: queued, jobId, name, path,
    /// progress: 0, quality, codec, sequence?}`, then its turn on the render queue's thread
    /// (`running`, then `completed`, `failed` or `cancelled`). A refusal is `error
    /// {message, code, command: export}` and nothing is queued.
    Export(queue::ExportRequest),
    /// Take a queued render out of the queue, or stop the one rendering: `export {status:
    /// cancelled}` and the `render_queue`. A finished job stays as it is.
    ExportCancel {
        #[serde(rename = "jobId")]
        job_id: String,
    },
    /// The render jobs gauged keeps: `render_queue`.
    RenderQueue,
    /// The captions as SRT or WebVTT: `export {status: completed, kind: captions, format,
    /// path}`, or `export {status: failed, kind, format, message}` with `error {message,
    /// command: export_captions, format}`.
    ExportCaptions(paperwork::CaptionsRequest),
    /// The person's models a recipe's `generate` can name, from their own generation file:
    /// `models {file, exists, models, error?}`.
    Models,
    /// Load a `project.gauge` changed outside Gauge (a git pull in a terminal, a text
    /// editor) as one revision: the `state`, or an `error`.
    ProjectionImport,
    /// Write the editor's project over a `project.gauge` changed outside Gauge: the `state`,
    /// or an `error`.
    ProjectionRepair,
    /// Republish the state with the viewer's media reopened: files changed on disk under
    /// an unchanged document. Sent by the bridge's own workers only, and never read from
    /// or written as JSON.
    #[doc(hidden)]
    #[serde(skip)]
    Reload,
    /// gauged says the project changed: publish its state. Sent by the bridge's own workers
    /// only, and never read from or written as JSON.
    #[doc(hidden)]
    #[serde(skip)]
    Changed,
    /// How `effects` would look on `clip`, on its picture at sequence time `at`, or a
    /// generator alone on black: an `effect_preview` event per entry that has a picture,
    /// `width` pixels wide (at most 640, even). A newer request stops an older one.
    EffectPreviews(previews::Request),
    /// The conversations kept beside the project, in `.gauge/conversations/`: list
    /// (`conversations`), open (`conversation`), archive, rename or delete one
    /// (`conversation`, but for delete, and `conversations`). A refusal is `error
    /// {message, command: conversation}`.
    Conversations(conversations::Request),
    /// Switch the live viewer compositor pass (`"picture"`, `"cue"`, `"clay"`, `"depth"`,
    /// `"relative"`, `"normals"`, `"motion"`, `"ids"`).
    ViewerPass {
        pass: String,
    },
    /// Compute the spatiotemporal interaction report (3D contacts, screen overlaps, Z-swaps)
    /// for the active project sequence and emit [`Event::Interactions`].
    Interactions,
    /// Apply typed [`gauge_runtime::EditOp`]s atomically on `revision` (e.g. Track Solo/FX,
    /// Track/Bus Aux Sends, Sequence Tempo/TimeWarp) and publish the resulting `state`.
    ApplyOps {
        ops: Vec<gauge_runtime::EditOp>,
        revision: u64,
    },
    /// Inspect the 4-class Geometry Spreadsheet (`Detail`/`Primitive`/`Point`/`Vertex`) for
    /// procedural `gen=mesh@1` clips at `at_flicks` and emit [`Event::GeoSpreadsheet`].
    GeoSpreadsheet {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sequence: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        clip: Option<String>,
        #[serde(default, rename = "atFlicks")]
        at_flicks: i64,
        #[serde(default = "default_spreadsheet_rows", rename = "maxRows")]
        max_rows: usize,
    },
}

fn default_spreadsheet_rows() -> usize {
    16
}

impl Command {
    /// Its name, as its `type` says it on the wire.
    pub fn name(&self) -> &'static CommandName {
        match self {
            Self::Refresh => &CommandName::Refresh,
            Self::Reconnect => &CommandName::Reconnect,
            Self::Preview { .. } => &CommandName::Preview,
            Self::PreviewLive { .. } => &CommandName::PreviewLive,
            Self::PreviewSide { .. } => &CommandName::PreviewSide,
            Self::PreviewStop => &CommandName::PreviewStop,
            Self::PreviewExit => &CommandName::PreviewExit,
            Self::Import { .. } => &CommandName::Import,
            Self::Undo { .. } => &CommandName::Undo,
            Self::Redo { .. } => &CommandName::Redo,
            Self::Accept { .. } => &CommandName::Accept,
            Self::Reject { .. } => &CommandName::Reject,
            Self::Forward { .. } => &CommandName::Forward,
            Self::Agent { .. } => &CommandName::Agent,
            Self::AgentSteer { .. } => &CommandName::AgentSteer,
            Self::Abort => &CommandName::Abort,
            Self::Play => &CommandName::Play,
            Self::Pause => &CommandName::Pause,
            Self::Seek { .. } => &CommandName::Seek,
            Self::Volume { .. } => &CommandName::Volume,
            Self::Export(_) => &CommandName::Export,
            Self::ExportCancel { .. } => &CommandName::ExportCancel,
            Self::RenderQueue => &CommandName::RenderQueue,
            Self::ExportCaptions(_) => &CommandName::ExportCaptions,
            Self::Models => &CommandName::Models,
            Self::ProjectionImport => &CommandName::ProjectionImport,
            Self::ProjectionRepair => &CommandName::ProjectionRepair,
            Self::Reload => &CommandName::Reload,
            Self::Changed => &CommandName::Changed,
            Self::EffectPreviews(_) => &CommandName::EffectPreviews,
            Self::Conversations(_) => &CommandName::Conversations,
            Self::ViewerPass { .. } => &CommandName::ViewerPass,
            Self::Interactions => &CommandName::Interactions,
            Self::ApplyOps { .. } => &CommandName::ApplyOps,
            Self::GeoSpreadsheet { .. } => &CommandName::GeoSpreadsheet,
        }
    }

    /// Its `type`, as the wire names it (`seek`, `preview_live`, ...).
    pub fn kind(&self) -> &'static str {
        self.name().as_str()
    }
}

/// A name [`CommandName`] has no variant for, as it came: a bridge of another build said it.
/// Only [`CommandName::from_name`] makes one, so a name this build knows is always its own
/// variant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnnamedCommand(String);

impl UnnamedCommand {
    /// For [`CommandName::from_name`] alone, which has looked for the name among its own.
    fn new(name: &str) -> Self {
        Self(name.to_owned())
    }

    /// The name, as it came.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

gauge_runtime::named! {
    unnamed = UnnamedCommand;
    /// A command's name, as its `type` says it (`seek`, `preview_live`, ...), and what an
    /// `error` says it is about where no one command is: a conversation, whichever command
    /// it was that asked, or a making.
    ///
    /// An `error` names one ([`ErrorEvent::command`](crate::event::ErrorEvent::command)) for
    /// what sent it to tell its own refusals from the rest. A name this build does not know
    /// still reads, as [`CommandName::Other`].
    pub enum CommandName {
        Refresh = "refresh",
        Reconnect = "reconnect",
        Preview = "preview",
        PreviewLive = "preview_live",
        PreviewSide = "preview_side",
        PreviewStop = "preview_stop",
        PreviewExit = "preview_exit",
        Import = "import",
        Undo = "undo",
        Redo = "redo",
        Accept = "accept",
        Reject = "reject",
        Forward = "forward",
        Agent = "agent",
        AgentSteer = "agent_steer",
        Abort = "abort",
        Play = "play",
        Pause = "pause",
        Seek = "seek",
        Volume = "volume",
        Export = "export",
        ExportCancel = "export_cancel",
        RenderQueue = "render_queue",
        ExportCaptions = "export_captions",
        Models = "models",
        ProjectionImport = "projection_import",
        ProjectionRepair = "projection_repair",
        Reload = "reload",
        Changed = "changed",
        EffectPreviews = "effect_previews",
        Conversations = "conversations",
        ViewerPass = "viewer_pass",
        Interactions = "interactions",
        ApplyOps = "apply_ops",
        GeoSpreadsheet = "geo_spreadsheet",

        // What an error is about, where no one command is.
        /// Changing a conversation: renaming, archiving, deleting or opening it.
        Conversation = "conversation",
        /// A making that ended with no take: the agent's own, or another program's.
        MediaMake = "media_make",
    }
}

/// A chat's mode on the wire, by the name the person's own file gives it
/// ([`Mode::name`]). A name that is none of them asks, never lets more through.
mod mode_named {
    use super::Mode;
    use serde::{Deserialize, Deserializer, Serializer};

    #[expect(
        clippy::ref_option,
        reason = "serde's `with` hands a field over by reference"
    )]
    pub(super) fn serialize<S: Serializer>(mode: &Option<Mode>, to: S) -> Result<S::Ok, S::Error> {
        match mode {
            Some(mode) => to.serialize_str(mode.name()),
            None => to.serialize_none(),
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        from: D,
    ) -> Result<Option<Mode>, D::Error> {
        let name = Option::<String>::deserialize(from)?;
        Ok(name.map(|name| Mode::named(&name).unwrap_or(Mode::Ask)))
    }
}
