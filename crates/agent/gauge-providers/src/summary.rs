//! Bounded, human-facing summaries of tool calls and results for progress
//! displays. Raw tool input and output never reach an event.

use crate::bounded_text;
use serde_json::Value;

pub(crate) const MAX_AGENT_SUMMARY_TEXT_BYTES: usize = 512;
const MAX_AGENT_SUMMARY_ITEMS: usize = 8;
const MAX_AGENT_SUMMARY_NODES: usize = 256;

/// Bounded entity references extracted from a tool call for human-facing
/// progress displays. Raw tool input is intentionally not part of an event.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AgentTargetSummary {
    pub sources: Vec<String>,
    pub clips: Vec<String>,
    pub tracks: Vec<String>,
    pub jobs: Vec<String>,
    /// Positions on the program the call looks at, as written.
    pub times: Vec<String>,
}

/// The `status` of a tool result that waits on the person. The tool that answers with one,
/// the agent that reads it and what shows it to the person all name it from here, so that
/// what one writes is what another looks for.
pub mod status {
    /// An edit staged as a proposal, for the person to accept or reject.
    pub const AWAITING_REVIEW: &str = "awaiting_review";
    /// A making or a script kept for the person to start themself.
    pub const ASKED: &str = "asked";
}

/// Bounded, human-facing metadata extracted from a tool result. The canonical
/// result remains in the agent conversation; this summary is the only result
/// shape exposed through desktop event transport.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolResultSummary {
    pub targets: AgentTargetSummary,
    pub artifact_paths: Vec<String>,
    pub revision: Option<u64>,
    pub status: Option<String>,
    pub count: Option<usize>,
    /// The proposal the call staged or added to.
    pub proposal: Option<String>,
    pub error: Option<String>,
    pub truncated: bool,
    /// The media a `make` named, and, where the person is asked to make it,
    /// how many takes, the first of them, and the plan they are asked about.
    pub media: Option<String>,
    pub rolls: Option<u32>,
    pub take: Option<u32>,
    pub ask: Option<String>,
    /// The project's script a `run` kept, and ran or asked the person to run.
    pub script: Option<String>,
    /// A `render` of the cut itself: whole, at full quality, not a proposal.
    pub deliverable: bool,
    /// A sequence written for another program: a timeline, or its captions.
    pub handoff: bool,
}

/// The longest plan a person is asked to make, in bytes.
const MAX_ASK_BYTES: usize = 4 * 1024;

#[derive(Clone, Copy)]
enum TargetKind {
    Source,
    Clip,
    Track,
    Job,
}

pub fn summarize_targets(value: &Value) -> AgentTargetSummary {
    let mut summary = AgentTargetSummary::default();
    collect_targets(
        value,
        None,
        &mut summary,
        MAX_AGENT_SUMMARY_NODES,
        past_bound(value),
    );
    collect_times(value, &mut summary);
    summary
}

/// `at` and `from` are positions on the program unless the call names media,
/// whose own positions they are then.
fn collect_times(value: &Value, summary: &mut AgentTargetSummary) {
    let Some(object) = value.as_object() else {
        return;
    };
    // What a change was found to touch, as a tool's envelope says it.
    let changed = object
        .get("targets")
        .and_then(|targets| targets.get("times"))
        .and_then(Value::as_array);
    for time in changed.into_iter().flatten().filter_map(Value::as_str) {
        add_target(&mut summary.times, Some(time), MAX_AGENT_SUMMARY_ITEMS);
    }
    if object.contains_key("media") {
        return;
    }
    let at = object.get("at").into_iter().flat_map(|at| match at {
        Value::Array(values) => values.iter().filter_map(Value::as_str).collect::<Vec<_>>(),
        other => other.as_str().into_iter().collect(),
    });
    let from = object.get("from").and_then(Value::as_str);
    for time in at.chain(from) {
        add_target(&mut summary.times, Some(time), MAX_AGENT_SUMMARY_ITEMS);
    }
}

fn collect_targets(
    value: &Value,
    context: Option<TargetKind>,
    summary: &mut AgentTargetSummary,
    nodes: usize,
    fair: bool,
) -> usize {
    if nodes == 0 {
        return 0;
    }
    let mut left = nodes - 1;
    match value {
        Value::Array(values) => {
            for (index, value) in values.iter().enumerate() {
                let share = share_of(left, values.len() - index, fair);
                left -= collect_targets(value, context, summary, share, fair);
            }
        }
        Value::Object(object) => {
            for (index, (key, value)) in object.iter().enumerate() {
                let nested_context = target_kind(key).or(context);
                match key.as_str() {
                    "sourceId" => add_target(
                        &mut summary.sources,
                        value.as_str(),
                        MAX_AGENT_SUMMARY_ITEMS,
                    ),
                    "clipId" => {
                        add_target(&mut summary.clips, value.as_str(), MAX_AGENT_SUMMARY_ITEMS)
                    }
                    "trackId" => {
                        add_target(&mut summary.tracks, value.as_str(), MAX_AGENT_SUMMARY_ITEMS)
                    }
                    "jobId" => {
                        add_target(&mut summary.jobs, value.as_str(), MAX_AGENT_SUMMARY_ITEMS)
                    }
                    "src" | "source" => add_target(
                        &mut summary.sources,
                        value.as_str(),
                        MAX_AGENT_SUMMARY_ITEMS,
                    ),
                    "id" => match context {
                        Some(TargetKind::Source) => add_target(
                            &mut summary.sources,
                            value.as_str(),
                            MAX_AGENT_SUMMARY_ITEMS,
                        ),
                        Some(TargetKind::Clip) => {
                            add_target(&mut summary.clips, value.as_str(), MAX_AGENT_SUMMARY_ITEMS)
                        }
                        Some(TargetKind::Track) => {
                            add_target(&mut summary.tracks, value.as_str(), MAX_AGENT_SUMMARY_ITEMS)
                        }
                        Some(TargetKind::Job) | None => {}
                    },
                    _ => {}
                }
                // A string is a target where its key says of what: `"clip": "c1"`, as an id
                // under `"clips": ["c1"]` is.
                if !value.is_string() || target_kind(key).is_some() {
                    let share = share_of(left, object.len() - index, fair);
                    left -= collect_targets(value, nested_context, summary, share, fair);
                }
            }
        }
        Value::String(id) => match context {
            Some(TargetKind::Source) => {
                add_target(&mut summary.sources, Some(id), MAX_AGENT_SUMMARY_ITEMS)
            }
            Some(TargetKind::Clip) => {
                add_target(&mut summary.clips, Some(id), MAX_AGENT_SUMMARY_ITEMS)
            }
            Some(TargetKind::Track) => {
                add_target(&mut summary.tracks, Some(id), MAX_AGENT_SUMMARY_ITEMS)
            }
            Some(TargetKind::Job) => {
                add_target(&mut summary.jobs, Some(id), MAX_AGENT_SUMMARY_ITEMS)
            }
            None => {}
        },
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
    nodes - left
}

/// How much of what is left of a walk's bound one value may spend, where `siblings` values
/// (itself among them) are still to be walked beside it. A long list read early is so held
/// to its share, and the keys after it are still reached; what one leaves unspent passes on
/// to the next.
/// Where the whole of what is walked is within the bound (`fair` is false) nothing is held
/// back, and it is walked as it lies.
fn share_of(left: usize, siblings: usize, fair: bool) -> usize {
    match fair {
        true => left.div_ceil(siblings.max(1)),
        false => left,
    }
}

/// Whether `value` holds more values than a walk may read.
fn past_bound(value: &Value) -> bool {
    fn count(value: &Value, left: &mut usize) {
        *left = left.saturating_sub(1);
        if *left == 0 {
            return;
        }
        match value {
            Value::Array(values) => values.iter().for_each(|value| count(value, left)),
            Value::Object(object) => object.values().for_each(|value| count(value, left)),
            _ => {}
        }
    }
    let mut left = MAX_AGENT_SUMMARY_NODES + 1;
    count(value, &mut left);
    left == 0
}

fn target_kind(key: &str) -> Option<TargetKind> {
    match key {
        "source" | "sources" => Some(TargetKind::Source),
        "clip" | "clips" => Some(TargetKind::Clip),
        "track" | "tracks" => Some(TargetKind::Track),
        "job" | "jobs" => Some(TargetKind::Job),
        _ => None,
    }
}

fn add_target(targets: &mut Vec<String>, value: Option<&str>, limit: usize) {
    let Some(value) = value.filter(|value| !value.trim().is_empty()) else {
        return;
    };
    let value = bounded_text(value, MAX_AGENT_SUMMARY_TEXT_BYTES);
    if targets.iter().any(|target| target == &value) || targets.len() >= limit {
        return;
    }
    targets.push(value);
}

pub fn summarize_tool_result(value: &Value) -> ToolResultSummary {
    let mut summary = ToolResultSummary {
        targets: summarize_targets(value),
        ..ToolResultSummary::default()
    };
    // What the result says of itself at its top is read first: a long answer would otherwise
    // be walked past its bound before the walk came to its `proposal` or its `status`.
    for top in [Some(value), value.get("result")].into_iter().flatten() {
        let said = |key: &str| {
            top.get(key)
                .and_then(Value::as_str)
                .map(|text| bounded_text(text, MAX_AGENT_SUMMARY_TEXT_BYTES))
        };
        if summary.proposal.is_none() {
            summary.proposal = said("proposal");
        }
        if summary.status.is_none() {
            summary.status = said("status");
        }
        if summary.revision.is_none() {
            summary.revision = top.get("revision").and_then(Value::as_u64);
        }
    }
    collect_result_fields(
        value,
        &mut summary,
        MAX_AGENT_SUMMARY_NODES,
        past_bound(value),
    );
    summary
}

/// Reads what a result says of itself, and answers how much of `nodes` the walk spent.
fn collect_result_fields(
    value: &Value,
    summary: &mut ToolResultSummary,
    nodes: usize,
    fair: bool,
) -> usize {
    if nodes == 0 {
        summary.truncated = true;
        return 0;
    }
    let mut left = nodes - 1;
    match value {
        Value::Array(values) => {
            for (index, value) in values.iter().enumerate() {
                let share = share_of(left, values.len() - index, fair);
                left -= collect_result_fields(value, summary, share, fair);
            }
        }
        Value::Object(object) => {
            for (index, (key, value)) in object.iter().enumerate() {
                match key.as_str() {
                    "revision" if summary.revision.is_none() => summary.revision = value.as_u64(),
                    "proposal" if summary.proposal.is_none() => {
                        summary.proposal = value
                            .as_str()
                            .map(|value| bounded_text(value, MAX_AGENT_SUMMARY_TEXT_BYTES))
                    }
                    "status" if summary.status.is_none() => {
                        summary.status = value
                            .as_str()
                            .map(|value| bounded_text(value, MAX_AGENT_SUMMARY_TEXT_BYTES))
                    }
                    "error" if summary.error.is_none() => {
                        summary.error = value
                            .as_str()
                            .or_else(|| value.get("message").and_then(Value::as_str))
                            .or_else(|| value.get("code").and_then(Value::as_str))
                            .map(compact_error);
                    }
                    "path" | "output" => {
                        let Some(path) = value.as_str() else {
                            continue;
                        };
                        if path.starts_with("data:") || path.trim().is_empty() {
                            continue;
                        }
                        if !add_artifact_path(&mut summary.artifact_paths, path) {
                            summary.truncated = true;
                        }
                    }
                    "media" if summary.media.is_none() => {
                        summary.media = value
                            .as_str()
                            .map(|value| bounded_text(value, MAX_AGENT_SUMMARY_TEXT_BYTES))
                    }
                    "rolls" if summary.rolls.is_none() => {
                        summary.rolls = value.as_u64().and_then(|value| u32::try_from(value).ok())
                    }
                    "take" if summary.take.is_none() => {
                        summary.take = value.as_u64().and_then(|value| u32::try_from(value).ok())
                    }
                    "ask" if summary.ask.is_none() => {
                        summary.ask = value
                            .as_str()
                            .map(|value| bounded_text(value, MAX_ASK_BYTES))
                    }
                    "script" if summary.script.is_none() => {
                        summary.script = value
                            .as_str()
                            .map(|value| bounded_text(value, MAX_AGENT_SUMMARY_TEXT_BYTES))
                    }
                    "deliverable" => summary.deliverable |= value.as_bool() == Some(true),
                    "handoff" => summary.handoff |= value.is_string(),
                    "count" if summary.count.is_none() => {
                        summary.count = value.as_u64().and_then(|value| usize::try_from(value).ok())
                    }
                    "frames" | "ranges" | "tracks" | "clips" if summary.count.is_none() => {
                        summary.count = value.as_array().map(|values| values.len());
                    }
                    _ => {}
                }
                if !value.is_string() {
                    let share = share_of(left, object.len() - index, fair);
                    left -= collect_result_fields(value, summary, share, fair);
                }
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
    nodes - left
}

fn add_artifact_path(paths: &mut Vec<String>, path: &str) -> bool {
    let path = bounded_text(path, MAX_AGENT_SUMMARY_TEXT_BYTES);
    if paths.iter().any(|existing| existing == &path) {
        return true;
    }
    if paths.len() >= MAX_AGENT_SUMMARY_ITEMS {
        return false;
    }
    paths.push(path);
    true
}

fn compact_error(error: &str) -> String {
    let lower = error.to_ascii_lowercase();
    if [
        "api_key",
        "apikey",
        "access_token",
        "authorization",
        "bearer ",
        "cookie",
        "password",
        "secret",
        "token=",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
    {
        "sensitive tool error redacted".into()
    } else {
        bounded_text(error, MAX_AGENT_SUMMARY_TEXT_BYTES)
    }
}

impl ToolResultSummary {
    /// Whether the call staged a proposal that waits for the person's answer.
    pub fn awaiting_review(&self) -> bool {
        self.status.as_deref() == Some(status::AWAITING_REVIEW)
    }

    /// Whether the call kept something for the person to start themself.
    pub fn asked(&self) -> bool {
        self.status.as_deref() == Some(status::ASKED)
    }

    pub(crate) fn from_error(error: &str) -> Self {
        Self {
            error: Some(compact_error(error)),
            ..Self::default()
        }
    }
}
