//! A tool call as one line of a turn's work log, the way a coding agent shows
//! "Read main.rs" and then "Edited main.rs": said as it starts, and said
//! again, in its place, once it ends.

use gauge_providers::{status, AgentTargetSummary, ToolResultSummary};

use gauge_providers::server::CLAUDE_PREFIX as MCP_PREFIX;
/// The most targets a line names before it says how many more.
const NAMED: usize = 3;
/// The longest reason a failed line gives, in characters.
const REASON_CHARS: usize = 80;

/// The tool's own name, without the MCP server's prefix.
pub(crate) fn tool_name(name: &str) -> &str {
    name.strip_prefix(MCP_PREFIX).unwrap_or(name)
}

/// What kind of work a call of the tool `name` is, as its line says it: Gauge's tools by the
/// names they had before they were five (`observe` and `solve` look, `tx` edits, `script`
/// runs), and `produce` renders or makes as its answer says.
pub(crate) fn kind<'a>(name: &'a str, summary: Option<&ToolResultSummary>) -> &'a str {
    match tool_name(name) {
        "observe" | "solve" => "look",
        "tx" => "edit",
        "python" | "script" => "run",
        "produce" => match summary {
            Some(summary)
                if summary.media.is_some()
                    || matches!(
                        summary.status.as_deref(),
                        Some(status::ASKED | "making" | "made" | "stopped")
                    ) =>
            {
                "make"
            }
            Some(_) => "render",
            None => "produce",
        },
        other => other,
    }
}

/// Whether `status` says a render is over and its file is whole.
fn finished_status(status: &str) -> bool {
    matches!(status, "completed" | "done" | "succeeded")
}

/// The file a call of the tool `name` made for the person to take, once it is all there:
/// the cut itself rendered whole, or a sequence handed off as a timeline or as captions. A
/// render that has only started has made none yet, and a draft or a proposal's is a check.
pub(crate) fn made_file<'a>(
    name: &str,
    ok: bool,
    summary: &'a ToolResultSummary,
) -> Option<&'a str> {
    let whole =
        summary.deliverable && finished_status(summary.status.as_deref().unwrap_or_default());
    (ok && kind(name, Some(summary)) == "render" && (summary.handoff || whole))
        .then(|| summary.artifact_paths.first().map(String::as_str))
        .flatten()
}

/// What the call is about: its clips, media, tracks and times, a few of them.
fn about(targets: &AgentTargetSummary) -> String {
    let all: Vec<&str> = targets
        .clips
        .iter()
        .chain(&targets.sources)
        .chain(&targets.tracks)
        .chain(&targets.times)
        .map(String::as_str)
        .collect();
    match all.len() {
        0 => String::new(),
        n if n <= NAMED => all.join(", "),
        n => format!("{} and {} more", all[..NAMED].join(", "), n - NAMED),
    }
}

/// `verb` and what it is about, or `alone` where the call names nothing.
fn said(verb: &str, about: &str, alone: &str) -> String {
    if about.is_empty() {
        alone.to_owned()
    } else {
        format!("{verb} {about}")
    }
}

/// The line while the call runs.
pub(crate) fn running(name: &str, targets: &AgentTargetSummary) -> String {
    let about = about(targets);
    match kind(name, None) {
        "look" => said("Looking at", &about, "Looking at the project"),
        "produce" => "Producing".to_owned(),
        "edit" => said("Editing", &about, "Editing the cut"),
        "render" => "Rendering".to_owned(),
        "make" => "Preparing a making".to_owned(),
        "run" => "Running a script".to_owned(),
        "WebSearch" | "web_search" => "Searching the web".to_owned(),
        "WebFetch" | "web_fetch" => "Reading a web page".to_owned(),
        "Read" | "Glob" | "Grep" => "Reading files".to_owned(),
        "Write" | "Edit" => "Writing a file".to_owned(),
        "Bash" => "Running a command".to_owned(),
        "suggest" => "Suggesting next steps".to_owned(),
        "session.read" => "Reading earlier work".to_owned(),
        other => said(other, &about, other),
    }
}

/// The line once the call has ended. `targets` are those it started with.
pub(crate) fn finished(
    name: &str,
    targets: &AgentTargetSummary,
    ok: bool,
    summary: &ToolResultSummary,
) -> String {
    let about = about(targets);
    let tool = kind(name, Some(summary));
    if !ok {
        let verb = match tool {
            "look" => "Looking",
            "edit" => "The edit",
            "render" => "The render",
            "make" => "The making",
            "run" => "The script",
            "WebSearch" | "web_search" => "The web search",
            "WebFetch" | "web_fetch" => "Reading the web page",
            "Read" | "Glob" | "Grep" => "Reading files",
            "Write" | "Edit" => "Writing the file",
            "Bash" => "The command",
            other => other,
        };
        let reason = summary
            .error
            .as_deref()
            .map(|error| {
                let short: String = error.chars().take(REASON_CHARS).collect();
                if short.len() < error.len() {
                    format!(" · {}…", short.trim_end())
                } else {
                    format!(" · {short}")
                }
            })
            .unwrap_or_default();
        return format!("{verb} failed{reason}");
    }
    let said_status = summary.status.as_deref().unwrap_or_default();
    let media = summary.media.as_deref().unwrap_or("a media");
    match tool {
        "look" => said("Looked at", &about, "Looked at the project"),
        "edit" => match said_status {
            status::AWAITING_REVIEW => said("Proposed a change to", &about, "Proposed a change"),
            "accepted" => said("Changed", &about, "Changed the cut"),
            "undone" => "Undid a change".to_owned(),
            "redone" => "Redid a change".to_owned(),
            "rejected" => "Rejected a proposal".to_owned(),
            _ => said("Edited", &about, "Edited the cut"),
        },
        "render" => {
            let file = summary
                .artifact_paths
                .first()
                .and_then(|path| std::path::Path::new(path).file_name())
                .map(|name| name.to_string_lossy().into_owned());
            let done = finished_status(said_status);
            match (done, file) {
                // A timeline or captions written for another program is no render.
                (_, Some(file)) if summary.handoff => format!("Exported {file}"),
                (true, Some(file)) => format!("Rendered {file}"),
                (true, None) => "Rendered".to_owned(),
                (false, Some(file)) => format!("Rendering {file}"),
                (false, None) => "Started a render".to_owned(),
            }
        }
        "make" => match said_status {
            status::ASKED => format!("Asked to make {media}"),
            "making" => format!("Making {media}"),
            "made" => match summary.take {
                Some(take) => format!("Made take {take} of {media}"),
                None => format!("Made {media}"),
            },
            "stopped" => format!("Stopped making {media}"),
            _ => format!("Checked the making of {media}"),
        },
        "run" => match said_status {
            status::ASKED => "Saved a script for you to run".to_owned(),
            "failed" => "The script stopped with an error".to_owned(),
            "timedOut" => "The script ran out of time".to_owned(),
            _ => "Ran a script".to_owned(),
        },
        "WebSearch" | "web_search" => "Searched the web".to_owned(),
        "WebFetch" | "web_fetch" => "Read a web page".to_owned(),
        "Read" | "Glob" | "Grep" => "Read files".to_owned(),
        "Write" | "Edit" => "Wrote a file".to_owned(),
        "Bash" => "Ran a command".to_owned(),
        "suggest" => "Suggested next steps".to_owned(),
        "session.read" => "Read earlier work".to_owned(),
        other => said(other, &about, other),
    }
}
