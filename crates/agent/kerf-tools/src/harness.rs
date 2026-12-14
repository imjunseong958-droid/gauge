//! The agent harness on the kernel: `observe`, `solve`, `tx`, `produce`, and `script`.
//!
//! An agent works from two pieces of context: the annotated `.kerf` document
//! and the language reference. It looks at media and frames, changes the
//! project with one edit script, renders, and has media made from the steps
//! an edit wrote under them. Each edit becomes a proposal for the user, returned
//! with its document diff, the check findings, and a before/after preview of
//! the range it changed. Proposals are by the router's author: Kerf, or the
//! MCP client that made them.

mod autograde;
mod director;
mod edit;
mod footage;
mod former;
mod look;
pub mod manual;
mod mesh;
mod neural_preview;
mod preview;
mod project;
mod projection;
mod proxy;
mod readings;
mod render;
mod shots;
mod stability;
mod surface;
mod tools;
mod track;
mod tx;

pub(crate) use footage::{preview_frame_cache_stats, source_frame_cache_stats};
pub use project::{models_listed, render_models_listed, ListedModel};
pub(crate) use surface::disclosed;
pub use tools::system_prompt;
pub(crate) use tools::{input, input_schema, PreviewInput};

/// The description, input schema and hints of the tool `name`, but `make` and `run`.
pub(crate) fn metadata(name: &str) -> Option<(&'static str, Value, crate::ToolAnnotations)> {
    tools::metadata(name).or_else(|| surface::metadata(name))
}

use super::{KerfMcpRouter, McpCode, McpError};
use base64::Engine;
use kerf_lang::{apply_script, parse_document};
use kerf_model::{Catalog, Project, Sequence, Time};
use kerf_runtime::{
    PendingProposal, ProposalEntry, ProposalFreshness, RuntimeClient, RuntimeError, StateSnapshot,
};
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_KEY: AtomicU64 = AtomicU64::new(1);
const MAX_INLINE_ARTIFACT_BYTES: usize = 8 * 1024 * 1024;

/// The tools every agent and MCP client uses, and the names they had before.
pub use kerf_protocol::{FORMER_TOOL_NAMES, TOOL_NAMES};

/// Where a tool writes the file an agent named as its argument `field`, `rel`: in the project's
/// cache (`.kerf/cache/`), or where an edit may write a file ([`kerf_runtime::cas::check_path`]:
/// not the document, kerfd's own files, a hidden file or another place of the project);
/// never through a link out of the project folder, and never over a file of the project's
/// media, however its name is spelled. What is checked is the file the name really leads to,
/// through every link inside the project too: a cache whose folder is a link to the project
/// folder is no cache, and an `assets` that is a link to `.git` no place for assets; and a
/// file with another name (a hard link) is no file to write, on Unix.
///
/// This checks the name once, as the tool takes it. The tool then writes the file itself,
/// most in place, some through a renderer that opens it by name: a folder on its way swapped
/// for a link between this check and that write is not seen. What an edit writes is narrower
/// ([`kerf_runtime::cas::Staged`] checks again just before each rename); a tool's output is
/// not, and is held to the cache or an edit's places so that what it can reach there is little.
pub(super) fn safe_project_output(dir: &Path, field: &str, rel: &str) -> Result<PathBuf, McpError> {
    const CACHE: &str = ".kerf/cache/";
    let refused = |why: String| {
        McpError::new(
            McpCode::InvalidArguments,
            format!(
                "`{field}` cannot be written at `{}`: {why}",
                rel.escape_debug()
            ),
        )
    };
    let normal = rel.trim_start_matches("./");
    let plain = |path: &str| {
        !path.contains('\\')
            && Path::new(path)
                .components()
                .all(|part| matches!(part, std::path::Component::Normal(_)))
    };
    let in_cache = normal.starts_with(CACHE) && plain(normal);
    if !in_cache {
        kerf_runtime::cas::check_path(normal).map_err(|error| refused(error.message))?;
    }
    let real = kerf_runtime::cas::real_path(dir, normal).map_err(|error| refused(error.message))?;
    if in_cache {
        kerf_runtime::cas::check_one_name(dir, normal).map_err(|error| refused(error.message))?;
        if !(real.starts_with(CACHE) && real.len() > CACHE.len() && plain(&real)) {
            return Err(refused(format!(
                "a link on its way makes it `{}`, outside the cache",
                real.escape_debug()
            )));
        }
    } else {
        kerf_runtime::cas::check_on_disk(dir, normal).map_err(|error| refused(error.message))?;
    }
    not_over_media(dir, normal).map_err(refused)?;
    Ok(dir.join(normal))
}

/// Refuse a file `path` of the project in `dir` that is a file of its media, by the media
/// the project's document names: whatever case its letters are in, through a link to its
/// folder, or by another name of it.
pub(super) fn not_over_media(dir: &Path, path: &str) -> Result<(), String> {
    let text = match fs::read_to_string(dir.join("project.kerf")) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(format!("the project's media could not be read: {error}")),
    };
    let project = kerf_runtime::parse_document_with_catalog(&text, Catalog::builtin())
        .map_err(|error| format!("the project's media could not be read: {}", error.message))?;
    let file = kerf_runtime::FileChange {
        path: path.to_owned(),
        ..kerf_runtime::FileChange::default()
    };
    kerf_runtime::cas::check_not_media(dir, &project, &[file]).map_err(|error| error.message)
}

/// As many frames as one tool result carries to a model.
const MAX_LOOK_FRAMES: usize = kerf_providers::MAX_TOOL_RESULT_IMAGES;
/// The largest document carried as context; `observe` `state` returns all of it.
const MAX_CONTEXT_DOCUMENT_BYTES: usize = 96 * 1024;
const MAX_CONTEXT_DIFF_BYTES: usize = 8 * 1024;
const MAX_SHEET_FRAMES: usize = 16;
/// The width frames are drawn at for scopes to read.
const SCOPE_WIDTH: f64 = 960.0;

/// The context read before every model request: the annotated document at
/// the current revision and the state of the agent's proposal.
pub fn context(runtime: &RuntimeClient) -> Result<String, String> {
    let error = |error: RuntimeError| format!("{}: {}", error.code, error.message);
    let (revision, document) = runtime.get_document(true).map_err(error)?;
    let state = runtime.get_state().map_err(error)?;
    let mut text = format!(
        "# Current project (revision {revision})\n\n```kerf\n{}```\n",
        bounded_lines(
            &document,
            MAX_CONTEXT_DOCUMENT_BYTES,
            "# … the document continues; `observe` `state` with `include: [\"document\"]` returns all of it"
        )
    );
    if let Some(status) = proposals_status(&state) {
        text.push('\n');
        text.push_str(&status);
    }
    Ok(text)
}

/// What is said of a proposal the project has changed under.
const STALE: &str = " The project has changed since, so the user cannot accept it: bring it \
                     forward with `tx` `mode: \"forward\"` and its id, or `revise` it.";

/// The proposals waiting for review, each with who made it, its version,
/// and its diff; with none waiting, what became of the last one.
fn proposals_status(state: &StateSnapshot) -> Option<String> {
    let open: Vec<&ProposalEntry> = state
        .proposals
        .iter()
        .filter(|entry| entry.is_pending())
        .collect();
    if open.is_empty() {
        return proposal_status(state.pending_proposal.as_ref());
    }
    let budget = (MAX_CONTEXT_DIFF_BYTES / open.len()).max(1024);
    let mut text = String::new();
    for entry in open {
        let stale = if entry.freshness == ProposalFreshness::Stale {
            STALE
        } else {
            ""
        };
        let earlier: Vec<String> = entry
            .versions
            .iter()
            .filter(|version| version.proposal_id != entry.proposal_id)
            .map(|version| format!("v{} {}", version.version, version.proposal_id))
            .collect();
        let earlier = if earlier.is_empty() {
            String::new()
        } else {
            format!(" Earlier versions: {}.", earlier.join(", "))
        };
        // Writing to a String never fails.
        let _ = write!(
            text,
            "Proposal {} (v{}, by {}, from revision {}) is waiting for the user's \
             review.{stale}{earlier}\n\n```diff\n{}```\n",
            entry.proposal_id,
            entry.version,
            entry.author.name,
            entry.base_revision,
            bounded_lines(&entry.document_diff, budget, "… diff continues")
        );
    }
    Some(text)
}

fn proposal_status(proposal: Option<&PendingProposal>) -> Option<String> {
    Some(match proposal? {
        PendingProposal::Pending {
            proposal_id,
            base_revision,
            freshness,
            document_diff,
            ..
        } => {
            let stale = if *freshness == ProposalFreshness::Stale {
                STALE
            } else {
                ""
            };
            format!(
                "Proposal {proposal_id} (from revision {base_revision}) is waiting for the \
                 user's review.{stale}\n\n```diff\n{}```\n",
                bounded_lines(document_diff, MAX_CONTEXT_DIFF_BYTES, "… diff continues")
            )
        }
        PendingProposal::Accepted {
            proposal_id,
            applied_revision,
            ..
        } => format!("Proposal {proposal_id} was accepted at revision {applied_revision}.\n"),
        PendingProposal::Rejected { proposal_id, .. } => {
            format!("Proposal {proposal_id} was rejected.\n")
        }
    })
}

/// `text` cut at a line boundary within `max` bytes, ending with `note`.
fn bounded_lines(text: &str, max: usize, note: &str) -> String {
    if text.len() <= max {
        return text.to_owned();
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let end = text[..end].rfind('\n').map_or(0, |line| line + 1);
    format!("{}{note}\n", &text[..end])
}

fn parse(text: &str, catalog: &Catalog) -> Result<Project, McpError> {
    parse_document(text, catalog)
        .map(|document| document.project)
        .map_err(|errors| McpError::new(McpCode::InvalidProject, diagnostics(&errors)))
}

fn diagnostics(errors: &[kerf_model::Diagnostic]) -> String {
    errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n")
}

/// The sequence a request is about: `id`, or the first one.
fn program<'a>(project: &'a Project, id: Option<&str>) -> Result<&'a Sequence, McpError> {
    match id {
        Some(id) => project.sequence(id).ok_or_else(|| {
            McpError::new(
                McpCode::UnknownSequence,
                format!("no sequence `{id}` in the project"),
            )
        }),
        None => project
            .sequences
            .first()
            .ok_or_else(|| McpError::new(McpCode::NoSequence, "the project has no sequence")),
    }
}

/// A position of `sequence`, read as `edit` reads one: timecode, frames or
/// seconds, or an anchor such as `c3.end-1f`, `beat1` or `end`.
fn program_position(project: &Project, sequence: &Sequence, text: &str) -> Result<Time, McpError> {
    kerf_lang::sequence_position(project, sequence, text)
        .map_err(|error| McpError::new(McpCode::InvalidArguments, error))
}

fn pending_in(state: &StateSnapshot, id: &str) -> Result<(String, String, u64), McpError> {
    // Proposals staged before they kept their source wrote none.
    let written =
        |source: &str, script: &str| if source.is_empty() { script } else { source }.to_owned();
    // Any version of an open proposal: the current one, or one the
    // user can still accept in its place.
    for entry in state.proposals.iter().filter(|entry| entry.is_pending()) {
        if entry.proposal_id == id {
            return Ok((
                entry.script.clone(),
                written(&entry.source, &entry.script),
                entry.base_revision,
            ));
        }
        if let Some(version) = entry
            .versions
            .iter()
            .find(|version| version.proposal_id == id)
        {
            return Ok((
                version.script.clone(),
                written(&version.source, &version.script),
                version.base_revision,
            ));
        }
    }
    if !state.proposals.is_empty() {
        return Err(not_pending(id));
    }
    match &state.pending_proposal {
        Some(PendingProposal::Pending {
            proposal_id,
            script,
            source,
            base_revision,
            ..
        }) if proposal_id == id => Ok((script.clone(), written(source, script), *base_revision)),
        _ => Err(not_pending(id)),
    }
}

impl KerfMcpRouter {
    /// When `id` is an earlier version of an open proposal: its version,
    /// and the newest version and its id.
    fn newer_version(&self, id: &str) -> Result<Option<(u32, u32, String)>, McpError> {
        let state = self.runtime.get_state()?;
        Ok(state
            .proposals
            .iter()
            .filter(|entry| entry.is_pending() && entry.proposal_id != id)
            .find_map(|entry| {
                let version = entry
                    .versions
                    .iter()
                    .find(|version| version.proposal_id == id)?;
                Some((version.version, entry.version, entry.proposal_id.clone()))
            }))
    }

    /// The proposal `id` waiting for review: the operations it runs, the
    /// script as it was written, and its base revision.
    fn pending(&self, id: &str) -> Result<(String, String, u64), McpError> {
        let state = self.runtime.get_state()?;
        pending_in(&state, id)
    }

    /// The current revision and the project, or what the pending
    /// `proposal` would make of it.
    pub(crate) fn project_at(&self, proposal: Option<&str>) -> Result<(u64, Project), McpError> {
        let catalog = self.catalog();
        let (revision, document) = self.runtime.get_document(false)?;
        let project = parse(&document, &catalog)?;
        let Some(id) = proposal else {
            return Ok((revision, project));
        };
        let (script, _, base_revision) = self.pending(id)?;
        if base_revision != revision {
            return Err(McpError::new(
                McpCode::ProposalStale,
                format!(
                    "proposal {id} was made at revision {base_revision} and the project is \
                     at revision {revision}; bring it forward (`tx` `mode: \"forward\"`) \
                     or revise it"
                ),
            ));
        }
        let proposed = apply_script(&project, &catalog, &script)
            .map_err(|errors| McpError::new(McpCode::ProposalStale, diagnostics(&errors)))?;
        Ok((revision, proposed.project))
    }

    /// The current revision and project decoded from an already-fetched `StateSnapshot`,
    /// avoiding a second `kerfd` round-trip when the caller already has `state`.
    pub(crate) fn project_at_from_state(
        &self,
        state: &StateSnapshot,
        catalog: &Catalog,
        proposal: Option<&str>,
    ) -> Result<(u64, Project), McpError> {
        let revision = state.revision;
        let project = parse(&state.document, catalog)?;
        let Some(id) = proposal else {
            return Ok((revision, project));
        };
        let (script, _, base_revision) = pending_in(state, id)?;
        if base_revision != revision {
            return Err(McpError::new(
                McpCode::ProposalStale,
                format!(
                    "proposal {id} was made at revision {base_revision} and the project is \
                     at revision {revision}; bring it forward (`tx` `mode: \"forward\"`) \
                     or revise it"
                ),
            ));
        }
        let proposed = apply_script(&project, catalog, &script)
            .map_err(|errors| McpError::new(McpCode::ProposalStale, diagnostics(&errors)))?;
        Ok((revision, proposed.project))
    }

    /// What a pending proposal holds that the project does not, and how to reach it: ` <id> is in
    /// pending proposal p: pass it as `extend`` for what to say after a name was not found.
    fn in_pending(&self, name: &str, argument: &str) -> String {
        self.pending_with(name).map_or_else(String::new, |id| {
            format!("; `{name}` is in pending proposal {id}: pass it as `{argument}`")
        })
    }

    /// The pending proposal whose script names `name`, if one does.
    pub(crate) fn pending_with(&self, name: &str) -> Option<String> {
        let state = self.runtime.get_state().ok()?;
        let holds = |script: &str| {
            script
                .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '-'))
                .any(|word| word == name)
        };
        state
            .proposals
            .iter()
            .filter(|entry| entry.is_pending())
            .find(|entry| holds(&entry.script))
            .map(|entry| entry.proposal_id.clone())
    }

    /// Where the rest of a cut may be, for a sequence that has too little in it.
    fn any_pending(&self, argument: &str) -> String {
        let Ok(state) = self.runtime.get_state() else {
            return String::new();
        };
        state
            .proposals
            .iter()
            .find(|entry| entry.is_pending())
            .map_or_else(String::new, |entry| {
                format!(
                    ", which stays as it is until a proposal is accepted; to see pending proposal {}, pass it as `{argument}`",
                    entry.proposal_id
                )
            })
    }
}

fn resolve_project_source_path(dir: &Path, input: &str) -> PathBuf {
    let path = Path::new(input);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        dir.join(path)
    }
}

/// Inline already-encoded image `bytes` of `media_type` into `object` as `imageBase64`,
/// avoiding a redundant disk read when the caller just encoded the image in memory.
pub(super) fn inline_image_bytes(
    object: &mut Value,
    bytes: &[u8],
    media_type: &str,
) -> Result<(), McpError> {
    if bytes.len() > MAX_INLINE_ARTIFACT_BYTES {
        return Err(McpError::new(
            McpCode::ResultTooLarge,
            format!("inline artifact exceeds {MAX_INLINE_ARTIFACT_BYTES} bytes"),
        ));
    }
    object["imageBase64"] = json!(base64::engine::general_purpose::STANDARD.encode(bytes));
    object["mediaType"] = json!(media_type);
    Ok(())
}

/// Inline the image at `object.path` as `imageBase64`, with its `mediaType`.
fn inline_image(object: &mut Value) -> Result<(), McpError> {
    let path = object
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| McpError::new(McpCode::HandlerFailed, "artifact path is missing"))?
        .to_owned();
    let media_type = match Path::new(&path).extension().and_then(|ext| ext.to_str()) {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("png") => "image/png",
        _ => {
            return Err(McpError::new(
                McpCode::HandlerFailed,
                format!("artifact is not an image: {path}"),
            ))
        }
    };
    let metadata = fs::metadata(&path).map_err(io_error)?;
    if metadata.len() > MAX_INLINE_ARTIFACT_BYTES as u64 {
        return Err(McpError::new(
            McpCode::ResultTooLarge,
            format!("inline artifact exceeds {MAX_INLINE_ARTIFACT_BYTES} bytes"),
        ));
    }
    let data = fs::read(path).map_err(io_error)?;
    inline_image_bytes(object, &data, media_type)
}

/// Inline already-encoded audio `bytes` of `media_type` into `object` as `audioBase64`.
pub(super) fn inline_audio_bytes(
    object: &mut Value,
    bytes: &[u8],
    media_type: &str,
) -> Result<(), McpError> {
    if bytes.len() > MAX_INLINE_ARTIFACT_BYTES {
        return Err(McpError::new(
            McpCode::ResultTooLarge,
            format!("inline audio artifact exceeds {MAX_INLINE_ARTIFACT_BYTES} bytes"),
        ));
    }
    object["audioBase64"] = json!(base64::engine::general_purpose::STANDARD.encode(bytes));
    object["mediaType"] = json!(media_type);
    Ok(())
}

/// Inline the audio file at `object.path` as `audioBase64`, with its `mediaType`.
pub(super) fn inline_audio(object: &mut Value) -> Result<(), McpError> {
    let path = object
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| McpError::new(McpCode::HandlerFailed, "artifact path is missing"))?
        .to_owned();
    let media_type = match Path::new(&path).extension().and_then(|ext| ext.to_str()) {
        Some("wav") => "audio/wav",
        _ => {
            return Err(McpError::new(
                McpCode::HandlerFailed,
                format!("artifact is not a supported audio file: {path}"),
            ))
        }
    };
    let metadata = fs::metadata(&path).map_err(io_error)?;
    if metadata.len() > MAX_INLINE_ARTIFACT_BYTES as u64 {
        return Err(McpError::new(
            McpCode::ResultTooLarge,
            format!("inline audio artifact exceeds {MAX_INLINE_ARTIFACT_BYTES} bytes"),
        ));
    }
    let data = fs::read(path).map_err(io_error)?;
    inline_audio_bytes(object, &data, media_type)
}

fn io_error(error: io::Error) -> McpError {
    McpError::new(McpCode::HandlerFailed, error.to_string())
}

/// A transaction written on `expected` refused on the project at `actual`.
fn revision_conflict(expected: u64, actual: u64) -> McpError {
    McpError::new(
        McpCode::RevisionConflict,
        format!(
            "the transaction was written on revision {expected} and the project is at revision {actual}: read it again (`observe` `state`) and write it there"
        ),
    )
    .with_details(json!({"expectedRevision": expected, "actualRevision": actual}))
}

fn not_pending(id: &str) -> McpError {
    McpError::new(
        McpCode::NotPending,
        format!("proposal {id} is not waiting for review"),
    )
}

/// What would refuse a making, as an agent is told it: a model that is not set up as
/// [`no_model_said`] says it, where `models` are the ones read; anything else as it is said.
pub(crate) fn cannot_said(
    cannot: kerf_engine::EngineError,
    models: Option<&kerf_generate::Generator>,
) -> String {
    match (&cannot, models) {
        (kerf_engine::EngineError::NoModel { name, .. }, Some(models)) => {
            no_model_said(name, models)
        }
        _ => cannot.to_string(),
    }
}

/// That no model `model` is set up, as an agent is told it: where a person's own file is, and
/// the servers they reach, are theirs to be told and not an agent's, which is told which models
/// there are, and which providers could not be asked just now.
pub(crate) fn no_model_said(model: &str, models: &kerf_generate::Generator) -> String {
    use kerf_engine::recipe::model::Generator as _;
    let have = models.catalog().names();
    let unreached: Vec<String> = models
        .unreached()
        .iter()
        .map(|(provider, _)| format!("`{provider}`"))
        .collect();
    format!(
        "no model `{model}` is set up: {}{}; a person sets one up in Settings ▸ Generation",
        if have.is_empty() {
            "none is".to_owned()
        } else {
            format!("the models set up are {}", have.join(", "))
        },
        if unreached.is_empty() {
            String::new()
        } else {
            format!(
                ", and {} could not be asked which models {} reach just now",
                unreached.join(", "),
                if unreached.len() == 1 {
                    "it can"
                } else {
                    "they can"
                }
            )
        }
    )
}

pub(crate) fn operation_key(kind: &str) -> String {
    let sequence = NEXT_KEY.fetch_add(1, Ordering::Relaxed);
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{kind}-{}-{sequence}-{timestamp}", std::process::id())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_lang::{Breaks, Facts, Sound, Speech, Word};
    use kerf_model::Media;
    use kerf_qc::cuts;
    use kerf_qc::lint::{
        CUT_FADE_IN_SOUND, CUT_IN_SOUND, CUT_IN_WORD, PAUSE_KEPT, PHRASE_RESTARTED, WORD_REPEATED,
    };

    const DOCUMENT: &str = "kerf 1
project name=\"Test\"
media m1 path=\"a.mov\" rate=24 dur=00:01:00:00 video=1920x1080 audio=2ch@48000
sequence s1 rate=24 size=1920x1080
  track V1 video
    clip c1 media=m1 at=00:00:00:00 dur=00:00:04:00 link=L1
    clip c2 media=m1 src=00:00:10:00 at=00:00:04:00 dur=00:00:04:00 link=L2
  track A1 audio
    clip a1 media=m1 at=00:00:00:00 dur=00:00:04:00 link=L1
    clip a2 media=m1 src=00:00:10:00 at=00:00:04:00 dur=00:00:04:00 link=L2
";

    #[derive(Default)]
    struct Known {
        words: Vec<Word>,
        covered: Vec<(f64, f64)>,
        sound: Option<Sound>,
    }

    impl Facts for Known {
        fn speech(&self, _: &Media) -> Speech {
            Speech {
                words: self.words.clone(),
                covered: self.covered.clone(),
            }
        }

        fn breaks(&self, _: &Media) -> Option<Breaks> {
            Some(Breaks {
                pauses: Vec::new(),
                gaps: Vec::new(),
                cuts: Vec::new(),
                onsets: Vec::new(),
                beats: Vec::new(),
            })
        }

        fn sound(&self, _: &Media) -> Option<Sound> {
            self.sound.clone()
        }
    }

    fn words(entries: &[(f64, f64, &str)]) -> Vec<Word> {
        entries
            .iter()
            .map(|(start, end, text)| Word {
                start: *start,
                end: *end,
                text: (*text).to_owned(),
            })
            .collect()
    }

    fn recording(loud: &[(f64, f64)], quiet: &[(f64, f64)]) -> Sound {
        let mut levels: Vec<f32> = (0..6000)
            .map(|hop| if hop % 200 < 120 { -20.0 } else { -55.0 })
            .collect();
        for (stretches, level) in [(loud, -20.0), (quiet, -55.0)] {
            for (from, to) in stretches {
                levels[(from * 100.0).round() as usize..(to * 100.0).round() as usize].fill(level);
            }
        }
        Sound::new(0.01, levels)
    }

    fn names_in(value: &Value, names: &mut Vec<String>) {
        match value {
            Value::Object(fields) => {
                for (name, value) in fields {
                    names.push(name.clone());
                    names_in(value, names);
                }
            }
            Value::Array(values) => values.iter().for_each(|value| names_in(value, names)),
            _ => {}
        }
    }

    /// Every `op` a schema names, in `taken`: the ops of a tool, and those of a transaction.
    fn ops_in(value: &Value, taken: &mut Vec<String>) {
        match value {
            Value::Object(fields) => {
                if let Some(op) = fields.get("properties").and_then(|fields| fields.get("op")) {
                    for word in op
                        .get("enum")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                    {
                        taken.extend(word.as_str().map(str::to_owned));
                    }
                    taken.extend(op.get("const").and_then(Value::as_str).map(str::to_owned));
                }
                fields.values().for_each(|value| ops_in(value, taken));
            }
            Value::Array(values) => values.iter().for_each(|value| ops_in(value, taken)),
            _ => {}
        }
    }

    /// The playbooks for speech put what they name in backticks: a line of a script, a word of
    /// one, an argument or `op` of a tool, a field of an answer, a check's code. Each is one
    /// the grammar, a tool's schema, a report, or a check has, so that a name changed there
    /// fails here, and not in an edit an agent wrote by a playbook.
    #[test]
    fn the_playbooks_for_speech_name_only_what_the_tools_have() {
        let grammar = kerf_lang::reference(Catalog::builtin());
        let mut said = system_prompt(&[]);
        let mut taken = Vec::new();
        for tool in TOOL_NAMES {
            let (about, schema, _) = metadata(tool).unwrap();
            said.push_str(about);
            ops_in(&schema, &mut taken);
            for (name, property) in schema["properties"].as_object().unwrap() {
                taken.push(name.clone());
                said.push_str(property["description"].as_str().unwrap_or_default());
            }
        }
        let project = parse_document(DOCUMENT, Catalog::builtin())
            .unwrap()
            .project;
        let known = Known {
            words: words(&[
                (1.0, 1.2, "so"),
                (1.2, 1.5, "this"),
                (1.5, 1.8, "is"),
                (1.8, 2.2, "the"),
                (2.2, 2.6, "plan"),
                (5.0, 5.3, "um"),
                (10.2, 10.4, "okay"),
                (10.4, 10.7, "this"),
                (10.7, 11.0, "is"),
                (11.0, 11.3, "the"),
                (11.3, 11.6, "plan"),
                (11.6, 11.9, "plan"),
                (13.0, 13.3, "done"),
            ]),
            covered: vec![(0.0, 60.0)],
            sound: Some(recording(&[(9.8, 10.0)], &[])),
        };
        let report = cuts::report(
            &project,
            &project.sequences[0],
            &known,
            &cuts::Asked::default(),
        );
        for list in ["pauses", "repeats", "restarts", "joins"] {
            assert!(
                report[list]["count"].as_u64() > Some(0),
                "{list}: {report:#}"
            );
        }
        assert_eq!(report["restarts"]["atCuts"], 1, "{report:#}");
        assert!(!report["cuts"].as_array().unwrap().is_empty(), "{report:#}");
        let mut answered = Vec::new();
        names_in(&report, &mut answered);
        for heard in ["quiet", "low", "sound"] {
            assert!(report["summary"][heard].is_number(), "{heard}");
        }
        let codes = [
            CUT_IN_WORD,
            CUT_IN_SOUND,
            CUT_FADE_IN_SOUND,
            PAUSE_KEPT,
            WORD_REPEATED,
            PHRASE_RESTARTED,
        ];
        let document = kerf_lang::print_document(
            &project,
            Catalog::builtin(),
            kerf_lang::PrintOptions { annotate: true },
        );
        let skills = kerf_skills::bundled_skills();
        let operation = |word: &str| grammar.contains(&format!("\n{word} "));
        let given = |name: &str| grammar.contains(&format!("{name}="));
        let mut read = 0;
        for playbook in ["speech-cleanup", "target-length", "wait-speedup"] {
            let body = &kerf_skills::find_skill(&skills, playbook).unwrap().body;
            let body = body.split_whitespace().collect::<Vec<_>>().join(" ");
            for span in body.split('`').skip(1).step_by(2) {
                read += 1;
                let mut parts = span.split(' ');
                let first = parts.next().unwrap();
                let there = if span.starts_with('{') {
                    let asked: Value = serde_json::from_str(span).unwrap();
                    let cuts_prop = &metadata("observe").unwrap().1["properties"]["cuts"];
                    asked["pauses"].as_f64() >= Some(cuts::LEAST_PAUSE_SECONDS)
                        && cuts_prop["description"]
                            .as_str()
                            .unwrap()
                            .contains("{\"pauses\": <seconds>}")
                } else if span.contains(' ') && operation(first) {
                    parts
                        .filter_map(|part| part.split_once('='))
                        .all(|(name, _)| given(name))
                } else if let Some((name, value)) = span.split_once('=') {
                    given(name) && (value.is_empty() || grammar.contains(span))
                } else if span.ends_with(".start") || span.ends_with(".end") {
                    grammar.contains("`c3.start`") && grammar.contains("`c3.end`")
                } else if span.contains('@') {
                    grammar.contains("`c3@<media timecode>`")
                } else if span.starts_with('#') {
                    document.contains(span)
                } else if span.contains('.') {
                    codes.contains(&span)
                } else {
                    operation(span)
                        || taken.iter().any(|name| name == span)
                        || answered.iter().any(|name| name == span)
                        || said.contains(&format!("`{span}`"))
                        || skills.iter().any(|skill| skill.name == span)
                };
                assert!(there, "`{span}`, which `{playbook}` names, is not there");
            }
        }
        assert!(read > 100, "{read}");
    }
}
