//! `gauge load`, `gauge proposals`, `gauge accept` and `gauge reject`: a project worked on from a
//! terminal with no editor open.

use crate::{confirmed, in_step, operation_key, runtime_error, runtime_for};
use anyhow::{bail, Context, Result};
use gauge_model::Catalog;
use gauge_runtime::ProjectionStatus;
use std::fs;
use std::path::Path;

/// Take `project.gauge` as it is on disk as the project, as the editor's Load from Disk does:
/// what would change is shown first, and a person says yes. It becomes one revision that undo
/// does not go back past, and the proposals waiting, made for the project before it, are
/// dropped.
pub(crate) fn run_load(directory: &Path, gauged: Option<&Path>, yes: bool) -> Result<()> {
    if let Some(agent) = crate::acting()? {
        return Err(not_yours(format!(
            "loading project.gauge is the person's to do: it takes what the file says and drops \
             the proposals that wait, and this `gauge` acts as {}, an agent",
            agent.name
        )));
    }
    let runtime = runtime_for(directory, gauged)?;
    let state = runtime.get_state().map_err(runtime_error)?;
    let file = directory.join("project.gauge");
    let text =
        fs::read_to_string(&file).with_context(|| format!("cannot read {}", file.display()))?;
    // Read here first, so what is wrong with it is said with its lines and nothing is asked.
    let catalog = Catalog::builtin();
    let project = gauge_runtime::parse_document_with_catalog(&text, catalog).map_err(|error| {
        crate::coded(
            &error.code,
            format!("{} does not read: {}", file.display(), error.message),
        )
    })?;
    let printed =
        gauge_lang::print_document(&project, catalog, gauge_lang::PrintOptions::default());
    let changes = gauge_lang::diff_text(&state.document, &printed);
    if changes.is_empty() && state.projection_status == ProjectionStatus::Current {
        println!(
            "project.gauge is the project as Gauge has it (revision {}); nothing to load",
            state.revision
        );
        return Ok(());
    }
    if changes.is_empty() {
        println!(
            "project.gauge says what Gauge has, in other words; loading it writes it as Gauge does"
        );
    } else {
        print!("{changes}");
        let waiting = waiting(&state).len();
        println!(
            "loading it makes this the project, as one revision that undo does not go back past{}",
            match waiting {
                0 => String::new(),
                1 => ", and drops the proposal that waits".to_owned(),
                several => format!(", and drops the {several} proposals that wait"),
            }
        );
    }
    if !yes && !confirmed("Load it?") {
        bail!("not loaded; `gauge load --yes` loads it without asking");
    }
    let loaded = runtime
        .import_projection_request("ui", &operation_key("load"), state.revision)
        .map_err(runtime_error)?;
    println!("loaded project.gauge (revision {})", loaded.revision);
    Ok(())
}

/// The proposals of `state` that wait for an answer, oldest first.
fn waiting(state: &gauge_runtime::StateSnapshot) -> Vec<&gauge_runtime::ProposalEntry> {
    let mut waiting: Vec<_> = state
        .proposals
        .iter()
        .filter(|proposal| proposal.is_pending())
        .collect();
    // A snapshot lists the newest first.
    waiting.reverse();
    waiting
}

/// A waiting proposal as a line of `gauge proposals`: its id and version, who made it and
/// when, and whether the project has changed since it was made.
fn proposal_line(proposal: &gauge_runtime::ProposalEntry, revision: u64) -> String {
    let mut line = format!(
        "{}  v{}  by {}",
        proposal.proposal_id, proposal.version, proposal.author.name
    );
    if let Some(staged) = &proposal.staged {
        line.push_str(&format!("  {staged}"));
    }
    if proposal.base_revision != revision {
        line.push_str(&format!(
            "  (made for revision {}; the project is at {revision})",
            proposal.base_revision
        ));
    }
    line
}

/// What a proposal would change, as a person reads it before answering: its line, the
/// script it runs, and the document's lines before and after.
fn proposal_shown(proposal: &gauge_runtime::ProposalEntry, revision: u64) -> String {
    let script = if proposal.source.is_empty() {
        &proposal.script
    } else {
        &proposal.source
    };
    format!(
        "{}\n\n{}\n\n{}",
        proposal_line(proposal, revision),
        script.trim_end(),
        proposal.document_diff.trim_end()
    )
}

/// The proposal `id` names among those `waiting`, or the one that waits when none is named.
/// An id is long, so enough of its start or its end to be one proposal's alone names it
/// too. What is said otherwise ends with how to `verb` one.
fn chosen<'a>(
    waiting: &[&'a gauge_runtime::ProposalEntry],
    id: Option<&str>,
    revision: u64,
    verb: &str,
) -> Result<&'a gauge_runtime::ProposalEntry> {
    let listed = || {
        waiting
            .iter()
            .map(|proposal| proposal_line(proposal, revision))
            .collect::<Vec<_>>()
            .join("\n")
    };
    match (id, waiting) {
        (_, []) => bail!("no proposal is waiting"),
        (None, [only]) => Ok(only),
        (None, _) => bail!(
            "{} proposals wait; name one, as `gauge {verb} {}`:\n{}",
            waiting.len(),
            waiting[0].proposal_id,
            listed()
        ),
        (Some(id), _) => {
            let exact = waiting
                .iter()
                .copied()
                .find(|proposal| proposal.proposal_id == id);
            let part: Vec<_> = waiting
                .iter()
                .copied()
                .filter(|proposal| {
                    proposal.proposal_id.starts_with(id) || proposal.proposal_id.ends_with(id)
                })
                .collect();
            match (exact, part.as_slice()) {
                (Some(proposal), _) | (None, &[proposal]) => Ok(proposal),
                (None, []) => bail!("no proposal `{id}` is waiting; these are:\n{}", listed()),
                (None, _) => bail!(
                    "`{id}` is part of {} proposals' ids; these wait:\n{}",
                    part.len(),
                    listed()
                ),
            }
        }
    }
}

pub(crate) fn run_proposals(
    directory: &Path,
    gauged: Option<&Path>,
    id: Option<&str>,
    json: bool,
) -> Result<()> {
    let runtime = runtime_for(directory, gauged)?;
    let state = runtime.get_state().map_err(runtime_error)?;
    let waiting = waiting(&state);
    if let Some(id) = id {
        let proposal = chosen(&waiting, Some(id), state.revision, "proposals")?;
        if json {
            println!(
                "{}",
                serde_json::json!({ "revision": state.revision, "proposal": proposal })
            );
        } else {
            println!("{}", proposal_shown(proposal, state.revision));
        }
        return Ok(());
    }
    if json {
        println!(
            "{}",
            serde_json::json!({ "revision": state.revision, "proposals": waiting })
        );
        return Ok(());
    }
    if waiting.is_empty() {
        println!("no proposal is waiting");
    }
    for proposal in waiting {
        println!("{}", proposal_line(proposal, state.revision));
    }
    Ok(())
}

/// What a person says to a proposal from a terminal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answer {
    /// Accept it, once the person has seen it and said yes.
    AcceptAsked,
    /// Accept it without asking.
    Accept,
    Reject,
}

/// A refusal of what only the person decides, coded as a tool's is.
fn not_yours(said: String) -> anyhow::Error {
    crate::coded("PERMISSIONS", said)
}

/// Answer a waiting proposal as the editor's Accept and Reject do. An accept shows what the
/// proposal would change and asks first.
///
/// Where an agent's script runs `gauge` ([`crate::acting`]), the answer is that agent's and
/// held to what its `tx` would be: only a proposal its session staged, by its newest version
/// (gauged checks both under its lock), and an accept only where the person lets the agent's
/// edits be accepted and nothing of it was brought forward.
pub(crate) fn run_answer(
    directory: &Path,
    gauged: Option<&Path>,
    id: Option<&str>,
    answer: Answer,
    json: bool,
) -> Result<()> {
    let runtime = runtime_for(directory, gauged)?;
    let state = runtime.get_state().map_err(runtime_error)?;
    let verb = if answer == Answer::Reject {
        "reject"
    } else {
        "accept"
    };
    in_step(&state)?;
    let waiting = waiting(&state);
    let proposal = chosen(&waiting, id, state.revision, verb)?;
    let id = proposal.proposal_id.clone();
    let agent = crate::acting()?;
    let by = agent.as_ref().and_then(|agent| agent.session.clone());
    let actor = if agent.is_some() { "agent" } else { "ui" };
    if let Some(agent) = &agent {
        let what = if answer == Answer::Reject {
            "rejecting"
        } else {
            "accepting"
        };
        if proposal.author.session != agent.session {
            return Err(not_yours(format!(
                "{what} proposal {id} is the person's to decide: it is {}'s, and this `gauge` \
                 acts as {}",
                proposal.author.name, agent.name
            )));
        }
        if answer != Answer::Reject {
            if proposal.versions.iter().any(|version| version.forwarded) {
                return Err(not_yours(format!(
                    "accepting proposal {id} is the person's to decide: it was brought forward \
                     onto a later project, so what it makes there is not what was looked at"
                )));
            }
            let permissions = gauge_tools::permissions::Permissions::load().map_err(not_yours)?;
            if !permissions.accepts_edits() {
                return Err(not_yours(format!(
                    "accepting proposal {id} is the person's to do: their permissions keep \
                     {}'s edits for their review",
                    agent.name
                )));
            }
        }
    }
    if answer == Answer::Reject {
        runtime
            .reject_proposal_request_by(
                &id,
                actor,
                &operation_key("reject"),
                state.revision,
                by.as_deref(),
            )
            .map_err(runtime_error)?;
        if json {
            println!(
                "{}",
                serde_json::json!({ "rejected": id, "revision": state.revision })
            );
        } else {
            println!(
                "rejected {id}; the project is as it was (revision {})",
                state.revision
            );
        }
        return Ok(());
    }
    if !json {
        println!("{}", proposal_shown(proposal, state.revision));
    }
    if answer == Answer::AcceptAsked && !confirmed("Accept it?") {
        bail!("not accepted; `gauge accept {id} --yes` accepts it without asking");
    }
    let accepted = runtime
        .accept_proposal_by(
            &id,
            actor,
            &operation_key("accept"),
            state.revision,
            by.as_deref(),
        )
        .map_err(runtime_error)?;
    if json {
        println!(
            "{}",
            serde_json::json!({ "accepted": id, "revision": accepted.revision })
        );
    } else {
        println!("accepted {id} (revision {})", accepted.revision);
    }
    Ok(())
}
