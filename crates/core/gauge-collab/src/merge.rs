//! Structural three-way merges of `project.gauge`.
//!
//! Git merges lines, and two people editing one project collide on lines
//! constantly. Here the three versions are read into the model and merged
//! element by element, by id (including Layer-P physics and Layer-E output
//! graph entries), and the result is printed as the canonical document again.

mod collisions;
mod summary;
mod three_way;
mod worlds;

use collisions::rename_collisions;
use gauge_lang::{parse_document, print_document, PrintOptions};
use gauge_model::{Catalog, Diagnostic, Id, Media, Project, Sequence};
use serde::Serialize;
use std::collections::{BTreeSet, HashSet};
use three_way::{changed_on_both, merge_list, merge_media, merge_sequence, pick};

pub use summary::summarize;

/// Something both sides changed that the merge settled one way.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Conflict {
    /// Where, as a path of ids: "media m2", "sequence s1", "s1 world physics sensor cam".
    pub path: String,
    /// What collided, in plain words: "name changed on both sides",
    /// "removed here, changed there".
    pub what: String,
    /// "ours" or "theirs": whose version the merged project keeps.
    pub kept: &'static str,
}

/// A merged project, what collided in it, and what was renamed.
#[derive(Debug, Clone)]
pub struct Merged {
    pub project: Project,
    pub conflicts: Vec<Conflict>,
    /// Ids added on both sides for different things: (theirs' old id, its new id).
    pub renamed: Vec<(Id, Id)>,
}

/// A merged project as its canonical document.
#[derive(Debug, Clone)]
pub struct MergedDocument {
    pub text: String,
    pub conflicts: Vec<Conflict>,
    pub renamed: Vec<(Id, Id)>,
}

/// Parse the three documents (an empty `base` means the file was added on
/// both sides, from an empty project), merge, and print the canonical text.
pub fn merge_documents(
    base: &str,
    ours: &str,
    theirs: &str,
    catalog: &Catalog,
) -> Result<MergedDocument, String> {
    let parse = |text: &str, side: &str| {
        parse_document(text, catalog)
            .map(|document| document.project)
            .map_err(|errors| format!("{side} does not parse: {}", list(&errors)))
    };
    let base = if base.trim().is_empty() {
        Project::default()
    } else {
        parse(base, "the base")?
    };
    let merged = merge_projects(
        &base,
        &parse(ours, "ours")?,
        &parse(theirs, "theirs")?,
        catalog,
    )?;
    Ok(MergedDocument {
        text: print_document(&merged.project, catalog, PrintOptions::default()),
        conflicts: merged.conflicts,
        renamed: merged.renamed,
    })
}

/// Merge `ours` and `theirs`, both edited from `base`, element by element.
/// `Err` says why when the result cannot be made valid.
pub fn merge_projects(
    base: &Project,
    ours: &Project,
    theirs: &Project,
    catalog: &Catalog,
) -> Result<Merged, String> {
    let mut renamed_theirs = theirs.clone();
    let renamed = rename_collisions(base, ours, &mut renamed_theirs);
    let mut conflicts = Vec::new();
    let mut clashes = Vec::new();
    let name = pick("name", &base.name, &ours.name, &theirs.name, &mut clashes);
    if !clashes.is_empty() {
        conflicts.push(Conflict {
            path: "project".to_owned(),
            what: changed_on_both(&clashes),
            kept: "ours",
        });
    }
    let keyed_media = |p: &Project| -> Vec<(Id, Media)> {
        p.media.iter().map(|m| (m.id.clone(), m.clone())).collect()
    };
    let keyed_seqs = |p: &Project| -> Vec<(Id, Sequence)> {
        p.sequences
            .iter()
            .map(|s| (s.id.clone(), s.clone()))
            .collect()
    };
    let media: Vec<Media> = merge_list(
        [
            &keyed_media(base),
            &keyed_media(ours),
            &keyed_media(&renamed_theirs),
        ],
        merge_media,
        |id, _| format!("media {id}"),
        &mut conflicts,
    )
    .into_iter()
    .map(|(_, m)| m)
    .collect();
    let sequences: Vec<Sequence> = merge_list(
        [
            &keyed_seqs(base),
            &keyed_seqs(ours),
            &keyed_seqs(&renamed_theirs),
        ],
        merge_sequence,
        |id, _| format!("sequence {id}"),
        &mut conflicts,
    )
    .into_iter()
    .map(|(_, s)| s)
    .collect();
    let mut project = Project {
        name,
        media,
        sequences,
        retired: BTreeSet::new(),
    };
    worlds::merge_worlds(&mut project, [base, ours, &renamed_theirs], &mut conflicts);
    restore_referenced(&mut project, [ours, &renamed_theirs], &mut conflicts);
    let live: HashSet<&Id> = project.ids().collect();
    let retired = [base, ours, theirs]
        .iter()
        .flat_map(|side| side.retired.iter().chain(side.ids()))
        .filter(|id| !live.contains(id))
        .cloned()
        .collect();
    project.retired = retired;
    let errors = gauge_model::validate::errors(&project, catalog);
    if !errors.is_empty() {
        return Err(format!(
            "the merged project is not valid: {}",
            list(&errors)
        ));
    }
    Ok(Merged {
        project,
        conflicts,
        renamed,
    })
}

/// Restore any media or sequence removed on one side that is still referenced by
/// another media's `sync` / `Step::Render` or a Layer-P `media_source`.
fn restore_referenced(
    project: &mut Project,
    [ours, theirs]: [&Project; 2],
    conflicts: &mut Vec<Conflict>,
) {
    loop {
        let mut needed_media: Vec<Id> = Vec::new();
        let mut needed_seqs: Vec<Id> = Vec::new();
        for m in &project.media {
            if let Some(sync) = &m.sync
                && project.media(sync.with.as_str()).is_none()
            {
                needed_media.push(sync.with.clone());
            }
            for step in &m.steps {
                if let gauge_model::making::Step::Render { sequence, .. } = step
                    && let Ok(id) = Id::new(sequence)
                    && project.sequence(id.as_str()).is_none()
                {
                    needed_seqs.push(id);
                }
            }
        }
        for s in &project.sequences {
            if let Some(phys) = s.world.as_ref().and_then(|w| w.physics.as_deref()) {
                for ms in &phys.media_sources {
                    if let Ok(id) = Id::new(&ms.media_path)
                        && project.media(id.as_str()).is_none()
                        && (ours.media(id.as_str()).is_some()
                            || theirs.media(id.as_str()).is_some())
                    {
                        needed_media.push(id);
                    }
                }
            }
        }
        let mut restored = false;
        for id in needed_media {
            if project.media(id.as_str()).is_some() {
                continue;
            }
            let (found, kept) = match ours.media(id.as_str()) {
                Some(m) => (Some(m.clone()), "ours"),
                None => (theirs.media(id.as_str()).cloned(), "theirs"),
            };
            if let Some(m) = found {
                conflicts.push(Conflict {
                    path: format!("media {id}"),
                    what: "removed on one side, still referenced on the other; kept".to_owned(),
                    kept,
                });
                project.media.push(m);
                restored = true;
            }
        }
        for id in needed_seqs {
            if project.sequence(id.as_str()).is_some() {
                continue;
            }
            let (found, kept) = match ours.sequence(id.as_str()) {
                Some(s) => (Some(s.clone()), "ours"),
                None => (theirs.sequence(id.as_str()).cloned(), "theirs"),
            };
            if let Some(s) = found {
                conflicts.push(Conflict {
                    path: format!("sequence {id}"),
                    what: "removed on one side, still referenced on the other; kept".to_owned(),
                    kept,
                });
                project.sequences.push(s);
                restored = true;
            }
        }
        if !restored {
            break;
        }
    }
}

fn list(diagnostics: &[Diagnostic]) -> String {
    let lines: Vec<String> = diagnostics.iter().map(ToString::to_string).collect();
    lines.join("; ")
}

#[cfg(test)]
mod tests;
