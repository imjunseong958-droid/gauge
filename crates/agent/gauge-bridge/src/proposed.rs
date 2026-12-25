//! What the open proposals make of the project, each worked out once: the project a version
//! makes (what the viewer plays when it is previewed live) and its timeline (what the `state`
//! snapshot shows of it). They are kept while the document they were made on is the one gauged
//! holds, so that a state published again works out only the versions new to it, and the
//! document is read once for all of them rather than once for each.

use gauge_model::{Catalog, Project};
use gauge_runtime::{PendingProposal, StateSnapshot, TimelineView};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

/// What the open proposals make of one document of the project.
#[derive(Default)]
pub(crate) struct Made {
    /// The document they were made on, as gauged wrote it, and the project it reads as.
    document: String,
    base: Option<Arc<Project>>,
    /// The sequence their timelines show (`None` is the first).
    sequence: Option<String>,
    /// What each version (by its id) makes of the project; none where its script does not run
    /// there.
    projects: HashMap<String, Option<Arc<Project>>>,
    timelines: HashMap<String, TimelineView>,
}

impl Made {
    /// Keep to `document`, read with `catalog`, and to timelines of `sequence`: what was worked
    /// out on another document, or another sequence's timelines, goes.
    fn on(&mut self, document: &str, catalog: &Catalog, sequence: Option<&str>) {
        if self.base.is_none() || self.document != document {
            self.document = document.to_owned();
            self.base = gauge_runtime::parse_document_with_catalog(document, catalog)
                .ok()
                .map(Arc::new);
            self.projects.clear();
            self.timelines.clear();
        } else if self.sequence.as_deref() != sequence {
            self.timelines.clear();
        }
        self.sequence = sequence.map(str::to_owned);
    }

    /// What the version `id`, whose script is `script`, makes of the project: what accepting it
    /// makes (`gauge_runtime::proposal_applied`), worked out the first time it is asked.
    pub(crate) fn project(
        &mut self,
        id: &str,
        script: &str,
        catalog: &Catalog,
        directory: &Path,
    ) -> Option<Arc<Project>> {
        let base = self.base.clone()?;
        self.projects
            .entry(id.to_owned())
            .or_insert_with(|| {
                gauge_runtime::proposal_applied(&base, script, catalog, directory)
                    .ok()
                    .map(Arc::new)
            })
            .clone()
    }

    /// The timeline of what the version `id` makes of the project.
    fn timeline(
        &mut self,
        id: &str,
        script: &str,
        catalog: &Catalog,
        directory: &Path,
    ) -> Option<TimelineView> {
        if let Some(timeline) = self.timelines.get(id) {
            return Some(timeline.clone());
        }
        let project = self.project(id, script, catalog, directory)?;
        let timeline = gauge_runtime::timeline_view_for_with_catalog(
            &project,
            catalog,
            self.sequence.as_deref(),
        );
        self.timelines.insert(id.to_owned(), timeline.clone());
        Some(timeline)
    }

    /// The timelines of `state`'s open proposals, worked out on its document for `sequence`:
    /// each open proposal's current version, and its earlier versions made on the revision the
    /// project is at, by id; and the timeline of the pending proposal gauged names. What was
    /// worked out for a version no longer among them is let go.
    pub(crate) fn timelines(
        &mut self,
        state: &StateSnapshot,
        catalog: &Catalog,
        sequence: Option<&str>,
        directory: &Path,
    ) -> (
        Option<TimelineView>,
        std::collections::BTreeMap<String, TimelineView>,
    ) {
        self.on(&state.document, catalog, sequence);
        let mut shown = std::collections::BTreeMap::new();
        for entry in state.proposals.iter().filter(|entry| entry.is_pending()) {
            let earlier = entry.versions.iter().filter(|version| {
                version.proposal_id != entry.proposal_id && version.base_revision == state.revision
            });
            let scripts = std::iter::once((&entry.proposal_id, &entry.script))
                .chain(earlier.map(|version| (&version.proposal_id, &version.script)));
            for (id, script) in scripts {
                if let Some(timeline) = self.timeline(id, script, catalog, directory) {
                    shown.insert(id.clone(), timeline);
                }
            }
        }
        let pending = match &state.pending_proposal {
            Some(PendingProposal::Pending {
                proposal_id,
                script,
                ..
            }) => self.timeline(proposal_id, script, catalog, directory),
            _ => None,
        };
        let kept: HashSet<&String> = shown.keys().collect();
        self.projects.retain(|id, _| kept.contains(id));
        self.timelines.retain(|id, _| kept.contains(id));
        (pending, shown)
    }
}

/// The script of the version `id` among `state`'s open proposals, when that version can be
/// accepted on the project as it is: it was made on the revision the project is at.
pub(crate) fn acceptable<'a>(state: &'a StateSnapshot, id: &str) -> Option<&'a str> {
    state
        .proposals
        .iter()
        .filter(|entry| entry.is_pending())
        .flat_map(|entry| {
            let current = (entry.proposal_id == id && entry.base_revision == state.revision)
                .then_some(entry.script.as_str());
            current.or_else(|| {
                entry
                    .versions
                    .iter()
                    .find(|version| {
                        version.proposal_id == id && version.base_revision == state.revision
                    })
                    .map(|version| version.script.as_str())
            })
        })
        .next()
}
