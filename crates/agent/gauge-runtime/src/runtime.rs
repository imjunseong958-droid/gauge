//! The runtime actor: the reducer that owns project state, history,
//! receipts, proposals, and render jobs, and commits each change through
//! the journal before publishing `project.gauge`.

use crate::author::timestamp;
use crate::kernel::{self, CachedFacts, Edited};
use crate::store::{
    append_journal_record_or_cut, inspect_projection, projection_digest, seal_journal_record,
    sha256_hex, truncate_journal, Change, HistoryEntry, ImportRecord, JournalAction, JournalImport,
    JournalOperation, JournalRecord, OperationRecord, ProposalRecord, RuntimeLock, JOURNAL_VERSION,
};
use crate::timeline;
use crate::{
    cas, validate_actor, Author, Changes, ErrorCode, FileChange, MailboxMessage, PendingProposal,
    ProjectionStatus, RenderJob, RenderRange, RuntimeError, RuntimeRequest, RuntimeResponse,
    StartRenderOptions, StateSnapshot,
};
use gauge_model::{Catalog, Project};
use gauge_protocol::SOURCE_VERSION;
use projection::{collab_error, merge_driver, Undo};
use proposals::{bound_bases, freshness_at, made_on, proposal_entry};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

// The test modules below name these through `use super::*`; the reducer
// itself does not use them.
#[cfg(test)]
use crate::store::{CHECKPOINT_FILE, PROJECT_FILE};
#[cfg(test)]
use crate::{unique_id, ProposalEntry, ProposalFreshness};
#[cfg(test)]
use std::fs;

mod edits;
mod projection;
mod proposals;
mod recovery;
mod renders;

const CHECKPOINT_INTERVAL: u64 = 32;

/// History holds project snapshots, so it is bounded more tightly than the
/// command history it replaced.
const MAX_HISTORY_ENTRIES: usize = 100;
const MAX_RECEIPTS: usize = 1024;
/// Finished render jobs kept for clients that ask after them; queued and
/// running jobs are always kept.
const MAX_FINISHED_JOBS: usize = 50;
/// Settled proposals kept beside the open ones, so their cards can say how
/// they ended and a retried accept or reject finds its receipt.
const MAX_SETTLED_PROPOSALS: usize = 4;

enum JournalEvent {
    Mutation {
        action: JournalAction,
        change: Option<Change>,
        operation: Option<JournalOperation>,
        import: Option<JournalImport>,
        proposals: Vec<ProposalRecord>,
    },
    Proposal {
        proposals: Vec<ProposalRecord>,
    },
    Job {
        job: RenderJob,
    },
    ProjectionImport {
        change: Change,
        operation: Option<JournalOperation>,
    },
}

impl JournalRecord {
    fn from_event(sequence: u64, revision: u64, event: JournalEvent) -> Self {
        let mut record = Self {
            format_version: JOURNAL_VERSION,
            sequence,
            revision,
            action: JournalAction::Noop,
            change: None,
            operation: None,
            import: None,
            proposal: None,
            job: None,
            proposals: None,
            time: None,
            checksum: String::new(),
        };
        match event {
            JournalEvent::Mutation {
                action,
                change,
                operation,
                import,
                proposals,
            } => {
                record.action = action;
                record.change = change;
                record.operation = operation;
                record.import = import;
                record.proposals = Some(proposals);
            }
            JournalEvent::Proposal { proposals } => {
                record.action = JournalAction::StageProposal;
                record.proposals = Some(proposals);
            }
            JournalEvent::Job { job } => {
                record.action = JournalAction::Job;
                record.job = Some(job);
            }
            JournalEvent::ProjectionImport { change, operation } => {
                record.action = JournalAction::ProjectionImport;
                record.change = Some(change);
                record.operation = operation;
            }
        }
        record
    }
}

#[derive(Debug, Clone)]
struct DurableState {
    project: Project,
    revision: u64,
    past: Vec<HistoryEntry>,
    future: Vec<HistoryEntry>,
    jobs: HashMap<String, RenderJob>,
    operations: HashMap<String, OperationRecord>,
    imports: HashMap<String, ImportRecord>,
    /// Newest first: the open proposals and the last few settled.
    proposals: Vec<ProposalRecord>,
    /// The project as it was at each revision a stale open proposal was
    /// made on, kept from when the project left that revision: what the
    /// proposal is brought forward from.
    bases: HashMap<u64, Arc<Project>>,
    /// When `revision` was made, RFC 3339.
    revision_time: Option<String>,
}

impl DurableState {
    /// Keep the receipt of `operation`, which leaves this state's revision,
    /// and return the journal entry that carries it.
    fn record_operation(&mut self, operation: String, fingerprint: String) -> JournalOperation {
        let record = OperationRecord::new(fingerprint, self.revision);
        self.operations.insert(operation.clone(), record.clone());
        JournalOperation {
            key: operation,
            record,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProjectionStamp {
    modified: std::time::SystemTime,
    len: u64,
    inode: u64,
}

fn projection_stamp(path: &Path) -> Option<ProjectionStamp> {
    let meta = std::fs::metadata(path).ok()?;
    let modified = meta.modified().ok()?;
    #[cfg(unix)]
    let inode = {
        use std::os::unix::fs::MetadataExt;
        meta.ino()
    };
    #[cfg(not(unix))]
    let inode = 0;
    Some(ProjectionStamp {
        modified,
        len: meta.len(),
        inode,
    })
}

#[derive(Debug)]
struct Runtime {
    _lock: RuntimeLock,
    project_path: PathBuf,
    journal_path: PathBuf,
    /// What a commit replaces as one unit.
    state: DurableState,
    import_warnings: Vec<String>,
    journal_sequence: u64,
    journal_records_since_checkpoint: u64,
    projection_status: ProjectionStatus,
    projection_digest: Option<String>,
    projection_stamp: Option<ProjectionStamp>,
    /// Whether the journal may hold a record this process does not know it holds: an append
    /// failed, and cutting the journal back did too, whatever the change carried. Only a
    /// start, which reads the journal, can tell; until then nothing is committed.
    journal_unsure: bool,
}

pub(crate) fn runtime_actor(
    directory: PathBuf,
    receiver: Receiver<MailboxMessage>,
    ready_sender: mpsc::SyncSender<Result<(), RuntimeError>>,
    changes: &Changes,
) {
    let mut runtime = match Runtime::open(&directory) {
        // `RuntimeHandle::open` waits for this; it is gone only when the
        // thread that opened it ended, and nobody is left to tell.
        Ok(runtime) => {
            let _ = ready_sender.send(Ok(()));
            runtime
        }
        Err(error) => {
            let _ = ready_sender.send(Err(error));
            return;
        }
    };
    for message in receiver {
        // What a client is shown of the state moves with each change committed, and with the
        // document's own state on disk, which any request looks at again.
        let seen =
            |runtime: &Runtime| (runtime.journal_sequence, runtime.projection_status.clone());
        let before = seen(&runtime);
        let result = match message.request {
            // Answered by the handle, which waits for it; one that reaches the runtime is
            // answered at once.
            RuntimeRequest::WaitChange { .. } => Ok(RuntimeResponse::Change(changes.now())),
            request => runtime.execute(request),
        };
        if seen(&runtime) != before {
            changes.moved();
        }
        // A caller that stopped waiting needs no answer: what it asked for
        // is done all the same.
        let _ = message.reply.send(result);
    }
}

/// Empty the journal after a checkpoint took in its records. One left
/// unemptied only holds records the checkpoint has, which a start skips.
fn truncate_after_checkpoint(journal: &Path) {
    if let Err(error) = truncate_journal(journal) {
        log::warn!(
            "{}: the journal was not emptied after a checkpoint: {}",
            journal.display(),
            error.message
        );
    }
}

// The reducer is private to the actor; the public surface is
// `RuntimeHandle`.
impl Runtime {
    /// Built-in catalog snapshot.
    fn catalog(&self) -> Arc<Catalog> {
        Catalog::builtin_arc()
    }

    pub fn snapshot(&self) -> StateSnapshot {
        self.snapshot_of_sequence(&self.state, None)
    }

    /// What clients see of `state` for `sequence` (or the first sequence when `None`).
    fn snapshot_of(&self, state: &DurableState) -> StateSnapshot {
        self.snapshot_of_sequence(state, None)
    }

    fn snapshot_of_sequence(&self, state: &DurableState, sequence: Option<&str>) -> StateSnapshot {
        let catalog = self.catalog();
        let duration = sequence
            .and_then(|id| state.project.sequence(id))
            .or_else(|| state.project.sequences.first())
            .map_or(gauge_model::Time::ZERO, gauge_model::Sequence::duration)
            .seconds();
        StateSnapshot {
            duration,
            document: kernel::print(&state.project, &catalog),
            timeline: timeline::to_json(&timeline::timeline_with_takes_for(
                &state.project,
                &catalog,
                self.project_path.parent().unwrap_or(Path::new("")),
                sequence,
            )),
            revision: state.revision,
            review_revision: 0,
            can_undo: !state.past.is_empty(),
            can_redo: !state.future.is_empty(),
            pending_proposal: state
                .proposals
                .iter()
                .find(|record| matches!(record.lifecycle, PendingProposal::Pending { .. }))
                .or(state.proposals.first())
                .map(|record| {
                    let mut lifecycle = record.lifecycle.clone();
                    if let PendingProposal::Pending {
                        base_revision,
                        freshness,
                        ..
                    } = &mut lifecycle
                    {
                        *freshness = freshness_at(*base_revision, state.revision);
                    }
                    lifecycle
                }),
            source_version: SOURCE_VERSION,
            projection_status: self.projection_status.clone(),
            import_warnings: self.import_warnings.clone(),
            proposals: state
                .proposals
                .iter()
                .map(|record| proposal_entry(record, state.revision))
                .collect(),
            revision_time: state.revision_time.clone(),
        }
    }

    fn candidate_state(
        &self,
        project: Project,
        revision: u64,
        past: Vec<HistoryEntry>,
        future: Vec<HistoryEntry>,
    ) -> DurableState {
        let mut candidate = self.state.clone();
        candidate.project = project;
        candidate.revision = revision;
        candidate.past = past;
        candidate.future = future;
        candidate
    }

    fn commit_candidate(
        &mut self,
        candidate: DurableState,
        event: JournalEvent,
    ) -> Result<StateSnapshot, RuntimeError> {
        self.commit_candidate_with_policy(candidate, event, false)
    }

    fn commit_projection_import(
        &mut self,
        candidate: DurableState,
        event: JournalEvent,
    ) -> Result<StateSnapshot, RuntimeError> {
        self.commit_candidate_with_policy(candidate, event, true)
    }

    fn commit_candidate_with_policy(
        &mut self,
        mut candidate: DurableState,
        event: JournalEvent,
        allow_diverged_projection: bool,
    ) -> Result<StateSnapshot, RuntimeError> {
        if self.journal_unsure {
            return Err(RuntimeError::new(
                ErrorCode::IoError,
                "the journal may or may not keep the last change: its record could not be \
                 written whole, nor cut back. Nothing is written until gauged starts again and \
                 reads the journal, which keeps that change or drops it whole",
            ));
        }
        let preserve_operation = match &event {
            JournalEvent::Mutation { operation, .. }
            | JournalEvent::ProjectionImport { operation, .. } => {
                operation.as_ref().map(|value| value.key.as_str())
            }
            _ => None,
        };
        let preserve_import = match &event {
            JournalEvent::Mutation { import, .. } => {
                import.as_ref().map(|value| value.key.as_str())
            }
            _ => None,
        };
        bound_receipts(
            &mut candidate.operations,
            preserve_operation,
            OperationRecord::revision,
        );
        bound_receipts(
            &mut candidate.imports,
            preserve_import,
            ImportRecord::revision,
        );
        let revised = candidate.revision != self.state.revision;
        if revised && candidate.revision_time == self.state.revision_time {
            candidate.revision_time = Some(timestamp());
        }
        // An open proposal made on the revision being left goes stale here.
        // The project it was made on is kept for it to be brought forward
        // from. A journal carries none of them: replay keeps them as this
        // does.
        if revised && made_on(&candidate.proposals, self.state.revision) {
            candidate
                .bases
                .entry(self.state.revision)
                .or_insert_with(|| Arc::new(self.state.project.clone()));
        }
        bound_bases(&mut candidate.bases, &candidate.proposals);
        let project_changed = candidate.project != self.state.project;
        if project_changed {
            let catalog = self.catalog();
            self.projection_status =
                inspect_projection(&self.project_path, &self.state.project, &catalog);
            if self.projection_status == ProjectionStatus::Diverged && !allow_diverged_projection {
                return Err(RuntimeError::new(
                    ErrorCode::ProjectionDiverged,
                    "project.gauge differs from authoritative gauged state; repair or explicitly import the projection before editing",
                ));
            }
        }

        let (written, written_before) = match &event {
            JournalEvent::Mutation {
                change: Some(change),
                ..
            } => (change.files.clone(), change.files_before.clone()),
            _ => (Vec::new(), Vec::new()),
        };
        let held_before = held_blobs(&self.state);
        let sequence = self.journal_sequence + 1;
        let mut record = JournalRecord::from_event(sequence, candidate.revision, event);
        if revised {
            record.time = candidate.revision_time.clone();
        }
        let record = seal_journal_record(record)?;
        // The files an edit writes are written beside where they go, then put in place, before
        // the journal keeps the edit: one that cannot be refuses the edit, with every file as
        // it was and nothing journaled. What they held is noted first, for a start to put back
        // what a stop on the way left (`cas::settle_intent`).
        let mut staged = cas::stage(
            self.directory(),
            &self.state.project,
            &written,
            &written_before,
            sequence,
        )?;
        staged.publish()?;
        // The journal is the authoritative durable commit. Publish the
        // document only after the record is safely appended; startup can then
        // replay a committed record and repair a stale document without
        // mistaking it for an external edit.
        if let Err((error, surely_absent)) =
            append_journal_record_or_cut(&self.journal_path, &record)
        {
            if !surely_absent {
                // A record cut short, or whole and not known to be, may sit at the journal's
                // end: another appended after it, or by its sequence, would not read.
                self.journal_unsure = true;
                // The record may be in the journal after all: the files are left as written,
                // with what they held noted, for the next start to keep or put back by what
                // the journal holds. Nothing more is written until then (`cas::stage`).
                staged.leave_for_next_start();
                log::warn!(
                    "the journal may or may not keep an edit whose append failed ({}); its \
                     files are left for the next start to keep or put back",
                    error.message
                );
                return Err(error);
            }
            if let Err(back) = staged.take_back() {
                log::warn!(
                    "the files of an edit the journal did not keep were not all put back; the \
                     next start puts them back: {}",
                    back.message
                );
            }
            return Err(error);
        }
        staged.settle();

        self.state = candidate;
        self.journal_sequence = sequence;
        self.journal_records_since_checkpoint += 1;
        cas::release(self.directory(), &held_before, &held_blobs(&self.state));
        if project_changed {
            if self.materialize_project().is_ok() {
                self.projection_status = ProjectionStatus::Current;
                self.projection_digest = projection_digest(&self.project_path).ok();
                self.projection_stamp = projection_stamp(&self.project_path);
            } else {
                // The canonical state is already committed in the journal;
                // keep it in memory and require projection repair instead of
                // reporting an ambiguous mutation failure to the caller.
                self.projection_status = ProjectionStatus::Diverged;
                self.projection_digest = None;
                self.projection_stamp = None;
            }
        }
        if self.projection_status == ProjectionStatus::Current
            && self.journal_records_since_checkpoint >= CHECKPOINT_INTERVAL
        {
            // The journal is the durable commit. Checkpointing is a bounded
            // optimization; a temporary checkpoint failure leaves the
            // records available for recovery on the next startup.
            if self.persist_checkpoint().is_ok() {
                truncate_after_checkpoint(&self.journal_path);
                self.journal_records_since_checkpoint = 0;
            }
        }
        Ok(self.snapshot())
    }

    /// The state now when `operation` already ran as the request
    /// `fingerprint` describes, or a conflict when its key was used for a
    /// different request. The state includes what the request did, and
    /// what came after it.
    fn replayed(
        &self,
        operation: &str,
        fingerprint: &str,
    ) -> Option<Result<StateSnapshot, RuntimeError>> {
        let record = self.state.operations.get(operation)?;
        Some(if record.fingerprint == fingerprint {
            Ok(self.snapshot())
        } else {
            Err(RuntimeError::new(
                ErrorCode::IdempotencyConflict,
                "idempotency key was already used for a different request",
            ))
        })
    }

    /// The state after an edit that writes `files` besides the document, which held
    /// `files_before`, with a history entry, `by` the agent's session whose step it is, and
    /// how to journal it.
    fn edit_candidate(
        &self,
        edited: Edited,
        files: Vec<FileChange>,
        files_before: Vec<FileChange>,
        by: Option<String>,
    ) -> (DurableState, Change) {
        let catalog = self.catalog();
        let Edited { project, script } = edited;
        let mut past = self.state.past.clone();
        past.push(HistoryEntry {
            script: script.clone(),
            project: Arc::new(self.state.project.clone()),
            files: edits::with_lines_of(&files, files_before.clone()),
            after: edits::settled(&files, &files),
            by: by.clone(),
        });
        let change = Change {
            script: Some(script),
            document: None,
            digest: digest(&project, &catalog),
            files,
            files_before,
            by,
        };
        bound_history(&mut past);
        (
            self.candidate_state(project, self.state.revision + 1, past, Vec::new()),
            change,
        )
    }

    /// What analysis the project's cache holds, for scripts that read it.
    fn facts(&self) -> CachedFacts {
        CachedFacts::new(self.project_path.parent().unwrap_or(Path::new(".")))
    }

    /// The document for a renderer: media paths resolved against the
    /// project directory.
    fn renderable(&self, project: &Project) -> String {
        let catalog = self.catalog();
        kernel::renderable(
            project,
            &catalog,
            self.project_path.parent().unwrap_or(Path::new(".")),
        )
    }

    /// The project folder: media paths in the document are relative to it.
    fn directory(&self) -> &Path {
        self.project_path.parent().unwrap_or(Path::new("."))
    }

    fn execute(&mut self, request: RuntimeRequest) -> Result<RuntimeResponse, RuntimeError> {
        self.refresh_projection_status();
        match request {
            RuntimeRequest::GetState { sequence } => {
                if let Some(id) = sequence.as_deref()
                    && self.state.project.sequence(id).is_none()
                {
                    return Err(RuntimeError::new(
                        ErrorCode::UnknownSequence,
                        format!("no sequence `{id}`"),
                    ));
                }
                Ok(RuntimeResponse::State(
                    self.snapshot_of_sequence(&self.state, sequence.as_deref()),
                ))
            }
            RuntimeRequest::GetDocument { annotated } => Ok(RuntimeResponse::Document {
                revision: self.state.revision,
                document: self.document(annotated),
            }),
            RuntimeRequest::GetGeoSpreadsheet {
                sequence,
                clip,
                at_flicks,
                max_rows,
            } => {
                let seq = match sequence.as_deref() {
                    Some(id) => self.state.project.sequence(id).ok_or_else(|| {
                        RuntimeError::new(ErrorCode::UnknownSequence, format!("no sequence `{id}`"))
                    })?,
                    None => self.state.project.sequences.first().ok_or_else(|| {
                        RuntimeError::new(ErrorCode::UnknownSequence, "project has no sequences")
                    })?,
                };
                let at = gauge_model::Time::from_flicks(at_flicks.max(0));
                let rows = max_rows.clamp(1, 256);
                let mut clips = std::collections::BTreeMap::new();
                for track in &seq.tracks {
                    for c in &track.clips {
                        if let Some(target_id) = clip.as_deref()
                            && c.id.as_str() != target_id
                        {
                            continue;
                        }
                        if let Some(sheet) =
                            gauge_engine::compose::clip_geo_spreadsheet(c, at, rows)
                        {
                            clips.insert(c.id.to_string(), sheet);
                        }
                    }
                }
                Ok(RuntimeResponse::GeoSpreadsheet {
                    revision: self.state.revision,
                    clips,
                })
            }
            RuntimeRequest::ApplyScript {
                actor,
                idempotency_key,
                base_revision,
                script,
            } => Ok(RuntimeResponse::State(self.apply_script_request(
                &actor,
                &idempotency_key,
                &script,
                base_revision,
            )?)),
            RuntimeRequest::ApplyOps {
                actor,
                idempotency_key,
                base_revision,
                ops,
            } => Ok(RuntimeResponse::State(self.apply_ops_request(
                &actor,
                &idempotency_key,
                ops,
                base_revision,
            )?)),
            RuntimeRequest::StageScriptProposal {
                request_key,
                base_revision,
                script,
                source,
                author,
                revises,
                files,
                by_session,
            } => Ok(RuntimeResponse::State(self.stage_script_proposal_by(
                &request_key,
                base_revision,
                &script,
                source.as_deref(),
                // Who names no author is the person, whose proposals no agent decides.
                &author.unwrap_or_else(Author::person),
                revises.as_deref(),
                &files,
                by_session.as_deref(),
            )?)),
            RuntimeRequest::ForwardProposal {
                proposal_id,
                request_key,
                base_revision,
                by_session,
            } => Ok(RuntimeResponse::State(self.forward_proposal_by(
                &request_key,
                base_revision,
                &proposal_id,
                by_session.as_deref(),
            )?)),
            RuntimeRequest::GetProposalDocuments { proposal_id } => {
                let (before, after) = self.proposal_documents(&proposal_id)?;
                Ok(RuntimeResponse::ProposalDocuments { before, after })
            }
            RuntimeRequest::Undo {
                actor,
                idempotency_key,
                base_revision,
                by_session,
            } => Ok(RuntimeResponse::State(self.undo_request_by(
                &actor,
                &idempotency_key,
                base_revision,
                by_session.as_deref(),
            )?)),
            RuntimeRequest::Redo {
                actor,
                idempotency_key,
                base_revision,
                by_session,
            } => Ok(RuntimeResponse::State(self.redo_request_by(
                &actor,
                &idempotency_key,
                base_revision,
                by_session.as_deref(),
            )?)),
            RuntimeRequest::Import {
                actor,
                idempotency_key,
                base_revision,
                path,
                media_only,
            } => {
                let (state, media_id, clip_id) = self.import_request(
                    &actor,
                    &idempotency_key,
                    &path,
                    base_revision,
                    media_only,
                )?;
                Ok(RuntimeResponse::Import {
                    state,
                    media_id,
                    clip_id,
                })
            }
            RuntimeRequest::ReplaceMedia {
                actor,
                idempotency_key,
                base_revision,
                media,
                path,
            } => Ok(RuntimeResponse::State(self.replace_media_request(
                &actor,
                &idempotency_key,
                &media,
                &path,
                base_revision,
            )?)),
            RuntimeRequest::StartRender {
                quality,
                start,
                duration,
                proposal_id,
                sequence,
                codec,
                output,
                name,
            } => {
                let range = match (start, duration) {
                    (None, None) => None,
                    (Some(start), Some(duration)) => Some(RenderRange::new(start, duration)?),
                    _ => {
                        return Err(RuntimeError::new(
                            ErrorCode::InvalidRenderRange,
                            "render start and duration must be provided together",
                        ))
                    }
                };
                let (job, document, output) = self.start_render_with(StartRenderOptions {
                    quality,
                    range,
                    proposal: proposal_id,
                    sequence,
                    codec,
                    output,
                    name,
                })?;
                Ok(RuntimeResponse::RenderStarted {
                    job,
                    document,
                    output,
                })
            }
            RuntimeRequest::GetRender { job_id } => {
                Ok(RuntimeResponse::RenderJob(self.render_job(&job_id)?))
            }
            RuntimeRequest::ListRenders => Ok(RuntimeResponse::RenderJobs(self.render_jobs())),
            RuntimeRequest::UpdateJob {
                job_id,
                status,
                error,
                output_url,
                progress,
            } => {
                self.update_job(&job_id, status, error, output_url, progress)?;
                Ok(RuntimeResponse::Empty)
            }
            RuntimeRequest::CancelRender { job_id } => {
                Ok(RuntimeResponse::RenderJob(self.cancel_render(&job_id)?))
            }
            RuntimeRequest::RepairProjection => {
                Ok(RuntimeResponse::State(self.repair_projection()?))
            }
            RuntimeRequest::ImportProjection {
                actor,
                idempotency_key,
                base_revision,
            } => Ok(RuntimeResponse::State(self.import_projection(
                &actor,
                &idempotency_key,
                base_revision,
            )?)),
            RuntimeRequest::CollabIntegrate {
                actor,
                idempotency_key,
                message,
            } => self.collab(
                &actor,
                &idempotency_key,
                "integrate",
                message,
                |directory, message| {
                    let integration =
                        gauge_collab::git::integrate(directory, &merge_driver()?, message)
                            .map_err(collab_error)?;
                    let undo = integration.previous.clone().map(Undo::Merge);
                    Ok((serde_json::to_value(integration).unwrap_or_default(), undo))
                },
            ),
            RuntimeRequest::CollabSwitch {
                actor,
                idempotency_key,
                branch,
                create,
                message,
            } => self.collab(
                &actor,
                &idempotency_key,
                &format!("switch:{branch}:{create}"),
                message,
                |directory, message| {
                    let switched = gauge_collab::git::switch(directory, &branch, create, message)
                        .map_err(collab_error)?;
                    let undo = switched.previous.clone().map(Undo::Switch);
                    Ok((serde_json::to_value(switched).unwrap_or_default(), undo))
                },
            ),
            RuntimeRequest::AcceptProposal {
                proposal_id,
                actor,
                idempotency_key,
                base_revision,
                by_session,
            } => Ok(RuntimeResponse::State(self.accept_proposal_by(
                &proposal_id,
                &actor,
                &idempotency_key,
                base_revision,
                by_session.as_deref(),
            )?)),
            RuntimeRequest::RejectProposal {
                proposal_id,
                actor,
                idempotency_key,
                base_revision,
                by_session,
            } => match (actor, idempotency_key, base_revision) {
                (None, None, None) if by_session.is_none() => {
                    Ok(RuntimeResponse::State(self.reject_proposal(&proposal_id)?))
                }
                (Some(actor), Some(idempotency_key), Some(base_revision)) => {
                    Ok(RuntimeResponse::State(self.reject_proposal_request_by(
                        &proposal_id,
                        &actor,
                        &idempotency_key,
                        base_revision,
                        by_session.as_deref(),
                    )?))
                }
                _ => Err(RuntimeError::new(
                    ErrorCode::InvalidRequest,
                    "proposal rejection requires actor, idempotencyKey, and baseRevision together",
                )),
            },
            // The actor answers a wait itself (`runtime_actor`), and never waits.
            RuntimeRequest::WaitChange { .. } => Err(RuntimeError::new(
                ErrorCode::InvalidRequest,
                "a wait for a change is answered outside the runtime",
            )),
        }
    }

    fn check_revision(&self, expected: Option<u64>) -> Result<(), RuntimeError> {
        if let Some(value) = expected
            && value != self.state.revision
        {
            return Err(RuntimeError::conflict(value, self.state.revision));
        }
        Ok(())
    }

    fn document(&self, annotated: bool) -> String {
        let catalog = self.catalog();
        if annotated {
            kernel::print_annotated(&self.state.project, &catalog)
        } else {
            kernel::print(&self.state.project, &catalog)
        }
    }
}

/// The digest a journaled change records of the project it produced.
/// Every blob of the content store `state` names: what its history puts back and what its
/// proposals write.
fn held_blobs(state: &DurableState) -> std::collections::BTreeSet<String> {
    let history = state.past.iter().chain(&state.future);
    let proposed = state
        .proposals
        .iter()
        .filter_map(|record| record.meta.as_ref())
        .flat_map(|meta| &meta.versions);
    cas::names(
        history
            .flat_map(|entry| &entry.files)
            .chain(proposed.flat_map(|version| &version.files)),
    )
}

fn digest(project: &Project, catalog: &Catalog) -> String {
    sha256_hex(kernel::print(project, catalog).as_bytes())
}

fn validate_request_identity(actor: &str, key: &str) -> Result<(), RuntimeError> {
    validate_actor(actor)?;
    if key.trim().is_empty() {
        return Err(RuntimeError::new(
            ErrorCode::InvalidRequest,
            "idempotencyKey is required",
        ));
    }
    Ok(())
}

fn bound_history(entries: &mut Vec<HistoryEntry>) {
    if entries.len() > MAX_HISTORY_ENTRIES {
        let excess = entries.len() - MAX_HISTORY_ENTRIES;
        entries.drain(..excess);
    }
}

/// Drop the receipts that left the oldest revisions, never `preserve`,
/// until at most `MAX_RECEIPTS` remain.
fn bound_receipts<T>(
    receipts: &mut HashMap<String, T>,
    preserve: Option<&str>,
    revision: impl Fn(&T) -> u64,
) {
    while receipts.len() > MAX_RECEIPTS {
        let Some(key) = receipts
            .iter()
            .filter(|(key, _)| preserve != Some(key.as_str()))
            .min_by_key(|(_, receipt)| revision(receipt))
            .map(|(key, _)| key.clone())
        else {
            break;
        };
        receipts.remove(&key);
    }
}

#[cfg(test)]
mod edit_render_tests;
#[cfg(test)]
mod forward_tests;
#[cfg(test)]
mod proposal_tests;
#[cfg(test)]
mod tests;
