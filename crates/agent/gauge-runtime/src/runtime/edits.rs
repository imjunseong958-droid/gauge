//! Requests that change the project and its history: edit scripts and
//! typed operations, undo and redo, and importing or replacing media.

use super::{bound_history, digest, validate_request_identity, JournalEvent, Runtime};
use crate::author::timestamp;
use crate::kernel::{self, Edit};
use crate::store::{
    Change, HistoryEntry, ImportRecord, JournalAction, JournalImport, ProposalReceipt,
    ProposalRecord,
};
use crate::{cas, EditOp, ErrorCode, FileChange, RuntimeError, StateSnapshot};
use gauge_model::Project;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

impl Runtime {
    pub fn apply_script_request(
        &mut self,
        actor: &str,
        key: &str,
        script: &str,
        base_revision: u64,
    ) -> Result<StateSnapshot, RuntimeError> {
        validate_request_identity(actor, key)?;
        self.apply_edit_request(
            actor,
            key,
            Edit::Script {
                script: script.to_owned(),
            },
            base_revision,
            self.state.proposals.clone(),
            None,
            Vec::new(),
            None,
        )
    }

    pub fn apply_ops_request(
        &mut self,
        actor: &str,
        key: &str,
        ops: Vec<EditOp>,
        base_revision: u64,
    ) -> Result<StateSnapshot, RuntimeError> {
        validate_request_identity(actor, key)?;
        self.apply_edit_request(
            actor,
            key,
            Edit::Ops { ops },
            base_revision,
            self.state.proposals.clone(),
            None,
            Vec::new(),
            None,
        )
    }

    /// Apply `edit`, which writes `files` besides the document, leaving `proposals`.
    /// `accepted` is the index of the proposal the edit accepts, whose receipt keeps the
    /// state it leaves; `by`, the session of the agent whose step it is in the history.
    #[expect(clippy::too_many_arguments, reason = "the fields of one edit request")]
    pub(super) fn apply_edit_request(
        &mut self,
        actor: &str,
        key: &str,
        edit: Edit,
        base_revision: u64,
        proposals: Vec<ProposalRecord>,
        accepted: Option<usize>,
        files: Vec<FileChange>,
        by: Option<&str>,
    ) -> Result<StateSnapshot, RuntimeError> {
        let operation = format!("{actor}:{key}");
        let fingerprint = format!("{actor}:{base_revision}:{}", edit.fingerprint());
        if let Some(replayed) = self.replayed(&operation, &fingerprint) {
            return replayed;
        }
        self.check_revision(Some(base_revision))?;
        cas::check_changes(self.directory(), &files)?;
        cas::check_not_media(self.directory(), &self.state.project, &files)?;
        let catalog = self.catalog();
        let edited = edit.run(&self.state.project, &catalog, &self.facts())?;
        let files_before = cas::snapshot(
            self.directory(),
            files.iter().map(|change| change.path.as_str()),
        )?;
        // What each file held as it was kept is what it held when the proposal was staged, or
        // the edit would write over what someone wrote since.
        for (change, was) in files.iter().zip(&files_before) {
            if let Some(before) = &change.before
                && before.sha256 != was.sha256
            {
                return Err(RuntimeError::new(
                    ErrorCode::ProposalStale,
                    format!(
                        "`{}` has changed since the proposal was staged, and accepting it would \
                         write over that; revise the proposal",
                        change.path
                    ),
                ));
            }
        }
        let (mut candidate, change) =
            self.edit_candidate(edited, files, files_before, by.map(str::to_owned));
        candidate.proposals = proposals;
        candidate.revision_time = Some(timestamp());
        if let Some(index) = accepted {
            let snapshot = Arc::new(self.snapshot_of(&candidate));
            if let Some(proposal) = candidate.proposals.get_mut(index) {
                proposal.receipt = Some(ProposalReceipt {
                    actor: actor.to_owned(),
                    key: key.to_owned(),
                    base_revision,
                    snapshot,
                });
            }
        }
        let operation = candidate.record_operation(operation, fingerprint);
        let proposals = candidate.proposals.clone();
        self.commit_candidate(
            candidate,
            JournalEvent::Mutation {
                action: JournalAction::Apply,
                change: Some(change),
                operation: Some(operation),
                import: None,
                proposals,
            },
        )
    }

    #[cfg(test)]
    pub fn undo_request(
        &mut self,
        actor: &str,
        key: &str,
        base_revision: u64,
    ) -> Result<StateSnapshot, RuntimeError> {
        self.undo_request_by(actor, key, base_revision, None)
    }

    #[cfg(test)]
    pub fn redo_request(
        &mut self,
        actor: &str,
        key: &str,
        base_revision: u64,
    ) -> Result<StateSnapshot, RuntimeError> {
        self.redo_request_by(actor, key, base_revision, None)
    }

    /// Undo, as the agent of the session `by` where one asks: only the step that session
    /// took last.
    pub fn undo_request_by(
        &mut self,
        actor: &str,
        key: &str,
        base_revision: u64,
        by: Option<&str>,
    ) -> Result<StateSnapshot, RuntimeError> {
        validate_request_identity(actor, key)?;
        self.history_request(Direction::Undo, actor, key, base_revision, by)
    }

    /// Redo, as the agent of the session `by` where one asks: only the step that session
    /// took back last.
    pub fn redo_request_by(
        &mut self,
        actor: &str,
        key: &str,
        base_revision: u64,
        by: Option<&str>,
    ) -> Result<StateSnapshot, RuntimeError> {
        validate_request_identity(actor, key)?;
        self.history_request(Direction::Redo, actor, key, base_revision, by)
    }

    fn history_request(
        &mut self,
        direction: Direction,
        actor: &str,
        key: &str,
        base_revision: u64,
        by: Option<&str>,
    ) -> Result<StateSnapshot, RuntimeError> {
        let operation = format!("{actor}:{key}");
        let fingerprint = format!("{actor}:{base_revision}:{}", direction.name());
        if let Some(replayed) = self.replayed(&operation, &fingerprint) {
            return replayed;
        }
        self.check_revision(Some(base_revision))?;
        if let Some(session) = by {
            let whose = self
                .history(direction)
                .last()
                .map(|entry| entry.by.as_deref());
            if whose != Some(Some(session)) {
                return Err(RuntimeError::new(
                    ErrorCode::HistoryNotYours,
                    format!(
                        "the step to {} is not this agent's own: the history is the person's to step",
                        direction.name()
                    ),
                ));
            }
        }
        self.history_step(direction, operation, fingerprint, by)
    }

    /// Restore the newest snapshot in the direction's stack. With nothing to
    /// restore, the request still records a no-op receipt.
    fn history_step(
        &mut self,
        direction: Direction,
        operation: String,
        fingerprint: String,
        by: Option<&str>,
    ) -> Result<StateSnapshot, RuntimeError> {
        let (mut candidate, action, change) = if self.history(direction).is_empty() {
            (self.state.clone(), JournalAction::Noop, None)
        } else {
            let (project, past, future, change) =
                self.stepped(direction, Stepped::Now(by.map(str::to_owned)))?;
            let candidate = self.candidate_state(project, self.state.revision + 1, past, future);
            (candidate, direction.action(), Some(change))
        };
        let operation = candidate.record_operation(operation, fingerprint);
        let proposals = candidate.proposals.clone();
        self.commit_candidate(
            candidate,
            JournalEvent::Mutation {
                action,
                change,
                operation: Some(operation),
                import: None,
                proposals,
            },
        )
    }

    /// The history an undo or redo takes its entry from.
    pub(super) fn history(&self, direction: Direction) -> &[HistoryEntry] {
        match direction {
            Direction::Undo => &self.state.past,
            Direction::Redo => &self.state.future,
        }
    }

    /// The project, past, and future after one undo or redo, and how to journal it. Now, an
    /// agent's step is refused where a file it puts back holds other than the step left there
    /// (the person's goes through), and the files are read as they are, to be put back in
    /// turn; the cast file has the lines the step added taken out of it as it is, or added to
    /// it again. Replayed, the journal's change says what each was and is. The caller has
    /// checked that the stack to take from is not empty.
    pub(super) fn stepped(
        &self,
        direction: Direction,
        how: Stepped<'_>,
    ) -> Result<(Project, Vec<HistoryEntry>, Vec<HistoryEntry>, Change), RuntimeError> {
        let (mut from, mut to) = match direction {
            Direction::Undo => (self.state.past.clone(), self.state.future.clone()),
            Direction::Redo => (self.state.future.clone(), self.state.past.clone()),
        };
        let entry = from
            .pop()
            .expect("history_step and replay check that the stack is not empty");
        let project = kernel::restore(&entry.project, &self.state.project);
        let (written, left, by) = match how {
            Stepped::Replayed(change) => (
                change.files.clone(),
                change.files_before.clone(),
                change.by.clone(),
            ),
            Stepped::Now(by) => {
                // An agent never writes over what someone did since. The person's own step
                // goes through, as it did before steps kept what they left: what a file holds
                // now is read below and kept, so their redo puts it back.
                if by.is_some() {
                    self.check_not_stale(&entry, direction)?;
                }
                let written = self.step_files(&entry.files, direction)?;
                let left = cas::snapshot(
                    self.directory(),
                    written.iter().map(|change| change.path.as_str()),
                )?;
                (written, left, by)
            }
        };
        to.push(HistoryEntry {
            script: entry.script,
            project: Arc::new(self.state.project.clone()),
            files: with_lines_of(&entry.files, left.clone()),
            after: settled(&written, &entry.files),
            by: by.clone(),
        });
        bound_history(&mut to);
        let catalog = self.catalog();
        let change = Change {
            script: None,
            document: None,
            digest: digest(&project, &catalog),
            files: written,
            files_before: left,
            by,
        };
        Ok(match direction {
            Direction::Undo => (project, from, to, change),
            Direction::Redo => (project, to, from, change),
        })
    }

    /// Refuse an agent's step of `entry` where a file it puts back holds other than the step
    /// left there: someone changed it since, and stepping would write over that.
    fn check_not_stale(
        &self,
        entry: &HistoryEntry,
        direction: Direction,
    ) -> Result<(), RuntimeError> {
        for after in &entry.after {
            if cas::preimage(self.directory(), &after.path)?.sha256 != after.sha256 {
                return Err(RuntimeError::new(
                    ErrorCode::HistoryStale,
                    format!(
                        "`{}` has changed since the step to {} was taken, and stepping it would \
                         write over that",
                        after.path,
                        direction.name()
                    ),
                ));
            }
        }
        Ok(())
    }

    /// What stepping writes of `files`, an entry's: each as it says, but the cast file, whose
    /// lines the step added are taken out of it as it is now (undo) or added to it (redo).
    fn step_files(
        &self,
        files: &[FileChange],
        direction: Direction,
    ) -> Result<Vec<FileChange>, RuntimeError> {
        use gauge_engine::recipe::cast::Cast;
        files
            .iter()
            .map(|change| {
                if change.lines.is_empty() {
                    return Ok(change.clone());
                }
                let text = match direction {
                    Direction::Undo => Cast::without(self.directory(), &change.lines),
                    Direction::Redo => {
                        Cast::with_added(self.directory(), &change.lines).map(|(text, _)| text)
                    }
                }
                .map_err(|error| {
                    RuntimeError::new(
                        ErrorCode::HistoryStale,
                        format!(
                            "`{}` cannot take the step to {} as it is now: {error}",
                            change.path,
                            direction.name()
                        ),
                    )
                })?;
                // A file the step made, holding nothing else now, goes with it.
                let made = change
                    .before
                    .as_ref()
                    .is_some_and(|before| before.sha256.is_none());
                if direction == Direction::Undo
                    && made
                    && (text.is_empty() || text.trim() == gauge_engine::recipe::cast::HEADER)
                {
                    return Ok(FileChange {
                        path: change.path.clone(),
                        ..FileChange::default()
                    });
                }
                Ok(FileChange {
                    path: change.path.clone(),
                    sha256: Some(cas::put(self.directory(), text.as_bytes())?),
                    ..FileChange::default()
                })
            })
            .collect()
    }

    #[cfg(test)]
    pub(super) fn import_media_request(
        &mut self,
        actor: &str,
        key: &str,
        path: &str,
        base_revision: u64,
    ) -> Result<(StateSnapshot, String, String), RuntimeError> {
        self.import_request(actor, key, path, base_revision, false)
    }

    pub(super) fn import_request(
        &mut self,
        actor: &str,
        key: &str,
        path: &str,
        base_revision: u64,
        media_only: bool,
    ) -> Result<(StateSnapshot, String, String), RuntimeError> {
        validate_request_identity(actor, key)?;
        let operation = format!("{actor}:{key}");
        let fingerprint = format!("{actor}:{base_revision}:{path}:{media_only}");
        if let Some(record) = self.state.imports.get(&operation) {
            if record.fingerprint != fingerprint {
                return Err(RuntimeError::new(
                    ErrorCode::IdempotencyConflict,
                    "idempotency key was already used for a different import",
                ));
            }
            return Ok((
                self.snapshot(),
                record.media_id.clone(),
                record.clip_id.clone(),
            ));
        }
        self.check_revision(Some(base_revision))?;
        // Build the import candidate without mutating the actor, so a failed
        // probe or edit leaves every in-memory field untouched.
        let MediaFile { file, stored } = media_file(self.directory(), path)?;
        let file = file.to_string_lossy().into_owned();
        let probe = gauge_engine::media::probe::info(&file).ok();
        let (ops, media_id, clip_id) = if media_only {
            let (ops, media_id) = kernel::add_media(&self.state.project, &stored, probe.as_ref())?;
            (ops, media_id, None)
        } else {
            let (ops, media_id, clip_id) =
                kernel::import_media(&self.state.project, &stored, probe.as_ref())?;
            (ops, media_id, Some(clip_id))
        };
        let catalog = self.catalog();
        let (mut candidate, change) = self.edit_candidate(
            kernel::apply_ops(&self.state.project, &catalog, &ops)?,
            Vec::new(),
            Vec::new(),
            None,
        );
        let media_id = media_id.to_string();
        let clip_id = clip_id.map(|clip| clip.to_string()).unwrap_or_default();
        let record = ImportRecord::new(
            fingerprint,
            candidate.revision,
            media_id.clone(),
            clip_id.clone(),
        );
        candidate.imports.insert(operation.clone(), record.clone());
        let proposals = candidate.proposals.clone();
        let snapshot = self.commit_candidate(
            candidate,
            JournalEvent::Mutation {
                action: JournalAction::Apply,
                change: Some(change),
                operation: None,
                import: Some(JournalImport {
                    key: operation,
                    record,
                }),
                proposals,
            },
        )?;
        kernel::prepare_media(file, self.directory().to_path_buf());
        Ok((snapshot, media_id, clip_id))
    }

    /// Swap the file behind `media` for the one at `path`, as an ordinary
    /// undoable edit. The file must be downloaded and readable as media
    /// (its length and streams are probed, never guessed); clips that would
    /// no longer fit it are named and nothing changes.
    pub fn replace_media_request(
        &mut self,
        actor: &str,
        key: &str,
        media: &str,
        path: &str,
        base_revision: u64,
    ) -> Result<StateSnapshot, RuntimeError> {
        validate_request_identity(actor, key)?;
        let operation = format!("{actor}:{key}");
        let fingerprint = format!("{actor}:{base_revision}:replace_media:{media}:{path}");
        if let Some(replayed) = self.replayed(&operation, &fingerprint) {
            return replayed;
        }
        self.check_revision(Some(base_revision))?;
        let existing = self.state.project.media(media).ok_or_else(|| {
            RuntimeError::new(ErrorCode::UnknownMedia, format!("no media `{media}`"))
        })?;
        let MediaFile { file, stored } = media_file(self.directory(), path)?;
        let packets = gauge_model::making::names_packets(&stored);
        let mesh = is_mesh_file(&file);
        let file = file.to_string_lossy().into_owned();
        // Posterior v2 packets (`.gpb2`) a render model answered are footage, which their
        // own manifest says the frames, size and rate of. Those a model is still to read
        // hold no picture, and are not probed.
        let answered = if packets {
            gauge_engine::media::probe::info(&file).ok()
        } else {
            None
        };
        let unprobed = mesh || (packets && answered.is_none());
        let mut replacement = if unprobed {
            // A mesh, a set a model made, is no picture to probe: a gen=mesh clip
            // draws it. Nor are packets a render model reads. The media keeps what its
            // line says and takes the new file.
            let mut same = existing.clone();
            same.path.clone_from(&stored);
            same
        } else {
            let probe = match answered {
                Some(probe) => probe,
                None => gauge_engine::media::probe::info(&file).map_err(|error| {
                    RuntimeError::new(
                        ErrorCode::MediaUnreadable,
                        format!("{path} cannot be read as media: {error}"),
                    )
                })?,
            };
            // A file without picture keeps the timecode rate the media had.
            kernel::media_from_probe(existing.id.clone(), &stored, &probe, existing.rate)?
        };
        // No probe reads a reel or a recipe, so those the media was given stay.
        replacement.reel.clone_from(&existing.reel);
        replacement.recipe.clone_from(&existing.recipe);
        let catalog = self.catalog();
        let (mut candidate, change) = self.edit_candidate(
            kernel::replace_media(&self.state.project, &catalog, replacement)?,
            Vec::new(),
            Vec::new(),
            None,
        );
        let operation = candidate.record_operation(operation, fingerprint);
        let proposals = candidate.proposals.clone();
        let snapshot = self.commit_candidate(
            candidate,
            JournalEvent::Mutation {
                action: JournalAction::Apply,
                change: Some(change),
                operation: Some(operation),
                import: None,
                proposals,
            },
        )?;
        if !unprobed {
            kernel::prepare_media(file, self.directory().to_path_buf());
        }
        Ok(snapshot)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Direction {
    Undo,
    Redo,
}

impl Direction {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Undo => "undo",
            Self::Redo => "redo",
        }
    }

    fn action(self) -> JournalAction {
        match self {
            Self::Undo => JournalAction::Undo,
            Self::Redo => JournalAction::Redo,
        }
    }
}

/// How a step of the history is taken: now, by the agent of a session or the person (none);
/// or replayed from the journal's change, which says what it wrote.
pub(super) enum Stepped<'a> {
    Now(Option<String>),
    Replayed(&'a Change),
}

/// What an edit that wrote `files`, which held `before`, puts back when it is stepped back:
/// `before`, but for each file it added lines to (the cast file), those lines, which it takes
/// out of the file as it is then.
pub(super) fn with_lines_of(files: &[FileChange], before: Vec<FileChange>) -> Vec<FileChange> {
    before
        .into_iter()
        .map(|was| {
            match files
                .iter()
                .find(|change| change.path == was.path && !change.lines.is_empty())
            {
                // What the file held before the step that first added the lines, which a step
                // back and forth keeps: an undo of a step that made the file takes it away.
                Some(added) => FileChange {
                    path: was.path,
                    lines: added.lines.clone(),
                    before: added
                        .before
                        .clone()
                        .or(Some(crate::Preimage { sha256: was.sha256 })),
                    ..FileChange::default()
                },
                None => was,
            }
        })
        .collect()
}

/// What each of `written` must still hold for its step to be taken back: each as written, but
/// a file `merged` says lines of (the cast file), which is stepped by its lines and may hold
/// more.
pub(super) fn settled(written: &[FileChange], merged: &[FileChange]) -> Vec<FileChange> {
    written
        .iter()
        .filter(|change| {
            change.lines.is_empty()
                && !merged
                    .iter()
                    .any(|by_lines| by_lines.path == change.path && !by_lines.lines.is_empty())
        })
        .map(|change| FileChange {
            path: change.path.clone(),
            sha256: change.sha256.clone(),
            ..FileChange::default()
        })
        .collect()
}

/// A media file a request names: where it is, and the path the document
/// keeps for it.
struct MediaFile {
    /// The file itself; a relative request path is read against the
    /// project folder.
    file: PathBuf,
    /// Relative to the project folder with `/` separators when the file is
    /// inside it, so the project reads the same on every collaborator's
    /// machine; otherwise where it is.
    stored: String,
}

/// A glTF scene (`.glb`, `.gltf`), as `gen=mesh@1` reads one.
fn is_mesh_file(file: &Path) -> bool {
    file.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("glb") || extension.eq_ignore_ascii_case("gltf")
        })
}

/// Find the media file `path` names for the project in `directory`: it
/// must be a file and not a Git LFS pointer, which stands for media that
/// was not downloaded.
fn media_file(directory: &Path, path: &str) -> Result<MediaFile, RuntimeError> {
    if path.trim().is_empty() {
        return Err(RuntimeError::new(
            ErrorCode::InvalidImport,
            "media path is required",
        ));
    }
    let given = Path::new(path);
    let file = if given.is_absolute() {
        given.to_path_buf()
    } else {
        directory.join(given)
    };
    let metadata = fs::metadata(&file).map_err(|error| {
        RuntimeError::new(
            ErrorCode::InvalidImport,
            format!(
                "media path is not a readable file: {} ({error})",
                file.display()
            ),
        )
    })?;
    if !metadata.is_file() {
        return Err(RuntimeError::new(
            ErrorCode::InvalidImport,
            format!("media path is not a file: {}", file.display()),
        ));
    }
    if gauge_collab::git::is_lfs_pointer(&file) {
        return Err(RuntimeError::new(
            ErrorCode::MediaNotDownloaded,
            format!(
                "{path} is a Git LFS pointer, not the media itself; download it (git lfs pull) first"
            ),
        ));
    }
    let stored = match project_relative(directory, &file) {
        Some(relative) => relative,
        None if given.is_absolute() => path.to_owned(),
        None => file
            .parent()
            .and_then(|parent| gauge_paths::canonicalize(parent).ok())
            .zip(file.file_name())
            .map_or_else(|| file.clone(), |(parent, name)| parent.join(name))
            .to_string_lossy()
            .into_owned(),
    };
    Ok(MediaFile { file, stored })
}

/// `file` relative to `directory` with `/` separators, when it is inside
/// it. Folders are compared as they resolve, so a project reached through
/// a symbolic link (macOS's `/var` and `/private/var`) still holds its
/// files; the file's own name is kept even when it is a link.
fn project_relative(directory: &Path, file: &Path) -> Option<String> {
    let plain = |path: &Path| path.components().all(|c| matches!(c, Component::Normal(_)));
    let relative = file
        .strip_prefix(directory)
        .ok()
        .filter(|relative| plain(relative))
        .map(Path::to_path_buf)
        .or_else(|| {
            let directory = gauge_paths::canonicalize(directory).ok()?;
            let parent = gauge_paths::canonicalize(file.parent()?).ok()?;
            Some(parent.strip_prefix(directory).ok()?.join(file.file_name()?))
        })
        .filter(|relative| plain(relative))?;
    let parts = relative
        .components()
        .map(|component| component.as_os_str().to_str())
        .collect::<Option<Vec<_>>>()?;
    (!parts.is_empty()).then(|| parts.join("/"))
}
