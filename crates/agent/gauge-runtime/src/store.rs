//! Durable runtime state on disk: the directory lock, the checksummed
//! journal, checkpoints, and atomic file replacement.

use crate::kernel;
use crate::{
    io_error, Author, ErrorCode, FileChange, PendingProposal, ProjectionStatus, ProposalVersion,
    RenderJob, RuntimeError, StateSnapshot,
};
use fs2::FileExt;
use gauge_model::{Catalog, Project};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(crate) const PROJECT_FILE: &str = "project.gauge";
pub(crate) const JOURNAL_FILE: &str = ".gauge-runtime.journal";
pub(crate) const LOCK_FILE: &str = ".gauge-runtime.lock";
pub(crate) const CHECKPOINT_FILE: &str = ".gauge-runtime.checkpoint.json";
pub(crate) const CHECKPOINT_TEMP_FILE: &str = ".gauge-runtime.checkpoint.json.tmp";

/// Where state written by an older gauged is moved, untouched, on first open.
pub(crate) const PREVIOUS_STATE_PREFIX: &str = ".gauge-runtime.previous";
/// Format 5 keeps receipts without the state they left. Format 4, which
/// kept it, still reads.
pub(crate) const CHECKPOINT_VERSION: u64 = 5;
const OLDEST_CHECKPOINT_VERSION: u64 = 4;
/// Likewise, journal records of format 3 still read.
pub(crate) const JOURNAL_VERSION: u64 = 4;
const OLDEST_JOURNAL_VERSION: u64 = 3;

/// A project directory has exactly one canonical runtime owner.  Keeping the
/// lock open for the lifetime of the runtime prevents two desktop windows (or
/// two daemons) from concurrently advancing and overwriting the same history.
#[derive(Debug)]
pub(crate) struct RuntimeLock {
    pub(crate) _file: File,
}

impl RuntimeLock {
    pub(crate) fn acquire(directory: &Path) -> Result<Self, RuntimeError> {
        let path = directory.join(LOCK_FILE);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(io_error)?;
        file.try_lock_exclusive().map_err(|error| {
            // fs2 reports lock contention with a platform-specific OS error;
            // Windows uses ERROR_LOCK_VIOLATION rather than WouldBlock.
            let is_contention = matches!(
                error.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::AlreadyExists
            ) || error.raw_os_error()
                == fs2::lock_contended_error().raw_os_error();
            if is_contention {
                RuntimeError::new(
                    ErrorCode::RuntimeAlreadyRunning,
                    format!("another gauge runtime already owns {}", directory.display()),
                )
            } else {
                io_error(error)
            }
        })?;
        Ok(Self { _file: file })
    }
}

impl Drop for RuntimeLock {
    fn drop(&mut self) {
        // Closing the file, just after, lets go of the lock as well.
        let _ = self._file.unlock();
    }
}

/// Whether a runtime owns `directory` now: its lock there is held. A
/// directory no runtime has run in, or one that is gone, is owned by none.
/// For a host that moves a project's folder, which waits for its gauged to
/// have left first.
pub fn directory_owned(directory: &Path) -> bool {
    let Ok(file) = OpenOptions::new()
        .read(true)
        .write(true)
        .open(directory.join(LOCK_FILE))
    else {
        return false;
    };
    match file.try_lock_exclusive() {
        Ok(()) => {
            let _ = file.unlock();
            false
        }
        Err(_) => true,
    }
}

/// One undoable edit: how it reads, and the project on the other side of
/// it (before the edit in `past`, after it in `future`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct HistoryEntry<P = Arc<Project>> {
    pub(crate) script: String,
    pub(crate) project: P,
    /// The project files besides the document the edit wrote, as they are on the same side
    /// as `project`. The cast file's is the lines the edit added to it, which an undo takes
    /// out of it, and a redo adds, as it is then.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) files: Vec<FileChange>,
    /// Those files as the step left them on the other side, the project's now: what each must
    /// still hold for the step to be taken back, so that it writes over no one's since.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) after: Vec<FileChange>,
    /// The session of the agent whose step it is, the last to take it: only it may step it
    /// back as an agent. None for the person's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) by: Option<String>,
}

/// The project as it was at `revision`, kept from when the project moved on
/// while a proposal made on it was still open: what that proposal is
/// brought forward from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ProposalBase<P = Arc<Project>> {
    pub(crate) revision: u64,
    pub(crate) project: P,
}

/// How a journaled mutation changed the project. Edits replay from their
/// script; projection imports carry the imported document. The digest of
/// the resulting document guards every replay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Change {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) script: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) document: Option<String>,
    pub(crate) digest: String,
    /// The project files besides the document as the change leaves them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) files: Vec<FileChange>,
    /// Those files as they were before it: what undo, or redo after an undo, puts back.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) files_before: Vec<FileChange>,
    /// The session of the agent that made it, where one did: whose step it is in the history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) by: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum JournalAction {
    Apply,
    Undo,
    Redo,
    Noop,
    StageProposal,
    RejectProposal,
    Job,
    ProjectionImport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct JournalOperation {
    pub(crate) key: String,
    pub(crate) record: OperationRecord,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct JournalImport {
    pub(crate) key: String,
    pub(crate) record: ImportRecord,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct JournalRecord {
    pub(crate) format_version: u64,
    pub(crate) sequence: u64,
    pub(crate) revision: u64,
    pub(crate) action: JournalAction,
    #[serde(default)]
    pub(crate) change: Option<Change>,
    #[serde(default)]
    pub(crate) operation: Option<JournalOperation>,
    #[serde(default)]
    pub(crate) import: Option<JournalImport>,
    /// The one proposal slot records before several proposals were kept.
    #[serde(default)]
    pub(crate) proposal: Option<ProposalRecord>,
    #[serde(default)]
    pub(crate) job: Option<RenderJob>,
    /// Every proposal kept after this record; absent in older records,
    /// which carry `proposal` instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) proposals: Option<Vec<ProposalRecord>>,
    /// When a record that made a new revision made it, RFC 3339.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) time: Option<String>,
    pub(crate) checksum: String,
}

impl JournalRecord {
    /// The proposals this record leaves, from either format.
    pub(crate) fn take_proposals(&mut self) -> Vec<ProposalRecord> {
        match self.proposals.take() {
            Some(proposals) => proposals,
            None => self.proposal.take().into_iter().collect(),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct PersistedCheckpoint<P = Arc<Project>> {
    pub(crate) format_version: u64,
    pub(crate) project: P,
    pub(crate) revision: u64,
    #[serde(default)]
    pub(crate) past: Vec<HistoryEntry<P>>,
    #[serde(default)]
    pub(crate) future: Vec<HistoryEntry<P>>,
    #[serde(default)]
    pub(crate) journal_sequence: u64,
    pub(crate) operations: HashMap<String, OperationRecord>,
    pub(crate) imports: HashMap<String, ImportRecord>,
    /// Checkpoints from before several proposals were kept hold one here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) proposal: Option<ProposalRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) proposals: Vec<ProposalRecord>,
    /// The projects stale open proposals were made on; absent in
    /// checkpoints from before they were kept, whose stale proposals are
    /// revised instead.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) bases: Vec<ProposalBase<P>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) revision_time: Option<String>,
    #[serde(default)]
    pub(crate) jobs: HashMap<String, RenderJob>,
    #[serde(default)]
    pub(crate) import_warnings: Vec<String>,
    #[serde(default)]
    pub(crate) projection_digest: Option<String>,
}

impl PersistedCheckpoint {
    /// Convert in-memory projects to `.gauge` document text for JSON persistence using `catalog`.
    pub(crate) fn to_wire(&self, catalog: &Catalog) -> PersistedCheckpoint<String> {
        PersistedCheckpoint {
            format_version: self.format_version,
            project: kernel::print(&self.project, catalog),
            revision: self.revision,
            past: self
                .past
                .iter()
                .map(|entry| HistoryEntry {
                    script: entry.script.clone(),
                    project: kernel::print(&entry.project, catalog),
                    files: entry.files.clone(),
                    after: entry.after.clone(),
                    by: entry.by.clone(),
                })
                .collect(),
            future: self
                .future
                .iter()
                .map(|entry| HistoryEntry {
                    script: entry.script.clone(),
                    project: kernel::print(&entry.project, catalog),
                    files: entry.files.clone(),
                    after: entry.after.clone(),
                    by: entry.by.clone(),
                })
                .collect(),
            journal_sequence: self.journal_sequence,
            operations: self.operations.clone(),
            imports: self.imports.clone(),
            proposal: self.proposal.clone(),
            proposals: self.proposals.clone(),
            bases: self
                .bases
                .iter()
                .map(|base| ProposalBase {
                    revision: base.revision,
                    project: kernel::print(&base.project, catalog),
                })
                .collect(),
            revision_time: self.revision_time.clone(),
            jobs: self.jobs.clone(),
            import_warnings: self.import_warnings.clone(),
            projection_digest: self.projection_digest.clone(),
        }
    }
}

impl PersistedCheckpoint<String> {
    /// Parse persisted `.gauge` document text back into in-memory projects using `catalog`.
    pub(crate) fn into_projects(
        self,
        catalog: &Catalog,
    ) -> Result<PersistedCheckpoint, RuntimeError> {
        let parse = |text: String| -> Result<Arc<Project>, RuntimeError> {
            kernel::parse(&text, catalog)
                .map(Arc::new)
                .map_err(|error| RuntimeError::new(ErrorCode::InvalidCheckpoint, error.message))
        };
        Ok(PersistedCheckpoint {
            format_version: self.format_version,
            project: parse(self.project)?,
            revision: self.revision,
            past: self
                .past
                .into_iter()
                .map(|entry| {
                    Ok(HistoryEntry {
                        script: entry.script,
                        project: parse(entry.project)?,
                        files: entry.files,
                        after: entry.after,
                        by: entry.by,
                    })
                })
                .collect::<Result<Vec<_>, RuntimeError>>()?,
            future: self
                .future
                .into_iter()
                .map(|entry| {
                    Ok(HistoryEntry {
                        script: entry.script,
                        project: parse(entry.project)?,
                        files: entry.files,
                        after: entry.after,
                        by: entry.by,
                    })
                })
                .collect::<Result<Vec<_>, RuntimeError>>()?,
            journal_sequence: self.journal_sequence,
            operations: self.operations,
            imports: self.imports,
            proposal: self.proposal,
            proposals: self.proposals,
            bases: self
                .bases
                .into_iter()
                .map(|base| {
                    Ok(ProposalBase {
                        revision: base.revision,
                        project: parse(base.project)?,
                    })
                })
                .collect::<Result<Vec<_>, RuntimeError>>()?,
            revision_time: self.revision_time,
            jobs: self.jobs,
            import_warnings: self.import_warnings,
            projection_digest: self.projection_digest,
        })
    }
}

/// The receipt of a keyed request: what it asked, and the revision it
/// left. A retry is answered with the state as it is now, so a receipt
/// stays small whatever the size of the project.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct OperationRecord {
    pub(crate) fingerprint: String,
    /// The whole state the request left, which receipts kept before format
    /// 5. It is read so their journal records still verify, then dropped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    snapshot: Option<Arc<StateSnapshot>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    revision: Option<u64>,
}

impl OperationRecord {
    pub(crate) fn new(fingerprint: String, revision: u64) -> Self {
        Self {
            fingerprint,
            snapshot: None,
            revision: Some(revision),
        }
    }

    /// The revision the request left.
    pub(crate) fn revision(&self) -> u64 {
        receipt_revision(self.revision, self.snapshot.as_deref())
    }

    /// The receipt without the snapshot an older format kept.
    pub(crate) fn settled(mut self) -> Self {
        self.revision = Some(self.revision());
        self.snapshot = None;
        self
    }
}

/// The receipt of a keyed import, with the media and clip it added.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ImportRecord {
    pub(crate) fingerprint: String,
    /// As in [`OperationRecord`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    snapshot: Option<Arc<StateSnapshot>>,
    pub(crate) media_id: String,
    pub(crate) clip_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    revision: Option<u64>,
}

impl ImportRecord {
    pub(crate) fn new(
        fingerprint: String,
        revision: u64,
        media_id: String,
        clip_id: String,
    ) -> Self {
        Self {
            fingerprint,
            snapshot: None,
            media_id,
            clip_id,
            revision: Some(revision),
        }
    }

    pub(crate) fn revision(&self) -> u64 {
        receipt_revision(self.revision, self.snapshot.as_deref())
    }

    pub(crate) fn settled(mut self) -> Self {
        self.revision = Some(self.revision());
        self.snapshot = None;
        self
    }
}

fn receipt_revision(revision: Option<u64>, snapshot: Option<&StateSnapshot>) -> u64 {
    revision
        .or_else(|| snapshot.map(|snapshot| snapshot.revision))
        .unwrap_or_default()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ProposalReceipt {
    pub(crate) actor: String,
    pub(crate) key: String,
    pub(crate) base_revision: u64,
    pub(crate) snapshot: Arc<StateSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ProposalRecord {
    pub(crate) lifecycle: PendingProposal,
    pub(crate) request_key: String,
    pub(crate) fingerprint: String,
    #[serde(default)]
    pub(crate) receipt: Option<ProposalReceipt>,
    /// Who made it and its versions; absent on proposals staged before
    /// they were kept, which read as Gauge's v1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) meta: Option<ProposalMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ProposalMeta {
    pub(crate) author: Author,
    pub(crate) version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) supersedes: Option<String>,
    /// Every version, oldest first, the current one included.
    #[serde(default)]
    pub(crate) versions: Vec<ProposalVersion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) staged: Option<String>,
}

/// Move an older gauged's checkpoint and journal aside, unchanged.
pub(crate) fn preserve_previous_state(directory: &Path) -> Result<(), RuntimeError> {
    for (from, suffix) in [
        (CHECKPOINT_FILE, "checkpoint.json"),
        (CHECKPOINT_TEMP_FILE, "checkpoint.json.tmp"),
        (JOURNAL_FILE, "journal"),
    ] {
        let from = directory.join(from);
        if from.exists() {
            let to = directory.join(format!("{PREVIOUS_STATE_PREFIX}.{suffix}"));
            fs::rename(&from, &to).map_err(io_error)?;
        }
    }
    sync_parent_dir(directory);
    Ok(())
}

fn canonicalize_snapshot(snapshot: &mut Option<Arc<StateSnapshot>>) {
    if let Some(arc) = snapshot {
        gauge_protocol::canonicalize_json(&mut Arc::make_mut(arc).timeline);
    }
}

fn canonicalize_proposal(proposal: &mut ProposalRecord) {
    if let Some(receipt) = &mut proposal.receipt {
        gauge_protocol::canonicalize_json(&mut Arc::make_mut(&mut receipt.snapshot).timeline);
    }
}

fn canonicalize_journal_record(record: &mut JournalRecord) {
    if let Some(op) = &mut record.operation {
        canonicalize_snapshot(&mut op.record.snapshot);
    }
    if let Some(import) = &mut record.import {
        canonicalize_snapshot(&mut import.record.snapshot);
    }
    if let Some(proposal) = &mut record.proposal {
        canonicalize_proposal(proposal);
    }
    if let Some(proposals) = &mut record.proposals {
        for proposal in proposals {
            canonicalize_proposal(proposal);
        }
    }
}

pub(crate) fn seal_journal_record(
    mut record: JournalRecord,
) -> Result<JournalRecord, RuntimeError> {
    canonicalize_journal_record(&mut record);
    record.checksum.clear();
    let bytes = serde_json::to_vec(&record)
        .map_err(|error| RuntimeError::new(ErrorCode::SerializeError, error.to_string()))?;
    record.checksum = sha256_hex(&bytes);
    Ok(record)
}

fn verify_journal_record(record: &JournalRecord) -> Result<(), RuntimeError> {
    if !(OLDEST_JOURNAL_VERSION..=JOURNAL_VERSION).contains(&record.format_version) {
        return Err(RuntimeError::new(
            ErrorCode::JournalVersionUnsupported,
            format!(
                "journal record format {} is not supported",
                record.format_version
            ),
        ));
    }
    let mut unsigned = record.clone();
    canonicalize_journal_record(&mut unsigned);
    let checksum = unsigned.checksum.clone();
    unsigned.checksum.clear();
    let bytes = serde_json::to_vec(&unsigned)
        .map_err(|error| RuntimeError::new(ErrorCode::InvalidJournal, error.to_string()))?;
    if checksum != sha256_hex(&bytes) {
        return Err(RuntimeError::new(
            ErrorCode::JournalChecksumMismatch,
            format!(
                "journal record {} failed checksum verification",
                record.sequence
            ),
        ));
    }
    Ok(())
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
thread_local! {
    static TEAR_NEXT_APPEND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Have the next journal append on this thread write half its record, then fail, and fail to
/// cut the journal back too: what a full disk or a pulled cable may leave.
#[cfg(test)]
pub(crate) fn tear_next_append() {
    TEAR_NEXT_APPEND.with(|tear| tear.set(true));
}

#[cfg(test)]
pub(crate) fn append_journal_record(
    path: &Path,
    record: &JournalRecord,
) -> Result<(), RuntimeError> {
    append_journal_record_or_cut(path, record).map_err(|(error, _)| error)
}

/// Append `record` to the journal at `path`, synced. Where that fails, the journal is cut
/// back to what it held before, so that the record is surely not in it; the error says too
/// whether it is surely not (`true`), or may be, where cutting it back failed as well: a write
/// can land and the sync after it fail, which leaves the record in the file.
pub(crate) fn append_journal_record_or_cut(
    path: &Path,
    record: &JournalRecord,
) -> Result<(), (RuntimeError, bool)> {
    let bytes = serde_json::to_vec(record).map_err(|error| {
        (
            RuntimeError::new(ErrorCode::SerializeError, error.to_string()),
            true,
        )
    })?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| (io_error(error), true))?;
    let held = file
        .metadata()
        .map_err(|error| (io_error(error), true))?
        .len();
    #[cfg(test)]
    if TEAR_NEXT_APPEND.with(|tear| tear.replace(false)) {
        let _ = file.write_all(&bytes[..bytes.len() / 2]);
        let _ = file.sync_all();
        return Err((
            io_error(std::io::Error::other("the record was torn by a test")),
            false,
        ));
    }
    let appended = (|| {
        file.write_all(&bytes)?;
        file.write_all(b"\n")?;
        file.sync_all()
    })();
    let Err(error) = appended else {
        return Ok(());
    };
    let cut = file.set_len(held).and_then(|()| file.sync_all());
    Err((io_error(error), cut.is_ok()))
}

pub(crate) fn load_journal(
    path: &Path,
    after_sequence: u64,
) -> Result<Vec<JournalRecord>, RuntimeError> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(io_error)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(io_error)?;
    let mut records = Vec::new();
    let mut offset = 0;
    while offset < bytes.len() {
        let start = offset;
        let newline = bytes[offset..].iter().position(|byte| *byte == b'\n');
        let (end, terminated) = match newline {
            Some(index) => (offset + index, true),
            None => (bytes.len(), false),
        };
        let line = &bytes[start..end];
        offset = if terminated { end + 1 } else { end };
        if line.iter().all(u8::is_ascii_whitespace) {
            if !terminated {
                file.set_len(start as u64).map_err(io_error)?;
                file.sync_all().map_err(io_error)?;
            }
            break;
        }
        let parsed = serde_json::from_slice::<JournalRecord>(line);
        let record = match parsed {
            Ok(record) => record,
            Err(error) if offset == bytes.len() && !terminated => {
                // A process can die after writing only part of the final JSON
                // line. The valid prefix remains authoritative; discard only
                // this torn tail and keep all earlier records.
                file.set_len(start as u64).map_err(io_error)?;
                file.sync_all().map_err(io_error)?;
                log::warn!(
                    "{}: a record cut short at byte {start} was dropped: {error}",
                    path.display()
                );
                break;
            }
            Err(error) => {
                return Err(RuntimeError::new(
                    ErrorCode::InvalidJournal,
                    format!("journal record at byte {start} is invalid: {error}"),
                ));
            }
        };
        if let Err(error) = verify_journal_record(&record) {
            if offset == bytes.len() && !terminated {
                file.set_len(start as u64).map_err(io_error)?;
                file.sync_all().map_err(io_error)?;
                break;
            }
            return Err(error);
        }
        if record.sequence <= after_sequence {
            continue;
        }
        records.push(record);
    }
    Ok(records)
}

pub(crate) fn truncate_journal(path: &Path) -> Result<(), RuntimeError> {
    if !path.exists() {
        return Ok(());
    }
    let file = OpenOptions::new()
        .write(true)
        .truncate(true)
        .open(path)
        .map_err(io_error)?;
    file.sync_all().map_err(io_error)
}

/// Whether `project.gauge` holds `expected`. Formatting and comments do not
/// matter; the parsed project does.
pub(crate) fn inspect_projection(
    path: &Path,
    expected: &Project,
    catalog: &Catalog,
) -> ProjectionStatus {
    if !path.is_file() {
        return ProjectionStatus::Missing;
    }
    let Ok(text) = fs::read_to_string(path) else {
        return ProjectionStatus::Diverged;
    };
    match kernel::parse(&text, catalog) {
        Ok(project) if project == *expected => ProjectionStatus::Current,
        _ => ProjectionStatus::Diverged,
    }
}

pub(crate) fn projection_matches(path: &Path, expected: &Project, catalog: &Catalog) -> bool {
    inspect_projection(path, expected, catalog) == ProjectionStatus::Current
}

pub(crate) fn projection_digest(path: &Path) -> Result<String, RuntimeError> {
    let bytes = fs::read(path).map_err(io_error)?;
    Ok(sha256_hex(&bytes))
}

/// What a directory's checkpoint holds.
pub(crate) enum Loaded {
    None,
    Current(Box<PersistedCheckpoint>),
    /// A checkpoint written by an older gauged.
    Previous,
}

pub(crate) fn load_checkpoint(directory: &Path, catalog: &Catalog) -> Result<Loaded, RuntimeError> {
    let checkpoint_path = directory.join(CHECKPOINT_FILE);
    let temporary_path = directory.join(CHECKPOINT_TEMP_FILE);
    for path in [&checkpoint_path, &temporary_path] {
        if path.is_file()
            && checkpoint_format(path).is_some_and(|format| format < OLDEST_CHECKPOINT_VERSION)
        {
            return Ok(Loaded::Previous);
        }
    }
    if !checkpoint_path.is_file() && temporary_path.is_file() {
        let value = read_checkpoint(&temporary_path, catalog)?;
        replace_file(&temporary_path, &checkpoint_path)?;
        sync_parent_dir(directory);
        return Ok(Loaded::Current(Box::new(value)));
    }
    if checkpoint_path.is_file() {
        match read_checkpoint(&checkpoint_path, catalog) {
            Ok(value) => {
                // A completed checkpoint supersedes an abandoned write left
                // by a crash.  The temp path is explicit and safe to remove,
                // and one that stays loses to the checkpoint again.
                if temporary_path.is_file() {
                    let _ = fs::remove_file(temporary_path);
                }
                return Ok(Loaded::Current(Box::new(value)));
            }
            Err(canonical_error) if temporary_path.is_file() => {
                // A manually interrupted/corrupted canonical file can still
                // be recovered from the last complete atomic temp write.
                let value =
                    read_checkpoint(&temporary_path, catalog).map_err(|temporary_error| {
                        RuntimeError::new(
                            ErrorCode::InvalidCheckpoint,
                            format!(
                                "canonical checkpoint failed: {}; temp checkpoint failed: {}",
                                canonical_error.message, temporary_error.message
                            ),
                        )
                    })?;
                replace_file(&temporary_path, &checkpoint_path)?;
                sync_parent_dir(directory);
                return Ok(Loaded::Current(Box::new(value)));
            }
            Err(error) => return Err(error),
        }
    }
    Ok(Loaded::None)
}

/// The format version a checkpoint file declares, if it is readable.
fn checkpoint_format(path: &Path) -> Option<u64> {
    let text = fs::read_to_string(path).ok()?;
    let value: Value = serde_json::from_str(&text).ok()?;
    value
        .get("format_version")
        .or_else(|| value.get("formatVersion"))
        .and_then(Value::as_u64)
}

fn read_checkpoint(path: &Path, catalog: &Catalog) -> Result<PersistedCheckpoint, RuntimeError> {
    let text = fs::read_to_string(path).map_err(io_error)?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|error| RuntimeError::new(ErrorCode::InvalidCheckpoint, error.to_string()))?;
    let format_version = value
        .get("format_version")
        .or_else(|| value.get("formatVersion"))
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            RuntimeError::new(
                ErrorCode::InvalidCheckpoint,
                "checkpoint format_version is required",
            )
        })?;
    if !(OLDEST_CHECKPOINT_VERSION..=CHECKPOINT_VERSION).contains(&format_version) {
        return Err(RuntimeError::new(
            ErrorCode::CheckpointVersionUnsupported,
            format!("checkpoint format {format_version} is not supported"),
        ));
    }
    let wire: PersistedCheckpoint<String> = serde_json::from_value(value)
        .map_err(|error| RuntimeError::new(ErrorCode::InvalidCheckpoint, error.to_string()))?;
    wire.into_projects(catalog)
}

pub(crate) fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), RuntimeError> {
    // Compact: a checkpoint is written on the actor's thread, and nobody
    // reads it by eye.
    let bytes = serde_json::to_vec(value)
        .map_err(|error| RuntimeError::new(ErrorCode::SerializeError, error.to_string()))?;
    write_bytes_atomic(path, &bytes)
}

/// Write through a synced temporary file and an atomic rename. The temporary file is new,
/// under a name no one could have put there before: never a file or a link a project brought
/// with it, which would have the bytes written wherever it points.
pub(crate) fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<(), RuntimeError> {
    let temporary_path = atomic_temp_path(path);
    let result = (|| {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary_path)
            .map_err(io_error)?;
        file.write_all(bytes).map_err(io_error)?;
        file.sync_all().map_err(io_error)?;
        replace_file(&temporary_path, path)?;
        if let Some(parent) = path.parent() {
            sync_parent_dir(parent);
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary_path);
    }
    result
}

/// The name a file is written under before it is moved to `path`, beside it. It is one of
/// gauged's own `.gauge-runtime.*` names, which a project keeps out of Git, and no longer than
/// the longest of them was: the name of the file with an id after it ran past what Windows
/// lets a path be, in a project folder deep enough, and gauged could not start there.
fn atomic_temp_path(path: &Path) -> PathBuf {
    let id = crate::author::random_id();
    path.with_file_name(format!(".gauge-runtime.tmp-{}", &id[..12]))
}

#[cfg(not(windows))]
pub(crate) fn replace_file(temporary_path: &Path, destination: &Path) -> Result<(), RuntimeError> {
    fs::rename(temporary_path, destination).map_err(io_error)
}

#[cfg(windows)]
pub(crate) fn replace_file(temporary_path: &Path, destination: &Path) -> Result<(), RuntimeError> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
    };

    let source: Vec<u16> = temporary_path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let target: Vec<u16> = destination
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // MoveFileExW with REPLACE_EXISTING and WRITE_THROUGH is the Windows
    // equivalent of the same-volume atomic replacement used by rename(2).
    #[expect(unsafe_code, reason = "std offers no write-through MoveFileExW")]
    // SAFETY: both paths are NUL-terminated, and the pointers remain valid for
    // the duration of the synchronous call.
    let replaced = unsafe {
        MoveFileExW(
            source.as_ptr(),
            target.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if replaced == 0 {
        return Err(io_error(std::io::Error::last_os_error()));
    }
    Ok(())
}

pub(crate) fn sync_parent_dir(directory: &Path) {
    // Directory fsync is available on Unix and harmlessly unsupported on a
    // few platforms.  The file itself is always synced before its rename.
    if let Ok(file) = File::open(directory) {
        let _ = file.sync_all();
    }
}

#[cfg(test)]
mod owned_tests {
    use super::{directory_owned, RuntimeLock};

    #[test]
    fn a_directory_is_owned_while_a_runtime_holds_its_lock() {
        let folder = tempfile::tempdir().unwrap();
        // No runtime has run here, and asking leaves nothing behind that one would trip on.
        assert!(!directory_owned(folder.path()));
        let lock = RuntimeLock::acquire(folder.path()).unwrap();
        assert!(directory_owned(folder.path()));
        drop(lock);
        assert!(!directory_owned(folder.path()));
        // Asking did not keep the lock: the next runtime takes it.
        let _lock = RuntimeLock::acquire(folder.path()).unwrap();
        assert!(!directory_owned(&folder.path().join("gone")));
    }
}
