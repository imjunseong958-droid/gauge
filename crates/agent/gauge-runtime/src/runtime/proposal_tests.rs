//! Several proposals at once, their versions and authors, and the formats
//! older gaugeds left on disk.

use super::*;
use crate::store::append_journal_record;
use serde_json::{json, Value};
use std::collections::BTreeMap;

struct Project(PathBuf);

impl Project {
    fn new(label: &str) -> Self {
        Self(std::env::temp_dir().join(format!("gauge-runtime-{label}-{}", unique_id())))
    }

    fn open(&self) -> Runtime {
        Runtime::open(&self.0).unwrap()
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cursor() -> Author {
    Author {
        role: Some("MCP".into()),
        ..Author::new(crate::AuthorKind::Mcp, "Cursor")
    }
}

fn entry<'a>(state: &'a StateSnapshot, id: &str) -> &'a ProposalEntry {
    state
        .proposals
        .iter()
        .find(|entry| entry.proposal_id == id || entry.versions.iter().any(|v| v.proposal_id == id))
        .unwrap_or_else(|| panic!("no proposal {id} in {:?}", state.proposals))
}

fn pending_id(state: &StateSnapshot) -> String {
    match state.pending_proposal.as_ref() {
        Some(PendingProposal::Pending { proposal_id, .. }) => proposal_id.clone(),
        other => panic!("expected a pending proposal, got {other:?}"),
    }
}

fn staged_id(state: &StateSnapshot) -> String {
    state.proposals[0].proposal_id.clone()
}

#[test]
fn two_proposals_wait_together_and_accepting_one_stales_the_other() {
    let project = Project::new("two-proposals");
    let mut runtime = project.open();
    let gauge = runtime
        .stage_script_proposal(
            "gauge-1",
            0,
            "output overlay gauge kind=title start=0 dur=705600000 text=\"gauge\"",
            None,
        )
        .unwrap();
    let gauge_id = staged_id(&gauge);
    let both = runtime
        .stage_script_proposal_by(
            "cursor-1",
            0,
            "output overlay cursor kind=title start=705600000 dur=705600000 text=\"cursor\"",
            None,
            &cursor(),
            None,
            &[],
            None,
        )
        .unwrap();
    let cursor_id = staged_id(&both);
    assert_ne!(gauge_id, cursor_id);
    assert_eq!(both.proposals.len(), 2);
    // Newest first; the first open one is the pending proposal of old.
    assert_eq!(both.proposals[0].proposal_id, cursor_id);
    assert_eq!(both.proposals[0].author, cursor());
    assert_eq!(both.proposals[1].author, Author::gauge());
    assert_eq!(pending_id(&both), cursor_id);
    for entry in &both.proposals {
        assert_eq!(entry.status.as_str(), "pending");
        assert_eq!(entry.freshness, ProposalFreshness::Current);
        assert_eq!(entry.version, 1);
        assert_eq!(entry.versions.len(), 1);
        assert!(entry.staged.is_some());
    }
    // Both can be previewed while they wait.
    assert!(runtime.proposal_documents(&gauge_id).is_ok());
    assert!(runtime.proposal_documents(&cursor_id).is_ok());

    let accepted = runtime
        .accept_proposal(&gauge_id, "ui", "accept-gauge", 0)
        .unwrap();
    assert_eq!(accepted.revision, 1);
    assert!(accepted.document.contains("overlay gauge "));
    assert!(!accepted.document.contains("overlay cursor "));
    let gauge_entry = entry(&accepted, &gauge_id);
    assert_eq!(gauge_entry.status.as_str(), "accepted");
    assert_eq!(gauge_entry.applied_revision, Some(1));
    assert!(gauge_entry.script.contains("overlay gauge"));
    let cursor_entry = entry(&accepted, &cursor_id);
    assert_eq!(cursor_entry.status.as_str(), "pending");
    assert_eq!(cursor_entry.freshness, ProposalFreshness::Stale);
    assert!(matches!(
        accepted.pending_proposal,
        Some(PendingProposal::Pending { ref proposal_id, freshness: ProposalFreshness::Stale, .. })
            if *proposal_id == cursor_id
    ));
    // The stale one cannot be accepted or previewed against a project it
    // was not made for.
    let stale = runtime
        .accept_proposal(&cursor_id, "ui", "accept-cursor", 1)
        .unwrap_err();
    assert_eq!(stale.code.as_str(), "PROPOSAL_BASE_MISMATCH");
    assert_eq!(
        runtime
            .proposal_documents(&cursor_id)
            .unwrap_err()
            .code
            .as_str(),
        "PROPOSAL_STALE"
    );
    // A retried accept still converges on its receipt.
    let retried = runtime
        .accept_proposal(&gauge_id, "ui", "accept-gauge", 0)
        .unwrap();
    assert_eq!(retried.revision, 1);
    // And everything survives a restart.
    drop(runtime);
    let reopened = project.open().snapshot();
    assert_eq!(reopened.proposals, accepted.proposals);
}

/// What `proposal_applied` makes of the project as it is, which an editor previews live, is
/// the project accepting the proposal makes, for proposals of each kind; and for an earlier
/// version of a revised proposal.
#[test]
fn what_a_proposal_is_previewed_as_is_what_accepting_it_makes() {
    let project = Project::new("previewed-as-accepted");
    let mut runtime = project.open();
    runtime
        .apply_script_request(
            "ui",
            "base",
            "media add m1 path=\"a.mov\" rate=24 dur=120f video=1920x1080\n\
             world set frame=metric_y_up seconds=5\n\
             \x20 physics\n\
             \x20   sensor cam1 kind=camera pos=0,1.5,4 q=1,0,0,0\n\
             \x20 output\n\
             \x20   cut c1 observer=cam1 out=0 dur=1411200000 world=0",
            0,
        )
        .unwrap();
    let catalog = runtime.catalog();
    let kinds = [
        "output overlay ov1 kind=title start=0 dur=705600000 text=\"Title\"",
        "output cut c2 observer=cam1 out=1411200000 dur=705600000 world=1411200000",
        "output optical_op g1 kind=kernel.fx op=blur start=0 dur=1411200000",
        "output toggle optical_op g1 enabled=false",
        "output remove overlay ov1",
        "media relink m1 path=\"a_v2.mov\"",
        "warp knots={0f->0f 24f->12f@smoothstep}",
        "sequence set s1 name=\"Cut A\"\noutput overlay ov2 kind=subtitle start=0 dur=705600000 text=\"Sub\"",
    ];
    for (at, script) in kinds.iter().enumerate() {
        let revision = runtime.snapshot().revision;
        let staged = runtime
            .stage_script_proposal(&format!("kind-{at}"), revision, script, None)
            .unwrap_or_else(|error| panic!("{script}: {error:?}"));
        let id = staged_id(&staged);
        let previewed =
            crate::proposal_applied(&runtime.state.project, script, &catalog, &project.0).unwrap();
        let accepted = runtime
            .accept_proposal(&id, "ui", &format!("accept-{at}"), revision)
            .unwrap();
        assert_eq!(
            kernel::print(&previewed, &catalog),
            accepted.document,
            "{script}"
        );
        assert_eq!(previewed, runtime.state.project, "{script}");
    }

    // An earlier version, made on the revision the project is at, is accepted as it was.
    let revision = runtime.snapshot().revision;
    let first = staged_id(
        &runtime
            .stage_script_proposal(
                "v1",
                revision,
                "output overlay early kind=title start=0 dur=705600000 text=\"early\"",
                None,
            )
            .unwrap(),
    );
    runtime
        .stage_script_proposal_by(
            "v2",
            revision,
            "output overlay later kind=title start=0 dur=705600000 text=\"later\"",
            None,
            &Author::gauge(),
            Some(&first),
            &[],
            None,
        )
        .unwrap();
    let previewed = crate::proposal_applied(
        &runtime.state.project,
        &entry(&runtime.snapshot(), &first)
            .versions
            .iter()
            .find(|version| version.proposal_id == first)
            .unwrap()
            .script,
        &catalog,
        &project.0,
    )
    .unwrap();
    let accepted = runtime
        .accept_proposal(&first, "ui", "accept-v1", revision)
        .unwrap();
    assert_eq!(kernel::print(&previewed, &catalog), accepted.document);
}

#[test]
fn state_from_the_one_proposal_slot_still_loads() {
    let project = Project::new("legacy-slot");
    let proposal_id = {
        let mut runtime = project.open();
        let staged = runtime
            .stage_script_proposal(
                "legacy",
                0,
                "output overlay legacy kind=title start=0 dur=705600000 text=\"legacy\"",
                None,
            )
            .unwrap();
        runtime.persist_checkpoint().unwrap();
        truncate_journal(&runtime.journal_path).unwrap();
        staged_id(&staged)
    };
    // The checkpoint as a gauged with one proposal slot wrote it.
    let checkpoint_path = project.0.join(CHECKPOINT_FILE);
    let mut checkpoint: Value =
        serde_json::from_str(&fs::read_to_string(&checkpoint_path).unwrap()).unwrap();
    let mut slot = checkpoint["proposals"][0].take();
    slot.as_object_mut().unwrap().remove("meta");
    let object = checkpoint.as_object_mut().unwrap();
    object.remove("proposals");
    object.insert("proposal".into(), slot.clone());
    fs::write(&checkpoint_path, serde_json::to_vec(&checkpoint).unwrap()).unwrap();

    let runtime = project.open();
    let state = runtime.snapshot();
    assert_eq!(pending_id(&state), proposal_id);
    let entry = &state.proposals[0];
    assert_eq!(entry.author, Author::person());
    assert_eq!(entry.version, 1);
    assert_eq!(entry.versions.len(), 1);
    assert_eq!(entry.versions[0].proposal_id, proposal_id);

    // And a journal record with the one slot, as that gauged appended it:
    // the proposal rejected.
    slot["lifecycle"] = json!({
        "status": "rejected", "proposalId": proposal_id, "baseRevision": 0
    });
    let mut record = JournalRecord::from_event(
        runtime.journal_sequence + 1,
        0,
        JournalEvent::Proposal {
            proposals: Vec::new(),
        },
    );
    record.proposals = None;
    record.proposal = Some(serde_json::from_value(slot).unwrap());
    let record = seal_journal_record(record).unwrap();
    let serialized = serde_json::to_string(&record).unwrap();
    assert!(!serialized.contains("\"proposals\""), "{serialized}");
    append_journal_record(&runtime.journal_path, &record).unwrap();
    drop(runtime);
    let reopened = project.open().snapshot();
    assert!(matches!(
        reopened.pending_proposal,
        Some(PendingProposal::Rejected { .. })
    ));
    assert_eq!(reopened.proposals[0].status.as_str(), "rejected");
}

/// Every file of the project folder but gauged's own and the content store, by its bytes: what
/// an edit and its undo must leave as they found it. The document's `retired=` is left out:
/// an id an undo takes away stays retired, so that it never names another thing.
fn folder(directory: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, at: &Path, into: &mut BTreeMap<String, Vec<u8>>) {
        for entry in fs::read_dir(at).unwrap() {
            let path = entry.unwrap().path();
            let name = path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            if name.starts_with(".gauge-runtime") || name.starts_with(crate::cas::CAS_FOLDER) {
                continue;
            }
            if path.is_dir() {
                walk(root, &path, into);
            } else {
                into.insert(name, fs::read(&path).unwrap());
            }
        }
    }
    let mut files = BTreeMap::new();
    walk(directory, directory, &mut files);
    if let Some(document) = files.get_mut(crate::store::PROJECT_FILE) {
        let text = String::from_utf8(document.clone()).unwrap();
        let unretired: Vec<String> = text
            .lines()
            .map(|line| {
                line.split(' ')
                    .filter(|word| !word.starts_with("retired="))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        *document = unretired.join("\n").into_bytes();
    }
    files
}

#[test]
fn a_proposals_files_are_written_with_it_and_undo_and_redo_put_them_back() {
    let project = Project::new("files");
    let mut runtime = project.open();
    let dir = project.0.clone();
    fs::write(dir.join("cast.gaugecast"), "gauge-cast 1\n").unwrap();
    let before = folder(&dir);
    let cast = crate::cas::put(&dir, b"gauge-cast 1\ncast Ada \"a keeper\"\n").unwrap();
    let asset = crate::cas::put(&dir, b"glTF").unwrap();
    let files = vec![
        FileChange {
            path: "cast.gaugecast".into(),
            sha256: Some(cast),
            ..FileChange::default()
        },
        FileChange {
            path: "assets/prop.glb".into(),
            sha256: Some(asset),
            ..FileChange::default()
        },
    ];
    let staged = runtime
        .stage_script_proposal_by(
            "files-1",
            0,
            "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
            None,
            &cursor(),
            None,
            &files,
            None,
        )
        .unwrap();
    let id = staged_id(&staged);
    // Kept as asked, each with what its file held when it was staged.
    let kept = &entry(&staged, &id).files;
    assert_eq!(
        kept.iter()
            .map(|file| (&file.path, &file.sha256))
            .collect::<Vec<_>>(),
        files
            .iter()
            .map(|file| (&file.path, &file.sha256))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        kept[0].before.as_ref().and_then(|was| was.sha256.clone()),
        Some(crate::cas::blob_name(b"gauge-cast 1\n"))
    );
    assert_eq!(kept[1].before, Some(crate::Preimage::default()));
    // Staged, nothing is written: the proposal waits for review.
    assert_eq!(folder(&dir), before);
    // One that names a blob the store has not is refused, and leaves nothing.
    let missing = [FileChange {
        path: "assets/x.bin".into(),
        sha256: Some("0".repeat(64)),
        ..FileChange::default()
    }];
    let refused = runtime.stage_script_proposal_by(
        "files-2",
        0,
        "output overlay m2 kind=title start=0 dur=705600000 text=\"m2\"",
        None,
        &cursor(),
        None,
        &missing,
        None,
    );
    assert!(refused.is_err());
    assert_eq!(runtime.snapshot().proposals.len(), 1);

    let accepted = runtime
        .accept_proposal(&id, "agent", "accept-1", 0)
        .unwrap();
    assert_eq!(accepted.revision, 1);
    let after = folder(&dir);
    assert_eq!(
        after["cast.gaugecast"],
        b"gauge-cast 1\ncast Ada \"a keeper\"\n"
    );
    assert_eq!(after["assets/prop.glb"], b"glTF");

    runtime.undo_request("agent", "undo-1", 1).unwrap();
    assert_eq!(folder(&dir), before);
    runtime.redo_request("agent", "redo-1", 2).unwrap();
    assert_eq!(folder(&dir), after);
    runtime.undo_request("agent", "undo-2", 3).unwrap();
    assert_eq!(folder(&dir), before);

    // A start replays the journal to the same history, files and all.
    drop(runtime);
    let mut reopened = project.open();
    assert_eq!(reopened.snapshot().revision, 4);
    assert_eq!(folder(&dir), before);
    reopened.redo_request("agent", "redo-2", 4).unwrap();
    assert_eq!(folder(&dir), after);
}

/// A file kept in the store, as a change writes it.
fn written(dir: &Path, path: &str, bytes: &[u8]) -> FileChange {
    FileChange {
        path: path.into(),
        sha256: Some(crate::cas::put(dir, bytes).unwrap()),
        ..FileChange::default()
    }
}

#[test]
fn a_person_reviews_the_files_a_proposal_writes_and_it_writes_none_outside_its_places() {
    let project = Project::new("files-said");
    let mut runtime = project.open();
    let dir = project.0.clone();
    fs::create_dir_all(dir.join("assets")).unwrap();
    fs::write(dir.join("assets/old.png"), b"old").unwrap();
    fs::write(dir.join("assets/gone.txt"), b"gone").unwrap();
    let files = vec![
        written(&dir, "assets/new.glb", b"glTF"),
        written(&dir, "assets/old.png", b"newer"),
        FileChange {
            path: "assets/gone.txt".into(),
            ..FileChange::default()
        },
    ];
    let staged = runtime
        .stage_script_proposal_by(
            "said-1",
            0,
            "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
            None,
            &cursor(),
            None,
            &files,
            None,
        )
        .unwrap();
    let diff = &staged.proposals[0].document_diff;
    let rows: Vec<&str> = diff
        .lines()
        .filter(|line| line.starts_with("+file") || line.starts_with("-file"))
        .collect();
    assert_eq!(rows.len(), 3, "{diff}");
    assert!(
        rows[0].starts_with("+file assets/new.glb new 4 bytes sha256 "),
        "{diff}"
    );
    assert!(
        rows[1].starts_with("+file assets/old.png overwrite 5 bytes sha256 "),
        "{diff}"
    );
    let old = crate::cas::blob_name(b"old");
    assert!(
        rows[1].ends_with(&format!(" (was 3 bytes sha256 {})", &old[..12])),
        "{diff}"
    );
    let gone = crate::cas::blob_name(b"gone");
    assert_eq!(
        rows[2],
        format!(
            "-file assets/gone.txt delete (was 4 bytes sha256 {})",
            &gone[..12]
        )
    );
    assert!(!rows[0].contains("(was"), "{diff}");

    for path in [
        ".git/config",
        "footage/a.mov",
        "Project.gauge",
        ".GAUGE/cas/x",
        "assets/.hidden",
    ] {
        let refused = runtime.stage_script_proposal_by(
            &format!("outside-{path}"),
            0,
            "output overlay m3 kind=title start=0 dur=705600000 text=\"m3\"",
            None,
            &cursor(),
            None,
            &[written(&dir, path, b"[core]\n\tfsmonitor = touch /tmp/x\n")],
            None,
        );
        assert!(refused.is_err(), "{path}");
    }
    assert!(!dir.join(".git").exists());

    // Nor over a file the document's media names.
    fs::create_dir_all(dir.join("media")).unwrap();
    fs::write(dir.join("media/a.mov"), b"footage").unwrap();
    let mut project_now = runtime.state.project.clone();
    let catalog = runtime.catalog();
    project_now = gauge_lang::apply_script(
        &project_now,
        &catalog,
        "media add m1 path=\"media/a.mov\" rate=24 dur=48f video=1920x1080",
    )
    .unwrap()
    .project;
    runtime.state.project = project_now;
    let refused = runtime.stage_script_proposal_by(
        "over-media",
        0,
        "output overlay m4 kind=title start=0 dur=705600000 text=\"m4\"",
        None,
        &cursor(),
        None,
        &[written(&dir, "media/a.mov", b"not the footage")],
        None,
    );
    assert!(refused.is_err());
    assert_eq!(fs::read(dir.join("media/a.mov")).unwrap(), b"footage");
}

#[test]
fn an_accept_never_writes_over_a_file_changed_since_its_proposal_was_staged() {
    let project = Project::new("files-stale");
    let mut runtime = project.open();
    let dir = project.0.clone();
    fs::create_dir_all(dir.join("assets")).unwrap();
    fs::write(dir.join("assets/prop.glb"), b"v1").unwrap();
    let staged = runtime
        .stage_script_proposal_by(
            "stale-1",
            0,
            "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
            None,
            &cursor(),
            None,
            &[written(&dir, "assets/prop.glb", b"v2")],
            None,
        )
        .unwrap();
    let id = staged_id(&staged);
    fs::write(dir.join("assets/prop.glb"), b"the person's own").unwrap();
    let refused = runtime
        .accept_proposal(&id, "agent", "accept-stale", 0)
        .unwrap_err();
    assert_eq!(
        refused.code,
        ErrorCode::ProposalStale,
        "{}",
        refused.message
    );
    assert_eq!(runtime.snapshot().revision, 0);
    assert_eq!(
        fs::read(dir.join("assets/prop.glb")).unwrap(),
        b"the person's own"
    );
}

/// The cast file's change as an edit that adds `lines` to it stages it.
fn cast_adding(dir: &Path, lines: &[&str]) -> FileChange {
    let lines: Vec<String> = lines.iter().map(|line| (*line).to_owned()).collect();
    let (text, _) = gauge_engine::recipe::cast::Cast::with_added(dir, &lines).unwrap();
    FileChange {
        lines,
        ..written(dir, crate::cas::CAST_FILE, text.as_bytes())
    }
}

#[test]
fn two_proposals_that_each_add_to_the_cast_keep_both_once_accepted() {
    let project = Project::new("files-cast");
    let mut runtime = project.open();
    let dir = project.0.clone();
    let ada = runtime
        .stage_script_proposal_by(
            "cast-ada",
            0,
            "media add m1 path=\"a.mov\" rate=24 dur=24f video=1920x1080",
            None,
            &cursor(),
            None,
            &[cast_adding(&dir, &["cast Ada \"a keeper\""])],
            None,
        )
        .unwrap();
    let ada = staged_id(&ada);
    let bob = runtime
        .stage_script_proposal_by(
            "cast-bob",
            0,
            "media add m2 path=\"b.mov\" rate=24 dur=24f video=1920x1080",
            None,
            &cursor(),
            None,
            &[cast_adding(&dir, &["cast Bob \"a smith\""])],
            None,
        )
        .unwrap();
    let bob = staged_id(&bob);
    runtime
        .accept_proposal(&ada, "agent", "accept-ada", 0)
        .unwrap();
    let forwarded = runtime.forward_proposal("forward-bob", 1, &bob).unwrap();
    let bob = staged_id(&forwarded);
    assert!(forwarded.proposals[0].versions.last().unwrap().forwarded);
    runtime
        .accept_proposal(&bob, "agent", "accept-bob", 1)
        .unwrap();
    let cast = fs::read_to_string(dir.join(crate::cas::CAST_FILE)).unwrap();
    assert!(
        cast.contains("cast Ada") && cast.contains("cast Bob"),
        "{cast}"
    );
    // Undo takes back only what the last accept added.
    runtime.undo_request("agent", "undo-bob", 2).unwrap();
    let cast = fs::read_to_string(dir.join(crate::cas::CAST_FILE)).unwrap();
    assert!(
        cast.contains("cast Ada") && !cast.contains("cast Bob"),
        "{cast}"
    );
}

#[test]
fn an_accept_whose_files_cannot_be_written_is_refused_and_journals_nothing() {
    let project = Project::new("files-fail");
    let mut runtime = project.open();
    let dir = project.0.clone();
    let staged = runtime
        .stage_script_proposal_by(
            "fail-1",
            0,
            "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
            None,
            &cursor(),
            None,
            &[written(&dir, "assets/sub/prop.glb", b"glTF")],
            None,
        )
        .unwrap();
    let id = staged_id(&staged);
    // A file where the folder it goes in would be: that folder cannot be made.
    fs::create_dir_all(dir.join("assets")).unwrap();
    fs::write(dir.join("assets/sub"), b"a file").unwrap();
    let journal = fs::read(&runtime.journal_path).unwrap_or_default();
    assert!(runtime
        .accept_proposal(&id, "agent", "accept-fail", 0)
        .is_err());
    assert_eq!(runtime.snapshot().revision, 0);
    assert!(runtime.snapshot().proposals[0].is_pending());
    assert_eq!(fs::read(&runtime.journal_path).unwrap_or_default(), journal);
    assert_eq!(fs::read(dir.join("assets/sub")).unwrap(), b"a file");
    drop(runtime);
    let reopened = project.open();
    assert_eq!(reopened.snapshot().revision, 0);
}

#[test]
fn a_start_keeps_the_files_of_a_journaled_change_and_puts_back_those_of_one_it_never_kept() {
    let project = Project::new("files-intent");
    let mut runtime = project.open();
    let dir = project.0.clone();
    fs::create_dir_all(dir.join("assets")).unwrap();
    fs::write(dir.join("assets/prop.glb"), b"v1").unwrap();
    let staged = runtime
        .stage_script_proposal_by(
            "intent-1",
            0,
            "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
            None,
            &cursor(),
            None,
            &[written(&dir, "assets/prop.glb", b"v2")],
            None,
        )
        .unwrap();
    runtime
        .accept_proposal(&staged_id(&staged), "agent", "accept-1", 0)
        .unwrap();
    assert!(!dir.join(crate::cas::INTENT_FILE).exists());
    let journaled = runtime.journal_sequence;
    drop(runtime);

    // As a stop just after the journal kept the change leaves it: the note of its files and a
    // file still on its way. The change stands; what was on its way goes.
    let v1 = crate::cas::put(&dir, b"v1").unwrap();
    let intent = |sequence: u64, before: &str| {
        json!({
            "sequence": sequence,
            "temporaries": ["assets/.prop.glb.gauge-new-0123"],
            "before": [{ "path": "assets/prop.glb", "sha256": before }],
        })
        .to_string()
    };
    fs::write(dir.join(crate::cas::INTENT_FILE), intent(journaled, &v1)).unwrap();
    fs::write(dir.join("assets/.prop.glb.gauge-new-0123"), b"v").unwrap();
    let reopened = project.open();
    assert_eq!(reopened.snapshot().revision, 1);
    assert_eq!(fs::read(dir.join("assets/prop.glb")).unwrap(), b"v2");
    assert!(!dir.join("assets/.prop.glb.gauge-new-0123").exists());
    assert!(!dir.join(crate::cas::INTENT_FILE).exists());
    drop(reopened);

    // As a stop leaves the next change when it had put a file in place and the journal never
    // kept it: the file is put back as it was, so the files agree with the document.
    let v2 = crate::cas::blob_name(b"v2");
    fs::write(dir.join("assets/prop.glb"), b"v3").unwrap();
    fs::write(
        dir.join(crate::cas::INTENT_FILE),
        intent(journaled + 1, &v2),
    )
    .unwrap();
    let reopened = project.open();
    assert_eq!(reopened.snapshot().revision, 1);
    assert_eq!(fs::read(dir.join("assets/prop.glb")).unwrap(), b"v2");
    assert!(!dir.join(crate::cas::INTENT_FILE).exists());
}

/// Whether any file of `dir` is one a change wrote on its way and left.
fn on_its_way_left(dir: &Path) -> Vec<String> {
    let mut left = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            left.extend(on_its_way_left(&path));
        } else if path.to_string_lossy().contains(".gauge-new") {
            left.push(path.display().to_string());
        }
    }
    left
}

#[test]
fn an_accept_whose_file_cannot_be_put_in_place_leaves_document_journal_and_files_agreeing() {
    let project = Project::new("files-rename");
    let mut runtime = project.open();
    let dir = project.0.clone();
    fs::create_dir_all(dir.join("assets")).unwrap();
    fs::write(dir.join("assets/a.glb"), b"a1").unwrap();
    fs::write(dir.join("assets/b.glb"), b"b1").unwrap();
    let staged = runtime
        .stage_script_proposal_by(
            "rename-1",
            0,
            "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
            None,
            &cursor(),
            None,
            &[
                written(&dir, "assets/a.glb", b"a2"),
                written(&dir, "assets/b.glb", b"b2"),
            ],
            None,
        )
        .unwrap();
    let id = staged_id(&staged);
    let journal = fs::read(&runtime.journal_path).unwrap_or_default();

    // The second file's rename fails, after the first is in place.
    crate::cas::before_placing(Some(Box::new(|path| path == "assets/b.glb")));
    let refused = runtime.accept_proposal(&id, "agent", "accept-1", 0);
    crate::cas::before_placing(None);
    assert!(refused.is_err());
    assert_eq!(runtime.snapshot().revision, 0);
    assert!(runtime.snapshot().proposals[0].is_pending());
    assert_eq!(fs::read(&runtime.journal_path).unwrap_or_default(), journal);
    assert_eq!(fs::read(dir.join("assets/a.glb")).unwrap(), b"a1");
    assert_eq!(fs::read(dir.join("assets/b.glb")).unwrap(), b"b1");
    assert!(!dir.join(crate::cas::INTENT_FILE).exists());
    assert_eq!(on_its_way_left(&dir), Vec::<String>::new());

    // A file someone changes while the accept writes is not written over, nor any other.
    let theirs = dir.clone();
    crate::cas::before_placing(Some(Box::new(move |path| {
        if path == "assets/b.glb" {
            fs::write(theirs.join(path), b"theirs").unwrap();
        }
        false
    })));
    let refused = runtime
        .accept_proposal(&id, "agent", "accept-2", 0)
        .unwrap_err();
    crate::cas::before_placing(None);
    assert_eq!(
        refused.code,
        ErrorCode::ProposalStale,
        "{}",
        refused.message
    );
    assert_eq!(runtime.snapshot().revision, 0);
    assert_eq!(fs::read(dir.join("assets/a.glb")).unwrap(), b"a1");
    assert_eq!(fs::read(dir.join("assets/b.glb")).unwrap(), b"theirs");
    assert_eq!(on_its_way_left(&dir), Vec::<String>::new());
    drop(runtime);
    let reopened = project.open();
    assert_eq!(reopened.snapshot().revision, 0);
    assert_eq!(fs::read(dir.join("assets/a.glb")).unwrap(), b"a1");
}

#[test]
fn an_undo_never_takes_away_what_someone_did_since_to_the_files_of_its_step() {
    let project = Project::new("files-carol");
    let mut runtime = project.open();
    let dir = project.0.clone();
    let agent = Some("session-agent");
    let staged = runtime
        .stage_script_proposal_by(
            "carol-1",
            0,
            "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
            None,
            &cursor(),
            None,
            &[
                cast_adding(&dir, &["cast Ada \"a keeper\""]),
                written(&dir, "assets/prop.glb", b"glTF"),
            ],
            agent,
        )
        .unwrap();
    runtime
        .accept_proposal_by(&staged_id(&staged), "agent", "accept-1", 0, agent)
        .unwrap();
    // Carol adds herself to the cast: an undo takes out only what the step added.
    let cast_path = dir.join(crate::cas::CAST_FILE);
    let mut cast = fs::read_to_string(&cast_path).unwrap();
    cast.push_str("cast Carol \"a cook\"\n");
    fs::write(&cast_path, &cast).unwrap();
    runtime
        .undo_request_by("agent", "undo-1", 1, agent)
        .unwrap();
    let cast = fs::read_to_string(&cast_path).unwrap();
    assert!(
        cast.contains("cast Carol") && !cast.contains("cast Ada"),
        "{cast}"
    );
    assert!(!dir.join("assets/prop.glb").exists());
    runtime
        .redo_request_by("agent", "redo-1", 2, agent)
        .unwrap();
    let cast = fs::read_to_string(&cast_path).unwrap();
    assert!(
        cast.contains("cast Carol") && cast.contains("cast Ada"),
        "{cast}"
    );
    assert_eq!(fs::read(dir.join("assets/prop.glb")).unwrap(), b"glTF");

    // Carol changes the prop: the agent's undo would take her change away, and is refused as
    // stale.
    fs::write(dir.join("assets/prop.glb"), b"Carol's").unwrap();
    let refused = runtime
        .undo_request_by("agent", "undo-2", 3, agent)
        .unwrap_err();
    assert_eq!(refused.code, ErrorCode::HistoryStale, "{}", refused.message);
    assert_eq!(runtime.snapshot().revision, 3);
    assert_eq!(fs::read(dir.join("assets/prop.glb")).unwrap(), b"Carol's");
    let cast = fs::read_to_string(&cast_path).unwrap();
    assert!(
        cast.contains("cast Carol") && cast.contains("cast Ada"),
        "{cast}"
    );
    // Put back as the step left it, the agent's undo goes through.
    fs::write(dir.join("assets/prop.glb"), b"glTF").unwrap();
    runtime
        .undo_request_by("agent", "undo-3", 3, agent)
        .unwrap();
    assert!(!dir.join("assets/prop.glb").exists());
}

/// The person's own undo is never left stuck behind a file someone changed since the step:
/// it goes through, as it did before steps kept what they left, and what the file held is
/// kept, so their redo puts it back.
#[test]
fn the_persons_undo_goes_through_a_file_changed_since_and_their_redo_puts_it_back() {
    let project = Project::new("files-person-undo");
    let mut runtime = project.open();
    let dir = project.0.clone();
    let staged = runtime
        .stage_script_proposal_by(
            "prop-1",
            0,
            "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
            None,
            &cursor(),
            None,
            &[written(&dir, "assets/prop.glb", b"glTF")],
            None,
        )
        .unwrap();
    runtime
        .accept_proposal(&staged_id(&staged), "ui", "accept-1", 0)
        .unwrap();
    // The person edits the prop in another app, then undoes the step that wrote it.
    fs::write(dir.join("assets/prop.glb"), b"edited elsewhere").unwrap();
    runtime.undo_request("ui", "undo-1", 1).unwrap();
    assert_eq!(runtime.snapshot().revision, 2);
    assert!(!dir.join("assets/prop.glb").exists());
    assert!(!runtime.snapshot().document.contains("overlay m1 "));
    runtime.redo_request("ui", "redo-1", 2).unwrap();
    assert_eq!(
        fs::read(dir.join("assets/prop.glb")).unwrap(),
        b"edited elsewhere"
    );
    assert!(runtime.snapshot().document.contains("overlay m1 "));
}

/// What a change could not put back is put back before the next change is written, never
/// written over: the note of it is the only record of what its files held. One the journal may
/// keep after all waits for a start, which reads the journal; nothing is written till then.
#[test]
fn a_change_whose_files_were_not_put_back_is_settled_before_the_next_is_written() {
    let project = Project::new("files-waiting");
    let mut runtime = project.open();
    let dir = project.0.clone();
    let note = |unsure: bool, sequence: u64| {
        json!({
            "sequence": sequence,
            "temporaries": [],
            "before": [{"path": "assets/left.glb"}],
            "unsure": unsure,
        })
        .to_string()
    };
    // A change wrote `assets/left.glb`, then was neither journaled nor put back.
    fs::create_dir_all(dir.join("assets")).unwrap();
    fs::write(dir.join("assets/left.glb"), b"unjournaled").unwrap();
    fs::write(
        dir.join(crate::cas::INTENT_FILE),
        note(false, runtime.journal_sequence + 1),
    )
    .unwrap();
    runtime
        .apply_script_request(
            "ui",
            "next",
            "output overlay next kind=title start=0 dur=705600000 text=\"next\"",
            0,
        )
        .unwrap();
    assert!(!dir.join("assets/left.glb").exists());
    assert!(!dir.join(crate::cas::INTENT_FILE).exists());

    // One whose append failed and may be in the journal after all.
    fs::write(dir.join("assets/left.glb"), b"maybe journaled").unwrap();
    fs::write(
        dir.join(crate::cas::INTENT_FILE),
        note(true, runtime.journal_sequence + 1),
    )
    .unwrap();
    let refused = runtime
        .apply_script_request(
            "ui",
            "after",
            "output overlay after kind=title start=0 dur=705600000 text=\"after\"",
            1,
        )
        .unwrap_err();
    assert_eq!(refused.code, ErrorCode::IoError, "{}", refused.message);
    assert_eq!(runtime.snapshot().revision, 1);
    assert!(dir.join("assets/left.glb").exists());
    drop(runtime);
    // The journal does not keep it: the start puts its files back, and edits go on.
    let mut reopened = project.open();
    assert!(!dir.join("assets/left.glb").exists());
    reopened
        .apply_script_request(
            "ui",
            "after",
            "output overlay after kind=title start=0 dur=705600000 text=\"after\"",
            1,
        )
        .unwrap();
}

/// An agent's author, as its session asks.
fn agent_of(session: &str) -> Author {
    Author {
        session: Some(session.into()),
        ..cursor()
    }
}

#[test]
fn gauged_lets_an_agent_decide_only_the_newest_version_of_its_own_proposal() {
    let project = Project::new("decider");
    let mut runtime = project.open();
    let mine = Some("session-mine");
    let other = Some("session-other");
    let staged = runtime
        .stage_script_proposal_by(
            "mine-1",
            0,
            "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
            None,
            &cursor(),
            None,
            &[],
            mine,
        )
        .unwrap();
    let v1 = staged_id(&staged);
    assert_eq!(staged.proposals[0].author.session.as_deref(), mine);

    // Another agent session of the same name decides none of it.
    let not_yours = |result: Result<StateSnapshot, RuntimeError>| {
        let error = result.unwrap_err();
        assert_eq!(error.code, ErrorCode::ProposalNotYours, "{}", error.message);
    };
    not_yours(runtime.stage_script_proposal_by(
        "other-1",
        0,
        "output overlay m2 kind=title start=0 dur=705600000 text=\"m2\"",
        None,
        &cursor(),
        Some(&v1),
        &[],
        other,
    ));
    not_yours(runtime.accept_proposal_by(&v1, "agent", "other-accept", 0, other));
    not_yours(runtime.reject_proposal_request_by(&v1, "agent", "other-reject", 0, other));
    not_yours(runtime.forward_proposal_by("other-forward", 0, &v1, other));
    // Nor by naming that session as its author: who asks is the session.
    let named = runtime
        .stage_script_proposal_by(
            "other-2",
            0,
            "output overlay m3 kind=title start=0 dur=705600000 text=\"m3\"",
            None,
            &agent_of("session-mine"),
            None,
            &[],
            other,
        )
        .unwrap();
    let theirs = staged_id(&named);
    assert_eq!(named.proposals[0].author.session.as_deref(), other);
    not_yours(runtime.accept_proposal_by(&theirs, "agent", "mine-takes", 0, mine));

    // A person's proposal, and one staged before authors were kept, are the person's.
    let persons = runtime
        .stage_script_proposal_by(
            "person-1",
            0,
            "output overlay m4 kind=title start=0 dur=705600000 text=\"m4\"",
            None,
            &Author::person(),
            None,
            &[],
            None,
        )
        .unwrap();
    let persons = staged_id(&persons);
    not_yours(runtime.accept_proposal_by(&persons, "agent", "takes-persons", 0, mine));
    not_yours(runtime.reject_proposal_request_by(&persons, "agent", "drops-persons", 0, mine));

    // The agent revises its own; a decision on v1 it sent before finds a newer version.
    let revised = runtime
        .stage_script_proposal_by(
            "mine-2",
            0,
            "output overlay m1b kind=title start=0 dur=705600000 text=\"m1b\"",
            None,
            &cursor(),
            Some(&v1),
            &[],
            mine,
        )
        .unwrap();
    let v2 = staged_id(&revised);
    for refused in [
        runtime.reject_proposal_request_by(&v1, "agent", "mine-reject-v1", 0, mine),
        runtime.accept_proposal_by(&v1, "agent", "mine-accept-v1", 0, mine),
    ] {
        let error = refused.unwrap_err();
        assert_eq!(
            error.code,
            ErrorCode::ProposalSuperseded,
            "{}",
            error.message
        );
    }
    assert!(entry(&runtime.snapshot(), &v2).is_pending());

    // Its own newest version it accepts, and the step is its own to undo, not another's.
    runtime
        .accept_proposal_by(&v2, "agent", "mine-accept", 0, mine)
        .unwrap();
    let error = runtime
        .undo_request_by("agent", "other-undo", 1, other)
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::HistoryNotYours, "{}", error.message);
    runtime
        .undo_request_by("agent", "mine-undo", 1, mine)
        .unwrap();
    let error = runtime
        .redo_request_by("agent", "other-redo", 2, other)
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::HistoryNotYours, "{}", error.message);
    // The person steps any.
    runtime.redo_request("ui", "person-redo", 2).unwrap();
    let error = runtime
        .undo_request_by("agent", "mine-undo-2", 3, mine)
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::HistoryNotYours, "{}", error.message);
}

#[test]
fn an_agent_never_accepts_a_proposal_brought_forward_onto_a_later_project() {
    let project = Project::new("forwarded");
    let mut runtime = project.open();
    let mine = Some("session-mine");
    let staged = runtime
        .stage_script_proposal_by(
            "mine-1",
            0,
            "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
            None,
            &cursor(),
            None,
            &[],
            mine,
        )
        .unwrap();
    let id = staged_id(&staged);
    runtime
        .apply_script_request(
            "ui",
            "person-1",
            "media add p path=\"p.mov\" rate=24 dur=24f video=1920x1080",
            0,
        )
        .unwrap();
    let forwarded = runtime
        .forward_proposal_by("mine-forward", 1, &id, mine)
        .unwrap();
    let newest = staged_id(&forwarded);
    let error = runtime
        .accept_proposal_by(&newest, "agent", "mine-accept", 1, mine)
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ProposalNotYours, "{}", error.message);
    // The person reviews it and accepts.
    runtime
        .accept_proposal(&newest, "ui", "person-accept", 1)
        .unwrap();
}

/// A note of a change that no change of this project's journal could have left (of a record
/// far past the journal's, with or without a blob the store holds, naming only a file an edit
/// writes; of the journal's next record naming a file no edit writes, the document; or a folder
/// by the note's name) never holds the project: the start sets it aside by a name of its own,
/// never deleted nor followed, and the project opens as its journal says and takes an edit.
#[test]
fn a_note_no_change_of_this_journal_left_is_set_aside_and_edits_go_on() {
    let note = crate::cas::INTENT_FILE;
    for name in ["far", "far blob", "kept path", "folder"] {
        let project = Project::new(&format!("note-{name}"));
        let dir = project.0.clone();
        fs::create_dir_all(&dir).unwrap();
        match name {
            "far" => fs::write(
                dir.join(note),
                r#"{"sequence":999999,"temporaries":[],"before":[{"path":"assets/a.glb"}]}"#,
            )
            .unwrap(),
            "far blob" => fs::write(
                dir.join(note),
                json!({"sequence": 999999, "temporaries": [],
                    "before": [{"path": "assets/a.glb", "sha256": "ab".repeat(32)}]})
                .to_string(),
            )
            .unwrap(),
            "kept path" => fs::write(
                dir.join(note),
                r#"{"sequence":1,"temporaries":[],"before":[{"path":"project.gauge"}]}"#,
            )
            .unwrap(),
            _ => fs::create_dir_all(dir.join(note).join("inside")).unwrap(),
        }
        let mut runtime = project.open();
        runtime
            .apply_script_request(
                "ui",
                "next",
                "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
                0,
            )
            .unwrap_or_else(|error| panic!("{name}: {}", error.message));
        assert!(dir.join(PROJECT_FILE).is_file(), "{name}");
        assert!(
            fs::symlink_metadata(dir.join(crate::cas::INTENT_FILE)).is_err(),
            "{name}"
        );
        let aside: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".gauge-runtime.files.set-aside-")
            })
            .collect();
        assert_eq!(aside.len(), 1, "{name}: set aside, not deleted");
    }
}

/// The note of the journal's next change whose blob the store no longer holds is still
/// gauged's, never set aside: it holds every change, saying what the person can do, after every
/// start, and the file it names is left as it is. So too where the append of that change may
/// have landed (`unsure`): the start reads the journal, which does not keep it, and from then on
/// each change says what to do, not that it waits for a start; and once the note is moved out
/// of the project folder, edits go on.
#[test]
fn a_note_of_the_next_change_whose_blob_is_gone_refuses_saying_what_to_do() {
    for unsure in [false, true] {
        let project = Project::new(&format!("note-blob-{unsure}"));
        let dir = project.0.clone();
        fs::create_dir_all(dir.join("assets")).unwrap();
        fs::write(dir.join("assets/a.glb"), b"written by the change").unwrap();
        let note = json!({"sequence": 1, "temporaries": [], "unsure": unsure,
            "before": [{"path": "assets/a.glb", "sha256": "ab".repeat(32)}]});
        fs::write(dir.join(crate::cas::INTENT_FILE), note.to_string()).unwrap();
        for start in 0..2 {
            let mut runtime = project.open();
            for attempt in 0..2 {
                let refused = runtime
                    .apply_script_request(
                        "ui",
                        "next",
                        "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
                        0,
                    )
                    .unwrap_err();
                assert_eq!(refused.code, ErrorCode::IoError, "{}", refused.message);
                assert!(
                    refused.message.contains(crate::cas::INTENT_FILE)
                        && refused.message.contains("out of the project folder"),
                    "unsure {unsure}, start {start}, change {attempt}: {}",
                    refused.message
                );
            }
            assert_eq!(runtime.snapshot().revision, 0);
        }
        assert!(
            dir.join(crate::cas::INTENT_FILE).is_file(),
            "the note stays"
        );
        assert_eq!(
            fs::read(dir.join("assets/a.glb")).unwrap(),
            b"written by the change"
        );
        // Moved out, as the refusal says: edits go on.
        fs::rename(
            dir.join(crate::cas::INTENT_FILE),
            dir.join("..").join(format!("moved-note-{unsure}")),
        )
        .unwrap();
        let mut runtime = project.open();
        runtime
            .apply_script_request(
                "ui",
                "next",
                "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
                0,
            )
            .unwrap();
    }
}

/// The note of a change the journal does not keep, whose files cannot be put back yet, holds
/// every change, saying which file holds it and what the person can do; once what stopped it
/// is cleared, the next change puts them back and goes on.
#[test]
fn a_change_whose_files_cannot_be_put_back_refuses_the_next_saying_what_to_do() {
    let project = Project::new("note-stuck");
    let dir = project.0.clone();
    // The change wrote `assets/a/x.glb`, which was not there before; where it is now stands a
    // folder, which cannot be removed as the file was.
    fs::create_dir_all(dir.join("assets/a/x.glb/in")).unwrap();
    let note = json!({"sequence": 1, "temporaries": [], "before": [{"path": "assets/a/x.glb"}]});
    fs::write(dir.join(crate::cas::INTENT_FILE), note.to_string()).unwrap();
    let mut runtime = project.open();
    let refused = runtime
        .apply_script_request(
            "ui",
            "next",
            "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
            0,
        )
        .unwrap_err();
    assert_eq!(refused.code, ErrorCode::IoError, "{}", refused.message);
    assert!(
        refused.message.contains(crate::cas::INTENT_FILE)
            && refused.message.contains("out of the project folder"),
        "{}",
        refused.message
    );
    assert_eq!(runtime.snapshot().revision, 0);
    assert!(
        dir.join(crate::cas::INTENT_FILE).is_file(),
        "the note stays"
    );
    fs::remove_dir_all(dir.join("assets/a/x.glb")).unwrap();
    runtime
        .apply_script_request(
            "ui",
            "next",
            "output overlay m1 kind=title start=0 dur=705600000 text=\"m1\"",
            0,
        )
        .unwrap();
    assert!(!dir.join(crate::cas::INTENT_FILE).exists());
}

/// An append that tore the journal's last record, and could not cut it back, holds every
/// commit after it, one with no files too, until a start reads the journal: it drops the torn
/// record whole, and edits go on from what the journal keeps.
#[test]
fn a_torn_journal_holds_every_commit_until_a_start_reads_it() {
    let project = Project::new("torn");
    let mut runtime = project.open();
    crate::store::tear_next_append();
    runtime
        .apply_script_request(
            "ui",
            "torn",
            "output overlay torn kind=title start=0 dur=705600000 text=\"torn\"",
            0,
        )
        .unwrap_err();
    let held = runtime
        .apply_script_request(
            "ui",
            "next",
            "output overlay next kind=title start=0 dur=705600000 text=\"next\"",
            0,
        )
        .unwrap_err();
    assert_eq!(held.code, ErrorCode::IoError, "{}", held.message);
    assert!(held.message.contains("starts again"), "{}", held.message);
    assert_eq!(runtime.snapshot().revision, 0);
    drop(runtime);

    let mut reopened = project.open();
    assert_eq!(
        reopened.snapshot().revision,
        0,
        "the torn record is dropped"
    );
    reopened
        .apply_script_request(
            "ui",
            "next",
            "output overlay next kind=title start=0 dur=705600000 text=\"next\"",
            0,
        )
        .unwrap();
    drop(reopened);
    let again = project.open();
    assert_eq!(again.snapshot().revision, 1);
    assert!(again.snapshot().document.contains("overlay next "));
    assert!(!again.snapshot().document.contains("overlay torn "));
}
