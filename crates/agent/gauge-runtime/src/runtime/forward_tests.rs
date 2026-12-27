//! A stale proposal brought forward onto the project as it is.

use super::*;

struct Project(PathBuf);

impl Project {
    fn new(label: &str) -> Self {
        let directory = std::env::temp_dir().join(format!("gauge-runtime-{label}-{}", unique_id()));
        fs::create_dir_all(&directory).unwrap();
        fs::write(
            directory.join(PROJECT_FILE),
            "gauge 1\nproject name=\"Forward\"\n\n\
             media m1 path=\"a.mov\" rate=24 dur=00:10:00:00 video=1920x1080\n\
             media m2 path=\"b.mov\" rate=24 dur=00:05:00:00 video=1920x1080\n\n\
             sequence s1 name=\"Main\" rate=24 size=1920x1080 audio=48000 start=00:00:00:00\n\
             \x20 world frame=metric_y_up seconds=8\n\
             \x20   physics\n\
             \x20     media_source bg kind=backdrop_plate media=m1 start=0 dur=5644800000\n\
             \x20   output\n\
             \x20     cut c1 observer=cam_main out=0 dur=5644800000 world=0\n",
        )
        .unwrap();
        Self(directory)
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

/// Stage `script` as Cursor's proposal on the project as it is.
fn propose(runtime: &mut Runtime, key: &str, script: &str) -> String {
    let revision = runtime.state.revision;
    let staged = runtime
        .stage_script_proposal_by(key, revision, script, None, &cursor(), None, &[], None)
        .unwrap();
    staged.proposals[0].proposal_id.clone()
}

/// Apply `script` as the editor does, which leaves open proposals stale.
fn edit(runtime: &mut Runtime, key: &str, script: &str) -> StateSnapshot {
    let revision = runtime.state.revision;
    runtime
        .apply_script_request("ui", key, script, revision)
        .unwrap()
}

/// The proposal edits sequence `s1` while an earlier accepted edit relinked media `m2`.
fn disjoint_edits(runtime: &mut Runtime) -> String {
    let id = propose(
        runtime,
        "add-title",
        "output overlay t1 kind=title start=0 dur=705600000 text=\"Opening\"",
    );
    edit(runtime, "relink-m2", "media relink m2 path=\"b_v2.mov\"");
    id
}

#[test]
fn a_proposal_whose_target_changed_is_refused_by_name_and_stays() {
    let project = Project::new("forward-refused");
    let mut runtime = project.open();
    let id = propose(
        &mut runtime,
        "relink-mine",
        "media relink m2 path=\"b_mine.mov\"",
    );
    edit(
        &mut runtime,
        "relink-other",
        "media relink m2 path=\"b_other.mov\"",
    );
    let before = runtime.snapshot();
    let records = runtime.journal_sequence;
    let error = runtime.forward_proposal("forward-1", 1, &id).unwrap_err();
    assert_eq!(error.code.as_str(), "PROPOSAL_NOT_FORWARDED");
    assert!(
        error
            .message
            .contains("1:1: media `m2` has changed since this was proposed"),
        "{}",
        error.message
    );
    let after = runtime.snapshot();
    assert_eq!(after.proposals, before.proposals);
    assert_eq!(after.proposals[0].proposal_id, id);
    assert_eq!(after.proposals[0].freshness, ProposalFreshness::Stale);
    assert_eq!(after.document, before.document);
    assert_eq!(runtime.journal_sequence, records, "nothing was recorded");
    // It can still be revised, or brought forward once the media is as it was.
    runtime.undo_request("ui", "undo-relink", 1).unwrap();
    let forwarded = runtime.forward_proposal("forward-2", 2, &id).unwrap();
    assert_eq!(forwarded.proposals[0].version, 2);
    assert_eq!(
        forwarded.proposals[0].script,
        "media relink m2 path=\"b_mine.mov\"\n"
    );
}

#[test]
fn a_forwarded_proposal_is_the_same_after_a_restart() {
    let project = Project::new("forward-restart");
    let mut runtime = project.open();
    let v1 = disjoint_edits(&mut runtime);
    // Stale across a restart: the journal says what the project was.
    drop(runtime);
    let mut runtime = project.open();
    assert!(runtime.state.bases.contains_key(&0));
    let forwarded = runtime.forward_proposal("forward-1", 1, &v1).unwrap();
    drop(runtime);
    let mut runtime = project.open();
    let reopened = runtime.snapshot();
    assert_eq!(reopened.proposals, forwarded.proposals);
    assert_eq!(reopened.document, forwarded.document);
    assert_eq!(reopened.revision, forwarded.revision);
    assert!(runtime.state.bases.is_empty());
    // And it is accepted there as it would have been.
    let v2 = reopened.proposals[0].proposal_id.clone();
    let accepted = runtime
        .accept_proposal(&v2, "ui", "accept-forwarded", 1)
        .unwrap();
    assert!(accepted.document.contains("path=\"b_v2.mov\""));
    assert!(accepted.document.contains("overlay t1 kind=title"));
    drop(runtime);
    assert_eq!(project.open().snapshot().document, accepted.document);
}
