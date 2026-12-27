//! What the editor's review and delivery screens ask of gauged, over the
//! real socket (or named pipe) and from more than one client: proposals
//! waiting side by side and a revised version, the render jobs kept for
//! the queue, and titles placed by the generator insert op on a sequence
//! whose frame rate was set while it was empty.

use gauge_runtime::{
    Author, AuthorKind, EditOp, RenderQuality, RuntimeClient, StartRenderOptions, StateSnapshot,
};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// A project folder with a running gauged, both gone when the test ends.
struct Project {
    directory: PathBuf,
    daemon: Child,
}

impl Project {
    fn new(label: &str, document: Option<&str>) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!("gauged-review-{label}-{stamp}"));
        fs::create_dir_all(&directory).unwrap();
        if let Some(document) = document {
            fs::write(directory.join("project.gauge"), document).unwrap();
        }
        #[expect(
            clippy::disallowed_methods,
            reason = "gauged under test, killed and waited on when the test ends"
        )]
        let daemon = Command::new(env!("CARGO_BIN_EXE_gauged"))
            .arg("--dir")
            .arg(&directory)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn gauged");
        let project = Self { directory, daemon };
        let client = project.client();
        // A busy Windows runner takes more than five seconds to start several at once.
        for _ in 0..1500 {
            if client.get_state().is_ok() {
                return project;
            }
            thread::sleep(Duration::from_millis(20));
        }
        panic!("gauged did not become ready for {:?}", project.directory);
    }

    fn client(&self) -> RuntimeClient {
        RuntimeClient::new(&self.directory).unwrap()
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = self.daemon.kill();
        let _ = self.daemon.wait();
        let _ = fs::remove_dir_all(&self.directory);
    }
}

/// Two seconds of a Layer-P/E world, so renders need no external media.
const SOLID: &str = "gauge 1\nproject name=\"Queue\"\n\
    media m1 path=\"a.mov\" rate=24 dur=00:01:00:00 video=64x36\n\
    media m2 path=\"b.mov\" rate=24 dur=00:01:00:00 video=64x36\n\
    sequence s1 rate=24 size=64x36 audio=48000\n\
    \x20 world frame=metric_y_up seconds=2\n\
    \x20   physics gravity=0,-9.81,0 substeps=2\n\
    \x20     body box1 mass=1 static=true pos=0,0,0 q=1,0,0,0 shape=\"box:0.5,0.5,0.5\" color=0.2,0.4,0.6\n\
    \x20     sensor cam1 kind=camera pos=0,0,3 q=1,0,0,0\n\
    \x20   output\n\
    \x20     cut c1 observer=cam1 out=0 dur=1411200000 world=0\n";

fn ops(value: serde_json::Value) -> Vec<EditOp> {
    serde_json::from_value(value).unwrap()
}

fn pending(state: &StateSnapshot) -> Vec<&gauge_runtime::ProposalEntry> {
    state
        .proposals
        .iter()
        .filter(|entry| entry.status.as_str() == "pending")
        .collect()
}

fn agent() -> Author {
    Author {
        id: Some("codex".into()),
        ..Author::new(AuthorKind::Mcp, "Codex")
    }
}

#[test]
fn proposals_from_two_clients_wait_side_by_side_and_a_revise_makes_version_two() {
    let project = Project::new("proposals", Some(SOLID));
    let (editor, mcp) = (project.client(), project.client());
    let base = editor.get_state().unwrap().revision;
    let gauge = editor
        .stage_script_proposal_by(
            "gauge",
            base,
            "output overlay ov_one kind=title start=705600000 dur=705600000 text=\"one\"",
            None,
            &Author::gauge(),
            None,
        )
        .unwrap()
        .proposals[0]
        .proposal_id
        .clone();
    let theirs = mcp
        .stage_script_proposal_by(
            "agent",
            base,
            "output overlay ov_two kind=title start=705600000 dur=705600000 text=\"two\"",
            None,
            &agent(),
            None,
        )
        .unwrap()
        .proposals[0]
        .proposal_id
        .clone();
    let both = editor.get_state().unwrap();
    assert_eq!(pending(&both).len(), 2, "{:#?}", both.proposals);
    // Newest first, each with its author.
    assert_eq!(both.proposals[0].proposal_id, theirs);
    assert_eq!(both.proposals[0].author, agent());
    assert_eq!(both.proposals[1].author, Author::gauge());

    // Accepting one makes the other stale for every client.
    let accepted = editor
        .accept_proposal(&gauge, "ui", "accept-gauge", both.revision)
        .unwrap();
    assert_eq!(accepted.revision, both.revision + 1);
    let seen = mcp.get_state().unwrap();
    let stale = seen
        .proposals
        .iter()
        .find(|entry| entry.proposal_id == theirs)
        .unwrap();
    assert_eq!(stale.status.as_str(), "pending");
    assert_eq!(stale.freshness, gauge_runtime::ProposalFreshness::Stale);
    // A stale proposal cannot be accepted until it is revised.
    assert!(editor
        .accept_proposal(&theirs, "ui", "accept-stale", seen.revision)
        .is_err());

    // The revise is version 2 on the new revision, and keeps version 1.
    let revised = mcp
        .stage_script_proposal_by(
            "agent-2",
            seen.revision,
            "output overlay ov_two kind=title start=705600000 dur=705600000 text=\"two, again\"",
            None,
            &agent(),
            Some(&theirs),
        )
        .unwrap();
    let v2 = revised
        .proposals
        .iter()
        .find(|entry| entry.supersedes.as_deref() == Some(theirs.as_str()))
        .expect("version 2");
    assert_eq!(v2.version, 2);
    assert_eq!(v2.freshness, gauge_runtime::ProposalFreshness::Current);
    let versions: Vec<(u32, &str)> = v2
        .versions
        .iter()
        .map(|version| (version.version, version.proposal_id.as_str()))
        .collect();
    assert_eq!(
        versions,
        [(1, theirs.as_str()), (2, v2.proposal_id.as_str())]
    );
    assert!(!pending(&revised)
        .iter()
        .any(|entry| entry.proposal_id == theirs));
    let after = editor
        .accept_proposal(&v2.proposal_id, "ui", "accept-v2", revised.revision)
        .unwrap();
    assert!(after.document.contains("two, again"), "{}", after.document);
}

#[test]
fn a_stale_proposal_is_brought_forward_by_either_client_or_refused_by_name() {
    let project = Project::new("forward", Some(SOLID));
    let (editor, mcp) = (project.client(), project.client());
    let base = editor.get_state().unwrap().revision;
    // The agent proposes adding a second cut on `s1`.
    let theirs = mcp
        .stage_script_proposal_by(
            "agent",
            base,
            "output overlay ov2 kind=title start=0 dur=705600000 text=\"Agent\"",
            None,
            &agent(),
            None,
        )
        .unwrap()
        .proposals[0]
        .proposal_id
        .clone();
    // The person relinks an unrelated media `m2`, leaving `s1` untouched.
    let moved = editor
        .apply_script_request("ui", "relink-m2", "media relink m2 path=\"b_v2.mov\"", base)
        .unwrap();
    let refused = editor
        .accept_proposal(&theirs, "ui", "accept-stale", moved.revision)
        .unwrap_err();
    assert!(
        refused.message.contains("bring it forward"),
        "{}",
        refused.message
    );
    // The editor brings the agent's proposal forward; the agent sees it.
    let forwarded = editor
        .forward_proposal("forward", moved.revision, &theirs)
        .unwrap();
    let seen = mcp.get_state().unwrap();
    assert_eq!(seen.proposals, forwarded.proposals);
    let v2 = &seen.proposals[0];
    assert_eq!(
        (v2.version, v2.supersedes.as_deref()),
        (2, Some(theirs.as_str()))
    );
    assert_eq!(v2.freshness, gauge_runtime::ProposalFreshness::Current);
    assert_eq!(v2.author, agent());
    assert!(v2.script.contains("overlay ov2"), "{}", v2.script);

    // Changed since on `s1`, forwarding stops and names `sequence s1`, leaving the proposal waiting.
    let changed = editor
        .apply_script_request(
            "ui",
            "edit-s1",
            "sequence set s1 name=\"Renamed\"",
            moved.revision,
        )
        .unwrap();
    let error = mcp
        .forward_proposal("forward-again", changed.revision, &v2.proposal_id)
        .unwrap_err();
    assert_eq!(error.code.as_str(), "PROPOSAL_NOT_FORWARDED");
    assert!(error.message.contains("sequence `s1`"), "{}", error.message);
    let after = editor.get_state().unwrap();
    assert_eq!(after.proposals[0].proposal_id, v2.proposal_id);
    assert_eq!(
        after.proposals[0].freshness,
        gauge_runtime::ProposalFreshness::Stale
    );
}

#[test]
fn the_render_queue_keeps_the_newest_finished_jobs_for_every_client() {
    let project = Project::new("queue", Some(SOLID));
    let (editor, other) = (project.client(), project.client());
    let start = |number: usize| {
        let options = StartRenderOptions {
            name: Some(format!("History {number}")),
            ..StartRenderOptions::new(RenderQuality::Full)
        };
        editor.start_render_with(&options).unwrap().0.job_id
    };
    for number in 0..52 {
        let job = start(number);
        assert_eq!(
            editor.cancel_render(&job).unwrap().status.as_str(),
            "cancelled"
        );
    }
    // gauged trims the finished jobs as it queues one: the newest 50 stay,
    // oldest first, then the queued one, for any client that asks.
    let waiting = start(52);
    let jobs = other.list_renders().unwrap();
    let finished: Vec<&str> = jobs
        .iter()
        .filter(|job| job.status.as_str() != "queued" && job.status.as_str() != "running")
        .map(|job| job.name.as_deref().unwrap_or(""))
        .collect();
    let expected: Vec<String> = (2..52).map(|number| format!("History {number}")).collect();
    assert_eq!(finished, expected);
    let last = jobs.last().unwrap();
    assert_eq!(
        (last.job_id.as_str(), last.status.as_str()),
        (waiting.as_str(), "queued")
    );
    assert_eq!(
        last.quality.as_ref().map(|name| name.as_str()),
        Some("full")
    );
    assert_eq!(last.codec.as_ref().map(|name| name.as_str()), Some("h264"));
    other.cancel_render(&waiting).unwrap();
}

fn fps(state: &StateSnapshot) -> f64 {
    state.timeline["fps"].as_f64().unwrap()
}

#[test]
fn titles_go_in_as_generators_once_the_empty_sequences_rate_is_set() {
    let project = Project::new("titles", None);
    let client = project.client();
    let empty = client.get_state().unwrap();
    let spot = client
        .apply_ops_request(
            "ui",
            "rate",
            ops(json!([{"op": "set-sequence", "rate": {"num": 25, "den": 1}, "width": 640, "height": 360}])),
            empty.revision,
        )
        .unwrap();
    assert_eq!(fps(&spot), 25.0);
    assert!(
        spot.document.contains("rate=25 size=640x360"),
        "{}",
        spot.document
    );
    let titled = client
        .apply_ops_request(
            "ui",
            "title",
            ops(json!([
                {"op": "output-cut-set", "id": "cut1", "observerId": "cam0", "outStart": 0.0, "duration": 3.0, "worldStart": 0.0},
                {"op": "output-overlay-set", "id": "ov1", "kind": "title", "stage": "post_grade", "start": 0.0, "duration": 2.0, "text": "Atlas"}
            ])),
            spot.revision,
        )
        .unwrap();
    assert!(
        titled.document.contains("cut cut1") && titled.document.contains("overlay ov1"),
        "{}",
        titled.document
    );
    assert!((titled.duration - 3.0).abs() < 1e-9, "{}", titled.duration);
    // With world/output content in it, the rate stays, and nothing changes.
    let refused = client
        .apply_ops_request(
            "ui",
            "rate-again",
            ops(json!([{"op": "set-sequence", "rate": "29.97"}])),
            titled.revision,
        )
        .unwrap_err();
    assert!(
        refused.message.ends_with(gauge_runtime::RATE_NEEDS_EMPTY),
        "{refused:?}"
    );
    let kept = client.get_state().unwrap();
    assert_eq!((kept.revision, fps(&kept)), (titled.revision, 25.0));
    assert_eq!(kept.document, titled.document);
    // A project file that says the same opens the same in a new gauged.
    let reopened = Project::new("titles-again", Some(&kept.document));
    let state = reopened.client().get_state().unwrap();
    assert_eq!(state.document, kept.document);
    assert_eq!(fps(&state), 25.0);
}
