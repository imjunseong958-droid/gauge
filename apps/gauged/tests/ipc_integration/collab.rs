//! Two people editing one shared project through real gauged daemons, a
//! bare repository standing in for GitHub, and the structural merge driver.

use gauge_collab::git;
use gauge_collab::scaffold::{self, NewProject, Template};
use gauge_runtime::RuntimeClient;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

/// What the tests give git, here and in the daemons: the person's global git
/// configuration kept out, and an author.
fn hermetic_env() -> &'static [(&'static str, OsString)] {
    static ENV: OnceLock<Vec<(&'static str, OsString)>> = OnceLock::new();
    ENV.get_or_init(|| {
        let empty = std::env::temp_dir().join("gauge-runtime-empty-gitconfig");
        fs::write(&empty, "").unwrap();
        vec![
            ("GIT_CONFIG_GLOBAL", empty.into_os_string()),
            ("GIT_CONFIG_NOSYSTEM", "1".into()),
            ("GIT_AUTHOR_NAME", "Test".into()),
            ("GIT_AUTHOR_EMAIL", "test@example.com".into()),
            ("GIT_COMMITTER_NAME", "Test".into()),
            ("GIT_COMMITTER_EMAIL", "test@example.com".into()),
        ]
    })
}

/// Give the git these tests run [`hermetic_env`].
fn hermetic() {
    for (name, value) in hermetic_env() {
        git::set_env(*name, value);
    }
}

fn root(label: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    // Short: the daemon's socket lives in the project folder.
    let root = std::env::temp_dir().join(format!("kc-{label}-{:x}", stamp % 0xffff_ffff));
    fs::create_dir_all(&root).unwrap();
    root
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn sh(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .envs(hermetic_env().iter().cloned())
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

struct Team {
    root: PathBuf,
    alice: PathBuf,
    bob: PathBuf,
}

impl Drop for Team {
    fn drop(&mut self) {
        // Removing the folders orphans the daemons, which then exit.
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn team(label: &str) -> Team {
    hermetic();
    let root = root(label);
    let remote = root.join("remote.git");
    fs::create_dir_all(&remote).unwrap();
    sh(&remote, &["init", "-q", "--bare", "-b", "main"]);
    let created = scaffold::create(
        &NewProject {
            name: "Film".into(),
            location: root.join("a"),
            template: Template::Standard,
            rate: Some("24".into()),
            git: true,
            remote: Some(remote.to_string_lossy().into_owned()),
            github: None,
        },
        gauge_model::Catalog::builtin(),
    )
    .unwrap();
    let bob = git::clone(&remote.to_string_lossy(), &root.join("b")).unwrap();
    Team {
        alice: created.path,
        bob,
        root,
    }
}

/// The project's gauged, started with what the tests give git, and with itself
/// as the merge driver.
fn daemon(directory: &Path) -> RuntimeClient {
    RuntimeClient::connect_or_spawn(directory, Some(Path::new(env!("CARGO_BIN_EXE_gauged"))))
        .expect("spawn gauged")
        .with_daemon_env(hermetic_env().iter().cloned())
        .with_daemon_env([("GAUGE_MERGE_DRIVER", env!("CARGO_BIN_EXE_gauged"))])
}

fn edit(client: &RuntimeClient, key: &str, script: &str) {
    let revision = client.get_state().unwrap().revision;
    client
        .apply_script_request("ui", key, script, revision)
        .unwrap();
}

/// Commit, merge what the remote has, and push, as the editor's sync does.
fn sync(directory: &Path, client: &RuntimeClient, key: &str) -> serde_json::Value {
    git::fetch(directory).unwrap();
    let (_, report) = client.collab_integrate("ui", key, None).unwrap();
    git::push(directory).unwrap();
    report
}

#[test]
fn edits_made_at_the_same_time_on_two_machines_both_survive_a_sync() {
    let team = team("both");
    let alice = daemon(&team.alice);
    let bob = daemon(&team.bob);

    edit(
        &alice,
        "a1",
        "media add intro path=\"intro.mov\" rate=24 dur=24f video=1920x1080",
    );
    let report = sync(&team.alice, &alice, "sync-a1");
    assert!(report["committed"].is_string(), "{report}");
    let message = sh(&team.alice, &["log", "-1", "--format=%B"]);
    assert!(message.contains("intro"), "{message}");

    // Bob added his own media before he saw Alice's.
    edit(
        &bob,
        "b1",
        "media add outro path=\"outro.mov\" rate=24 dur=24f video=1920x1080",
    );
    let report = sync(&team.bob, &bob, "sync-b1");
    assert_eq!(report["incoming"].as_array().unwrap().len(), 1, "{report}");
    assert_eq!(report["fastForward"], false);
    let state = bob.get_state().unwrap();
    assert!(
        state.document.contains("media intro "),
        "{}",
        state.document
    );
    assert!(
        state.document.contains("media outro "),
        "{}",
        state.document
    );
    assert!(
        !state.can_undo,
        "a sync that changed the project clears history"
    );
    assert_eq!(state.projection_status.as_str(), "current");
    assert!(!git::status(&team.bob).unwrap().changed);

    let report = sync(&team.alice, &alice, "sync-a2");
    assert_eq!(report["fastForward"], true, "{report}");
    let state = alice.get_state().unwrap();
    assert!(state.document.contains("media intro "));
    assert!(state.document.contains("media outro "));
    assert_eq!(
        fs::read_to_string(team.alice.join("project.gauge")).unwrap(),
        fs::read_to_string(team.bob.join("project.gauge")).unwrap()
    );
}

#[test]
fn layer_p_and_layer_e_edits_on_two_machines_merge_cleanly() {
    let team = team("world");
    let alice = daemon(&team.alice);
    let bob = daemon(&team.bob);
    edit(
        &alice,
        "a1",
        "world set frame=metric_y_up seconds=4\n  physics gravity=0,-9.81,0 substeps=4\n    sensor cam1 kind=camera pos=0,1.5,4 q=1,0,0,0\n  output\n    cut c1 observer=cam1 out=0 dur=1411200000 world=0",
    );
    sync(&team.alice, &alice, "sync-a1");
    sync(&team.bob, &bob, "sync-b1");

    edit(
        &alice,
        "a2",
        "output optical_op grade1 kind=kernel.fx op=map start=0 dur=1411200000",
    );
    sync(&team.alice, &alice, "sync-a2");
    // Bob adds a title overlay before seeing Alice's optical grade op.
    edit(
        &bob,
        "b2",
        "output overlay title1 kind=title start=0 dur=705600000 text=\"Scene 1\"",
    );
    let report = sync(&team.bob, &bob, "sync-b2");
    assert_eq!(report["conflicts"], serde_json::json!([]), "{report}");
    let document = bob.get_state().unwrap().document;
    assert!(document.contains("optical_op grade1 "), "{document}");
    assert!(document.contains("overlay title1 "), "{document}");
}

#[test]
fn a_sync_with_nothing_new_changes_nothing() {
    let team = team("idle");
    let alice = daemon(&team.alice);
    let before = alice.get_state().unwrap();
    let report = sync(&team.alice, &alice, "idle-1");
    assert!(report["committed"].is_null(), "{report}");
    let after = alice.get_state().unwrap();
    assert_eq!(before.revision, after.revision);
    // The same request again replays its receipt.
    let (_, replayed) = alice.collab_integrate("ui", "idle-1", None).unwrap();
    assert!(replayed.is_object());
}

/// What git refuses, gauged passes on to its client under the name gauge-collab gives it.
#[test]
fn a_sync_of_a_folder_that_is_no_repository_is_refused_by_gits_name() {
    let folder = root("norepo");
    let client = daemon(&folder);
    let answered = client.collab_integrate("ui", "norepo-1", None);
    // Before anything is asserted: removing the folder orphans the daemon, which then exits.
    let _ = fs::remove_dir_all(&folder);
    let error = answered.unwrap_err();
    assert_eq!(error.code.as_str(), "NOT_A_REPOSITORY", "{error:?}");
}

#[test]
fn a_hand_edited_project_file_is_not_synced_until_it_is_settled() {
    let team = team("hand");
    let alice = daemon(&team.alice);
    alice.get_state().unwrap();
    let path = team.alice.join("project.gauge");
    let text = fs::read_to_string(&path).unwrap();
    fs::write(&path, format!("{text}\n# edited by hand\n  ")).unwrap();
    fs::write(&path, text.replace("name=\"Film\"", "name=\"Hand\"")).unwrap();
    let error = alice.collab_integrate("ui", "hand-1", None).unwrap_err();
    assert_eq!(error.code.as_str(), "PROJECTION_DIVERGED");
    let revision = alice.get_state().unwrap().revision;
    let state = alice
        .import_projection_request("ui", "hand-load", revision)
        .unwrap();
    assert!(state.document.contains("name=\"Hand\""));
    alice
        .collab_integrate("ui", "hand-2", Some("Rename"))
        .unwrap();
    assert_eq!(sh(&team.alice, &["log", "-1", "--format=%s"]), "Rename");
}

#[test]
fn branches_hold_their_own_edits() {
    let team = team("branch");
    let alice = daemon(&team.alice);
    let (state, report) = alice
        .collab_switch("ui", "to-color", "alice/color", true, None)
        .unwrap();
    assert_eq!(report["branch"], "alice/color");
    let base_revision = state.revision;
    edit(
        &alice,
        "c1",
        "output overlay grade kind=title start=0 dur=705600000 text=\"grade\"",
    );
    let (state, report) = alice
        .collab_switch("ui", "to-main", "main", false, None)
        .unwrap();
    assert!(report["committed"].is_string(), "{report}");
    assert!(!state.document.contains("overlay grade "));
    assert!(state.revision > base_revision);
    let (state, _) = alice
        .collab_switch("ui", "back", "alice/color", false, None)
        .unwrap();
    assert!(state.document.contains("overlay grade "));
    assert_eq!(git::branch(&team.alice).as_deref(), Some("alice/color"));
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn gauged_merges_project_documents_as_git_asks() {
    hermetic();
    let root = root("driver");
    let base =
        "gauge 1\nproject name=\"P\"\n\nsequence s1 name=\"P\" rate=24 size=1920x1080 audio=48000\n  world seconds=4\n    output\n";
    let ours = format!(
        "{base}      overlay m1 kind=title start=0 dur=705600000 rect=0,0,1,1 text=\"m1\"\n"
    );
    let theirs = format!(
        "{base}      overlay m2 kind=title start=705600000 dur=705600000 rect=0,0,1,1 text=\"m2\"\n"
    );
    for (name, text) in [
        ("base", base),
        ("ours", ours.as_str()),
        ("theirs", theirs.as_str()),
    ] {
        fs::write(root.join(name), text).unwrap();
    }
    let status = Command::new(env!("CARGO_BIN_EXE_gauged"))
        .envs(hermetic_env().iter().cloned())
        .current_dir(&root)
        .args(["merge-driver", "base", "ours", "theirs", "project.gauge"])
        .status()
        .unwrap();
    assert!(status.success());
    let merged = fs::read_to_string(root.join("ours")).unwrap();
    assert!(merged.contains("overlay m1 "), "{merged}");
    assert!(merged.contains("overlay m2 "), "{merged}");
    fs::write(root.join("broken"), "not a gauge document").unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_gauged"))
        .envs(hermetic_env().iter().cloned())
        .current_dir(&root)
        .args(["merge-driver", "base", "broken", "theirs"])
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(1));
    let _ = fs::remove_dir_all(&root);
}
