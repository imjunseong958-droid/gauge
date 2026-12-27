//! Shared projects through the editor's bridge with real gauged daemons: a
//! project started from a preset by the launcher.
//!
//! These need Unix sockets (gauged), git, and ffmpeg for the media parts.

use gauge_bridge::{preset_inspect, project_inspect, Task, TaskDone, TaskStatus};
use gauge_model::Catalog;
use gauge_runtime::RuntimeClient;
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn gauged() -> PathBuf {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/gauged");
    assert!(
        path.is_file(),
        "build gauged first: cargo build -p gauged --bin gauged"
    );
    path
}

/// Set in the process [`hermetic`] starts a test in.
const HERMETIC: &str = "GAUGE_BRIDGE_SHARING_HERMETIC";

/// Keep the person's git configuration and Gauge account out of the tests: `test` runs again
/// in a process of its own, this binary started for it alone, with a home and a git
/// configuration of the tests' own in its environment. The bridge reads the home in many
/// places (the Gauge account, the models, the caches) and the gauged and git it starts read
/// both, so the environment it starts with is what reaches them all. True in that process,
/// where the test goes on; false in this one, once the test has passed there.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn hermetic(test: &str) -> bool {
    if std::env::var_os(HERMETIC).is_some() {
        return true;
    }
    let home = std::env::temp_dir().join("gauge-bridge-sharing-home");
    fs::create_dir_all(&home).unwrap();
    let empty = home.join("gitconfig");
    fs::write(&empty, "").unwrap();
    let out = Command::new(std::env::current_exe().unwrap())
        .args([&format!("sharing::{test}"), "--exact", "--include-ignored"])
        .env(HERMETIC, "1")
        .env("HOME", &home)
        .env("GIT_CONFIG_GLOBAL", &empty)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_AUTHOR_NAME", "Test")
        .env("GIT_AUTHOR_EMAIL", "test@example.com")
        .env("GIT_COMMITTER_NAME", "Test")
        .env("GIT_COMMITTER_EMAIL", "test@example.com")
        .output()
        .unwrap();
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && said.contains("test result: ok. 1 passed"),
        "{test}, in a process of its own:\n{said}"
    );
    false
}

/// A short folder: each daemon's socket lives in its project folder.
struct Root(PathBuf);

impl Root {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("kq-{label}-{:x}", stamp % 0xffff_ffff));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }
}

impl Drop for Root {
    fn drop(&mut self) {
        // Removing the folders orphans the daemons, which then exit.
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn sh(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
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

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn has_ffmpeg() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|out| out.status.success())
}

/// Three seconds of 24 fps picture.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn footage(path: &Path) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
        .arg("testsrc2=size=320x180:rate=24")
        .args([
            "-t",
            "3",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(path)
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
fn the_launcher_starts_a_shared_project_from_a_preset() {
    if !has_ffmpeg() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }
    if !hermetic("the_launcher_starts_a_shared_project_from_a_preset") {
        return;
    }
    let root = Root::new("preset");
    let shot = root.0.join("footage/shot.mp4");
    footage(&shot);
    let program = gauge_runtime::parse_document(
        "gauge 1\nproject name=\"Source\"\n\
         media m1 path=\"/elsewhere/a.mov\" rate=24 dur=96f video=320x180\n\
         media m2 path=\"/elsewhere/b.mov\" rate=24 dur=96f video=320x180\n\
         sequence s1 rate=24 size=320x180 audio=48000\n\
         \x20 world frame=metric_y_up seconds=4\n\
         \x20   physics\n\
         \x20     media_source bg1 kind=backdrop_plate media=m1 start=0 dur=1411200000\n\
         \x20     media_source bg2 kind=backdrop_plate media=m2 start=1411200000 dur=705600000\n\
         \x20   output\n\
         \x20     cut c1 observer=cam_main out=0 dur=2116800000 world=0\n\
         \x20     overlay t1 kind=subtitle stage=post_grade start=0 dur=705600000 text=\"Hello\"\n",
    )
    .unwrap();
    let sequence = program.sequences[0].id.clone();
    let document =
        gauge_lang::preset::export(&program, Catalog::builtin(), &sequence, "Two Cuts").unwrap();
    let preset_path = root.0.join("Two Cuts.gpreset");
    fs::write(&preset_path, &document).unwrap();
    let slots: Vec<String> = gauge_lang::preset::parse(&document, Catalog::builtin())
        .unwrap()
        .pattern
        .media
        .iter()
        .map(|slot| slot.id.to_string())
        .collect();
    assert_eq!(slots.len(), 2);

    // The launcher shows which slots the file can fill.
    let inspected = preset_inspect(&preset_path, std::slice::from_ref(&shot)).unwrap();
    assert_eq!(inspected.name, "Two Cuts");
    assert_eq!(inspected.files[0].fits, slots, "{inspected:?}");
    assert!(inspected.files[0].video);

    let remote = root.0.join("remote.git");
    fs::create_dir_all(&remote).unwrap();
    sh(&remote, &["init", "-q", "--bare", "-b", "main"]);
    let request = json!({
        "type": "create", "name": "From Preset", "location": root.0.join("projects"),
        "template": "standard", "rate": "24", "git": true, "remote": remote,
        "gauged": gauged(),
        "preset": {"path": preset_path, "bindings": {
            slots[0].clone(): {"file": shot},
            slots[1].clone(): {"file": shot, "from": "2s"},
        }, "texts": {"t1": "Bonjour"}},
    });
    let task = Task::start(request);
    let deadline = Instant::now() + Duration::from_secs(90);
    let status = loop {
        let status = task.status();
        if !matches!(status, TaskStatus::Running { .. }) {
            break status;
        }
        assert!(
            Instant::now() < deadline,
            "the task did not finish: {status:?}"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    let TaskStatus::Done(TaskDone::Project(created)) = status else {
        panic!("{status:?}");
    };
    let project = created.path;
    assert!(project.join("presets/Two Cuts.gpreset").is_file());
    let copies: Vec<String> = fs::read_dir(project.join("media"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(copies.len(), 1, "one file fills both slots: {copies:?}");
    assert!(copies[0].starts_with("shot-") && copies[0].ends_with(".mp4"));

    let (_, document) = RuntimeClient::new(&project)
        .unwrap()
        .get_document(false)
        .unwrap();
    assert!(
        document.contains(&format!("path=\"media/{}\"", copies[0])),
        "{document}"
    );
    assert!(document.contains("text=\"Bonjour\""), "{document}");
    assert!(document.contains("name=\"Two Cuts\""), "{document}");
    let parsed = gauge_runtime::parse_document(&document).unwrap();
    let world = parsed.sequences[0].world.as_ref().expect("world present");
    let media_sources = world
        .physics
        .as_deref()
        .map_or(0, |p| p.media_sources.len());
    let overlays = world.output.as_deref().map_or(0, |o| o.overlays.len());
    assert_eq!(
        media_sources + overlays,
        3,
        "the pattern populated Layer-P media_sources and Layer-E overlay: {document}"
    );

    assert_eq!(
        sh(&project, &["log", "-1", "--format=%s"]),
        "Start from preset Two Cuts"
    );
    assert_eq!(
        sh(&remote, &["log", "-1", "--format=%s", "main"]),
        "Start from preset Two Cuts"
    );
    assert_eq!(sh(&project, &["status", "--porcelain"]), "");

    let inspected = project_inspect(&project);
    assert!(inspected.repository);
    assert_eq!(inspected.presets, 1);
    assert_eq!(inspected.name, "From Preset");
}
