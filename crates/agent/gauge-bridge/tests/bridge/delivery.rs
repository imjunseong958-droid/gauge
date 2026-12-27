//! Delivery through the editor's bridge and a real gauged: the render queue
//! with a ProRes master and one that is refused, captions beside it and
//! captions that fail.
//!
//! Needs gauged built beside this test (`cargo build -p gauged --bin
//! gauged`) and FFmpeg; without FFmpeg it says so and passes.

use gauge_bridge::Bridge;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn gauged() -> PathBuf {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/debug")
        .join(format!("gauged{}", std::env::consts::EXE_SUFFIX));
    assert!(
        path.is_file(),
        "build gauged first: cargo build -p gauged --bin gauged"
    );
    path
}

fn ffmpeg() -> String {
    std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".into())
}

/// A project folder, removed at the end, which ends its daemon.
struct Project(PathBuf);

impl Project {
    fn new(tag: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!("kq-{tag}-{:x}", stamp % 0xffff_ffff));
        fs::create_dir_all(&directory).unwrap();
        Self(directory)
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Editor {
    bridge: Bridge,
    events: Vec<Value>,
    /// After the bridge, to be let go after it.
    _settles: crate::Settles,
}

impl Editor {
    fn open(directory: &Path) -> Self {
        Self {
            bridge: Bridge::open(directory, &gauged()),
            events: Vec::new(),
            _settles: crate::Settles,
        }
    }

    fn send(&mut self, command: Value) -> bool {
        crate::send(&mut self.bridge, &command)
    }

    /// The next event that `matches`, among those not yet taken.
    fn expect(&mut self, what: &str, matches: impl Fn(&Value) -> bool) -> Value {
        if let Some(index) = self.events.iter().position(&matches) {
            return self.events.remove(index);
        }
        let deadline = Instant::now() + Duration::from_secs(90);
        while Instant::now() < deadline {
            let Some(event) = crate::poll(&mut self.bridge) else {
                std::thread::sleep(Duration::from_millis(20));
                continue;
            };
            if matches(&event) {
                return event;
            }
            self.events.push(event);
        }
        let recent = &self.events[self.events.len().saturating_sub(12)..];
        panic!("no event for {what}; recent events: {recent:#?}");
    }
}

/// Two seconds of picture that cuts from dark grey to light grey at 1 s,
/// under a tone that starts after half a second of silence.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn media(path: &Path) -> bool {
    Command::new(ffmpeg())
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "color=0x202020:s=160x90:r=24:d=1"])
        .args(["-f", "lavfi", "-i", "color=0xd0d0d0:s=160x90:r=24:d=1"])
        .args(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=0.5"])
        .args(["-f", "lavfi", "-i", "sine=f=440:r=48000:d=1.5"])
        .args([
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v];[2:a][3:a]concat=n=2:v=0:a=1,aformat=channel_layouts=stereo[a]",
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
        ])
        .arg(path)
        .status()
        .is_ok_and(|status| status.success())
}

#[test]
fn a_master_renders_in_the_queue_and_its_paperwork_follows() {
    let project = Project::new("deliver");
    fs::create_dir_all(project.0.join("media")).unwrap();
    if !media(&project.0.join("media/tone.mp4")) {
        eprintln!("skipping: FFmpeg could not make the test media");
        return;
    }
    fs::write(
        project.0.join("project.gauge"),
        "gauge 1\nproject name=\"Deliver\"\n\
         media m1 path=\"media/tone.mp4\" rate=24 dur=48f video=160x90 audio=2ch@48000\n\
         sequence s1 rate=24 size=160x90 audio=48000\n\
         \x20 world frame=metric_y_up seconds=2\n\
         \x20   physics\n\
         \x20     sensor cam0 kind=camera pos=0,0,0 q=1,0,0,0\n\
         \x20     media_source v1 kind=backdrop_plate media=m1 start=0 dur=1411200000\n\
         \x20     media_source a1 kind=audio_bed media=m1 start=0 dur=1411200000\n\
         \x20   output\n\
         \x20     cut c1 observer=cam0 out=0 dur=705600000 world=0\n\
         \x20     cut c2 observer=cam0 out=705600000 dur=705600000 world=705600000\n\
         \x20     optical_op g1 kind=grade.basic params=\"{\\\"p0\\\":0.3}\"\n\
         \x20     overlay t1 kind=subtitle start=0 dur=705600000 text=\"Hello there\"\n",
    )
    .unwrap();
    let mut editor = Editor::open(&project.0);
    editor.expect("gauged to be ready", |event| {
        event["type"] == "connection" && event["status"] == "ready"
    });

    // Three exports queue at once and render oldest first; the second is
    // cancelled before its turn or while it renders.
    assert!(editor.send(json!({"type": "export", "quality": "full", "name": "First"})));
    assert!(editor.send(json!({"type": "export", "quality": "full", "name": "Second"})));
    assert!(editor.send(json!({"type": "export", "quality": "master", "name": "Master"})));
    let first = editor.expect("the first queued", |event| {
        event["type"] == "export" && event["status"] == "queued" && event["name"] == "First"
    });
    let second = editor.expect("the second queued", |event| {
        event["type"] == "export" && event["status"] == "queued" && event["name"] == "Second"
    });
    let master = editor.expect("the master queued", |event| {
        event["type"] == "export" && event["status"] == "queued" && event["name"] == "Master"
    });
    assert_eq!(master["codec"], "prores_hq");
    assert!(
        master["path"].as_str().unwrap().ends_with("Master.mov"),
        "{master}"
    );
    assert!(editor.send(json!({"type": "export_cancel", "jobId": second["jobId"]})));
    editor.expect("the second cancelled", |event| {
        event["type"] == "export"
            && event["status"] == "cancelled"
            && event["jobId"] == second["jobId"]
    });
    let done = editor.expect("the first rendered", |event| {
        event["type"] == "export"
            && event["jobId"] == first["jobId"]
            && event["status"] != "running"
    });
    assert_eq!(done["status"], "completed", "{done}");
    assert!(Path::new(done["path"].as_str().unwrap()).is_file());
    let mastered = editor.expect("the master rendered", |event| {
        event["type"] == "export"
            && event["jobId"] == master["jobId"]
            && event["status"] != "running"
            && event["status"] != "queued"
    });
    assert_eq!(mastered["status"], "completed", "{mastered}");
    let master_file = PathBuf::from(mastered["path"].as_str().unwrap());
    assert!(master_file.is_file());
    assert!(editor.send(json!({"type": "render_queue"})));
    let queue = editor.expect("the queue", |event| {
        event["type"] == "render_queue"
            && event["jobs"].as_array().is_some_and(|jobs| {
                jobs.iter()
                    .any(|job| job["jobId"] == master["jobId"] && job["status"] == "completed")
            })
    });
    let statuses: Vec<(String, String)> = queue["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|job| {
            (
                job["name"].as_str().unwrap().to_owned(),
                job["status"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    assert_eq!(
        statuses,
        [
            ("First".to_owned(), "completed".to_owned()),
            ("Second".to_owned(), "cancelled".to_owned()),
            ("Master".to_owned(), "completed".to_owned())
        ]
    );

    // The paperwork goes beside the master.
    let folder = master_file.parent().unwrap().to_path_buf();
    assert!(editor.send(json!({"type": "export_captions", "format": "srt"})));
    let srt = editor.expect("the captions", |event| {
        event["type"] == "export" && event["kind"] == "captions"
    });
    assert_eq!(srt["status"], "completed", "{srt}");
    assert!(fs::read_to_string(folder.join("Master.srt"))
        .unwrap()
        .contains("Hello there"));
    // A picture track has no captions: the export fails, and says so.
    assert!(editor.send(json!({"type": "export_captions", "format": "srt", "track": "V1"})));
    let failed = editor.expect("captions of a picture track", |event| {
        event["type"] == "export" && event["kind"] == "captions" && event["status"] == "failed"
    });
    assert_eq!(failed["format"], "srt", "{failed}");
    assert!(
        failed["message"]
            .as_str()
            .is_some_and(|message| !message.is_empty()),
        "{failed}"
    );
    // A master is a .mov: asked for as an .mp4 it is refused, by the command's name.
    assert!(editor
        .send(json!({"type": "export", "quality": "master", "output": "deliveries/master.mp4"})));
    let refused = editor.expect("a master into an .mp4 refused", |event| {
        event["type"] == "error" && event["command"] == "export"
    });
    assert_eq!(refused["code"], "INVALID_RENDER_OUTPUT", "{refused}");
}
