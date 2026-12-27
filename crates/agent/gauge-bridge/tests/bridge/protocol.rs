//! What the other suites leave out, through the editor's bridge and a real
//! gauged: the meter while a -23 dBFS tone plays and when the program ends,
//! keyframes kept across a gauged restart, proposals
//! waiting side by side and a revised version, and a proposal previewed in place
//! of the program.
//!
//! Needs gauged built beside this test (`cargo build -p gauged --bin
//! gauged`) and FFmpeg; the tests that need media say so and pass without
//! FFmpeg.

use gauge_bridge::Bridge;
use gauge_runtime::{Author, AuthorKind, RuntimeClient};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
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

/// gauged for a project, started here so the test can stop it.
struct Daemon(Child);

impl Daemon {
    fn start(directory: &Path) -> Self {
        #[expect(
            clippy::disallowed_methods,
            reason = "gauged under test, killed and waited on when the test ends"
        )]
        let child = Command::new(gauged())
            .arg("--dir")
            .arg(directory)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn gauged");
        let daemon = Self(child);
        let client = RuntimeClient::new(directory).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while client.get_state().is_err() {
            assert!(Instant::now() < deadline, "gauged did not open its socket");
            std::thread::sleep(Duration::from_millis(20));
        }
        daemon
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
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

    fn send(&mut self, command: Value) {
        assert!(crate::send(&mut self.bridge, &command), "{command}");
    }

    fn poll(&mut self) -> Option<Value> {
        crate::poll(&mut self.bridge)
    }

    /// The next event that `matches`, among those not yet taken.
    fn expect(&mut self, what: &str, matches: impl Fn(&Value) -> bool) -> Value {
        if let Some(index) = self.events.iter().position(&matches) {
            return self.events.remove(index);
        }
        let deadline = Instant::now() + Duration::from_secs(120);
        while Instant::now() < deadline {
            match self.poll() {
                None => std::thread::sleep(Duration::from_millis(5)),
                Some(event) if matches(&event) => return event,
                Some(event) => self.events.push(event),
            }
        }
        let recent = &self.events[self.events.len().saturating_sub(12)..];
        panic!("no event for {what}; recent events: {recent:#?}");
    }

    /// The next state snapshot that `matches`.
    fn state(&mut self, what: &str, matches: impl Fn(&Value) -> bool) -> Value {
        self.expect(what, |event| {
            event["type"] == "state" && matches(&event["snapshot"])
        })["snapshot"]
            .clone()
    }

    /// Every event that matches over the next `seconds`.
    fn gather(&mut self, seconds: f64, matches: impl Fn(&Value) -> bool) -> Vec<Value> {
        let (mut taken, kept) = std::mem::take(&mut self.events)
            .into_iter()
            .partition(&matches);
        self.events = kept;
        let deadline = Instant::now() + Duration::from_secs_f64(seconds);
        while Instant::now() < deadline {
            match self.poll() {
                None => std::thread::sleep(Duration::from_millis(5)),
                Some(event) if matches(&event) => taken.push(event),
                Some(event) => self.events.push(event),
            }
        }
        taken
    }

    fn forget(&mut self, kind: &str) {
        self.events.retain(|event| event["type"] != kind);
    }

    /// The program's RGBA frame at `position`, and its size.
    fn frame_at(&mut self, position: f64) -> (Vec<u8>, u32, u32) {
        self.send(json!({"type": "seek", "position": position}));
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if let Some(event) = self.poll() {
                assert_ne!(event["type"], "error", "{event}");
                self.events.push(event);
            }
            if let Some(frame) = self
                .bridge
                .frame()
                .filter(|frame| (frame.time - position).abs() < 0.05)
            {
                assert_eq!(
                    frame.pixels.len(),
                    frame.width as usize * frame.height as usize * 4
                );
                return (frame.pixels.to_vec(), frame.width, frame.height);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("no frame at {position}");
    }

    /// The meter's readings and the clocks while the program plays for
    /// `seconds` from half a second in.
    fn play(&mut self, seconds: f64) -> (Vec<Value>, Vec<Value>) {
        self.forget("meter");
        self.forget("clock");
        self.send(json!({"type": "seek", "position": 0.5}));
        self.send(json!({"type": "play"}));
        // A busy machine may take a moment to start the sound.
        let first = self.expect("the first reading", |event| {
            event["type"] == "meter" && !event["peak"].is_null()
        });
        let mut events = vec![first];
        events.extend(self.gather(seconds, |event| {
            event["type"] == "meter" || event["type"] == "clock"
        }));
        self.send(json!({"type": "pause"}));
        self.expect("the meter cleared on pause", |event| {
            event["type"] == "meter" && event["peak"].is_null()
        });
        let (readings, clocks): (Vec<Value>, Vec<Value>) = events
            .into_iter()
            .filter(|event| event["type"] == "clock" || !event["peak"].is_null())
            .partition(|event| event["type"] == "meter");
        assert!(
            readings.len() >= 10,
            "{} readings in {seconds} s: {readings:?}; clocks: {clocks:?}",
            readings.len()
        );
        (readings, clocks)
    }
}

/// Four seconds of `picture` at 320x180 and 24 fps over stereo `sound`.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn media(path: &Path, picture: &str, sound: &str) -> bool {
    Command::new(ffmpeg())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg(format!("{picture}=size=320x180:rate=24:duration=4"))
        .args(["-f", "lavfi", "-i"])
        .arg(format!("{sound}:duration=4"))
        .args(["-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset"])
        .args([
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
        ])
        .arg("-shortest")
        .arg(path)
        .status()
        .is_ok_and(|status| status.success())
}

/// A 1 kHz tone at -23 dBFS in both channels (so -23 LUFS) on a1, under a
/// silent a2, with backdrop plate c1.
const TONE_PROJECT: &str = "gauge 1\nproject name=\"Tone\"\n\
    media m1 path=\"media/tone.mp4\" rate=24 dur=96f video=320x180 audio=2ch@48000\n\
    media m2 path=\"media/quiet.mp4\" rate=24 dur=96f video=320x180 audio=2ch@48000\n\
    sequence s1 rate=24 size=320x180 audio=48000\n\
    \x20 world seconds=4\n\
    \x20   physics\n\
    \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
    \x20     media_source c1 kind=backdrop_plate media=\"m1\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=2822400000\n\
    \x20     media_source a1 kind=audio_bed media=\"m1\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=2822400000\n\
    \x20     media_source a2 kind=audio_bed media=\"m2\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=2822400000\n\
    \x20   output\n\
    \x20     cut cut_0 observer=cam out=0 dur=2822400000 world=0\n";

/// The tone project, or `None` when FFmpeg cannot make its media.
fn tone_project(tag: &str) -> Option<Project> {
    let project = Project::new(tag);
    fs::create_dir_all(project.0.join("media")).unwrap();
    let tone = "aevalsrc=0.0707946*sin(2*PI*1000*t)|0.0707946*sin(2*PI*1000*t):c=stereo:s=48000";
    if !media(&project.0.join("media/tone.mp4"), "testsrc2", tone)
        || !media(
            &project.0.join("media/quiet.mp4"),
            "smptebars",
            "anullsrc=r=48000:cl=stereo",
        )
    {
        eprintln!("skipping: FFmpeg could not make the test media");
        return None;
    }
    fs::write(project.0.join("project.gauge"), TONE_PROJECT).unwrap();
    Some(project)
}

fn ready(editor: &mut Editor) {
    editor.expect("gauged to be ready", |event| {
        event["type"] == "connection" && event["status"] == "ready"
    });
}

fn loudest(reading: &Value, field: &str) -> f64 {
    reading[field]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .fold(f64::NEG_INFINITY, f64::max)
}

#[test]
fn the_meter_reads_a_tone_and_keys_hold_across_a_gauged_restart() {
    let Some(project) = tone_project("meter") else {
        return;
    };
    let mut daemon = Daemon::start(&project.0);
    let mut editor = Editor::open(&project.0);
    ready(&mut editor);
    let opened = editor.state("the project", |snapshot| {
        snapshot["document"].as_str().unwrap_or("").contains("a2")
    });
    // Volume applies after the meter: the speakers stay quiet.
    editor.send(json!({"type": "volume", "value": 0.0}));

    // The tone as played: -23 dBFS peaks, -26 dBFS RMS, -23 LUFS.
    let (readings, clocks) = editor.play(2.0);
    let settled = &readings[readings.len() / 2..];
    for reading in settled {
        let peak = loudest(reading, "peak");
        let rms = loudest(reading, "rms");
        assert!((-24.5..-21.5).contains(&peak), "{reading}");
        assert!((-27.5..-24.5).contains(&rms), "{reading}");
        if let Some(momentary) = reading["momentary"].as_f64() {
            assert!((momentary + 23.0).abs() < 1.5, "{reading}");
        }
    }
    assert!(settled.iter().any(|reading| reading["momentary"].is_f64()));
    assert!(readings.last().unwrap()["at"].as_f64() > readings[0]["at"].as_f64());
    assert!(!clocks.is_empty());
    assert!(
        clocks.iter().all(|clock| clock["dropped"].is_u64()),
        "{clocks:?}"
    );

    // Played to the end, the meter clears without a pause; played again from
    // there, the program starts over.
    editor.forget("meter");
    editor.send(json!({"type": "seek", "position": 3.4}));
    editor.send(json!({"type": "play"}));
    editor.expect("a reading near the end", |event| {
        event["type"] == "meter" && !event["peak"].is_null()
    });
    editor.expect("the meter cleared at the end", |event| {
        event["type"] == "meter" && event["peak"].is_null()
    });
    editor.forget("clock");
    editor.send(json!({"type": "play"}));
    editor.expect("the clock starting over", |event| {
        event["type"] == "clock" && event["position"].as_f64().is_some_and(|at| at < 1.0)
    });
    editor.send(json!({"type": "pause"}));

    // Edits set on the project by another client of gauged: persisted in snapshot document.
    RuntimeClient::new(&project.0)
        .unwrap()
        .apply_script_request(
            "ui",
            "keys",
            "output cut cut_0 observer=cam out=0 dur=2822400000 world=0 opacity=0.25",
            opened["revision"].as_u64().unwrap(),
        )
        .unwrap();
    let keyed = editor.state("the keys", |snapshot| {
        snapshot["revision"].as_u64() > opened["revision"].as_u64()
    });
    assert!(keyed["document"]
        .as_str()
        .unwrap_or("")
        .contains("opacity=0.25"));

    // gauged goes away and comes back: the edits come back from the project gauged wrote.
    drop(daemon);
    editor.expect("gauged gone", |event| {
        event["type"] == "connection" && event["status"] == "disconnected"
    });
    daemon = Daemon::start(&project.0);
    editor.forget("state");
    editor.send(json!({"type": "reconnect"}));
    ready(&mut editor);
    let reopened = editor.state("the project again", |snapshot| {
        snapshot["document"].as_str().unwrap_or("").contains("a2")
    });
    assert!(reopened["document"]
        .as_str()
        .unwrap_or("")
        .contains("opacity=0.25"));
    assert!(fs::read_to_string(project.0.join("project.gauge"))
        .unwrap()
        .contains("opacity=0.25"));
    drop(editor);
    drop(daemon);
}

fn proposal<'a>(snapshot: &'a Value, id: &str) -> Option<&'a Value> {
    snapshot["proposals"]
        .as_array()?
        .iter()
        .find(|entry| entry["proposalId"] == id)
}

fn pending(snapshot: &Value) -> usize {
    snapshot["proposals"].as_array().map_or(0, |entries| {
        entries
            .iter()
            .filter(|entry| entry["status"] == "pending")
            .count()
    })
}

#[test]
fn proposals_wait_side_by_side_and_one_previews_in_place_of_the_program() {
    let Some(project) = tone_project("proposals") else {
        return;
    };
    let mut editor = Editor::open(&project.0);
    ready(&mut editor);
    let client = RuntimeClient::new(&project.0).unwrap();
    let base = client.get_state().unwrap().revision;
    let agent = Author {
        id: Some("codex".into()),
        ..Author::new(AuthorKind::Mcp, "Codex")
    };
    let gauge = client
        .stage_script_proposal_by(
            "gauge-1",
            base,
            "output overlay ov_one kind=title start=705600000 dur=705600000 text=\"one\"",
            None,
            &Author::gauge(),
            None,
        )
        .unwrap();
    let gauge_id = gauge.proposals[0].proposal_id.clone();
    let staged = client
        .stage_script_proposal_by(
            "agent-1",
            base,
            "output overlay ov_two kind=title start=1411200000 dur=705600000 text=\"two\"",
            None,
            &agent,
            None,
        )
        .unwrap();
    let agent_id = staged.proposals[0].proposal_id.clone();
    assert_ne!(gauge_id, agent_id);
    let both = editor.state("two pending", |snapshot| pending(snapshot) == 2);
    assert_eq!(
        proposal(&both, &agent_id).unwrap()["author"]["name"],
        "Codex"
    );
    assert!(both["proposalTimelines"][&gauge_id].is_object());
    assert!(both["proposalTimelines"][&agent_id].is_object());

    // Accepting Gauge's proposal makes the other stale.
    editor.send(json!({"type": "accept", "proposalId": gauge_id, "revision": both["revision"]}));
    let accepted = editor.state("the accept", |snapshot| {
        snapshot["revision"].as_u64() > both["revision"].as_u64()
    });
    assert_eq!(
        proposal(&accepted, &gauge_id).unwrap()["status"],
        "accepted"
    );
    let stale = proposal(&accepted, &agent_id).unwrap();
    assert_eq!(stale["status"], "pending");
    assert_eq!(stale["freshness"], "stale");

    // The agent revises its stale proposal: version 2 on the new revision.
    client
        .stage_script_proposal_by(
            "agent-2",
            accepted["revision"].as_u64().unwrap(),
            "output overlay ov_two kind=title start=1411200000 dur=705600000 text=\"two, again\"",
            None,
            &agent,
            Some(&agent_id),
        )
        .unwrap();
    let revised = editor.state("version 2", |snapshot| {
        snapshot["proposals"].as_array().is_some_and(|entries| {
            entries
                .iter()
                .any(|entry| entry["supersedes"] == agent_id.as_str())
        })
    });
    let v2 = revised["proposals"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["supersedes"] == agent_id.as_str())
        .unwrap()
        .clone();
    assert_eq!(v2["version"], 2);
    assert_eq!(v2["freshness"], "current");
    let versions: Vec<&Value> = v2["versions"].as_array().unwrap().iter().collect();
    assert_eq!(versions.len(), 2);
    assert_eq!(versions[0]["proposalId"], agent_id.as_str());
    assert_eq!(versions[1]["proposalId"], v2["proposalId"]);
    let v2_id = v2["proposalId"].as_str().unwrap().to_owned();

    // Its preview plays in place of the program, until the editor leaves it.
    editor.forget("preview");
    editor.send(json!({"type": "preview", "proposalId": v2_id}));
    editor.expect("the preview rendering", |event| {
        event["type"] == "preview" && event["status"] == "running"
    });
    let shown = editor.expect("the preview shown", |event| {
        event["type"] == "preview"
            && (event["proposalId"] == v2_id.as_str() && event["status"] == "ready"
                || ["required", "failed"].contains(&event["status"].as_str().unwrap_or("")))
    });
    assert_eq!(shown["status"], "ready", "{shown}");
    assert_eq!(shown["proposalId"], v2_id.as_str());
    editor.forget("viewer_reset");
    editor.send(json!({"type": "preview_exit"}));
    editor.expect("the preview left", |event| {
        event["type"] == "preview" && event["status"] == "exited"
    });
    editor.expect("the program again", |event| event["type"] == "viewer_reset");

    // A range preview stopped while it renders, and a stop with none running.
    // The first preview's events are behind us: the `running` waited for
    // below is this render's.
    editor.forget("preview");
    editor.send(json!({"type": "preview", "start": 0.0, "duration": 4.0}));
    editor.expect("the range rendering", |event| {
        event["type"] == "preview" && event["status"] == "running"
    });
    editor.send(json!({"type": "preview_stop"}));
    editor.expect("the render stopped", |event| {
        event["type"] == "preview" && event["status"] == "stopped"
    });
    editor.send(json!({"type": "preview_stop"}));
    editor.expect("a stop with nothing running", |event| {
        event["type"] == "preview" && event["status"] == "stopped"
    });
}

#[test]
fn a_stale_proposal_is_brought_forward_or_refused_by_the_entity_that_changed() {
    let Some(project) = tone_project("forward") else {
        return;
    };
    fs::write(
        project.0.join("project.gauge"),
        "gauge 1\nproject name=\"Tone\"\n\
         media m1 path=\"media/tone.mp4\" rate=24 dur=96f video=320x180 audio=2ch@48000\n\
         media m2 path=\"media/quiet.mp4\" rate=24 dur=96f video=320x180 audio=2ch@48000\n\
         sequence s1 rate=24 size=320x180 audio=48000\n\
         \x20 world frame=metric_y_up seconds=4\n\
         \x20   physics\n\
         \x20     media_source bg kind=backdrop_plate media=m1 start=0 dur=2822400000\n\
         \x20     media_source bed kind=audio_bed media=m1 start=0 dur=2822400000\n\
         \x20   output\n\
         \x20     cut c1 observer=cam_main out=0 dur=2822400000 world=0\n",
    )
    .unwrap();
    let mut editor = Editor::open(&project.0);
    ready(&mut editor);
    let client = RuntimeClient::new(&project.0).unwrap();
    let base = client.get_state().unwrap().revision;
    let agent = Author {
        id: Some("codex".into()),
        ..Author::new(AuthorKind::Mcp, "Codex")
    };
    let staged = client
        .stage_script_proposal_by(
            "agent-1",
            base,
            "output overlay end kind=title start=2116800000 dur=705600000 text=\"end\"",
            None,
            &agent,
            None,
        )
        .unwrap();
    let v1 = staged.proposals[0].proposal_id.clone();
    // Relinking unrelated media `m2` leaves sequence `s1` untouched, so `forward` succeeds.
    client
        .apply_script_request(
            "ui",
            "relink-m2",
            "media relink m2 path=\"media/tone.mp4\"",
            base,
        )
        .unwrap();
    let stale = editor.state("the proposal gone stale", |snapshot| {
        proposal(snapshot, &v1).is_some_and(|entry| entry["freshness"] == "stale")
    });
    editor.send(json!({"type": "forward", "proposalId": v1, "revision": stale["revision"]}));
    let forwarded = editor.state("version 2", |snapshot| {
        snapshot["proposals"].as_array().is_some_and(|entries| {
            entries
                .iter()
                .any(|entry| entry["supersedes"] == v1.as_str())
        })
    });
    assert_eq!(
        forwarded["revision"], stale["revision"],
        "nothing is accepted"
    );
    let v2 = forwarded["proposals"][0].clone();
    assert_eq!(v2["version"], 2);
    assert_eq!(v2["freshness"], "current");
    assert_eq!(v2["author"]["name"], "Codex");
    assert!(
        v2["script"].as_str().unwrap_or("").contains("overlay end"),
        "{v2}"
    );
    let v2_id = v2["proposalId"].as_str().unwrap().to_owned();
    assert!(forwarded["proposalTimelines"][&v2_id].is_object());

    // Changing sequence `s1` makes forwarding refuse by name, leaving v2 waiting.
    client
        .apply_script_request(
            "ui",
            "rename-s1",
            "sequence set s1 name=\"Edited\"",
            forwarded["revision"].as_u64().unwrap(),
        )
        .unwrap();
    let cut = editor.state("stale again", |snapshot| {
        proposal(snapshot, &v2_id).is_some_and(|entry| entry["freshness"] == "stale")
    });
    editor.forget("error");
    editor.send(json!({"type": "forward", "proposalId": v2_id, "revision": cut["revision"]}));
    let refused = editor.expect("the refusal", |event| event["type"] == "error");
    assert_eq!(refused["command"], "forward");
    assert_eq!(refused["code"], "PROPOSAL_NOT_FORWARDED");
    let message = refused["message"].as_str().unwrap();
    assert!(
        message.contains("sequence `s1` has changed since this was proposed"),
        "{message}"
    );
    let after = client.get_state().unwrap();
    assert_eq!(after.proposals[0].proposal_id, v2_id);
    assert_eq!(after.proposals[0].version, 2);
}

/// The card's Reject, and Esc on the timeline, send the revision the editor
/// is at; a proposal made before it is rejected all the same, and nothing in
/// the program changes.
#[test]
fn a_stale_proposal_is_rejected_at_the_revision_the_editor_is_at() {
    let project = Project::new("reject");
    let mut editor = Editor::open(&project.0);
    ready(&mut editor);
    let client = RuntimeClient::new(&project.0).unwrap();
    let base = client.get_state().unwrap().revision;
    let staged = client
        .stage_script_proposal(
            "agent-1",
            base,
            "output overlay proposed kind=title start=0 dur=705600000 text=\"proposed\"",
            None,
        )
        .unwrap();
    let id = staged.proposals[0].proposal_id.clone();
    client
        .apply_script_request(
            "ui",
            "later",
            "output overlay later kind=title start=0 dur=705600000 text=\"later\"",
            base,
        )
        .unwrap();
    let stale = editor.state("the proposal gone stale", |snapshot| {
        proposal(snapshot, &id).is_some_and(|entry| entry["freshness"] == "stale")
    });
    assert_ne!(stale["revision"], base);
    editor.forget("error");
    editor.send(json!({"type": "reject", "proposalId": id, "revision": stale["revision"]}));
    let answer = editor.expect("the rejection", |event| {
        event["type"] == "error"
            || event["type"] == "state"
                && proposal(&event["snapshot"], &id)
                    .is_some_and(|entry| entry["status"] == "rejected")
    });
    assert_eq!(answer["type"], "state", "{answer}");
    let rejected = &answer["snapshot"];
    assert_eq!(rejected["revision"], stale["revision"]);
    assert_eq!(rejected["document"], stale["document"]);
    assert_eq!(pending(rejected), 0);
}

/// gauged as a bridge reaches it in a folder of its own (`front`): each request is passed on to
/// the gauged of another folder (`back`) and its answer back, changed as a test asks. It counts
/// what the bridge asks, and can make reading the project slow, serve the project as it was
/// read last until gauged has said it changed, hand over a document that does not read, or
/// answer `wait_change` as a gauged that does not know it.
#[cfg(unix)]
struct Gauged {
    ways: std::sync::Arc<Ways>,
    _daemon: Daemon,
    front: Project,
    back: Project,
}

/// How the stand-in gauged answers, and what it was asked.
#[cfg(unix)]
#[derive(Default)]
struct Ways {
    stop: std::sync::atomic::AtomicBool,
    /// How many changes more the test makes before a read of the project is answered:
    /// reading is that much slower than changing, whatever the machine. With 0, no slower.
    slower: std::sync::atomic::AtomicU64,
    /// How many changes the test has made.
    made: std::sync::atomic::AtomicU64,
    /// The project as it was read last is served until gauged says it changed.
    stale: std::sync::atomic::AtomicBool,
    /// The document read is not one.
    garbled: std::sync::atomic::AtomicBool,
    /// `wait_change` is refused so.
    refuse_wait: std::sync::Mutex<Option<gauge_runtime::ErrorCode>>,
    /// How many of each operation were asked.
    asked: std::sync::Mutex<std::collections::HashMap<String, usize>>,
    /// The project as read last, by what was asked.
    read: std::sync::Mutex<std::collections::HashMap<String, Value>>,
    /// The change gauged said last.
    change: std::sync::Mutex<Option<u64>>,
}

#[cfg(unix)]
impl Gauged {
    /// A project of one solid colour, its gauged, and the stand-in before it.
    fn start(tag: &str) -> Self {
        use std::os::unix::net::UnixListener;
        let back = Project::new(&format!("{tag}-back"));
        fs::write(
            back.0.join("project.gauge"),
            "gauge 1\nproject name=\"Stand-in\"\n\
             sequence s1 rate=24 size=320x180 audio=48000\n\
             \x20 world frame=metric_y_up seconds=2\n\
             \x20   physics gravity=0,-9.81,0 substeps=2\n\
             \x20     body g1 mass=1 static=true pos=0,0,0 q=1,0,0,0 shape=\"box:0.5,0.5,0.5\" color=0.5,0.5,0.5\n\
             \x20     sensor cam1 kind=camera pos=0,0,3 q=1,0,0,0\n\
             \x20   output\n\
             \x20     cut c1 observer=cam1 out=0 dur=1411200000 world=0\n",
        )
        .unwrap();
        let daemon = Daemon::start(&back.0);
        let front = Project::new(&format!("{tag}-front"));
        let listener = UnixListener::bind(front.0.join(".gauged.sock")).unwrap();
        listener.set_nonblocking(true).unwrap();
        let ways = std::sync::Arc::new(Ways::default());
        let (serving, to) = (ways.clone(), back.0.join(".gauged.sock"));
        std::thread::spawn(move || {
            while !serving.stop.load(std::sync::atomic::Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        stream.set_nonblocking(false).unwrap();
                        let (ways, to) = (serving.clone(), to.clone());
                        std::thread::spawn(move || pass(stream, &to, &ways));
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(2)),
                }
            }
        });
        Self {
            ways,
            _daemon: daemon,
            front,
            back,
        }
    }

    fn front(&self) -> &Path {
        &self.front.0
    }

    /// A client of the project's own gauged, as an agent is.
    fn client(&self) -> RuntimeClient {
        RuntimeClient::new(&self.back.0).unwrap()
    }

    fn asked(&self, operation: &str) -> usize {
        self.ways
            .asked
            .lock()
            .unwrap()
            .get(operation)
            .copied()
            .unwrap_or(0)
    }
}

#[cfg(unix)]
impl Drop for Gauged {
    fn drop(&mut self) {
        self.ways
            .stop
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Pass the request on `front` to the gauged listening at `to`, and its answer back, as `ways`
/// say.
#[cfg(unix)]
fn pass(front: std::os::unix::net::UnixStream, to: &Path, ways: &Ways) {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::Ordering;
    let mut reader = BufReader::new(front.try_clone().unwrap());
    let mut line = String::new();
    if reader.read_line(&mut line).unwrap_or(0) == 0 {
        return;
    }
    let request: Value = serde_json::from_str(&line).unwrap_or_default();
    let operation = request["operation"].as_str().unwrap_or_default().to_owned();
    *ways
        .asked
        .lock()
        .unwrap()
        .entry(operation.clone())
        .or_default() += 1;
    let mut front = front;
    let mut answer = |value: &Value| {
        let mut bytes = serde_json::to_vec(value).unwrap();
        bytes.push(b'\n');
        let _ = front.write_all(&bytes);
    };
    let ask = || {
        let mut stream = UnixStream::connect(to).ok()?;
        stream.write_all(line.as_bytes()).ok()?;
        let mut said = String::new();
        BufReader::new(stream).read_line(&mut said).ok()?;
        serde_json::from_str::<Value>(&said).ok()
    };
    match operation.as_str() {
        "wait_change" => {
            if let Some(code) = ways.refuse_wait.lock().unwrap().clone() {
                let error = gauge_runtime::RuntimeError::new(code, "unknown operation wait_change");
                answer(
                    &json!({"protocolVersion": 1, "id": request["id"], "ok": false,
                    "error": error}),
                );
                return;
            }
            let Some(said) = ask() else { return };
            if let Some(change) = said["change"].as_u64() {
                let mut last = ways.change.lock().unwrap();
                if last.is_some_and(|last| last != change) {
                    ways.read.lock().unwrap().clear();
                }
                *last = Some(change);
            }
            answer(&said);
        }
        "get_state" => {
            let until = ways.made.load(Ordering::SeqCst) + ways.slower.load(Ordering::SeqCst);
            while ways.made.load(Ordering::SeqCst) < until
                && ways.slower.load(Ordering::SeqCst) != 0
                && !ways.stop.load(Ordering::SeqCst)
            {
                std::thread::sleep(Duration::from_millis(1));
            }
            let mut what = request.clone();
            what["id"] = Value::Null;
            let what = what.to_string();
            let stale = ways.stale.load(Ordering::SeqCst);
            let kept = ways.read.lock().unwrap().get(&what).cloned();
            let mut said = match kept.filter(|_| stale) {
                Some(mut kept) => {
                    kept["id"] = request["id"].clone();
                    kept
                }
                None => {
                    let Some(said) = ask() else { return };
                    ways.read.lock().unwrap().insert(what, said.clone());
                    said
                }
            };
            if ways.garbled.load(Ordering::SeqCst) {
                said["state"]["document"] = json!("this is not a gauge document");
            }
            answer(&said);
        }
        // Anything else, such as the editor's hold on gauged, both ways as it comes.
        _ => {
            let Ok(mut back) = UnixStream::connect(to) else {
                return;
            };
            if back.write_all(line.as_bytes()).is_err() {
                return;
            }
            let mut from_back = back.try_clone().unwrap();
            let mut to_front = front.try_clone().unwrap();
            std::thread::spawn(move || {
                let _ = std::io::copy(&mut from_back, &mut to_front);
            });
            let _ = std::io::copy(&mut reader, &mut back);
        }
    }
}

#[cfg(unix)]
impl Editor {
    /// The next state snapshot that `matches` within `seconds`.
    fn state_within(
        &mut self,
        seconds: f64,
        what: &str,
        matches: impl Fn(&Value) -> bool,
    ) -> Value {
        let matches = |event: &Value| event["type"] == "state" && matches(&event["snapshot"]);
        if let Some(index) = self.events.iter().position(&matches) {
            return self.events.remove(index)["snapshot"].clone();
        }
        let deadline = Instant::now() + Duration::from_secs_f64(seconds);
        while Instant::now() < deadline {
            match self.poll() {
                None => std::thread::sleep(Duration::from_millis(5)),
                Some(event) if matches(&event) => return event["snapshot"].clone(),
                Some(event) => self.events.push(event),
            }
        }
        panic!("no state with {what} within {seconds} s");
    }
}

/// A proposal an agent makes reaches the editor as gauged tells the bridge the project changed.
/// The gauged here serves the project as it was read last until it has said that it changed,
/// so a bridge that only asked for the project now and then would never see one.
#[cfg(unix)]
#[test]
fn a_proposal_made_reaches_the_editor_as_gauged_tells_of_it() {
    let gauged = Gauged::start("told");
    gauged
        .ways
        .stale
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let mut editor = Editor::open(gauged.front());
    ready(&mut editor);
    editor.state("the project", |_| true);
    let client = gauged.client();
    for at in 0..4 {
        let revision = client.get_state().unwrap().revision;
        let id = client
            .stage_script_proposal(
                &format!("agent-{at}"),
                revision,
                &format!(
                    "output overlay m{at} kind=title start={} dur=705600000 text=\"m{at}\"",
                    at * 29_400_000
                ),
                None,
            )
            .unwrap()
            .proposals[0]
            .proposal_id
            .clone();
        // Well past the bridge's own look now and then, which sees nothing new here.
        editor.state_within(15.0, &format!("proposal {at}"), |snapshot| {
            proposal(snapshot, &id).is_some()
        });
    }
}

/// Changes gauged tells of faster than the bridge reads the project are read together: the
/// bridge has one change at most waiting to be read, and asks gauged for the next once that one
/// is read, so a burst of edits is asked after and read a few times rather than once for each,
/// the last of them is read, and nothing is left to read once it has been.
///
/// Reading is made slower than changing by a count of changes and not by the clock, so the
/// most the bridge reads is the same on a machine of any speed: a read lasts five changes, so
/// four reads last the twenty, and a fifth reads what was made during the fourth.
#[cfg(unix)]
#[test]
#[ignore = "slow e2e: rapid gauged change coalescing over gauge-bridge"]
fn changes_told_faster_than_the_project_is_read_are_read_together() {
    use std::sync::atomic::Ordering;
    let gauged = Gauged::start("burst");
    let opened = Instant::now();
    let mut editor = Editor::open(gauged.front());
    ready(&mut editor);
    editor.state("the project", |_| true);
    // Its first wait is answered at once, and it reads the project before it waits again: at
    // the second it has read all there is, and waits for the first change.
    let deadline = Instant::now() + Duration::from_secs(10);
    while gauged.asked("wait_change") < 2 {
        assert!(
            Instant::now() < deadline,
            "the bridge never waited on gauged"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    gauged.ways.slower.store(5, Ordering::SeqCst);
    let client = gauged.client();
    let mut revision = client.get_state().unwrap().revision;
    let (read, waited) = (gauged.asked("get_state"), gauged.asked("wait_change"));
    for at in 0..20 {
        revision = client
            .apply_script_request(
                "ui",
                &format!("burst-{at}"),
                &format!(
                    "output overlay m{at} kind=title start={} dur=705600000 text=\"m{at}\"",
                    at * 29_400_000
                ),
                revision,
            )
            .unwrap()
            .revision;
        gauged.ways.made.fetch_add(1, Ordering::SeqCst);
    }
    gauged.ways.slower.store(0, Ordering::SeqCst);
    editor.state_within(30.0, "the last edit", |snapshot| {
        snapshot["revision"].as_u64() == Some(revision)
    });
    // Time for every read more, were any left to do.
    std::thread::sleep(Duration::from_secs(5));
    let (read, waited) = (
        gauged.asked("get_state") - read,
        gauged.asked("wait_change") - waited,
    );
    // Told of nothing, the bridge reads the project itself every five seconds, and has a wait
    // answered with no change after five: once each for every five seconds it has been open.
    let most = 5 + usize::try_from(opened.elapsed().as_secs() / 5).unwrap();
    assert!(
        read <= most && waited <= most,
        "for 20 changes the project was read {read} times, and gauged asked {waited} times: \
         {most} of each at most"
    );
}

/// A gauged that does not know `wait_change`, refusing it as unknown or as not a request, is
/// not asked again until the bridge reaches gauged again; meanwhile the bridge looks for
/// changes itself.
#[cfg(unix)]
#[test]
#[ignore = "slow e2e: gauged fallback polling over gauge-bridge"]
fn a_gauged_that_does_not_tell_of_changes_is_asked_again_only_once_reached_again() {
    for code in [
        gauge_runtime::ErrorCode::UnknownOperation,
        gauge_runtime::ErrorCode::InvalidRequest,
    ] {
        let gauged = Gauged::start("untold");
        *gauged.ways.refuse_wait.lock().unwrap() = Some(code.clone());
        let mut editor = Editor::open(gauged.front());
        ready(&mut editor);
        editor.state("the project", |_| true);
        std::thread::sleep(Duration::from_millis(2500));
        assert_eq!(gauged.asked("wait_change"), 1, "{code:?}");

        // Changes still reach the editor.
        let client = gauged.client();
        let revision = client.get_state().unwrap().revision;
        let edited = client
            .apply_script_request(
                "ui",
                "edit",
                "output overlay m kind=title start=0 dur=705600000 text=\"m\"",
                revision,
            )
            .unwrap()
            .revision;
        editor.state_within(5.0, "the edit", |snapshot| {
            snapshot["revision"].as_u64() == Some(edited)
        });

        editor.forget("connection");
        editor.send(json!({"type": "reconnect"}));
        ready(&mut editor);
        std::thread::sleep(Duration::from_millis(1000));
        assert_eq!(gauged.asked("wait_change"), 2, "{code:?}, reached again");
    }
}

/// A document the bridge cannot read leaves the proposal previewed live, said so, as there is
/// no project to preview it on.
#[cfg(unix)]
#[test]
fn a_document_that_does_not_read_ends_the_live_preview() {
    let gauged = Gauged::start("garbled");
    let mut editor = Editor::open(gauged.front());
    ready(&mut editor);
    editor.state("the project", |_| true);
    let client = gauged.client();
    let revision = client.get_state().unwrap().revision;
    let id = client
        .stage_script_proposal(
            "agent",
            revision,
            "output overlay g1 kind=title start=0 dur=705600000 opacity=0.5 text=\"preview\"",
            None,
        )
        .unwrap()
        .proposals[0]
        .proposal_id
        .clone();
    editor.state("the proposal", |snapshot| proposal(snapshot, &id).is_some());
    editor.send(json!({"type": "preview_live", "proposalId": id}));
    editor.live(&id, "proposed");

    gauged
        .ways
        .garbled
        .store(true, std::sync::atomic::Ordering::SeqCst);
    editor.forget("error");
    editor.send(json!({"type": "refresh"}));
    editor.expect("the document refused", |event| event["type"] == "error");
    let ended = editor.gather(3.0, |event| {
        event["type"] == "preview" && event["status"] == "exited" && event["proposalId"] == id
    });
    assert_eq!(ended.len(), 1, "{ended:?}");
}

/// The files of a project folder, each by what it holds.
fn files_of(directory: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
    let mut files = std::collections::BTreeMap::new();
    let mut folders = vec![directory.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(&folder).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else if let Ok(bytes) = fs::read(&path) {
                files.insert(path, bytes);
            }
        }
    }
    files
}

impl Editor {
    /// The `preview` that says the viewer plays `proposal` previewed live, on `side`.
    fn live(&mut self, proposal: &str, side: &str) -> Value {
        self.expect("the proposal previewed live", |event| {
            event["type"] == "preview"
                && ["ready", "live"].contains(&event["status"].as_str().unwrap_or(""))
                && event["proposalId"] == proposal
                && event["side"] == side
        })
    }

    /// The `preview` that says the proposal previewed live is no longer.
    fn ended(&mut self, proposal: &str) -> Value {
        self.expect("the live preview ended", |event| {
            event["type"] == "preview"
                && event["status"] == "exited"
                && event["proposalId"] == proposal
        })
    }
}

/// A proposal previewed live plays what accepting it makes, frame for frame, at once and
/// with nothing written to the project folder; either side of it is shown in turn; and it
/// ends as it can no longer be accepted as it is (another chosen, rejected, made out of date,
/// accepted, or left), leaving the project as it is in the viewer.
#[test]
fn a_proposal_previews_live_as_accepting_it_makes_it_and_ends_when_it_cannot_be_accepted() {
    let Some(project) = tone_project("live") else {
        return;
    };
    let mut editor = Editor::open(&project.0);
    ready(&mut editor);
    let client = RuntimeClient::new(&project.0).unwrap();
    editor.state("the project", |_| true);
    let program = editor.frame_at(1.0);

    // Proposals of several kinds: each previewed is, frame for frame, what accepting it makes.
    for (at, (script, position)) in [
        (
            "output cut cut_0 observer=cam out=0 dur=2822400000 world=0 opacity=0.25",
            1.0,
        ),
        (
            "output cut cut_0 observer=cam out=352800000 dur=2469600000 world=0 opacity=0.25",
            0.25,
        ),
        (
            "output overlay g1 kind=title start=0 dur=705600000 text=\"HELLO\" opacity=1",
            0.5,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let revision = client.get_state().unwrap().revision;
        let id = client
            .stage_script_proposal(&format!("kind-{at}"), revision, script, None)
            .unwrap()
            .proposals[0]
            .proposal_id
            .clone();
        editor.state("the proposal", |snapshot| proposal(snapshot, &id).is_some());
        let before = files_of(&project.0);
        editor.forget("preview");
        editor.send(json!({"type": "preview_live", "proposalId": id}));
        editor.live(&id, "proposed");
        let previewed = editor.frame_at(position);
        // The other side, and back: the project as it is, then the proposal again.
        assert!(crate::send(
            &mut editor.bridge,
            &json!({"type": "preview_side", "side": "committed"})
        ));
        editor.live(&id, "committed");
        let committed = editor.frame_at(position);
        assert!(crate::send(
            &mut editor.bridge,
            &json!({"type": "preview_side", "side": "proposed"})
        ));
        editor.live(&id, "proposed");
        assert_eq!(editor.frame_at(position), previewed, "{script}");
        assert_ne!(committed, previewed, "{script} changes the picture");
        assert_eq!(
            files_of(&project.0),
            before,
            "previewing {script} wrote nothing"
        );

        // Accepted, the preview ends and the program plays what it showed.
        editor.forget("state");
        editor.send(json!({"type": "accept", "proposalId": id, "revision": revision}));
        editor.ended(&id);
        editor.state("the accept", |snapshot| {
            snapshot["revision"].as_u64() > Some(revision)
        });
        assert_eq!(editor.frame_at(position), previewed, "{script}, accepted");
    }
    assert_ne!(editor.frame_at(1.0), program);

    // Another chosen replaces it; rejected, it ends.
    let revision = client.get_state().unwrap().revision;
    let stage = |key: &str, script: &str| {
        client
            .stage_script_proposal(key, revision, script, None)
            .unwrap()
            .proposals[0]
            .proposal_id
            .clone()
    };
    let first = stage(
        "first",
        "output cut cut_0 observer=cam out=352800000 dur=2469600000 world=0 opacity=0.5",
    );
    let second = stage(
        "second",
        "output cut cut_0 observer=cam out=352800000 dur=2469600000 world=0 opacity=0.75",
    );
    editor.state("both", |snapshot| pending(snapshot) == 2);
    editor.forget("preview");
    editor.send(json!({"type": "preview_live", "proposalId": first}));
    editor.live(&first, "proposed");
    editor.send(json!({"type": "preview_live", "proposalId": second}));
    editor.live(&second, "proposed");
    editor.ended(&first);
    editor.send(json!({"type": "reject", "proposalId": second, "revision": revision}));
    editor.ended(&second);

    // Made out of date by an edit, it ends, and is refused once out of date.
    editor.send(json!({"type": "preview_live", "proposalId": first}));
    editor.live(&first, "proposed");
    client
        .apply_script_request(
            "ui",
            "edit",
            "output overlay later kind=title start=0 dur=705600000 text=\"later\"",
            revision,
        )
        .unwrap();
    editor.ended(&first);
    editor.forget("error");
    editor.send(json!({"type": "preview_live", "proposalId": first}));
    let refused = editor.expect("the refusal", |event| event["type"] == "error");
    assert_eq!(refused["command"], "preview_live");
    assert_eq!(refused["code"], "PROPOSAL_STALE");
    // With none previewed there is no side to show.
    assert!(!crate::send(
        &mut editor.bridge,
        &json!({"type": "preview_side", "side": "committed"})
    ));

    // Left, it ends.
    let revision = client.get_state().unwrap().revision;
    let third = client
        .stage_script_proposal(
            "third",
            revision,
            "output cut cut_0 observer=cam out=352800000 dur=2469600000 world=0 opacity=0.4",
            None,
        )
        .unwrap()
        .proposals[0]
        .proposal_id
        .clone();
    editor.state("the third", |snapshot| proposal(snapshot, &third).is_some());
    editor.send(json!({"type": "preview_live", "proposalId": third}));
    editor.live(&third, "proposed");
    editor.send(json!({"type": "preview_live"}));
    editor.ended(&third);
    editor.send(json!({"type": "preview_live", "proposalId": third}));
    editor.live(&third, "proposed");
    editor.send(json!({"type": "preview_exit"}));
    editor.expect("the preview left", |event| {
        event["type"] == "preview" && event["status"] == "exited"
    });
    assert!(!crate::send(
        &mut editor.bridge,
        &json!({"type": "preview_side", "side": "proposed"})
    ));
}

/// Whether `event` is of a rendered preview of `proposal`: one with no side, as the proposal
/// previewed live has, nor `exited`, which says that one ended.
fn rendered_preview(event: &Value, proposal: &str) -> bool {
    event["type"] == "preview"
        && event["proposalId"] == proposal
        && event["side"].is_null()
        && event["status"] != "exited"
}

/// A proposal previewed live and the other previews take the viewer from each other, and
/// what was taken says nothing more once it is: the rendered previews sent before it (wherever
/// they had got to) say nothing at all, which would take the editor's preview from it;
/// a rendered preview or a stop sent after it ends it; and a leave
/// sent before it has started keeps it from starting.
#[test]
#[ignore = "slow e2e: multi-second competing live previews over gauge-bridge"]
fn a_live_preview_and_the_other_previews_take_the_viewer_from_each_other() {
    let Some(project) = tone_project("takes") else {
        return;
    };
    let mut editor = Editor::open(&project.0);
    ready(&mut editor);
    let client = RuntimeClient::new(&project.0).unwrap();
    editor.state("the project", |_| true);
    let revision = client.get_state().unwrap().revision;
    let id = client
        .stage_script_proposal(
            "agent",
            revision,
            "output cut cut_0 observer=cam out=0 dur=2822400000 world=0 opacity=0.5",
            None,
        )
        .unwrap()
        .proposals[0]
        .proposal_id
        .clone();
    editor.state("the proposal", |snapshot| proposal(snapshot, &id).is_some());

    // A rendered preview, then the proposal live: at once, a moment after, and as it renders.
    for (round, wait) in [Some(0), Some(20), None].into_iter().enumerate() {
        editor.forget("preview");
        editor.send(json!({"type": "preview", "proposalId": id}));
        if round > 0 {
            // The rendered preview ends the one previewed live.
            editor.ended(&id);
        }
        match wait {
            Some(wait) => std::thread::sleep(Duration::from_millis(wait)),
            None => {
                editor.expect("the render running", |event| {
                    event["type"] == "preview" && event["status"] == "running"
                });
            }
        }
        editor.forget("preview");
        editor.send(json!({"type": "preview_live", "proposalId": id}));
        let said = editor.gather(2.5, |event| event["type"] == "preview");
        let live = said
            .iter()
            .position(|event| event["proposalId"] == id.as_str() && event["side"] == "proposed")
            .unwrap_or_else(|| panic!("round {round}: not previewed live: {said:?}"));
        let after: Vec<&Value> = said[live..]
            .iter()
            .filter(|event| rendered_preview(event, &id))
            .collect();
        let answered: Vec<&Value> = said
            .iter()
            .filter(|event| rendered_preview(event, &id) && event["status"] != "running")
            .collect();
        assert!(
            after.is_empty() && answered.is_empty(),
            "round {round}: the rendered preview spoke after the live one: {said:?}"
        );
    }

    // A stop ends it too.
    editor.forget("preview");
    editor.send(json!({"type": "preview_stop"}));
    editor.ended(&id);

    // Left straight after it was asked for: it never starts.
    for leave in [
        json!({"type": "preview_exit"}),
        json!({"type": "preview_stop"}),
        json!({"type": "preview_live"}),
    ] {
        editor.forget("preview");
        editor.send(json!({"type": "preview_live", "proposalId": id}));
        editor.send(leave.clone());
        let live = editor.gather(2.0, |event| {
            event["type"] == "preview" && !event["side"].is_null()
        });
        assert!(live.is_empty(), "{leave}: {live:?}");
    }
}

/// What the viewer says when it opens something to play: a preview shown,
/// or the program again.
fn opened(event: &Value) -> bool {
    event["type"] == "viewer_reset" || event["type"] == "preview" && event["status"] == "ready"
}

/// A stop or an exit sent straight after a preview, before the bridge has
/// begun to render it or just as it begins, still stops that preview: it
/// answers `stopped` once and nothing is shown in place of the program.
#[test]
#[ignore = "slow e2e: multi-second live preview cancellation over gauge-bridge"]
fn a_stop_or_exit_sent_straight_after_a_preview_keeps_it_from_showing() {
    let Some(project) = tone_project("stop") else {
        return;
    };
    let mut editor = Editor::open(&project.0);
    ready(&mut editor);
    editor.expect("the program in the viewer", |event| {
        event["type"] == "preview" && matches!(event["status"].as_str(), Some("ready" | "live"))
    });
    // How long after the preview the stop is sent: at once, which reaches the
    // bridge before the preview does, and at the moments the render starts.
    for (round, wait) in [0, 0, 0, 1, 2, 5, 10, 20, 40].into_iter().enumerate() {
        let stop = if round % 3 == 2 {
            "preview_exit"
        } else {
            "preview_stop"
        };
        editor.forget("preview");
        editor.forget("viewer_reset");
        editor.send(json!({"type": "preview", "start": 0.0, "duration": 4.0}));
        std::thread::sleep(Duration::from_millis(wait));
        editor.send(json!({"type": stop}));
        editor.expect(&format!("round {round}: the {stop} answered"), |event| {
            event["type"] == "preview" && event["status"] == "stopped"
        });
        if stop == "preview_exit" {
            editor.expect(&format!("round {round}: the exit answered"), |event| {
                event["type"] == "preview" && event["status"] == "exited"
            });
        }
        // The render, were it still going, would end and show in this time.
        let after = editor.gather(1.5, |event| {
            opened(event) || event["type"] == "preview" && event["status"] == "stopped"
        });
        assert!(
            after.is_empty(),
            "round {round}: {stop} sent {wait} ms after the preview left {after:?}"
        );
    }
}

/// Half a second of 320x180 at 24 frames a second whose brightness says which frame it is:
/// frame `n` is `16 + 18 n` light.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn counting_media(path: &Path) -> bool {
    Command::new(ffmpeg())
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi"])
        .args([
            "-i",
            "color=c=black:s=320x180:r=24:d=0.5,format=gray,geq=lum='16+N*18'",
        ])
        .args(["-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p"])
        .arg(path)
        .status()
        .is_ok_and(|status| status.success())
}

/// An effect's preview is drawn on the frame of the clip's media the program shows at the
/// playhead. Footage of 24 frames a second in a sequence of 30 is, on most of the sequence's
/// frames, part of the way through one of its own, and FFmpeg asked for that very moment
/// gives the frame after.
#[test]
fn an_effects_preview_is_of_the_frame_of_the_media_the_program_shows() {
    use base64::Engine as _;
    let project = Project::new("previewframe");
    fs::create_dir_all(project.0.join("media")).unwrap();
    if !counting_media(&project.0.join("media/count.mp4")) {
        eprintln!("skipping: FFmpeg could not make the test media");
        return;
    }
    fs::write(
        project.0.join("project.gauge"),
        "gauge 1\nproject name=\"Count\"\n\
         media m1 path=\"media/count.mp4\" rate=24 dur=12f video=320x180\n\
         sequence s1 rate=30 size=320x180 audio=48000\n\
         \x20 world seconds=0.5\n\
         \x20   physics\n\
         \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
         \x20     media_source c1 kind=backdrop_plate media=\"m1\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=352800000\n\
         \x20   output\n\
         \x20     cut cut_0 observer=cam out=0 dur=352800000 world=0\n",
    )
    .unwrap();
    let mut editor = Editor::open(&project.0);
    ready(&mut editor);
    editor.state("the project", |snapshot| {
        snapshot["document"].as_str().unwrap_or("").contains("c1")
    });
    // The sequence's frame, and the media's frame showing on it: 24 thirtieths of it.
    for (frame, shows) in [(1, 0), (6, 4), (11, 8), (5, 4)] {
        let key = frame.to_string();
        editor.send(json!({
            "type": "effect_previews",
            "clip": "c1",
            "at": f64::from(frame) / 30.0,
            "width": 320,
            "effects": ["kernel.fx"],
            "key": key,
        }));
        let preview = editor.expect("the preview", |event| {
            event["type"] == "effect_preview" && event["key"] == key.as_str()
        });
        let rgba = base64::engine::general_purpose::STANDARD
            .decode(preview["rgba"].as_str().expect("a picture"))
            .expect("base64");
        let (width, height) = (
            preview["width"].as_u64().unwrap() as usize,
            preview["height"].as_u64().unwrap() as usize,
        );
        // Identity kernel.fx, so frame `n` is `16 + 18 n`.
        let light = f64::from(rgba[(height / 2 * width + width / 2) * 4 + 1]);
        let shown = ((light - 16.0) / 18.0).round() as i64;
        assert_eq!(
            shown, shows,
            "on frame {frame} of the sequence, {light} light"
        );
    }
}
