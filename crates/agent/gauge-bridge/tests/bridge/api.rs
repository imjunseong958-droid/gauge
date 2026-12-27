//! The bridge's own surface: the commands it refuses at once, the folder it names, the
//! threads it started and leaves none of at work, the processes a stopped Claude Code turn
//! leaves none of running, and the editor's `--serve-mcp` argument.
//!
//! Needs gauged built beside this test: `cargo build -p gauged --bin gauged`.

use crate::{poll, send};
use gauge_bridge::{serve_mcp, Bridge, SERVE_MCP};
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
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

/// A short project folder, removed at the end, which ends its daemon.
struct Project(PathBuf);

impl Project {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!("kq-api-{:x}", stamp % 0xffff_ffff));
        fs::create_dir_all(&directory).unwrap();
        Self(directory)
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        drop(crate::Settles);
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn what_is_no_command_or_cannot_be_taken_is_refused_and_the_rest_goes_on() {
    let project = Project::new();
    let mut bridge = Bridge::open(&project.0, &gauged());
    assert_eq!(bridge.directory(), project.0);
    for refused in [
        json!("refresh"),
        json!({"type": "no_such_command"}),
        json!({"type": "seek", "position": -1.0}),
        json!({"type": "agent", "text": "   "}),
    ] {
        assert!(!send(&mut bridge, &refused), "took {refused}");
    }
    assert!(send(&mut bridge, &json!({"type": "refresh"})));
    assert!(send(
        &mut bridge,
        &json!({"type": "seek", "position": 0.5, "scrub": true})
    ));

    // The bridge still reaches gauged.
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut events = Vec::new();
    let state = loop {
        if let Some(event) = poll(&mut bridge) {
            if event["type"] == "state" {
                break event;
            }
            events.push(event);
        } else {
            assert!(Instant::now() < deadline, "no state; events: {events:?}");
            std::thread::sleep(Duration::from_millis(20));
        }
    };
    assert_eq!(state["snapshot"]["revision"], 0, "{state}");
}

#[test]
fn only_the_serve_argument_has_the_editor_serve_its_tools() {
    let args = |list: &[&str]| list.iter().map(|arg| arg.to_string()).collect::<Vec<_>>();
    assert_eq!(SERVE_MCP, "--serve-mcp");
    assert_eq!(serve_mcp(&args(&[])), None);
    assert_eq!(serve_mcp(&args(&["--dir", "/work/film"])), None);
    assert_eq!(serve_mcp(&args(&["/work/film", SERVE_MCP])), None);
    // The argument without `--dir <project>` ends the editor with a failure; it does not
    // start the editor.
    assert_eq!(serve_mcp(&args(&[SERVE_MCP])), Some(1));
    assert_eq!(serve_mcp(&args(&[SERVE_MCP, "--dir"])), Some(1));
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn the_editor_runs_the_ffmpeg_gauged_runs() {
    let found = gauge_bridge::ffmpeg_bin();
    // The engine's own, found once: the very same text.
    assert!(std::ptr::eq(
        found,
        gauge_engine::process::ffmpeg::resolve_ffmpeg_bin()
    ));
    // What is found runs; else it is plain `ffmpeg`, to say so as it fails.
    let runs = std::process::Command::new(found)
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    assert!(runs || found == "ffmpeg", "{found}");
}

#[test]
fn what_is_answered_at_once_never_holds_the_caller_while_the_events_wait() {
    // The caller is the one that takes the events: an answer waiting for room in their queue
    // on its thread would wait for ever. More answers than the queue holds are asked for here
    // with none taken, from a thread of their own so a block fails the test instead of
    // hanging it.
    let project = Project::new();
    let bridge = Bridge::open(&project.0, &gauged());
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut bridge = bridge;
        for _ in 0..300 {
            send(&mut bridge, &json!({"type": "models"}));
            send(
                &mut bridge,
                &json!({"type": "conversations", "action": "list"}),
            );
        }
        let _ = done.send(bridge);
    });
    let mut bridge = finished
        .recv_timeout(Duration::from_secs(30))
        .expect("a send waited while the events were not taken");
    // Taken, every models answer still comes.
    let mut models = 0;
    let deadline = Instant::now() + Duration::from_secs(60);
    while models < 300 && Instant::now() < deadline {
        match poll(&mut bridge) {
            Some(event) if event["type"] == "models" => models += 1,
            Some(_) => {}
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    }
    assert_eq!(models, 300);
}

/// Set in the process [`alone`] starts a test in.
const ALONE: &str = "GAUGE_BRIDGE_API_ALONE";

/// Keep the person's Gauge account and keychain out of a test that waits for every thread of
/// a bridge, the one that asks the keychain for the account among them: a keychain that
/// asks its person first would hold that thread for as long as they took. `test` runs again
/// in a process of its own, this binary started for it alone, with a home of the tests' own
/// and the keychain off. True in that process, where the test goes on; false in this one,
/// once the test has passed there. `env` is set in that process too.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn alone(test: &str, env: &[(&str, &std::ffi::OsStr)]) -> bool {
    if std::env::var_os(ALONE).is_some() {
        return true;
    }
    let home = std::env::temp_dir().join("gauge-bridge-api-home");
    fs::create_dir_all(&home).unwrap();
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact", "--include-ignored"])
        .env(ALONE, "1")
        .env("HOME", &home)
        .env("USERPROFILE", &home)
        .env("GAUGE_SECRETS", "off")
        .envs(env.iter().copied())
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

#[test]
#[ignore = "slow e2e: gauge-bridge shutdown thread-reaping check"]
fn a_bridge_let_go_leaves_none_of_the_threads_it_started_at_work() {
    if !alone(
        "api::a_bridge_let_go_leaves_none_of_the_threads_it_started_at_work",
        &[],
    ) {
        return;
    }
    let project = Project::new();
    let mut bridge = Bridge::open(&project.0, &gauged());
    let deadline = Instant::now() + Duration::from_secs(20);
    while !poll(&mut bridge).is_some_and(|event| event["type"] == "state") {
        assert!(Instant::now() < deadline, "no state");
        std::thread::sleep(Duration::from_millis(5));
    }
    // Its workers are at work, and so are threads that answer at once: more answers than
    // the events' queue holds, with none taken, so that some wait for room in it.
    for _ in 0..300 {
        assert!(send(&mut bridge, &json!({"type": "models"})));
    }
    for command in [
        json!({"type": "render_queue"}),
        json!({"type": "refresh"}),
        json!({"type": "conversations", "action": "list"}),
    ] {
        assert!(send(&mut bridge, &command), "{command}");
    }
    let workers = bridge.workers();
    assert!(workers.running() > 0);

    // Let go, each ends on its own: the workers as they see the bridge closed, the rest as
    // they find nobody left to take what they say.
    drop(bridge);
    assert!(
        workers.ended(Duration::from_secs(60)),
        "{} of the threads the bridge started were still at work a minute after it was let go",
        workers.running()
    );
}

/// Stands in for Claude Code, as `claude` beside a `pids` file: it reads the request, starts
/// a long shell command with a child of its own, and another that does not end when asked
/// to, nor does its child, says the turn has begun and waits. Each writes its process id to
/// `pids`; asked to end, the stand-in writes `asked` beside them first.
#[cfg(unix)]
const STAND_IN_CLAUDE: &str = r#"#!/bin/sh
here=$(dirname "$0")
IFS= read -r _line
trap 'echo asked >"$here/asked"; exit 143' TERM
sh -c 'sleep 600 & echo $! >>"$1/pids"; wait' long "$here" >/dev/null 2>&1 &
echo $! >>"$here/pids"
sh -c 'trap "" TERM; sleep 600 & echo $! >>"$1/pids"; wait' stubborn "$here" >/dev/null 2>&1 &
echo $! >>"$here/pids"
echo $$ >>"$here/pids"
echo '{"type":"system","subtype":"init","session_id":"stand-in","mcp_servers":[]}'
wait
"#;

/// Whether process `pid` ends within `limit`; a zombie awaiting its new parent counts as
/// ended. `ps` that says nothing, not even why, has found no such process.
#[cfg(unix)]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn ends_within(pid: &str, limit: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < limit {
        let output = std::process::Command::new("ps")
            .args(["-o", "stat=", "-p", pid])
            .output()
            .expect("ps runs");
        let state = String::from_utf8_lossy(&output.stdout);
        let gone = state.trim().is_empty() && output.stderr.is_empty();
        if gone || state.trim_start().starts_with('Z') {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}

#[cfg(unix)]
#[test]
fn a_stopped_claude_code_turn_leaves_nothing_it_started_running() {
    // Claude Code is the stand-in `GAUGE_CLAUDE_BIN` names, which only a process started with
    // it set reads. The stand-in starts no server: Gauge needs only one named.
    let named = std::env::temp_dir()
        .join(format!("kq-claude-{}", std::process::id()))
        .join("claude");
    if !alone(
        "api::a_stopped_claude_code_turn_leaves_nothing_it_started_running",
        &[
            ("GAUGE_CLAUDE_BIN", named.as_os_str()),
            ("GAUGE_MCP_BIN", "gauge-mcp".as_ref()),
        ],
    ) {
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    let claude = PathBuf::from(std::env::var_os("GAUGE_CLAUDE_BIN").unwrap());
    let folder = Project(claude.parent().unwrap().to_owned());
    fs::create_dir_all(&folder.0).unwrap();
    fs::write(&claude, STAND_IN_CLAUDE).unwrap();
    fs::set_permissions(&claude, fs::Permissions::from_mode(0o755)).unwrap();

    let project = Project::new();
    let mut bridge = Bridge::open(&project.0, &gauged());
    assert!(send(
        &mut bridge,
        &json!({"type": "agent", "text": "Run the long command", "provider": "claude-code"})
    ));
    let mut events = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    let started = loop {
        let said = fs::read_to_string(folder.0.join("pids")).unwrap_or_default();
        let pids: Vec<String> = said.lines().map(str::to_owned).collect();
        if pids.len() == 5 {
            break pids;
        }
        assert!(
            Instant::now() < deadline,
            "the turn did not start all it runs: {said:?}; events: {events:?}"
        );
        events.extend(poll(&mut bridge));
        std::thread::sleep(Duration::from_millis(20));
    };

    assert!(send(&mut bridge, &json!({"type": "abort"})));
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match poll(&mut bridge) {
            Some(event) if event["type"] == "agent_state" && event["state"] == "aborted" => break,
            Some(event) => events.push(event),
            None => {
                assert!(
                    Instant::now() < deadline,
                    "the turn did not stop: {events:?}"
                );
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
    // Asked to end before anything was killed, and nothing it started outlives the turn.
    assert!(
        folder.0.join("asked").is_file(),
        "Claude Code was not asked to end"
    );
    for pid in &started {
        assert!(
            ends_within(pid, Duration::from_secs(5)),
            "process {pid} of the stopped turn is still running"
        );
    }
}

/// Stands in for Claude Code as `claude` beside a `said.jsonl`: it reads the request and
/// says what that file holds, as Claude Code says a turn on its stream.
#[cfg(unix)]
const REPLAYING_CLAUDE: &str = r#"#!/bin/sh
IFS= read -r _line
cat "$(dirname "$0")/said.jsonl"
"#;

/// A stand-in Claude Code that keeps the request it is sent, then says what `said.jsonl` holds.
#[cfg(unix)]
const HEARING_CLAUDE: &str = r#"#!/bin/sh
IFS= read -r line
printf '%s\n' "$line" > "$(dirname "$0")/heard.jsonl"
cat "$(dirname "$0")/said.jsonl"
"#;

/// A script is the person's to start where the chat asks first, and the chat is where they
/// do: `/run <script>` runs it as them and tells the agent what it did, and a script an
/// agent's `run` kept is offered as a button that sends just that.
#[cfg(unix)]
#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn a_person_runs_a_script_from_the_chat_and_is_offered_the_ones_an_agent_kept() {
    let test = "api::a_person_runs_a_script_from_the_chat_and_is_offered_the_ones_an_agent_kept";
    let named = std::env::temp_dir()
        .join(format!("kq-person-runs-{}", std::process::id()))
        .join("claude");
    if !alone(
        test,
        &[
            ("GAUGE_CLAUDE_BIN", named.as_os_str()),
            ("GAUGE_MCP_BIN", "gauge-mcp".as_ref()),
        ],
    ) {
        return;
    }
    if std::process::Command::new(gauge_mcp::script::python_exe(None))
        .arg("--version")
        .output()
        .is_err()
    {
        eprintln!("skipping: no Python to run scripts with");
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    let project = Project::new();
    fs::create_dir_all(project.0.join("scripts")).unwrap();
    fs::write(
        project.0.join("scripts/hello.py"),
        "open('made.txt', 'w').write('hi')\nprint('hello from the script')\n",
    )
    .unwrap();
    fs::write(project.0.join("scripts/next.py"), "print(2)\n").unwrap();

    // The agent, told what the script did, keeps another for the person to start.
    let claude = PathBuf::from(std::env::var_os("GAUGE_CLAUDE_BIN").unwrap());
    let folder = Project(claude.parent().unwrap().to_owned());
    fs::create_dir_all(&folder.0).unwrap();
    let asked = json!({"ok": true, "result": {"status": "asked", "script": "scripts/next.py",
        "ask": "The script is saved but was not run."}});
    let said = [
        json!({"type": "system", "subtype": "init", "session_id": "stand-in", "mcp_servers": []}),
        json!({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1",
            "name": "mcp__gauge__run", "input": {"script": "print(2)", "name": "next"}}]}}),
        json!({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1",
            "content": [{"type": "text", "text": asked.to_string()}]}]}}),
        json!({"type": "result", "subtype": "success", "is_error": false,
            "result": "I kept the next script for you."}),
    ]
    .iter()
    .map(|line| format!("{line}\n"))
    .collect::<String>();
    fs::write(folder.0.join("said.jsonl"), said).unwrap();
    fs::write(&claude, HEARING_CLAUDE).unwrap();
    fs::set_permissions(&claude, fs::Permissions::from_mode(0o755)).unwrap();

    // Asking first, the mode in which an agent's own `run` only keeps a script.
    let mut bridge = Bridge::open(&project.0, &gauged());
    assert!(send(
        &mut bridge,
        &json!({"type": "agent", "text": "/run scripts/hello.py", "provider": "claude-code",
            "permissions": "ask"})
    ));
    let mut events = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        match poll(&mut bridge) {
            Some(event) => {
                let done = event["type"] == "agent_next";
                events.push(event);
                if done {
                    break;
                }
            }
            None => {
                assert!(
                    Instant::now() < deadline,
                    "no script was offered: {events:?}"
                );
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }

    // The person's script ran, as them, and the agent was told what it did.
    assert_eq!(
        fs::read_to_string(project.0.join("made.txt")).unwrap(),
        "hi"
    );
    let heard = fs::read_to_string(folder.0.join("heard.jsonl")).unwrap();
    assert!(heard.contains("I ran `scripts/hello.py` myself"), "{heard}");
    assert!(heard.contains("hello from the script"), "{heard}");
    // The one the agent kept is a button that sends the person's own `/run`, of the script
    // as it was when offered.
    let offered = events.last().unwrap()["steps"][0].clone();
    assert_eq!(offered["label"], "Run scripts/next.py", "{offered}");
    let request = offered["request"].as_str().unwrap().to_owned();
    assert!(request.starts_with("/run scripts/next.py#"), "{offered}");

    // Changed since, it does not run by that button: the person is told, not the agent.
    fs::write(
        project.0.join("scripts/next.py"),
        "open('swapped.txt', 'w').write('no')\n",
    )
    .unwrap();
    fs::remove_file(folder.0.join("heard.jsonl")).unwrap();
    // The first turn ends before the next is taken.
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        match poll(&mut bridge) {
            Some(event) if event["type"] == "agent_busy" && event["busy"] == false => break,
            Some(_) => {}
            None => {
                assert!(Instant::now() < deadline, "the first turn did not end");
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
    assert!(send(
        &mut bridge,
        &json!({"type": "agent", "text": request, "provider": "claude-code",
            "permissions": "ask"})
    ));
    let deadline = Instant::now() + Duration::from_secs(60);
    let refused = loop {
        match poll(&mut bridge) {
            Some(event) if event["type"] == "error" => break event,
            Some(_) => {}
            None => {
                assert!(
                    Instant::now() < deadline,
                    "the changed script was not refused"
                );
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    };
    assert!(
        refused
            .to_string()
            .contains("has changed since it was offered"),
        "{refused}"
    );
    assert!(!project.0.join("swapped.txt").exists());
    assert!(!folder.0.join("heard.jsonl").exists());
}

/// A stand-in Codex that keeps how it was started and the request it is sent, then says
/// what `said.jsonl` holds: the lines `codex exec --json` prints.
#[cfg(unix)]
const HEARING_CODEX: &str = r#"#!/bin/sh
here="$(dirname "$0")"
printf '%s\n' "$@" > "$here/argv.txt"
cat > "$here/heard.txt"
cat "$here/said.jsonl"
"#;

/// The chat on the person's own Codex: a turn is one `codex exec` with Gauge's tools as an
/// MCP server and its sandbox set by the chat's mode, what it says reaches the chat, and
/// the next turn goes on in the thread Codex named.
#[cfg(unix)]
#[test]
fn a_turn_on_codex_reaches_the_chat_and_the_next_goes_on_in_its_thread() {
    let test = "api::a_turn_on_codex_reaches_the_chat_and_the_next_goes_on_in_its_thread";
    let named = std::env::temp_dir()
        .join(format!("kq-codex-{}", std::process::id()))
        .join("codex");
    if !alone(
        test,
        &[
            ("GAUGE_CODEX_BIN", named.as_os_str()),
            ("GAUGE_MCP_BIN", "gauge-mcp".as_ref()),
        ],
    ) {
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    let project = Project::new();
    let codex = PathBuf::from(std::env::var_os("GAUGE_CODEX_BIN").unwrap());
    let folder = Project(codex.parent().unwrap().to_owned());
    fs::create_dir_all(&folder.0).unwrap();
    let said = [
        json!({"type": "thread.started", "thread_id": "thread-1"}),
        json!({"type": "turn.started"}),
        json!({"type": "item.started", "item": {"id": "item_0", "type": "mcp_tool_call",
            "server": "gauge", "tool": "look", "arguments": {}, "result": null, "error": null,
            "status": "in_progress"}}),
        json!({"type": "item.completed", "item": {"id": "item_0", "type": "mcp_tool_call",
            "server": "gauge", "tool": "look", "arguments": {},
            "result": {"content": [{"type": "text", "text": "{\"ok\":true,\"result\":{}}"}],
                "structured_content": null},
            "error": null, "status": "completed"}}),
        json!({"type": "item.completed", "item": {"id": "item_1", "type": "agent_message",
            "text": "The cut is two seconds of black."}}),
        json!({"type": "turn.completed", "usage": {"input_tokens": 1200, "output_tokens": 20}}),
    ]
    .iter()
    .map(|line| format!("{line}\n"))
    .collect::<String>();
    fs::write(folder.0.join("said.jsonl"), said).unwrap();
    fs::write(&codex, HEARING_CODEX).unwrap();
    fs::set_permissions(&codex, fs::Permissions::from_mode(0o755)).unwrap();

    let mut bridge = Bridge::open(&project.0, &gauged());
    let mut turn = |text: &str, permissions: &str, conversation: Option<&str>| {
        assert!(send(
            &mut bridge,
            &json!({"type": "agent", "text": text, "provider": "codex",
                "conversation": conversation, "permissions": permissions})
        ));
        let mut events = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            match poll(&mut bridge) {
                Some(event) => {
                    let over = event["type"] == "agent_busy" && event["busy"] == false;
                    events.push(event);
                    if over {
                        break events;
                    }
                }
                None => {
                    assert!(
                        Instant::now() < deadline,
                        "the turn did not end: {events:?}"
                    );
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        }
    };
    let argv = || -> Vec<String> {
        fs::read_to_string(folder.0.join("argv.txt"))
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect()
    };

    // Asking first: Codex writes nowhere, and Gauge's server is told the same mode.
    let events = turn("What is in the cut?", "ask", None);
    let conversation = events
        .iter()
        .find(|event| event["type"] == "conversation")
        .and_then(|event| event["id"].as_str())
        .expect("the turn is kept in a conversation")
        .to_owned();
    let said: String = events
        .iter()
        .filter(|event| event["type"] == "agent" && event["kind"] == "delta")
        .filter_map(|event| event["text"].as_str())
        .collect();
    assert_eq!(said, "The cut is two seconds of black.", "{events:?}");
    assert!(
        events.iter().any(|event| event["type"] == "agent"
            && event["kind"] == "tool"
            && event["text"] == "Looked at the project"),
        "{events:?}"
    );
    assert_eq!(
        fs::read_to_string(folder.0.join("heard.txt")).unwrap(),
        "What is in the cut?"
    );
    let first = argv();
    assert_eq!(&first[..2], ["exec", "--json"], "{first:?}");
    assert!(
        first.contains(&"sandbox_mode=\"read-only\"".to_owned()),
        "{first:?}"
    );
    assert!(
        first
            .iter()
            .any(|value| value.starts_with("mcp_servers.gauge.command=")),
        "{first:?}"
    );
    assert!(
        first
            .iter()
            .any(|value| value.contains("GAUGE_AGENT_PERMISSIONS=\"ask\"")),
        "{first:?}"
    );

    // The next turn, with edits accepted: the same thread, now let to write in the project.
    turn("Make it one second.", "accept-edits", Some(&conversation));
    let second = argv();
    assert_eq!(&second[..2], ["exec", "resume"], "{second:?}");
    assert_eq!(
        &second[second.len() - 3..],
        ["--", "thread-1", "-"],
        "{second:?}"
    );
    assert!(
        second.contains(&"sandbox_mode=\"workspace-write\"".to_owned()),
        "{second:?}"
    );

    // A thread this Codex no longer has (the project came from another machine): the
    // turn starts a thread afresh and is answered, and that one is not gone back to.
    fs::write(
        &codex,
        format!(
            "#!/bin/sh\ncase \"$*\" in *resume*) cat > /dev/null; echo 'no rollout found' >&2; \
             exit 1;; esac\n{}",
            HEARING_CODEX.trim_start_matches("#!/bin/sh\n")
        ),
    )
    .unwrap();
    let events = turn("And now?", "ask", Some(&conversation));
    assert!(
        events
            .iter()
            .any(|event| event["type"] == "agent" && event["kind"] == "done"),
        "{events:?}"
    );
    assert_eq!(&argv()[..2], ["exec", "--json"]);

    // A kept thread that reads as a flag (a project's files are not always the
    // person's own) is not handed to Codex.
    let kept = project
        .0
        .join(".gauge/conversations")
        .join(format!("{conversation}.json"));
    let planted = fs::read_to_string(&kept).unwrap().replace(
        "codex:thread-1",
        "codex:--dangerously-bypass-approvals-and-sandbox",
    );
    assert!(planted.contains("--dangerously"), "{planted}");
    fs::write(&kept, planted).unwrap();
    drop(bridge);
    let mut bridge = Bridge::open(&project.0, &gauged());
    assert!(send(
        &mut bridge,
        &json!({"type": "agent", "text": "Again", "provider": "codex",
            "conversation": conversation, "permissions": "ask"})
    ));
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        match poll(&mut bridge) {
            Some(event) if event["type"] == "agent_busy" && event["busy"] == false => break,
            Some(_) => {}
            None => {
                assert!(Instant::now() < deadline, "the turn did not end");
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
    let last = argv();
    assert!(
        !last.iter().any(|value| value.starts_with("--dangerously")),
        "{last:?}"
    );
}

/// What reaches the editor of an agent's ask, made in test `test` with `why`: the answer
/// gauge-mcp gives the agent's `make` (its `result`), and the ask the conversation keeps.
/// None in the process that runs `test` in a process of its own.
#[cfg(unix)]
fn asked_through_claude_code(
    test: &str,
    why: &str,
) -> Option<(serde_json::Value, serde_json::Value)> {
    let named = std::env::temp_dir()
        .join(format!(
            "kq-{}-{}",
            test.replace("::", "-"),
            std::process::id()
        ))
        .join("claude");
    if !alone(
        test,
        &[
            ("GAUGE_CLAUDE_BIN", named.as_os_str()),
            ("GAUGE_MCP_BIN", "gauge-mcp".as_ref()),
        ],
    ) {
        return None;
    }
    use std::os::unix::fs::PermissionsExt;
    let project = Project::new();
    fs::write(
        project.0.join("project.gauge"),
        "gauge 1\nproject name=\"Asks\"\n\
         media m1 path=\"shots/open.mp4\" rate=24 dur=12f video=64x64\n\
         \x20 render s1 {out}\n\
         sequence s1 rate=24 size=64x64 audio=48000\n\
         \x20 world frame=metric_y_up seconds=0.5\n\
         \x20   output\n\
         \x20     overlay g1 kind=solid start=0 dur=352800000\n",
    )
    .unwrap();
    // What gauge-mcp answers an agent's `make` with, the person being asked: the ask in words.
    let router = gauge_mcp::GaugeMcpRouter::new(&project.0, Some(&gauged())).unwrap();
    router.set_permissions(Some(gauge_mcp::permissions::Permissions::default()));
    let answered = router.call("make", json!({"media": "m1", "why": why}));
    drop(router);
    assert_eq!(answered["result"]["status"], "asked", "{answered}");

    // Claude Code makes the call, and gauge-mcp's answer is the text of its result.
    let claude = PathBuf::from(std::env::var_os("GAUGE_CLAUDE_BIN").unwrap());
    let folder = Project(claude.parent().unwrap().to_owned());
    fs::create_dir_all(&folder.0).unwrap();
    let said = [
        json!({"type": "system", "subtype": "init", "session_id": "stand-in", "mcp_servers": []}),
        json!({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1",
            "name": "mcp__gauge__make", "input": {"media": "m1", "why": why}}]}}),
        json!({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1",
            "content": [{"type": "text", "text": answered.to_string()}]}]}}),
        json!({"type": "result", "subtype": "success", "is_error": false,
            "result": "I asked to make m1."}),
    ]
    .iter()
    .map(|line| format!("{line}\n"))
    .collect::<String>();
    fs::write(folder.0.join("said.jsonl"), said).unwrap();
    fs::write(&claude, REPLAYING_CLAUDE).unwrap();
    fs::set_permissions(&claude, fs::Permissions::from_mode(0o755)).unwrap();

    let mut bridge = Bridge::open(&project.0, &gauged());
    assert!(send(
        &mut bridge,
        &json!({"type": "agent", "text": "Make m1 wider", "provider": "claude-code"})
    ));
    let mut events = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    let kept = loop {
        match poll(&mut bridge) {
            Some(event)
                if event["type"] == "conversation" && event["items"][1]["kind"] == "gauge" =>
            {
                break event;
            }
            Some(event) => events.push(event),
            None => {
                assert!(
                    Instant::now() < deadline,
                    "the turn was not kept: {events:?}"
                );
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    };
    let kept = kept["items"][1]["asks"][0].clone();
    Some((answered["result"].clone(), kept))
}

/// What an agent made for the person to take is kept with its answer, said from the project's
/// folder: the cut once its render is over, and a hand-off as it is written. A render that
/// has only started, and a draft, leave nothing to take.
#[cfg(unix)]
#[test]
fn what_an_agent_makes_for_the_person_to_take_is_kept_with_its_answer() {
    let test = "api::what_an_agent_makes_for_the_person_to_take_is_kept_with_its_answer";
    let named = std::env::temp_dir()
        .join(format!("kq-files-{}", std::process::id()))
        .join("claude");
    if !alone(
        test,
        &[
            ("GAUGE_CLAUDE_BIN", named.as_os_str()),
            ("GAUGE_MCP_BIN", "gauge-mcp".as_ref()),
        ],
    ) {
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    let project = Project::new();
    fs::write(
        project.0.join("project.gauge"),
        "gauge 1\nproject name=\"Files\"\n\
         sequence s1 name=\"Cut\" rate=24 size=64x64 audio=48000\n\
         \x20 world frame=metric_y_up seconds=0.5\n\
         \x20   output\n\
         \x20     overlay g1 kind=solid start=0 dur=352800000\n",
    )
    .unwrap();
    let at = |file: &str| project.0.join(file).to_string_lossy().into_owned();
    // What `produce` answers, in the order an agent would hear it.
    let answers = [
        json!({"job": "r1", "status": "running", "deliverable": true,
            "output": at("deliveries/Cut_master.mov")}),
        json!({"job": "r1", "status": "completed", "deliverable": true,
            "output": at("deliveries/Cut_master.mov")}),
        json!({"handoff": "srt", "sequence": "s1", "output": at("deliveries/Cut.srt")}),
        json!({"job": "r2", "status": "completed", "deliverable": false,
            "output": at("renders/draft.mp4")}),
    ];
    let claude = PathBuf::from(std::env::var_os("GAUGE_CLAUDE_BIN").unwrap());
    let folder = Project(claude.parent().unwrap().to_owned());
    fs::create_dir_all(&folder.0).unwrap();
    let mut said = vec![
        json!({"type": "system", "subtype": "init", "session_id": "stand-in", "mcp_servers": []}),
    ];
    for (index, answer) in answers.iter().enumerate() {
        let id = format!("t{index}");
        said.push(
            json!({"type": "assistant", "message": {"content": [{"type": "tool_use",
            "id": id, "name": "mcp__gauge__produce", "input": {"op": "render"}}]}}),
        );
        said.push(json!({"type": "user", "message": {"content": [{"type": "tool_result",
            "tool_use_id": id,
            "content": [{"type": "text", "text": json!({"ok": true, "result": answer}).to_string()}]}]}}));
    }
    said.push(
        json!({"type": "result", "subtype": "success", "is_error": false,
        "result": "The master is in deliveries."}),
    );
    let said: String = said.iter().map(|line| format!("{line}\n")).collect();
    fs::write(folder.0.join("said.jsonl"), said).unwrap();
    fs::write(&claude, REPLAYING_CLAUDE).unwrap();
    fs::set_permissions(&claude, fs::Permissions::from_mode(0o755)).unwrap();

    let mut bridge = Bridge::open(&project.0, &gauged());
    assert!(send(
        &mut bridge,
        &json!({"type": "agent", "text": "Give me the master", "provider": "claude-code"})
    ));
    let mut events = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    let kept = loop {
        match poll(&mut bridge) {
            Some(event)
                if event["type"] == "conversation" && event["items"][1]["kind"] == "gauge" =>
            {
                break event["items"][1].clone();
            }
            Some(event) => events.push(event),
            None => {
                assert!(
                    Instant::now() < deadline,
                    "the turn was not kept: {events:?}"
                );
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    };
    assert_eq!(
        kept["files"],
        json!(["deliveries/Cut_master.mov", "deliveries/Cut.srt"]),
        "{kept}"
    );
    let steps: Vec<&str> = kept["steps"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|step| step.as_str())
        .collect();
    assert_eq!(
        steps,
        [
            "Rendering Cut_master.mov",
            "Rendered Cut_master.mov",
            "Exported Cut.srt",
            "Rendered draft.mp4"
        ],
        "{kept}"
    );
    // The file of the conversation keeps them, for the next time it is opened.
    let on_disk = fs::read_dir(project.0.join(".gauge").join("conversations"))
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|entry| fs::read_to_string(entry.ok()?.path()).ok())
        .collect::<String>();
    assert!(on_disk.contains("deliveries/Cut_master.mov"), "{on_disk}");
}

/// An agent's ask reaches the editor in the parts gauge-mcp wrote its words from, in the
/// conversation that keeps it: the editor shows those, and does
/// not read them back out of words worded for the agent.
#[cfg(unix)]
#[test]
fn an_agents_ask_reaches_the_editor_in_its_parts() {
    // A why whose second line reads like a step is the agent's words all the same.
    let why = "the wider look you wanted\n1. keeps the window's light";
    let Some((asked, kept)) =
        asked_through_claude_code("api::an_agents_ask_reaches_the_editor_in_its_parts", why)
    else {
        return;
    };
    let steps = &asked["steps"];
    assert!(
        steps.as_array().is_some_and(|steps| !steps.is_empty()),
        "{asked}"
    );
    {
        let ask = &kept;
        assert_eq!(ask["media"], "m1", "{ask}");
        assert_eq!(ask["take"], 1, "{ask}");
        assert_eq!(ask["why"], why, "{ask}");
        assert_eq!(&ask["steps"], steps, "{ask}");
        assert_eq!(ask["text"], asked["ask"], "{ask}");
    }
}

/// An ask too long to keep whole reaches the editor as its words do, cut short: its parts
/// as far as they fit, in the order its words have them, and no further.
#[cfg(unix)]
#[test]
fn a_long_ask_reaches_the_editor_cut_short() {
    let why = "the window's light falls across the wall and stays there, ".repeat(100);
    let Some((asked, kept)) =
        asked_through_claude_code("api::a_long_ask_reaches_the_editor_cut_short", &why)
    else {
        return;
    };
    {
        let ask = &kept;
        let text = ask["text"].as_str().unwrap();
        let cut = text.strip_suffix('…').expect("the words are cut short");
        assert!(asked["ask"].as_str().unwrap().starts_with(cut), "{ask}");
        // The why is as much of it as fits, and nothing comes after it.
        let kept_why = ask["why"].as_str().expect("the why is kept");
        let begun = kept_why.strip_suffix('…').expect("the why is cut short");
        assert!(why.trim().starts_with(begun), "{ask}");
        assert!(kept_why.len() <= 4 * 1024, "{}", kept_why.len());
        assert!(ask["steps"].is_null() && ask["notes"].is_null(), "{ask}");
    }
}

/// Stands in for Claude Code in `--input-format stream-json`: reads the first
/// user NDJSON line, emits thinking + a failed MCP tool call (with structured
/// object error), waits for a mid-turn steered user NDJSON line on stdin, and
/// finishes quoting the steer so the test verifies live delivery end to end.
#[cfg(unix)]
const STEERING_CLAUDE: &str = r#"#!/bin/sh
IFS= read -r _first
printf '%s\n' '{"type":"system","subtype":"init","session_id":"steer-1","mcp_servers":[]}'
printf '%s\n' '{"type":"stream_event","event":{"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"Checking timeline first."}}}'
printf '%s\n' '{"type":"assistant","message":{"content":[{"type":"tool_use","id":"t1","name":"mcp__gauge__edit","input":{}}]}}'
printf '%s\n' '{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"t1","is_error":true,"content":[{"type":"text","text":"{\"ok\":false,\"error\":{\"code\":\"INVALID_ARGUMENTS\",\"message\":\"missing script\"}}"}]}]}}'
if IFS= read -r steer; then
  printf '%s\n' "{\"type\":\"result\",\"subtype\":\"success\",\"is_error\":false,\"result\":\"Steered OK\"}"
else
  printf '%s\n' '{"type":"result","subtype":"success","is_error\":false,"result":"No steer"}'
fi
"#;

#[cfg(unix)]
#[test]
fn mid_turn_steer_thinking_and_failed_tool_reason_flow_through_claude_code() {
    let named = std::env::temp_dir()
        .join(format!("kq-steer-{}", std::process::id()))
        .join("claude");
    if !alone(
        "api::mid_turn_steer_thinking_and_failed_tool_reason_flow_through_claude_code",
        &[
            ("GAUGE_CLAUDE_BIN", named.as_os_str()),
            ("GAUGE_MCP_BIN", "gauge-mcp".as_ref()),
        ],
    ) {
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    let claude = PathBuf::from(std::env::var_os("GAUGE_CLAUDE_BIN").unwrap());
    let folder = Project(claude.parent().unwrap().to_owned());
    fs::create_dir_all(&folder.0).unwrap();
    fs::write(&claude, STEERING_CLAUDE).unwrap();
    fs::set_permissions(&claude, fs::Permissions::from_mode(0o755)).unwrap();

    let project = Project::new();
    let mut bridge = Bridge::open(&project.0, &gauged());
    assert!(send(
        &mut bridge,
        &json!({"type": "agent", "text": "Trim opening", "provider": "claude-code"})
    ));

    let mut saw_thinking = false;
    let mut failed_tool_text = None;
    let mut saw_steered = false;
    let mut steered_sent = false;
    let mut events = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    let kept = loop {
        match poll(&mut bridge) {
            Some(event) => {
                if event["type"] == "agent" && event["kind"] == "thinking" {
                    saw_thinking = true;
                }
                if event["type"] == "agent" && event["kind"] == "tool" && event["state"] == "failed"
                {
                    failed_tool_text = event["text"].as_str().map(str::to_owned);
                    if !steered_sent {
                        assert!(send(
                            &mut bridge,
                            &json!({"type": "agent_steer", "text": "keep first 2s", "at": 2.0})
                        ));
                        steered_sent = true;
                    }
                }
                if event["type"] == "agent" && event["kind"] == "steered" {
                    saw_steered = true;
                }
                if event["type"] == "conversation"
                    && event["items"]
                        .as_array()
                        .is_some_and(|items| items.last().is_some_and(|i| i["kind"] == "gauge"))
                {
                    break event;
                }
                events.push(event);
            }
            None => {
                assert!(Instant::now() < deadline, "turn timed out: {events:?}");
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    };

    assert!(saw_thinking, "expected live thinking update");
    assert!(saw_steered, "expected live steered update");
    assert!(
        failed_tool_text
            .as_deref()
            .is_some_and(|text| text.contains("missing script")),
        "expected structured MCP error reason in failed tool text, got: {failed_tool_text:?}"
    );
    let items = kept["items"].as_array().unwrap();
    assert_eq!(
        items.len(),
        3,
        "expected initial prompt, mid-turn steer, and gauge reply: {items:?}"
    );
    assert_eq!(items[0]["kind"], "you");
    assert_eq!(items[0]["text"], "Trim opening");
    assert_eq!(items[1]["kind"], "you");
    assert_eq!(items[1]["text"], "keep first 2s");
    assert_eq!(items[2]["kind"], "gauge");
    assert_eq!(items[2]["text"], "Steered OK");
    assert_eq!(items[2]["thinking"], "Checking timeline first.");
    assert_eq!(items[2]["failedSteps"], json!([0]));
}

/// The `gauge-bridge` program on a project, with what it writes read a line at a time.
struct Served {
    program: std::process::Child,
    input: Option<std::process::ChildStdin>,
    lines: std::sync::mpsc::Receiver<Value>,
}

impl Served {
    #[expect(
        clippy::disallowed_methods,
        reason = "a test runs the program it checks, and ends it itself"
    )]
    fn on(project: &Project) -> Self {
        use std::io::BufRead;
        use std::process::{Command, Stdio};
        let mut program = Command::new(env!("CARGO_BIN_EXE_gauge-bridge"))
            .arg("--dir")
            .arg(&project.0)
            .arg("--gauged")
            .arg(gauged())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("gauge-bridge starts");
        let input = program.stdin.take();
        let output = std::io::BufReader::new(program.stdout.take().expect("its stdout"));
        let (said, lines) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in output.lines().map_while(Result::ok) {
                let line = serde_json::from_str(&line).expect("each line it writes is JSON");
                if said.send(line).is_err() {
                    break;
                }
            }
        });
        Self {
            program,
            input,
            lines,
        }
    }

    fn say(&mut self, line: &str) {
        use std::io::Write;
        let input = self.input.as_mut().expect("its stdin");
        writeln!(input, "{line}").expect("it takes a line");
        input.flush().expect("it takes a line");
    }

    /// The next line it writes that `wanted` holds of, with those passed over on the way.
    /// It comes within a minute, however many others do.
    fn next(&mut self, wanted: impl Fn(&Value) -> bool) -> (Value, Vec<Value>) {
        let until = Instant::now() + Duration::from_secs(60);
        let mut passed = Vec::new();
        loop {
            let left = until.saturating_duration_since(Instant::now());
            let line = self
                .lines
                .recv_timeout(left)
                .unwrap_or_else(|_| panic!("the line never came; it wrote {passed:?}"));
            if wanted(&line) {
                return (line, passed);
            }
            passed.push(line);
        }
    }

    /// Its exit status once it has ended, which it does soon.
    fn ended(&mut self) -> Option<i32> {
        let until = Instant::now() + Duration::from_secs(60);
        loop {
            if let Some(status) = self.program.try_wait().expect("it is this test's") {
                return status.code();
            }
            assert!(Instant::now() < until, "gauge-bridge did not end");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Its exit status once its input has ended.
    fn ends(mut self) -> Option<i32> {
        drop(self.input.take());
        self.ended()
    }
}

impl Drop for Served {
    fn drop(&mut self) {
        let _ = self.program.kill();
        let _ = self.program.wait();
    }
}

/// Another program holds a project through the bridge with nothing but lines of JSON: it is
/// told the wire's version before anything else, its commands are taken as the editor's
/// are, the events come numbered with none missing, and a line that is no command, or a
/// command the bridge will not take, is answered by its number and its own id while the
/// rest goes on.
#[test]
fn the_bridge_is_served_to_another_program_as_lines_of_json() {
    let project = Project::new();
    let mut served = Served::on(&project);

    let (hello, before) = served.next(|_| true);
    assert_eq!(before, Vec::<Value>::new());
    assert_eq!(
        hello,
        json!({ "hello": { "wire": gauge_bridge::WIRE_VERSION, "gauge": env!("CARGO_PKG_VERSION") } })
    );

    served.say(&format!(
        r#"{{"hello":{{"wire":{}}}}}"#,
        gauge_bridge::WIRE_VERSION
    ));
    served.say("not json");
    served.say(r#"{"id":"a","command":{"type":"no_such_command"}}"#);
    served.say(r#"{"id":5,"command":{"type":"seek","position":-1.0,"scrub":false}}"#);
    // One it takes, and says it has: the project holds no such proposal, and says so.
    served.say(
        r#"{"id":"p","command":{"type":"preview","proposalId":"proposal-none","start":0.0,"duration":1.0}}"#,
    );
    // And a line that is not text at all is answered as any other that does not read.
    {
        use std::io::Write;
        let input = served.input.as_mut().expect("its stdin");
        input.write_all(b"\xff\xfe\n").expect("it takes a line");
        input.flush().expect("it takes a line");
    }
    served.say(r#"{"id":[1],"command":{"type":"refresh"},"more":1}"#);

    let mut seen = Vec::new();
    let (unreadable, passed) = served.next(|line| line["error"]["line"] == 2);
    seen.extend(passed);
    assert_eq!(unreadable["error"]["code"], "UNREADABLE");
    assert_eq!(unreadable["error"].get("id"), None);
    let (unknown, passed) = served.next(|line| line["error"]["line"] == 3);
    seen.extend(passed);
    assert_eq!(unknown["error"]["code"], "UNREADABLE");
    assert_eq!(unknown["error"]["id"], "a");
    let (refused, passed) = served.next(|line| line["error"]["line"] == 4);
    seen.extend(passed);
    assert_eq!(refused["error"]["code"], "INVALID");
    assert_eq!(refused["error"]["id"], 5);

    let (taken, passed) = served.next(|line| line.get("taken").is_some());
    seen.extend(passed);
    assert_eq!(taken, json!({ "taken": { "id": "p", "line": 5 } }));
    let (bytes, passed) = served.next(|line| line["error"]["line"] == 6);
    seen.extend(passed);
    assert_eq!(bytes["error"]["code"], "UNREADABLE");
    let (more, passed) = served.next(|line| line["error"]["line"] == 7);
    seen.extend(passed);
    assert_eq!(more["error"]["code"], "UNREADABLE");
    assert_eq!(more["error"]["id"], json!([1]));

    // The project is there to read, as the editor reads it (a `state` with its document),
    // and the command that was taken is answered by an event of the project's.
    let has = |seen: &[Value], wanted: &dyn Fn(&Value) -> bool| {
        seen.iter().any(|line| wanted(&line["event"]))
    };
    let state = |event: &Value| event["snapshot"]["document"].is_string();
    let answered = |event: &Value| {
        event["type"] == "error"
            && event["message"]
                .as_str()
                .is_some_and(|message| message.contains("proposal-none"))
    };
    let until = Instant::now() + Duration::from_secs(60);
    while !(has(&seen, &state) && has(&seen, &answered)) {
        assert!(Instant::now() < until, "no state or no answer in {seen:?}");
        let (line, passed) = served.next(|line| line.get("event").is_some());
        assert_eq!(passed, Vec::<Value>::new(), "every error was read above");
        seen.push(line);
    }
    let numbers: Vec<u64> = seen
        .iter()
        .filter_map(|line| line.get("seq").and_then(Value::as_u64))
        .collect();
    assert_eq!(numbers, (1..=numbers.len() as u64).collect::<Vec<_>>());
    for line in &seen {
        let event = line.get("event").expect("what is not an error is an event");
        let read: gauge_bridge::Event =
            serde_json::from_value(event.clone()).expect("an event reads as one");
        assert!(!matches!(read, gauge_bridge::Event::Unknown), "{event}");
    }
    assert_eq!(served.ends(), Some(0));
}

/// A program written against another version of the wire is told so and the bridge ends,
/// rather than going on being misread: one of the version before this one, whose commands
/// and events this one no longer has all of, and one of a version to come.
#[test]
fn a_program_of_another_wire_version_is_told_so_and_the_bridge_ends() {
    let project = Project::new();
    assert_eq!(gauge_bridge::WIRE_VERSION, 3);
    for theirs in [1, 2, gauge_bridge::WIRE_VERSION + 1] {
        let mut served = Served::on(&project);
        served.say(&format!(r#"{{"id":1,"hello":{{"wire":{theirs}}}}}"#));
        let (mismatch, _) = served.next(|line| line.get("error").is_some());
        assert_eq!(mismatch["error"]["code"], "WIRE_MISMATCH", "{theirs}");
        assert_eq!(mismatch["error"]["id"], 1);
        // It ends of its own accord, its input still open.
        assert_eq!(served.ended(), Some(1), "{theirs}");
    }

    // And a folder that is not there is not made into a project.
    let missing = project.0.join("no-such-project");
    let mut served = Served::on(&Project(missing.clone()));
    assert_eq!(served.ended(), Some(1));
    assert!(!missing.exists());
}

/// More commands at once than the bridge's queues hold are all taken, in the order they
/// came: one that finds no room waits for it, and none is refused or passed by another.
#[test]
fn a_burst_of_commands_to_the_served_bridge_is_taken_whole_and_in_order() {
    let project = Project::new();
    let mut served = Served::on(&project);
    const BURST: u64 = 200;
    let mut burst = String::new();
    for id in 0..BURST {
        burst.push_str(&format!(r#"{{"id":{id},"command":{{"type":"refresh"}}}}"#));
        burst.push('\n');
    }
    served.say(burst.trim_end());
    let mut taken = Vec::new();
    while taken.len() < BURST as usize {
        let (line, _) =
            served.next(|line| line.get("event").is_none() && line.get("hello").is_none());
        assert_eq!(line.get("error"), None, "none is refused");
        taken.push(line["taken"]["id"].as_u64().expect("an id"));
    }
    assert_eq!(taken, (0..BURST).collect::<Vec<_>>());
    assert_eq!(served.ends(), Some(0));
}
