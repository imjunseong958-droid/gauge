//! kerf-mcp as an MCP host runs it: JSON-RPC on stdin and stdout.

use serde_json::Value;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// What kerf-mcp warns of goes to stderr, which the host keeps, at the level it logs at when
/// RUST_LOG says nothing; stdout carries MCP and nothing else. The warning here is of a clip's
/// media that cannot be indexed for the cuts asked about.
#[test]
fn a_warning_goes_to_stderr_and_stdout_carries_only_mcp() {
    let directory = tempfile::TempDir::new().unwrap();
    std::fs::write(directory.path().join("shot.mp4"), "not a video").unwrap();
    // The clip plays the first half of its media: a cut into its sound.
    std::fs::write(
        directory.path().join("project.kerf"),
        "kerf 1
project name=\"Stdio\"
media m1 path=\"shot.mp4\" rate=30 dur=00:00:04:00 video=320x180 audio=1ch@48000
sequence s1 rate=30 size=320x180
  track A1 audio
    clip a1 media=m1 at=00:00:00:00 dur=00:00:02:00
",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/kerfd");
    #[expect(
        clippy::disallowed_methods,
        reason = "kerf-mcp under test, talked to over its pipes and waited on"
    )]
    let mut mcp = Command::new(env!("CARGO_BIN_EXE_kerf-mcp"))
        .arg("--dir")
        .arg(directory.path())
        .env("KERFD_BIN", &kerfd)
        .env_remove("RUST_LOG")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = mcp.stdin.take().unwrap();
    for message in [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"stdio-test","version":"0"}}}"#,
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"observe","arguments":{"op":"measure","cuts":true}}}"#,
    ] {
        writeln!(input, "{message}").unwrap();
    }
    // The host is done: kerf-mcp answers what it was asked, and ends.
    drop(input);
    let output = mcp.wait_with_output().unwrap();
    assert!(output.status.success(), "{output:?}");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("WARN"), "{stderr}");
    assert!(stderr.contains("was not indexed for its cuts"), "{stderr}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let answers: Vec<Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).unwrap_or_else(|_| panic!("not MCP: {line}")))
        .collect();
    let ids: Vec<&Value> = answers.iter().map(|answer| &answer["id"]).collect();
    assert_eq!(ids, [1, 2], "{stdout}");
    assert!(answers[1]["result"].is_object(), "{stdout}");
}

/// A script the agent runs is started without the provider keys kerf-mcp was given, and with
/// the keychain off for the `kerf` it calls, so a script that prints its environment puts no
/// key in the tool's answer; the rest of its environment it keeps.
#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "Python looked for, and kerf-mcp under test talked to over its pipes and waited on"
)]
fn a_script_the_agent_runs_is_given_no_provider_key() {
    let python = ["python3", "python"]
        .into_iter()
        .find(|python| Command::new(python).arg("--version").output().is_ok());
    assert!(
        python.is_some(),
        "a script is run with Python 3: install it, as `python3` on the PATH"
    );
    let directory = tempfile::TempDir::new().unwrap();
    std::fs::write(
        directory.path().join("project.kerf"),
        "kerf 1\nproject name=\"Keys\"\nsequence s1 rate=30 size=320x180\n",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/kerfd");
    let keys = [
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_API_KEY",
        "KERF_GENERATION_KEY",
    ];
    let mut mcp = Command::new(env!("CARGO_BIN_EXE_kerf-mcp"));
    mcp.arg("--dir")
        .arg(directory.path())
        .env("KERFD_BIN", &kerfd)
        .env("KERF_AGENT", directory.path().join("no-agent.json"))
        .env("KERF_AGENT_PERMISSIONS", "auto")
        .env("KERF_AGENT_RUN_SCRIPTS", "true")
        .env("KERF_TEST_PLAIN", "kept")
        .env_remove("KERF_SECRETS");
    for key in keys {
        mcp.env(key, format!("secret-{key}"));
    }
    let mut mcp = mcp
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // What a script that prints its environment would show of these, and every name whose
    // value is one of the keys.
    let script = "import json, os\n\
        said = {name: os.environ.get(name) for name in \
            ['KERF_SECRETS', 'KERF_TEST_PLAIN', 'KERF_ACTING_AS']}\n\
        said['keys'] = sorted(k for k, v in os.environ.items() if v.startswith('secret-'))\n\
        print(json.dumps(said))\n";
    let call = serde_json::json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "python", "arguments": {"script": script, "name": "environment"}}});
    let mut input = mcp.stdin.take().unwrap();
    for message in [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"stdio-test","version":"0"}}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#.to_owned(),
        call.to_string(),
    ] {
        writeln!(input, "{message}").unwrap();
    }
    drop(input);
    let output = mcp.wait_with_output().unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let answer: Value = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|answer| answer["id"] == 2)
        .unwrap_or_else(|| panic!("no answer: {stdout}"));
    let text = answer["result"]["content"][0]["text"].as_str().unwrap();
    for key in keys {
        assert!(!text.contains(&format!("secret-{key}")), "{key}: {text}");
    }
    let body: Value = serde_json::from_str(text).unwrap();
    let ran = &body["result"];
    assert_eq!(ran["status"], "ran", "{text}");
    let environment: Value = serde_json::from_str(ran["stdout"].as_str().unwrap().trim())
        .unwrap_or_else(|error| panic!("{error}: {text}"));
    assert_eq!(environment["keys"], serde_json::json!([]), "{environment}");
    assert_eq!(environment["KERF_SECRETS"], "off", "{environment}");
    assert_eq!(environment["KERF_TEST_PLAIN"], "kept", "{environment}");
    assert!(environment["KERF_ACTING_AS"].is_string(), "{environment}");
}

/// Kerf's generation server, `services/kerf-gen`, with its fake model, on a free port of this
/// machine, with a key it takes; stopped when it is dropped. `None` where there is no Python.
struct GenerationServer {
    child: std::process::Child,
    url: String,
    key: String,
}

impl GenerationServer {
    #[expect(
        clippy::disallowed_methods,
        reason = "a test starts the server it speaks to, and kills it when it is done with it"
    )]
    fn start(data: &std::path::Path) -> Option<Self> {
        use std::io::BufRead;
        let script =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../services/kerf-gen/kerf-gen");
        let python = |words: &[&str]| {
            let mut command = Command::new("python3");
            command.arg(&script).args(words).arg("--data").arg(data);
            command
        };
        let Ok(added) = python(&["key", "add"]).output() else {
            eprintln!("skipping: no python3 to run the generation server");
            return None;
        };
        assert!(added.status.success(), "{added:?}");
        let key = String::from_utf8(added.stdout).unwrap().trim().to_owned();
        let mut child = python(&["serve", "--listen", "127.0.0.1:0", "--model", "fake"])
            .stdout(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut first = String::new();
        std::io::BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut first)
            .unwrap();
        let url = first
            .trim()
            .strip_prefix("listening on ")
            .unwrap_or_else(|| panic!("the server said {first:?}"))
            .to_owned();
        Some(Self { child, url, key })
    }
}

impl Drop for GenerationServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// What kerf-mcp, started on `directory` with `environment`, answers each of `calls` of its
/// tools, in order: each the `tools/call` result's JSON body, and all it printed.
#[expect(
    clippy::disallowed_methods,
    reason = "kerf-mcp under test, talked to over its pipes and waited on"
)]
fn answers(
    directory: &std::path::Path,
    environment: &[(&str, &str)],
    calls: &[Value],
) -> (Vec<Value>, String) {
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/kerfd");
    let mut mcp = Command::new(env!("CARGO_BIN_EXE_kerf-mcp"));
    mcp.arg("--dir")
        .arg(directory)
        .env("KERFD_BIN", &kerfd)
        .env("KERF_AGENT", directory.join("no-agent.json"))
        .env("KERF_GPU", "0")
        .env_remove("KERF_GENERATION_KEY")
        .env_remove("RUST_LOG");
    for (name, value) in environment {
        mcp.env(name, value);
    }
    let mut mcp = mcp
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = mcp.stdin.take().unwrap();
    for message in [
        r#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"stdio-test","version":"0"}}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#.to_owned(),
    ]
    .into_iter()
    .chain(calls.iter().enumerate().map(|(k, call)| {
        serde_json::json!({"jsonrpc": "2.0", "id": k + 1, "method": "tools/call",
            "params": call})
        .to_string()
    })) {
        writeln!(input, "{message}").unwrap();
    }
    drop(input);
    let output = mcp.wait_with_output().unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let printed = format!("{stdout}{}", String::from_utf8_lossy(&output.stderr));
    let bodies = (1..=calls.len())
        .map(|id| {
            let answer: Value = stdout
                .lines()
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .find(|answer| answer["id"] == id)
                .unwrap_or_else(|| panic!("no answer {id}: {printed}"));
            let text = answer["result"]["content"][0]["text"].as_str().unwrap();
            serde_json::from_str(text).unwrap_or_else(|_| serde_json::json!({"text": text}))
        })
        .collect();
    (bodies, printed)
}

/// `produce` `export_kpb` with `kpb2.live` streams a sequence's frames through the person's
/// Posterior v2 render model, as `kerf posterior stream` does, and writes the frames it made as
/// a `.kpb2` file: only where the person lets an agent run previews on its own, never more frames than a
/// preview makes, and with the key in no answer, and nothing written, where the server does
/// not take it.
#[test]
fn an_agent_streams_frames_through_a_render_model_as_a_preview_runs() {
    let folder = tempfile::TempDir::new().unwrap();
    let Some(server) = GenerationServer::start(&folder.path().join("server")) else {
        return;
    };
    let directory = folder.path().join("project");
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(
        directory.join("project.kerf"),
        concat!(
            "kerf 1\nproject name=\"t\"\nsequence s1 rate=24 size=32x18 audio=48000\n",
            "  track V1 video\n    clip room gen=mesh@1 at=0f dur=8f role=shell\n",
            "      set kind=box width=4 length=4 height=2.5 z=1.0 color=#8899aa\n",
            "  track V2 video\n    clip key gen=light@1 at=0f dur=8f\n",
            "      set kind=directional x=1 y=-1 z=0.5 intensity=1.5\n",
        ),
    )
    .unwrap();
    let settings = folder.path().join("generation.json");
    std::fs::write(
        &settings,
        format!(
            r#"{{"providers": {{"live": {{"url": "{}", "protocol": "posterior-v2"}}}}}}"#,
            server.url
        ),
    )
    .unwrap();
    let settings = settings.to_str().unwrap().to_owned();
    let cache = folder.path().join("cache").to_str().unwrap().to_owned();
    let stream = |frames: &str| {
        serde_json::json!({"name": "produce", "arguments": {"op": "export_kpb",
            "kpb2": {"out": "assets/live.kpb2", "frames": frames, "live": {"chunk": 4}}}})
    };
    let out = directory.join("assets/live.kpb2");
    let call = |mode: &str, key: &str, asked: Value| {
        let (mut said, printed) = answers(
            &directory,
            &[
                ("KERF_GENERATION", settings.as_str()),
                ("KERF_GENERATION_CACHE", cache.as_str()),
                ("KERF_GENERATION_KEY", key),
                ("KERF_SECRETS", "off"),
                ("KERF_AGENT_PERMISSIONS", mode),
            ],
            &[asked],
        );
        (said.remove(0), printed)
    };

    // Asked of the person, as a preview is, where they keep the agent's calls for review.
    let (said, printed) = call("ask", &server.key, stream("0..4"));
    assert_eq!(said["ok"], false, "{printed}");
    assert_eq!(said["error"]["code"], "PERMISSIONS", "{printed}");
    assert!(!out.exists());

    // No more frames than a preview makes, refused before the server is asked.
    let (said, printed) = call("auto", &server.key, stream("0..8,0..8,0..8,0..8,0..8"));
    assert_eq!(said["error"]["code"], "INVALID_ARGUMENTS", "{printed}");
    assert!(
        said["error"]["message"]
            .as_str()
            .unwrap()
            .contains("more than the 33"),
        "{printed}"
    );

    // A key the server does not take: said, never shown, and nothing written.
    let wrong = "kg_not-the-servers-key";
    let (said, printed) = call("auto", wrong, stream("0..4"));
    assert_eq!(said["ok"], false, "{printed}");
    assert!(
        said["error"]["message"]
            .as_str()
            .unwrap()
            .contains("did not take the key"),
        "{printed}"
    );
    assert!(!printed.contains(wrong), "{printed}");
    assert!(!out.exists());

    let (said, printed) = call("auto", &server.key, stream("0..4,2..6"));
    assert_eq!(said["ok"], true, "{printed}");
    assert!(!printed.contains(&server.key), "{printed}");
    let streamed = &said["result"]["live"];
    let frames: Vec<i64> = streamed["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|frame| frame["frame"].as_i64().unwrap())
        .collect();
    assert_eq!(frames, [0, 1, 2, 3, 2, 3, 4, 5], "{printed}");
    assert_eq!(streamed["made"], 8, "{printed}");
    assert_eq!(streamed["out"], "assets/live.kpb2", "{printed}");
    let written = std::fs::read(&out).unwrap();
    assert_eq!(&written[..4], b"KPB2");

    // What is refused without the provider spends no preview and makes no folder: with one
    // preview allowed, the stream after a refused one still runs.
    let one = folder.path().join("one-preview.json");
    std::fs::write(&one, r#"{"permissions": "auto", "previews": 1}"#).unwrap();
    let (said, printed) = answers(
        &directory,
        &[
            ("KERF_GENERATION", settings.as_str()),
            ("KERF_GENERATION_CACHE", cache.as_str()),
            ("KERF_GENERATION_KEY", server.key.as_str()),
            ("KERF_SECRETS", "off"),
            ("KERF_AGENT", one.to_str().unwrap()),
        ],
        &[
            serde_json::json!({"name": "produce", "arguments": {"op": "export_kpb",
                "kpb2": {"out": "never/made/x.kpb2", "scale": 2.0, "live": {}}}}),
            serde_json::json!({"name": "produce", "arguments": {"op": "export_kpb",
                "kpb2": {"out": "assets/once.kpb2", "frames": "0..2", "live": {"chunk": 1}}}}),
        ],
    );
    assert_eq!(said[0]["error"]["code"], "INVALID_ARGUMENTS", "{printed}");
    assert!(!directory.join("never").exists(), "{printed}");
    assert_eq!(said[1]["ok"], true, "{printed}");
    assert_eq!(said[1]["result"]["live"]["made"], 2, "{printed}");

    // Settings with no Posterior v2 server: said by the file's name, not where it is.
    let bare = folder.path().join("bare").join("generation.json");
    std::fs::create_dir_all(bare.parent().unwrap()).unwrap();
    std::fs::write(&bare, r#"{"providers": {}}"#).unwrap();
    let (said, printed) = answers(
        &directory,
        &[
            ("KERF_GENERATION", bare.to_str().unwrap()),
            ("KERF_SECRETS", "off"),
            ("KERF_AGENT_PERMISSIONS", "auto"),
        ],
        &[
            serde_json::json!({"name": "produce", "arguments": {"op": "export_kpb",
            "kpb2": {"out": "assets/none.kpb2", "frames": "0..2", "live": {}}}}),
        ],
    );
    let message = said[0]["error"]["message"].as_str().unwrap();
    assert!(message.contains("generation.json"), "{printed}");
    assert!(
        !printed.contains(folder.path().join("bare").to_str().unwrap()),
        "{printed}"
    );
    assert!(!directory.join("assets/none.kpb2").exists());
}

/// Two consecutive MCP `python` tool turns talk to `kerf-mcp`'s embedded worker endpoint
/// (`KERF_WORKER_ENDPOINT`), share the exact same `kerf-mcp` PID, hit warm Phase 3 caches
/// (`PREVIEW_FRAME_CACHE`, `CompiledWorldsheet`, `QcCache`) on turn 2, and clean up the socket
/// when `kerf-mcp` exits.
#[test]
fn python_tool_reuses_mcp_worker_and_warm_caches_across_turns() {
    let directory = tempfile::TempDir::new().unwrap();
    std::fs::write(
        directory.path().join("project.kerf"),
        concat!(
            "kerf 1\n",
            "project name=\"McpWarmCache\"\n",
            "sequence s1 name=\"Main\" rate=24 size=320x180 audio=48000 start=00:00:00:00\n",
            "  track V1 video\n",
            "    clip bg gen=solid@1 at=0f dur=24f\n",
            "      set color=#1e2d44\n",
            "  track V2 video\n",
            "    clip title1 gen=title@1 at=0f dur=24f\n",
            "      set text=\"WARM\" size=0.08 color=#f5f5f5\n",
        ),
    )
    .unwrap();

    let turn1_script = concat!(
        "import json, os, kpy\n",
        "from kpy import _worker\n",
        "ep = os.environ.get('KERF_WORKER_ENDPOINT', '')\n",
        "w = _worker.get_worker('.')\n",
        "assert w is not None and w.is_endpoint, f'expected endpoint worker, got {w}'\n",
        "before = w.ping()\n",
        "proj = kpy.Project('McpWarmCache', dir='.')\n",
        "st = proj.observe('state')\n",
        "rev = int(st['revision'])\n",
        "proj.observe('frame', at=['0f'])\n",
        "staged = proj.submit([{'op': 'script', 'script': 'set title1 opacity=0.8'}], mode='stage', base_revision=rev, compile_project=False)\n",
        "w.call('tx', {'mode': 'validate'})\n",
        "after = w.ping()\n",
        "print(json.dumps({\n",
        "    'endpoint': ep,\n",
        "    'worker_pid': after['pid'],\n",
        "    'py_pid': os.getpid(),\n",
        "    'proposal': staged.get('proposal'),\n",
        "    'before': before['cacheStats'],\n",
        "    'after': after['cacheStats'],\n",
        "}))\n",
    );

    let turn2_script = concat!(
        "import json, os, kpy\n",
        "from kpy import _worker\n",
        "ep = os.environ.get('KERF_WORKER_ENDPOINT', '')\n",
        "w = _worker.get_worker('.')\n",
        "assert w is not None and w.is_endpoint, f'expected endpoint worker, got {w}'\n",
        "before = w.ping()\n",
        "proj = kpy.Project('McpWarmCache', dir='.')\n",
        "st = proj.observe('state')\n",
        "rev = int(st['revision'])\n",
        "prop = st['proposals'][0]['id']\n",
        "# Validate first (hits warm QcCache from Turn 1 before new derived frames are written),\n",
        "# then query overlapping frame set ['0f', '12f'] (hits warm PREVIEW_FRAME_CACHE + CompiledWorldsheet).\n",
        "w.call('tx', {'mode': 'validate'})\n",
        "proj.observe('frame', at=['0f', '12f'])\n",
        "staged = proj.submit([{'op': 'script', 'script': 'set title1 opacity=0.65'}], mode='revise', proposal=prop, base_revision=rev, compile_project=False)\n",
        "after = w.ping()\n",
        "print(json.dumps({\n",
        "    'endpoint': ep,\n",
        "    'worker_pid': after['pid'],\n",
        "    'py_pid': os.getpid(),\n",
        "    'proposal': staged.get('proposal'),\n",
        "    'before': before['cacheStats'],\n",
        "    'after': after['cacheStats'],\n",
        "}))\n",
    );

    let (bodies, printed) = answers(
        directory.path(),
        &[
            ("KERF_AGENT_PERMISSIONS", "auto"),
            ("KERF_AGENT_RUN_SCRIPTS", "true"),
        ],
        &[
            serde_json::json!({
                "name": "python",
                "arguments": {"name": "turn1", "script": turn1_script}
            }),
            serde_json::json!({
                "name": "python",
                "arguments": {"name": "turn2", "script": turn2_script}
            }),
        ],
    );
    assert_eq!(bodies[0]["ok"], true, "turn1 failed: {printed}");
    assert_eq!(bodies[0]["result"]["status"], "ran", "turn1: {printed}");
    assert_eq!(bodies[1]["ok"], true, "turn2 failed: {printed}");
    assert_eq!(bodies[1]["result"]["status"], "ran", "turn2: {printed}");

    let t1: Value = serde_json::from_str(bodies[0]["result"]["stdout"].as_str().unwrap().trim())
        .unwrap_or_else(|e| panic!("turn1 stdout json {e}: {printed}"));
    let t2: Value = serde_json::from_str(bodies[1]["result"]["stdout"].as_str().unwrap().trim())
        .unwrap_or_else(|e| panic!("turn2 stdout json {e}: {printed}"));

    let endpoint = t1["endpoint"].as_str().unwrap();
    assert!(
        !endpoint.is_empty(),
        "KERF_WORKER_ENDPOINT must be set: {t1}"
    );
    assert_eq!(
        t1["endpoint"], t2["endpoint"],
        "both turns must share endpoint"
    );
    assert_eq!(
        t1["worker_pid"], t2["worker_pid"],
        "both turns must talk to the same kerf-mcp process"
    );
    assert_ne!(
        t1["py_pid"], t2["py_pid"],
        "turns must execute in separate sandboxed Python subprocesses"
    );

    // Turn 2 must hit warm Phase 3 caches populated by Turn 1.
    let pf_before = t2["before"]["previewFrame"]["hits"].as_u64().unwrap();
    let pf_after = t2["after"]["previewFrame"]["hits"].as_u64().unwrap();
    assert!(
        pf_after > pf_before,
        "expected warm PREVIEW_FRAME_CACHE hit on turn 2: before={pf_before}, after={pf_after} (t1={t1}, t2={t2})"
    );
    let ws_before = t2["before"]["worldsheet"]["hits"].as_u64().unwrap();
    let ws_after = t2["after"]["worldsheet"]["hits"].as_u64().unwrap();
    assert!(
        ws_after > ws_before,
        "expected warm CompiledWorldsheet cache hit on turn 2: before={ws_before}, after={ws_after}"
    );
    let qc_before = t2["before"]["qc"]["hits"].as_u64().unwrap();
    let qc_after = t2["after"]["qc"]["hits"].as_u64().unwrap();
    assert!(
        qc_after > qc_before,
        "expected warm QcCache hit on turn 2: before={qc_before}, after={qc_after}"
    );

    // After `kerf-mcp` exits (answers() already waited for exit), the Unix socket must be cleaned up.
    #[cfg(unix)]
    assert!(
        !std::path::Path::new(endpoint).exists(),
        "kerf-mcp worker socket should be removed on exit: {endpoint}"
    );
}
