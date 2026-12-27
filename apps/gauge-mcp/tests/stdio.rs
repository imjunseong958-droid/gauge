//! gauge-mcp as an MCP host runs it: JSON-RPC on stdin and stdout.

use serde_json::Value;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// What gauge-mcp warns of goes to stderr, which the host keeps, at the level it logs at when
/// RUST_LOG says nothing; stdout carries MCP and nothing else. The warning here is of a clip's
/// media that cannot be indexed for the cuts asked about.
#[test]
fn a_warning_goes_to_stderr_and_stdout_carries_only_mcp() {
    let directory = tempfile::TempDir::new().unwrap();
    std::fs::write(directory.path().join("shot.mp4"), "not a video").unwrap();
    // The audio_bed plays the first half of its media: a cut into its sound.
    std::fs::write(
        directory.path().join("project.gauge"),
        "gauge 1
project name=\"Stdio\"
media m1 path=\"shot.mp4\" rate=30 dur=00:00:04:00 video=320x180 audio=1ch@48000
sequence s1 rate=30 size=320x180
  world seconds=2
    physics gravity=0,-9.81,0
      media_source a1 kind=audio_bed media=\"m1\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=1411200000
",
    )
    .unwrap();
    let gauged = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/gauged");
    #[expect(
        clippy::disallowed_methods,
        reason = "gauge-mcp under test, talked to over its pipes and waited on"
    )]
    let mut mcp = Command::new(env!("CARGO_BIN_EXE_gauge-mcp"))
        .arg("--dir")
        .arg(directory.path())
        .env("GAUGED_BIN", &gauged)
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
    // The host is done: gauge-mcp answers what it was asked, and ends.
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

/// A script the agent runs is started without the provider keys gauge-mcp was given, and with
/// the keychain off for the `gauge` it calls, so a script that prints its environment puts no
/// key in the tool's answer; the rest of its environment it keeps.
#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "Python looked for, and gauge-mcp under test talked to over its pipes and waited on"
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
        directory.path().join("project.gauge"),
        "gauge 1\nproject name=\"Keys\"\nsequence s1 rate=30 size=320x180\n",
    )
    .unwrap();
    let gauged = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/gauged");
    let keys = [
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_API_KEY",
        "GAUGE_GENERATION_KEY",
    ];
    let mut mcp = Command::new(env!("CARGO_BIN_EXE_gauge-mcp"));
    mcp.arg("--dir")
        .arg(directory.path())
        .env("GAUGED_BIN", &gauged)
        .env("GAUGE_AGENT", directory.path().join("no-agent.json"))
        .env("GAUGE_AGENT_PERMISSIONS", "auto")
        .env("GAUGE_AGENT_RUN_SCRIPTS", "true")
        .env("GAUGE_TEST_PLAIN", "kept")
        .env_remove("GAUGE_SECRETS");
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
            ['GAUGE_SECRETS', 'GAUGE_TEST_PLAIN', 'GAUGE_ACTING_AS']}\n\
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
    assert_eq!(environment["GAUGE_SECRETS"], "off", "{environment}");
    assert_eq!(environment["GAUGE_TEST_PLAIN"], "kept", "{environment}");
    assert!(environment["GAUGE_ACTING_AS"].is_string(), "{environment}");
}

/// What gauge-mcp, started on `directory` with `environment`, answers each of `calls` of its
/// tools, in order: each the `tools/call` result's JSON body, and all it printed.
#[expect(
    clippy::disallowed_methods,
    reason = "gauge-mcp under test, talked to over its pipes and waited on"
)]
fn answers(
    directory: &std::path::Path,
    environment: &[(&str, &str)],
    calls: &[Value],
) -> (Vec<Value>, String) {
    let gauged = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/gauged");
    let mut mcp = Command::new(env!("CARGO_BIN_EXE_gauge-mcp"));
    mcp.arg("--dir")
        .arg(directory)
        .env("GAUGED_BIN", &gauged)
        .env("GAUGE_AGENT", directory.join("no-agent.json"))
        .env("GAUGE_GPU", "0")
        .env_remove("GAUGE_GENERATION_KEY")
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

/// `produce` `export_gpb2` writes offline `.gpb2` packets without any external server, and
/// rejects the retired `gpb2.live` field.
#[test]
fn an_agent_packs_offline_gpb2_and_legacy_live_is_refused() {
    let folder = tempfile::TempDir::new().unwrap();
    let directory = folder.path().join("project");
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(
        directory.join("project.gauge"),
        concat!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=32x18 audio=48000\n",
            "  world frame=metric_y_up seconds=1\n",
            "    physics gravity=0,-9.81,0 substeps=2\n",
            "      body room mass=1 static=true pos=0,0,0.5 q=1,0,0,0 shape=\"box:2,1.25,2.5\" color=0.53,0.6,0.67\n",
            "      light key kind=directional pos=1,1,0.5 color=1,1,1 intensity=1.5\n",
            "      sensor cam1 kind=camera pos=0,0,3 q=1,0,0,0\n",
            "    output\n",
            "      cut c1 observer=cam1 out=0 dur=235200000 world=0\n",
        ),
    )
    .unwrap();
    let out = directory.join("assets/packed.gpb2");
    let (said, printed) = answers(
        &directory,
        &[("GAUGE_AGENT_PERMISSIONS", "auto")],
        &[
            serde_json::json!({"name": "produce", "arguments": {"op": "export_gpb2",
                "gpb2": {"out": "assets/live.gpb2", "frames": "0..4", "live": {"chunk": 4}}}}),
            serde_json::json!({"name": "produce", "arguments": {"op": "export_gpb2",
                "gpb2": {"out": "assets/packed.gpb2", "frames": "0..4"}}}),
        ],
    );
    assert_eq!(said[0]["ok"], false, "{printed}");
    assert_eq!(said[0]["error"]["code"], "INVALID_ARGUMENTS", "{printed}");
    assert!(!directory.join("assets/live.gpb2").exists());

    assert_eq!(said[1]["ok"], true, "{printed}");
    assert_eq!(said[1]["result"]["gpb2"]["frames"], 4, "{printed}");
    let written = std::fs::read(&out).unwrap();
    assert_eq!(&written[..4], b"GPB2");
}

/// Two consecutive MCP `python` tool turns talk to `gauge-mcp`'s embedded worker endpoint
/// (`GAUGE_WORKER_ENDPOINT`), share the exact same `gauge-mcp` PID, hit warm Phase 3 caches
/// (`PREVIEW_FRAME_CACHE`, `CompiledWorldsheet`, `QcCache`) on turn 2, and clean up the socket
/// when `gauge-mcp` exits.
#[test]
fn python_tool_reuses_mcp_worker_and_warm_caches_across_turns() {
    let directory = tempfile::TempDir::new().unwrap();
    std::fs::write(
        directory.path().join("project.gauge"),
        concat!(
            "gauge 1\n",
            "project name=\"McpWarmCache\"\n",
            "sequence s1 name=\"Main\" rate=24 size=320x180 audio=48000 start=00:00:00:00\n",
            "  world frame=metric_y_up seconds=1\n",
            "    physics gravity=0,-9.81,0 substeps=2\n",
            "      body bg mass=1 static=true pos=0,0,0 q=1,0,0,0 shape=\"box:1,1,1\" color=0.12,0.18,0.27\n",
            "      sensor cam1 kind=camera pos=0,0,3 q=1,0,0,0\n",
            "    output\n",
            "      cut c1 observer=cam1 out=0 dur=705600000 world=0\n",
            "      overlay title1 kind=title start=0 dur=705600000 text=\"WARM\"\n",
        ),
    )
    .unwrap();

    let turn1_script = concat!(
        "import json, os, gpy\n",
        "from gpy import _worker\n",
        "ep = os.environ.get('GAUGE_WORKER_ENDPOINT', '')\n",
        "w = _worker.get_worker('.')\n",
        "assert w is not None and w.is_endpoint, f'expected endpoint worker, got {w}'\n",
        "before = w.ping()\n",
        "proj = gpy.Project('McpWarmCache', dir='.')\n",
        "st = proj.observe('state')\n",
        "rev = int(st['revision'])\n",
        "proj.observe('frame', at=['0f'])\n",
        "staged = proj.submit([{'op': 'script', 'script': 'output overlay title1 kind=title start=0 dur=705600000 opacity=0.8 text=\"WARM\"'}], mode='stage', base_revision=rev, compile_project=False)\n",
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
        "import json, os, gpy\n",
        "from gpy import _worker\n",
        "ep = os.environ.get('GAUGE_WORKER_ENDPOINT', '')\n",
        "w = _worker.get_worker('.')\n",
        "assert w is not None and w.is_endpoint, f'expected endpoint worker, got {w}'\n",
        "before = w.ping()\n",
        "proj = gpy.Project('McpWarmCache', dir='.')\n",
        "st = proj.observe('state')\n",
        "rev = int(st['revision'])\n",
        "prop = st['proposals'][0]['id']\n",
        "# Validate first (hits warm QcCache from Turn 1 before new derived frames are written),\n",
        "# then query overlapping frame set ['0f', '12f'] (hits warm PREVIEW_FRAME_CACHE + CompiledWorldsheet).\n",
        "w.call('tx', {'mode': 'validate'})\n",
        "proj.observe('frame', at=['0f', '12f'])\n",
        "staged = proj.submit([{'op': 'script', 'script': 'output overlay title1 kind=title start=0 dur=705600000 opacity=0.65 text=\"WARM\"'}], mode='revise', proposal=prop, base_revision=rev, compile_project=False)\n",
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
            ("GAUGE_AGENT_PERMISSIONS", "auto"),
            ("GAUGE_AGENT_RUN_SCRIPTS", "true"),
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
        "GAUGE_WORKER_ENDPOINT must be set: {t1}"
    );
    assert_eq!(
        t1["endpoint"], t2["endpoint"],
        "both turns must share endpoint"
    );
    assert_eq!(
        t1["worker_pid"], t2["worker_pid"],
        "both turns must talk to the same gauge-mcp process"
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

    // After `gauge-mcp` exits (answers() already waited for exit), the Unix socket must be cleaned up.
    #[cfg(unix)]
    assert!(
        !std::path::Path::new(endpoint).exists(),
        "gauge-mcp worker socket should be removed on exit: {endpoint}"
    );
}
