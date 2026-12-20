//! `look`, `edit`, `render`, and `note` against a real kerfd and real
//! footage.

use kerf_mcp::{KerfMcpRouter, McpCode, McpServer, PresetInspection, ToolError};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};
use tempfile::TempDir;

/// The scene `kerf-track`'s own solve tests film, known cameras and all.
use kerf_track::camera::scene;

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn ffmpeg_available() -> bool {
    Command::new("ffmpeg").arg("-version").output().is_ok()
}

/// Four seconds of picture with a cut at 2s, and a tone that stops at 3s.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn footage(directory: &Path) {
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args([
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=320x180:rate=30:duration=2",
        ])
        .args([
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:size=320x180:rate=30:duration=2",
        ])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=3",
        ])
        .args(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono"])
        .args([
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v];[2:a][3:a]concat=n=2:v=0:a=1,atrim=0:4[a]",
        ])
        .args([
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
        ])
        .args(["-pix_fmt", "yuv420p", "-c:a", "aac", "-t", "4"])
        .arg(directory.join("shot.mp4"))
        .status()
        .expect("ffmpeg");
    assert!(status.success());
}

/// A router on `directory` for a test. What it lets an agent do is the default, every edit proposed
/// and no making run, whatever the person running the tests lets their own agents do in their
/// `~/.kerf/agent.json`: a test that wants another way says so with `set_permissions`.
fn router_on(directory: &Path, kerfd: Option<&Path>) -> KerfMcpRouter {
    let router = KerfMcpRouter::new(directory, kerfd).unwrap();
    router.set_permissions(Some(kerf_mcp::permissions::Permissions::default()));
    router
}

fn router() -> Option<(TempDir, KerfMcpRouter)> {
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not installed");
        return None;
    }
    let directory = TempDir::new().unwrap();
    footage(directory.path());
    std::fs::write(
        directory.path().join("project.kerf"),
        "kerf 1
project name=\"Harness\"
media m1 path=\"shot.mp4\" rate=30 dur=00:00:04:00 video=320x180 audio=1ch@48000
sequence s1 rate=30 size=320x180
  track V1 video
    clip c1 media=m1 at=00:00:00:00 dur=00:00:04:00 link=L1
  track A1 audio
    clip a1 media=m1 at=00:00:00:00 dur=00:00:04:00 link=L1
",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(directory.path(), Some(&kerfd));
    Some((directory, router))
}

fn ok(router: &KerfMcpRouter, name: &str, arguments: Value) -> Value {
    let response = router.call(name, arguments);
    assert_eq!(response["ok"], true, "{name}: {response}");
    response["result"].clone()
}

fn error(router: &KerfMcpRouter, name: &str, arguments: Value) -> Value {
    let response = router.call(name, arguments);
    assert_eq!(response["ok"], false, "{name}: {response}");
    response["error"].clone()
}

fn has_image(value: &Value) -> bool {
    value["imageBase64"]
        .as_str()
        .is_some_and(|data| data.len() > 100)
}

/// A JPEG inlined as JPEG: `/9j/` is the base64 of its start marker.
fn is_jpeg(value: &Value) -> bool {
    value["mediaType"] == "image/jpeg"
        && value["imageBase64"]
            .as_str()
            .is_some_and(|data| data.starts_with("/9j/"))
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn presets_share_native_edit_code_and_apply_replacement_media_as_a_proposal() {
    let Some((source_directory, source)) = router() else {
        return;
    };
    let revision = source.runtime().get_state().unwrap().revision;
    source
        .runtime()
        .apply_script_request("ui", "preset-trim", "trim c1 out -60f", revision)
        .unwrap();
    let before_save = source.runtime().get_document(false).unwrap();
    let saved = ok(
        &source,
        "edit",
        json!({"savePreset":"style.kerfpreset", "name":"Two seconds"}),
    );
    assert_eq!(saved["slots"], 1);
    assert_eq!(source.runtime().get_document(false).unwrap(), before_save);
    assert_eq!(
        ok(&source, "look", json!({"presets":true}))["presets"],
        json!(["style.kerfpreset"])
    );
    // The shared library a repository carries is listed first.
    std::fs::create_dir_all(source_directory.path().join("presets")).unwrap();
    ok(
        &source,
        "edit",
        json!({"savePreset":"presets/team.kerfpreset", "name":"Team"}),
    );
    assert_eq!(
        ok(&source, "look", json!({"presets":true}))["presets"],
        json!(["presets/team.kerfpreset", "style.kerfpreset"])
    );
    let overwrite = error(&source, "edit", json!({"savePreset":"style.kerfpreset"}));
    assert_eq!(overwrite["code"], "PRESET_IO");
    assert_eq!(
        error(&source, "edit", json!({"savePreset":"project.kerf"}))["code"],
        "INVALID_PRESET"
    );

    let Some((destination_directory, destination)) = router() else {
        return;
    };
    std::fs::copy(
        source_directory.path().join("style.kerfpreset"),
        destination_directory.path().join("style.kerfpreset"),
    )
    .unwrap();
    let inspected = ok(&destination, "look", json!({"preset":"style.kerfpreset"}));
    assert_eq!(inspected["slots"][0]["seconds"], 2.0);
    // 4s of 30 fps media fills a 2s slot from any frame up to 60.
    assert_eq!(
        inspected["slots"][0]["fits"],
        json!([{"media": "m1", "latestFrame": 60}])
    );
    assert_eq!(
        inspected["slots"][0]["clips"][0]["track"].as_str(),
        Some("V1")
    );
    assert_eq!(
        inspected["slots"][0]["clips"][0]["at"].as_str(),
        Some("00:00:00:00")
    );
    assert!(!inspected["document"].as_str().unwrap().contains("shot.mp4"));
    // A host in this process has the same answer as its type, and a refusal with its code.
    let typed: PresetInspection = destination
        .call_as("look", json!({"preset":"style.kerfpreset"}))
        .unwrap();
    assert_eq!(json!(typed), inspected);
    let before = destination.runtime().get_document(false).unwrap();
    let missing = error(&destination, "edit", json!({"preset":"style.kerfpreset"}));
    assert_eq!(missing["code"], "INVALID_PRESET");
    match destination.call_as::<Value>("edit", json!({"preset":"style.kerfpreset"})) {
        Err(ToolError::Refused(refusal)) => {
            assert_eq!(refusal.code, McpCode::InvalidPreset);
            assert_eq!(json!(refusal.message), missing["message"]);
        }
        other => panic!("{other:?}"),
    }
    let short = error(
        &destination,
        "edit",
        json!({"preset":"style.kerfpreset", "bindings":{"slot1":{"media":"m1","from":"3s"}}}),
    );
    assert_eq!(short["code"], "INVALID_PRESET");
    assert_eq!(destination.runtime().get_document(false).unwrap(), before);
    assert!(destination
        .runtime()
        .get_state()
        .unwrap()
        .pending_proposal
        .is_none());

    let proposed = ok(
        &destination,
        "edit",
        json!({"preset":"style.kerfpreset", "bindings":{"slot1":{"media":"m1","from":"2s"}}}),
    );
    assert_eq!(proposed["check"]["valid"], true, "{proposed}");
    assert!(has_image(&proposed["preview"]["after"]));
    assert_eq!(destination.runtime().get_document(false).unwrap(), before);
    // What the preset calls `c1` and `a1` are clips of this project under
    // ids of its own. The answer says which each became, and those are the
    // names the script places them by; the target sequence keeps its own.
    let ids = proposed["ids"].as_object().unwrap();
    let script = proposed["script"].as_str().unwrap();
    for template in ["c1", "a1"] {
        let placed = ids[template].as_str().unwrap();
        assert_ne!(placed, template, "{ids:?}");
        assert!(
            script.contains(&format!("as={placed}")),
            "{template} became {placed}: {script}"
        );
    }
    assert_eq!(ids["s1"], "s1", "{ids:?}");
    // A slot became the media it was bound to.
    assert_eq!(ids["slot1"], "m1", "{ids:?}");
    let frame = ok(
        &destination,
        "look",
        json!({"proposal":proposed["proposal"], "at":["0f"]}),
    );
    let path = frame["frames"][0]["path"].as_str().unwrap();
    let pixels = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            path,
            "-vf",
            "scale=1:1",
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ])
        .output()
        .unwrap();
    assert!(pixels.status.success());
    assert_eq!(pixels.stdout.len(), 3);
    assert!(
        pixels.stdout[2] > 200 && pixels.stdout[0] < 40,
        "replacement is blue, not original red: {:?}",
        pixels.stdout
    );
    let accepted = destination
        .runtime()
        .accept_proposal(
            proposed["proposal"].as_str().unwrap(),
            "ui",
            "accept-preset",
            before.0,
        )
        .unwrap();
    assert_eq!(accepted.duration, 2.0);
    assert_eq!(accepted.revision, before.0 + 1);
}

#[test]
fn lists_the_tools_and_the_reference() {
    let directory = TempDir::new().unwrap();
    let router = router_on(directory.path(), None);
    let names = router
        .list_tools()
        .into_iter()
        .map(|tool| tool.name)
        .collect::<Vec<_>>();
    assert_eq!(names, ["observe", "python", "produce"]);
    // The built-in agent is shown the three; it answers to their former names unlisted.
    let agent = router.agent_tools();
    assert_eq!(
        agent
            .iter()
            .filter(|(_, tool)| !tool.unlisted)
            .map(|(name, _)| name)
            .collect::<Vec<_>>(),
        ["observe", "produce", "python"]
    );
    let unknown = error(&router, "synth", json!({}));
    assert_eq!(unknown["code"], "UNKNOWN_TOOL");
    let server = McpServer::new(router);
    let initialized = server
        .handle(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
        .unwrap();
    let instructions = initialized["result"]["instructions"].as_str().unwrap();
    assert!(instructions.contains("# Kerf edit script"));
    assert!(instructions.contains("kerf://document"));
    assert!(initialized["result"]["capabilities"]["resources"].is_object());
    let reference = server
        .handle(
            &json!({"jsonrpc": "2.0", "id": 2, "method": "resources/read",
            "params": {"uri": "kerf://reference"}}),
        )
        .unwrap();
    assert!(reference["result"]["contents"][0]["text"]
        .as_str()
        .unwrap()
        .contains("`kernel.fx@1`"));
}

#[test]
fn turn0_uses_progressive_disclosure_and_serves_skills_and_manuals_on_demand() {
    let directory = TempDir::new().unwrap();
    let router = router_on(directory.path(), None);

    // On-demand skill listing & lookup via `observe` `catalog`.
    let listed_skills = ok(&router, "observe", json!({"op": "catalog", "skill": ""}));
    let skill_entries = listed_skills["skills"].as_array().unwrap();
    assert!(skill_entries.len() >= 10);
    let loaded_skill = ok(
        &router,
        "observe",
        json!({"op": "catalog", "skill": "proxy-scene"}),
    );
    assert_eq!(loaded_skill["skill"], "proxy-scene");
    assert!(loaded_skill["body"].as_str().unwrap().len() > 1000);
    let bad_skill = error(
        &router,
        "observe",
        json!({"op": "catalog", "skill": "no-such-skill"}),
    );
    assert_eq!(bad_skill["code"], "INVALID_ARGUMENTS");

    // On-demand help topic listing & lookup via `observe` `catalog`.
    let listed_help = ok(&router, "observe", json!({"op": "catalog", "help": ""}));
    let topics = listed_help["topics"].as_array().unwrap();
    assert!(topics.iter().any(|t| t["topic"] == "cuts"));
    assert!(topics.iter().any(|t| t["topic"] == "python"));
    assert!(topics.iter().any(|t| t["topic"] == "kernel"));
    assert!(topics.iter().any(|t| t["topic"] == "reference"));
    assert!(topics.iter().all(|t| t["topic"] != "synth"));
    let cuts_doc = ok(&router, "observe", json!({"op": "catalog", "help": "cuts"}));
    assert!(cuts_doc["body"].as_str().unwrap().contains("fadesInSound"));
    let kernel_doc = ok(
        &router,
        "observe",
        json!({"op": "catalog", "help": "kernel"}),
    );
    let kernel_body = kernel_doc["body"].as_str().unwrap();
    assert!(kernel_body.contains("sample(color|a|b|aux|depth|normal|velocity|ids, uv)"));
    assert!(kernel_body.contains("for i in 0..8"));
    let full_ref = ok(
        &router,
        "observe",
        json!({"op": "catalog", "help": "reference"}),
    );
    assert!(full_ref["body"]
        .as_str()
        .unwrap()
        .contains("`kernel.transition@1`"));
    let bad_help = error(
        &router,
        "observe",
        json!({"op": "catalog", "help": "no-such-topic"}),
    );
    assert_eq!(bad_help["code"], "INVALID_ARGUMENTS");

    // MCP initialize + tools/list Turn-0 payload stays well below 48 KiB (< 25% of 192 KiB).
    let server = McpServer::new(router);
    let initialized = server
        .handle(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
        .unwrap();
    let instructions = initialized["result"]["instructions"].as_str().unwrap();
    let tools = server
        .handle(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        .unwrap();
    let tools_json = serde_json::to_string(&tools["result"]["tools"]).unwrap();
    let total_turn0 = instructions.len() + tools_json.len();
    assert!(
        total_turn0 < 48 * 1024,
        "Turn-0 payload ({total_turn0} B = {} B instructions + {} B tools) regressed past 48 KiB",
        instructions.len(),
        tools_json.len()
    );
    // MCP resources expose skills and manuals on demand.
    let resources = server
        .handle(&json!({"jsonrpc": "2.0", "id": 3, "method": "resources/list", "params": {}}))
        .unwrap();
    let uris: Vec<&str> = resources["result"]["resources"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|r| r["uri"].as_str())
        .collect();
    assert!(uris.contains(&"kerf://skill/proxy-scene"));
    assert!(uris.contains(&"kerf://manual/cuts"));
    assert!(uris.contains(&"kerf://manual/python"));

    let read_skill = server
        .handle(&json!({
            "jsonrpc": "2.0", "id": 4, "method": "resources/read",
            "params": {"uri": "kerf://skill/speech-cleanup"}
        }))
        .unwrap();
    assert!(read_skill["result"]["contents"][0]["text"]
        .as_str()
        .unwrap()
        .contains("Tidying speech"));
    let read_manual = server
        .handle(&json!({
            "jsonrpc": "2.0", "id": 5, "method": "resources/read",
            "params": {"uri": "kerf://manual/python"}
        }))
        .unwrap();
    assert!(read_manual["result"]["contents"][0]["text"]
        .as_str()
        .unwrap()
        .contains("stage_proposal"));
}

struct TestFont;

impl kerf_text::fonts::FontSource for TestFont {
    fn faces(&self) -> Vec<kerf_text::fonts::FaceInfo> {
        vec![kerf_text::fonts::FaceInfo {
            family: "Kerf Test Variable".into(),
            style: "Regular".into(),
            weight: 400,
            italic: false,
            index: 0,
            data: kerf_text::fonts::FaceData::Static(include_bytes!(
                "../../../../core/kerf-text/testdata/KerfTestVariable.ttf"
            )),
            origin: "test",
            names: Vec::new(),
            color: false,
        }]
    }
}

#[test]
fn look_says_what_axes_a_font_has_on_its_own_scale() {
    let Some((_directory, router)) = router() else {
        return;
    };
    kerf_text::fonts::add_source(&TestFont);
    let font = ok(&router, "look", json!({"font":"kerf test variable"}));
    assert_eq!(font["found"], true);
    assert_eq!(font["faces"][0]["style"], "Regular");
    assert_eq!(
        font["faces"][0]["axes"],
        json!([
            {"tag":"wght", "min":100.0, "default":400.0, "max":900.0},
            {"tag":"wdth", "min":50.0, "default":100.0, "max":200.0},
            {"tag":"opsz", "min":8.0, "default":14.0, "max":144.0},
            {"tag":"slnt", "min":-20.0, "default":0.0, "max":0.0},
            {"tag":"ital", "min":0.0, "default":0.0, "max":1.0},
        ])
    );
    // A font with no axes says so, and a generic name is the font it stands for.
    let plain = ok(&router, "look", json!({"font":"sans-serif"}));
    assert_eq!(plain["font"], "Inter");
    assert_eq!(plain["found"], true);
    assert!(plain["faces"]
        .as_array()
        .unwrap()
        .iter()
        .all(|face| face["axes"] == json!([])));
    // Each face names the OpenType features it has, by tag: Inter has tabular figures and no
    // small capitals, and the test font has none at all.
    let has = |font: &Value, tag: &str| {
        let features = font["faces"][0]["features"]
            .as_array()
            .expect("features")
            .clone();
        features.contains(&json!(tag))
    };
    assert!(
        has(&plain, "tnum") && has(&plain, "kern") && !has(&plain, "smcp"),
        "{plain}"
    );
    assert!(has(&ok(&router, "look", json!({"font":"serif"})), "smcp"));
    assert_eq!(font["faces"][0]["features"], json!([]));
    // A name no font has: the families that contain it, and for nothing, all of them.
    let near = ok(&router, "look", json!({"font":"kerf test"}));
    assert_eq!(near["found"], false);
    assert_eq!(near["families"], json!(["Kerf Test Variable"]));
    let all = ok(&router, "look", json!({"font":""}));
    assert!(all["families"]
        .as_array()
        .unwrap()
        .contains(&json!("Inter")));
    assert_eq!(
        ok(&router, "look", json!({"font":"nothing like it"}))["families"],
        json!([])
    );
    // It stands alone.
    assert_eq!(
        error(&router, "look", json!({"font":"Inter", "at":["0f"]}))["code"],
        "INVALID_ARGUMENTS"
    );
}

#[test]
fn look_shows_the_document_media_index_and_frames() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let document = ok(&router, "look", json!({}));
    let text = document["document"].as_str().unwrap();
    assert!(text.contains("clip c1 media=m1"), "{text}");
    assert!(text.contains('#'), "annotated: {text}");
    assert!(document["proposal"].is_null());
    // A project that says no cast and no brand lists neither.
    assert!(document.get("cast").is_none() && document.get("brand").is_none());
    std::fs::write(
        _directory.path().join("cast.kerfcast"),
        "kerf-cast 1\ncast Ada \"an old keeper\" ref=refs/ada.png\nstyle film \"35mm\"\n",
    )
    .unwrap();
    std::fs::write(
        _directory.path().join("brand.kerfbrand"),
        "kerf-brand 1\ncolor ember #c2410c\navoid cheap\n",
    )
    .unwrap();
    let said = ok(&router, "look", json!({}));
    assert_eq!(
        said["cast"],
        json!([{"name": "Ada", "words": "an old keeper", "refs": ["refs/ada.png"]}])
    );
    assert_eq!(said["styles"], json!([{"name": "film", "words": "35mm"}]));
    assert_eq!(
        said["brand"],
        json!({"colors": [{"name": "ember", "color": "#c2410c"}], "avoid": ["cheap"]})
    );
    // One that does not read is said, and the rest of the look is as it was.
    std::fs::write(_directory.path().join("cast.kerfcast"), "cast Ada\n").unwrap();
    let unread = ok(&router, "look", json!({}));
    assert!(unread["castError"]
        .as_str()
        .unwrap()
        .contains("starts with `kerf-cast 1`"));
    assert!(unread["document"].is_string());
    std::fs::remove_file(_directory.path().join("cast.kerfcast")).unwrap();
    std::fs::remove_file(_directory.path().join("brand.kerfbrand")).unwrap();

    let index = ok(&router, "look", json!({"media": "m1"}));
    assert_eq!(index["end"], "00:00:04:00");
    let uses = index["uses"].as_array().unwrap();
    assert_eq!(uses.len(), 2);
    assert_eq!(uses[0]["clip"], "c1");
    assert_eq!(uses[0]["out"], "00:00:04:00");
    assert_eq!(index["cuts"], json!(["00:00:02:00"]), "{index}");
    let pauses = index["pauses"].as_array().unwrap();
    assert_eq!(pauses.len(), 1, "{index}");
    assert!(
        pauses[0]["from"].as_str().unwrap().starts_with("00:00:03:"),
        "{index}"
    );

    let source = ok(
        &router,
        "look",
        json!({"media": "m1", "at": ["15f", "3s"], "width": 160}),
    );
    let frames = source["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 2);
    assert!(frames.iter().all(has_image));
    assert!(frames.iter().all(is_jpeg));
    assert_eq!(frames[1]["at"], "3s");

    let program = ok(&router, "look", json!({"at": ["00:00:01:00"]}));
    assert!(has_image(&program["frames"][0]), "{program}");

    let outside = error(&router, "look", json!({"media": "m1", "at": ["10s"]}));
    assert_eq!(outside["code"], "INVALID_ARGUMENTS");
    let untimed = error(&router, "look", json!({"media": "m1", "words": true}));
    assert_eq!(untimed["code"], "INVALID_ARGUMENTS");
    let unknown = error(&router, "look", json!({"media": "m9"}));
    assert_eq!(unknown["code"], "UNKNOWN_MEDIA");

    let revision = revision_of(&router);
    let server = McpServer::new(router.clone());
    let response = server
        .handle(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "observe", "arguments": {"op": "frame", "media": "m1", "at": ["1s"], "width": 160}}}))
        .unwrap();
    let content = response["result"]["content"].as_array().unwrap();
    assert_eq!(content.len(), 3, "{response}");
    // Each image comes after a line that says which it is.
    assert_eq!(content[1]["text"], "image 0: frames[0] at 1s");
    assert_eq!(content[2]["type"], "image");
    assert_eq!(content[2]["mimeType"], "image/jpeg");
    let frame = &response["result"]["structuredContent"]["result"]["frames"][0];
    assert!(frame.get("imageBase64").is_none());
    assert_eq!(frame["image"], 0);

    // External MCP refuses internal `tx`; internal router.call("tx") still yields
    // ordered before/after preview sheets for image extraction.
    let refused = refused_through(
        &server,
        "tx",
        json!({"baseRevision": revision,
            "ops": [{"op": "script", "script": "trim c1 out -30f ripple"}]}),
    );
    assert_eq!(refused["code"], "UNKNOWN_TOOL", "{refused}");
    let mut staged = ok(
        &router,
        "tx",
        json!({"baseRevision": revision,
            "ops": [{"op": "script", "script": "trim c1 out -30f ripple"}]}),
    );
    let images = kerf_providers::take_inline_images(&mut staged, "image");
    let preview = &staged["detail"]["preview"];
    assert_eq!(preview["before"]["image"], 0, "{preview}");
    assert_eq!(preview["after"]["image"], 1, "{preview}");
    assert_eq!(images.len(), 2);
    let frames = |side: &str| {
        preview[side]["frames"]
            .as_array()
            .unwrap()
            .iter()
            .map(|frame| frame.as_str().unwrap())
            .collect::<Vec<_>>()
            .join(", ")
    };
    assert_eq!(
        images[0].label,
        format!(
            "image 0: detail.preview.before, frames {}",
            frames("before")
        )
    );
    assert_eq!(
        images[1].label,
        format!("image 1: detail.preview.after, frames {}", frames("after"))
    );
    assert_eq!(images[0].media_type, "image/jpeg");
    assert_eq!(images[1].media_type, "image/jpeg");
}

/// `look` reads a position of the sequence as `edit` does: a clip's or a
/// marker's edge, the end of the sequence, where a clip plays a moment of its
/// media, each with an amount.
#[test]
fn look_takes_the_anchors_edit_takes_for_a_position_of_the_sequence() {
    let Some((_directory, router)) = router_with(
        "    clip c1 media=m1 at=00:00:00:00 dur=00:00:04:00\n  marker beat1 at=00:00:01:00 name=\"beat\"\n",
    ) else {
        return;
    };
    let frames = ok(
        &router,
        "look",
        json!({"at": ["c1.end-1f", "c1.start+15f", "beat1", "end-2f", "c1@00:00:02:00"], "width": 160}),
    );
    let frames = frames["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 5);
    assert!(frames.iter().all(has_image), "{frames:?}");
    assert_eq!(frames[0]["at"], "c1.end-1f");

    // The last frame of the clip is blue and its first second red: the
    // anchors land where they say.
    let scopes = ok(
        &router,
        "look",
        json!({"scopes": true, "at": ["c1.end-1f", "c1.start+15f"]}),
    );
    let readings = scopes["readings"].as_array().unwrap();
    assert_eq!(readings.len(), 2, "{scopes}");
    assert_ne!(readings[0]["scopes"], readings[1]["scopes"], "{scopes}");

    let sheet = ok(
        &router,
        "look",
        json!({"sheet": 2, "from": "c1.start+1s", "to": "c1.end-1s", "width": 160}),
    );
    assert_eq!(
        sheet["frames"],
        json!(["00:00:01:15", "00:00:02:15"]),
        "{sheet}"
    );

    // The end of the sequence is past its last frame, and an anchor that
    // names nothing says what it looked for.
    let past = error(&router, "look", json!({"at": ["c1.end"]}));
    assert_eq!(past["code"], "INVALID_ARGUMENTS");
    let unknown = error(&router, "look", json!({"at": ["c9.end-1f"]}));
    assert_eq!(unknown["code"], "INVALID_ARGUMENTS");
    assert!(
        unknown["message"].as_str().unwrap().contains("c9"),
        "{unknown}"
    );
    // A media's own positions take no anchors of the sequence.
    let source = error(&router, "look", json!({"media": "m1", "at": ["c1.end-1f"]}));
    assert_eq!(source["code"], "INVALID_ARGUMENTS");
}

#[test]
fn edit_stages_a_checked_proposal_with_a_preview() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let before = router.runtime().get_document(false).unwrap();

    let proposal = ok(&router, "edit", json!({"script": "ripple-delete c1\n"}));
    // The whole picture is gone, so there is nothing after to show.
    assert_eq!(proposal["preview"]["after"]["empty"], true, "{proposal}");

    let revised = ok(
        &router,
        "edit",
        json!({"script": "trim c1 out -30f ripple", "revise": proposal["proposal"]}),
    );
    let id = revised["proposal"].as_str().unwrap();
    let first = proposal["proposal"].as_str().unwrap();
    assert_ne!(id, first);
    assert_eq!(revised["status"], "awaiting_review");
    // A revise is the proposal's next version; the first is kept.
    assert_eq!(proposal["version"], 1, "{proposal}");
    assert_eq!(revised["version"], 2, "{revised}");
    assert_eq!(revised["supersedes"], first);
    let state = router.runtime().get_state().unwrap();
    let open: Vec<_> = state
        .proposals
        .iter()
        .filter(|entry| entry.status.as_str() == "pending")
        .collect();
    assert_eq!(open.len(), 1, "one proposal, two versions: {open:#?}");
    assert_eq!(open[0].proposal_id, id);
    let versions: Vec<(u32, &str)> = open[0]
        .versions
        .iter()
        .map(|version| (version.version, version.proposal_id.as_str()))
        .collect();
    assert_eq!(versions, [(1, first), (2, id)]);
    assert!(open[0].versions[0].script.starts_with("ripple-delete c1"));
    let diff = revised["diff"].as_str().unwrap();
    assert!(
        diff.contains("+    clip c1 media=m1 src=00:00:00:00 at=00:00:00:00 dur=00:00:03:00"),
        "{diff}"
    );
    assert!(
        diff.contains("+    clip a1 media=m1"),
        "linked sound follows: {diff}"
    );
    assert_eq!(revised["check"]["valid"], true, "{revised}");
    let preview = &revised["preview"];
    assert_eq!(preview["from"], "00:00:00:00");
    assert_eq!(preview["to"], "00:00:04:00");
    assert!(has_image(&preview["before"]), "{preview}");
    // The frames either side of the cut the trim moved.
    assert_eq!(
        preview["after"]["frames"],
        json!(["00:00:00:00", "00:00:02:29"]),
        "{preview}"
    );
    assert!(is_jpeg(&preview["after"]), "contact sheet");
    assert!(has_image(&preview["after"]), "{preview}");

    // Nothing changes until the user accepts.
    assert_eq!(router.runtime().get_document(false).unwrap(), before);
    let context = kerf_mcp::harness::context(router.runtime()).unwrap();
    assert!(context.contains(&format!("Proposal {id}")), "{context}");

    // The runtime keeps several proposals open: another edit is a second
    // proposal beside the first.
    let second = ok(&router, "edit", json!({"script": "trim c1 in +1f"}));
    let second = second["proposal"].as_str().unwrap().to_owned();
    assert_ne!(second, id, "a separate proposal");
    router.runtime().reject_proposal(&second).unwrap();
    let stale = error(
        &router,
        "edit",
        json!({"script": "trim c1 in +1f", "revise": "p0"}),
    );
    assert_eq!(stale["code"], "NOT_PENDING");
    router.runtime().reject_proposal(id).unwrap();

    let refused = error(
        &router,
        "edit",
        json!({"script": "trim c1 out -30f\ntrim c9 in +1f"}),
    );
    assert_eq!(refused["code"], "SCRIPT_REFUSED");
    assert!(
        refused["message"].as_str().unwrap().contains(" 2:"),
        "{refused}"
    );
    let unchanged = error(&router, "edit", json!({"script": "trim c1 out +0f"}));
    assert_eq!(unchanged["code"], "NO_CHANGE", "{unchanged}");
}

#[test]
fn render_runs_a_range_to_a_file() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let started = ok(&router, "render", json!({"from": "0f", "to": "1s"}));
    let finished = finish(&router, started["job"].as_str().unwrap());
    assert_eq!(finished["status"], "completed", "{finished}");
    assert!(Path::new(finished["output"].as_str().unwrap()).is_file());
    let invalid = error(&router, "render", json!({"quality": "best"}));
    assert_eq!(invalid["code"], "INVALID_ARGUMENTS");
}

#[test]
fn render_hands_the_sequence_to_another_editor_and_says_what_is_left_out() {
    let Some((directory, router)) = router() else {
        return;
    };
    // An `.fcpxml`, written at once: no job, and no Python.
    let handed = ok(&router, "render", json!({"handoff": "fcpxml"}));
    assert_eq!(handed["job"], Value::Null, "{handed}");
    assert_eq!(
        (handed["handoff"].as_str(), handed["sequence"].as_str()),
        (Some("fcpxml"), Some("s1"))
    );
    let output = Path::new(handed["output"].as_str().unwrap());
    // In the project's deliveries, and an unnamed sequence's file takes its id.
    assert_eq!(
        kerf_paths::canonicalize(output).unwrap(),
        kerf_paths::canonicalize(directory.path().join("deliveries/s1.fcpxml")).unwrap()
    );
    let text = std::fs::read_to_string(output).unwrap();
    assert!(text.contains("<fcpxml version=\"1.9\">"), "{text}");
    // The media is named by where its file is, not by where the project is.
    let source = text
        .split("src=\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap();
    assert!(
        source.starts_with("file:///") && source.ends_with("/shot.mp4"),
        "{source}"
    );
    // What the file leaves out, and what arrives in another form.
    let codes = |list: &Value| -> Vec<String> {
        list.as_array()
            .unwrap()
            .iter()
            .map(|issue| {
                format!(
                    "{} {}",
                    issue["code"].as_str().unwrap(),
                    issue["at"].as_str().unwrap()
                )
            })
            .collect()
    };
    assert_eq!(
        codes(&handed["notCarried"]),
        ["links_not_exported s1"],
        "{handed}"
    );
    assert_eq!(codes(&handed["check"]), ["tracks_as_lanes s1"], "{handed}");
    assert!(handed["notCarried"][0]["what"]
        .as_str()
        .unwrap()
        .contains("separate clips"));

    // An `.otio` of what a proposal would make, which the project is not yet.
    let proposed = ok(
        &router,
        "edit",
        json!({"script": "set c1 opacity=0.5\nmarker add at=1s name=\"here\""}),
    );
    let id = proposed["proposal"].as_str().unwrap();
    let handed = ok(
        &router,
        "render",
        json!({"handoff": "otio", "proposal": id}),
    );
    assert_eq!(handed["proposal"], id);
    let text = std::fs::read_to_string(handed["output"].as_str().unwrap()).unwrap();
    assert!(
        text.starts_with("{\n    \"OTIO_SCHEMA\": \"Timeline.1\","),
        "{text}"
    );
    assert!(text.contains("\"name\": \"here\""), "{text}");
    assert_eq!(
        codes(&handed["notCarried"]),
        [
            "canvas_not_exported s1",
            "links_not_exported s1",
            "properties_not_exported c1"
        ],
        "{handed}"
    );
    router.runtime().reject_proposal(id).unwrap();

    // It is the whole sequence and no job: a range, a quality, or a job with it is refused,
    // as is a format this does not write.
    for arguments in [
        json!({"handoff": "otio", "from": "0f"}),
        json!({"handoff": "otio", "quality": "full"}),
        json!({"handoff": "otio", "job": "j1"}),
        json!({"handoff": "edl"}),
        json!({"handoff": "json"}),
    ] {
        let refused = error(&router, "render", arguments.clone());
        assert_eq!(
            refused["code"], "INVALID_ARGUMENTS",
            "{arguments}: {refused}"
        );
    }
    assert_eq!(router.running_renders(), 0);
}

#[test]
fn renders_are_waited_for_or_cancelled_before_the_process_exits() {
    let Some((directory, router)) = router() else {
        return;
    };
    let waited = ok(&router, "render", json!({}));
    router.finish_renders(false);
    assert_eq!(router.running_renders(), 0);
    let status = ok(&router, "render", json!({"job": waited["job"]}));
    assert_eq!(status["status"], "completed", "{status}");

    let stopped = ok(&router, "render", json!({"quality": "full"}));
    router.finish_renders(true);
    assert_eq!(router.running_renders(), 0);
    let status = ok(&router, "render", json!({"job": stopped["job"]}));
    assert!(
        matches!(status["status"].as_str(), Some("cancelled" | "completed")),
        "{status}"
    );
    // The job's worker ran to its end and took its cancel file with it.
    let left = std::fs::read_dir(directory.path())
        .unwrap()
        .flatten()
        .filter(|entry| entry.file_name().to_string_lossy().ends_with(".cancel"))
        .count();
    assert_eq!(left, 0);
}

/// Whether `file` is right in the `deliveries` folder of the project at `directory`, however
/// either path is written.
fn in_deliveries(directory: &Path, file: &Path) -> bool {
    let Some(folder) = file.parent() else {
        return false;
    };
    folder.file_name().is_some_and(|name| name == "deliveries")
        && folder
            .parent()
            .and_then(|project| kerf_paths::canonicalize(project).ok())
            == kerf_paths::canonicalize(directory).ok()
}

#[test]
fn the_finished_file_goes_to_deliveries_under_the_sequences_name() {
    let Some((directory, router)) = router() else {
        return;
    };
    // The cut, whole, as a copy to send round: what the person keeps, where
    // deliveries are kept.
    let review = ok(&router, "render", json!({"quality": "review"}));
    assert_eq!(review["deliverable"], true, "{review}");
    let output = PathBuf::from(review["output"].as_str().unwrap());
    assert!(in_deliveries(directory.path(), &output), "{review}");
    let stem = output.file_stem().unwrap().to_string_lossy().into_owned();
    assert!(stem.ends_with("_review"), "{review}");
    assert_eq!(output.extension().unwrap(), "mp4", "{review}");
    router.finish_renders(false);
    let status = ok(&router, "render", json!({"job": review["job"]}));
    assert_eq!(status["status"], "completed", "{status}");
    // Read again, it is still said to be what the person keeps.
    assert_eq!(status["deliverable"], true, "{status}");
    assert!(output.is_file(), "{status}");

    // The master is ProRes in QuickTime unless a codec says otherwise, and
    // takes the name it is given.
    let master = ok(
        &router,
        "render",
        json!({"quality": "master", "name": "Final"}),
    );
    let master = PathBuf::from(master["output"].as_str().unwrap());
    assert!(in_deliveries(directory.path(), &master), "{master:?}");
    assert_eq!(master.file_name().unwrap(), "Final.mov");
    let small = ok(
        &router,
        "render",
        json!({"quality": "master", "codec": "h264"}),
    );
    let small = PathBuf::from(small["output"].as_str().unwrap());
    assert!(in_deliveries(directory.path(), &small), "{small:?}");
    assert_eq!(small.extension().unwrap(), "mp4");
    assert!(small
        .file_stem()
        .unwrap()
        .to_string_lossy()
        .ends_with("_master"));
    router.finish_renders(true);

    // A draft or a range is a check, and stays where kerfd puts it.
    for arguments in [json!({}), json!({"quality": "master", "to": "30f"})] {
        let check = ok(&router, "render", arguments.clone());
        assert_eq!(check["deliverable"], false, "{arguments}: {check}");
        let output = PathBuf::from(check["output"].as_str().unwrap());
        assert!(!in_deliveries(directory.path(), &output), "{check}");
        let read = ok(&router, "render", json!({"job": check["job"]}));
        assert_eq!(read["deliverable"], false, "{arguments}: {read}");
    }
    router.finish_renders(true);

    // A quality or a codec there is none of is refused, and starts nothing.
    for arguments in [
        json!({"quality": "best"}),
        json!({"quality": "master", "codec": "av1"}),
    ] {
        let refused = error(&router, "render", arguments.clone());
        assert_eq!(
            refused["code"], "INVALID_ARGUMENTS",
            "{arguments}: {refused}"
        );
    }
    assert_eq!(router.running_renders(), 0);
}

#[test]
fn captions_are_handed_off_as_subtitles_beside_the_deliveries() {
    let Some((directory, router)) = router() else {
        return;
    };
    // A sequence with no captions has none to hand off.
    let refused = error(&router, "render", json!({"handoff": "srt"}));
    assert_eq!(refused["code"], "INVALID_ARGUMENTS", "{refused}");
    assert!(
        refused["message"].as_str().unwrap().contains("no captions"),
        "{refused}"
    );
    // With one, as a proposal would have it: the file says when and what.
    let staged = ok(
        &router,
        "edit",
        json!({"script": "track add S1 subtitle\ninsert caption=\"lanterns\" at=0f dur=30f on=S1 as=cap"}),
    );
    let proposal = staged["proposal"].as_str().unwrap();
    for (format, starts) in [("srt", "1\n00:00:00,000 --> "), ("vtt", "WEBVTT")] {
        let handed = ok(
            &router,
            "render",
            json!({"handoff": format, "proposal": proposal}),
        );
        let output = PathBuf::from(handed["output"].as_str().unwrap());
        assert!(in_deliveries(directory.path(), &output), "{handed}");
        assert_eq!(output.extension().unwrap(), format, "{handed}");
        let text = std::fs::read_to_string(&output).unwrap();
        assert!(text.starts_with(starts), "{text}");
        assert!(text.contains("lanterns"), "{text}");
    }
}

#[test]
fn a_host_is_asked_before_anything_begins_and_holds_what_it_gave_until_it_is_over() {
    use kerf_mcp::permissions::{Mode, Permissions};
    use kerf_mcp::{Begins, Held};
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::{Arc, Mutex};
    let Some((directory, router)) = router() else {
        return;
    };

    /// What the host gave: when it is let go it says how far what it was given for had
    /// come, and whether it was let go on the thread it was given on or another.
    struct Given {
        what: String,
        on: std::thread::ThreadId,
        /// How far the render or making it was given for has come.
        stands: Box<dyn Fn() -> String + Send>,
        said: Arc<Mutex<Vec<String>>>,
    }
    impl Drop for Given {
        fn drop(&mut self) {
            let on = if std::thread::current().id() == self.on {
                "on the call's thread"
            } else {
                "on a thread of its own"
            };
            let over = format!("over: {} {on}{}", self.what, (self.stands)());
            self.said.lock().unwrap().push(over);
        }
    }
    const ALL: u8 = 0;
    const CALLS_ONLY: u8 = 1;
    const NOTHING: u8 = 2;
    let lets = Arc::new(AtomicU8::new(ALL));
    let said = Arc::new(Mutex::new(Vec::<String>::new()));
    router.draw_through({
        let (lets, said) = (lets.clone(), said.clone());
        // Asked of kerfd by a client of the host's own: the gate does not call the router.
        let runtime = router.runtime().clone();
        let take_file = directory.path().join("shots/open.takes/001.mp4");
        move |begins| {
            let what = match begins {
                Begins::Call => "a call".to_owned(),
                Begins::Render(job) => format!("render {job}"),
                Begins::Making(media) => format!("making {media}"),
            };
            let let_begin = match lets.load(Ordering::SeqCst) {
                ALL => true,
                CALLS_ONLY => begins == Begins::Call,
                _ => false,
            };
            if !let_begin {
                said.lock().unwrap().push(format!("refused: {what}"));
                return Err("the host is closing".to_owned());
            }
            said.lock().unwrap().push(format!("begins: {what}"));
            let stands: Box<dyn Fn() -> String + Send> = match begins {
                Begins::Call => Box::new(String::new),
                Begins::Render(job) => {
                    let (runtime, job) = (runtime.clone(), job.to_owned());
                    Box::new(move || {
                        let jobs = runtime.list_renders().unwrap();
                        let job = jobs.iter().find(|found| found.job_id == job).unwrap();
                        format!(", {}", job.status)
                    })
                }
                Begins::Making(_) => {
                    let take_file = take_file.clone();
                    Box::new(move || {
                        let made = if take_file.is_file() {
                            "made"
                        } else {
                            "not made"
                        };
                        format!(", {made}")
                    })
                }
            };
            let given: Held = Box::new(Given {
                what,
                on: std::thread::current().id(),
                stands,
                said: said.clone(),
            });
            Ok(given)
        }
    });
    let take = || std::mem::take(&mut *said.lock().unwrap());

    // A call is asked for, and what it was given is let go when it has answered.
    ok(&router, "look", json!({}));
    assert_eq!(
        take(),
        ["begins: a call", "over: a call on the call's thread"]
    );

    // A render is asked for as well, and holds what it was given on its own thread until it
    // has ended, after the call that started it.
    let render = ok(&router, "render", json!({}));
    let job = render["job"].as_str().unwrap().to_owned();
    router.finish_renders(false);
    let mut heard = take();
    assert_eq!(
        heard[..2],
        ["begins: a call".to_owned(), format!("begins: render {job}")]
    );
    heard.sort();
    assert_eq!(
        heard[2..],
        [
            "over: a call on the call's thread".to_owned(),
            format!("over: render {job} on a thread of its own, completed"),
        ]
    );

    // A making likewise.
    router.set_permissions(Some(Permissions {
        mode: Mode::Auto,
        makes: 1,
        ..Permissions::default()
    }));
    ok(
        &router,
        "edit",
        json!({
            "script": "media add m9 path=\"shots/open.mp4\" rate=30 dur=4s video=320x180\nstep m9 add render s1 {out} size=160x90",
        }),
    );
    take();
    let made = ok(&router, "make", json!({"media": "m9", "wait": true}));
    assert_eq!(made["status"], "made", "{made}");
    router.finish_makings(false);
    let mut heard = take();
    assert_eq!(heard[..2], ["begins: a call", "begins: making m9"]);
    heard.sort();
    assert_eq!(
        heard[2..],
        [
            "over: a call on the call's thread",
            "over: making m9 on a thread of its own, made",
        ]
    );

    // A host that lets calls begin and no render: the call is refused as cancelled, in the
    // host's words, and the job kerfd had made for it is off, with nothing left for a render
    // to stop on.
    lets.store(CALLS_ONLY, Ordering::SeqCst);
    let refused = error(&router, "render", json!({}));
    assert_eq!(
        (&refused["code"], &refused["message"]),
        (&json!("CANCELLED"), &json!("the host is closing"))
    );
    let heard = take();
    assert_eq!(heard[0], "begins: a call");
    let Some(job) = heard[1].strip_prefix("refused: render ") else {
        panic!("{heard:?}");
    };
    let jobs = router.runtime().list_renders().unwrap();
    let left = jobs.iter().find(|left| left.job_id == job).unwrap();
    assert_eq!(left.status.as_str(), "cancelled", "{left:?}");
    assert_eq!(router.running_renders(), 0);
    assert!(!kerf_runtime::render_cancel_path(directory.path(), job).exists());

    // A host that lets nothing begin: every call is refused, and nothing is started.
    lets.store(NOTHING, Ordering::SeqCst);
    let before = router.runtime().list_renders().unwrap().len();
    for (tool, arguments) in [
        ("look", json!({})),
        ("edit", json!({"script": "marker add at=0f as=late"})),
        ("render", json!({})),
        ("make", json!({"media": "m9"})),
    ] {
        let refused = error(&router, tool, arguments);
        assert_eq!(refused["code"], "CANCELLED", "{tool}: {refused}");
    }
    assert_eq!(take(), ["refused: a call"; 4]);
    assert_eq!(router.runtime().list_renders().unwrap().len(), before);
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn look_scans_with_sheets_and_indexes_sound() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let index = ok(&router, "look", json!({"media": "m1"}));
    for key in ["loudest", "onsets"] {
        assert!(index[key].is_array(), "{key}: {index}");
    }
    // The tone starts the sound; nothing starts after 2s.
    assert_eq!(index["onsets"], json!(["00:00:00:00"]), "{index}");
    let later = ok(&router, "look", json!({"media": "m1", "from": "2s"}));
    assert_eq!(later["onsets"], json!([]), "{later}");

    let sheet = ok(&router, "look", json!({"media": "m1", "sheet": 4}));
    assert_eq!(
        sheet["frames"],
        json!(["00:00:00:15", "00:00:01:15", "00:00:02:15", "00:00:03:15"]),
        "{sheet}"
    );
    assert!(is_jpeg(&sheet), "{sheet}");
    // Each frame has its time in its corner, white on a dark box over the red picture, where
    // this ffmpeg can draw text.
    let filters = Command::new("ffmpeg")
        .args(["-hide_banner", "-filters"])
        .output()
        .unwrap();
    if String::from_utf8_lossy(&filters.stdout).contains(" drawtext ") {
        let red_of = |crop: &str| {
            let pixel = Command::new("ffmpeg")
                .args(["-hide_banner", "-loglevel", "error", "-i"])
                .arg(sheet["path"].as_str().unwrap())
                .args(["-vf", &format!("crop={crop},scale=1:1")])
                .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
                .output()
                .unwrap();
            i32::from(pixel.stdout[0])
        };
        let (corner, middle) = (red_of("40:8:12:12"), red_of("40:8:140:100"));
        assert!(corner + 40 < middle, "corner {corner}, middle {middle}");
    }
    let program = ok(
        &router,
        "look",
        json!({"sheet": 2, "from": "1s", "to": "3s", "width": 160}),
    );
    assert_eq!(
        program["frames"],
        json!(["00:00:01:15", "00:00:02:15"]),
        "{program}"
    );
    assert!(is_jpeg(&program), "{program}");

    let both = error(
        &router,
        "look",
        json!({"media": "m1", "sheet": 4, "at": ["1s"]}),
    );
    assert_eq!(both["code"], "INVALID_ARGUMENTS");
    let lonely = error(&router, "look", json!({"from": "1s"}));
    assert_eq!(lonely["code"], "INVALID_ARGUMENTS");
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn imported_media_is_indexed_and_proxied_in_the_background() {
    let Some((directory, router)) = router() else {
        return;
    };
    let wide = directory.path().join("wide.mp4");
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args([
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=25:duration=2",
        ])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
        ])
        .args([
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
        ])
        .args(["-c:a", "aac", "-shortest"])
        .arg(&wide)
        .status()
        .unwrap();
    assert!(status.success());
    let revision = router.runtime().get_state().unwrap().revision;
    router
        .runtime()
        .import_media_request("ui", "import-wide", &wide.to_string_lossy(), revision)
        .unwrap();
    let cache = kerf_engine::media::derivatives::DerivativeCache::new(directory.path());
    let deadline = Instant::now() + Duration::from_secs(60);
    let proxy = loop {
        if let Some(proxy) = kerf_engine::cached_proxy(&wide, &cache) {
            break proxy;
        }
        assert!(Instant::now() < deadline, "no proxy was made");
        std::thread::sleep(Duration::from_millis(200));
    };
    assert!(proxy.is_file());
    let indexed = cache
        .source_entries(&wide, "media-index")
        .unwrap()
        .into_iter()
        .any(|entry| entry.is_complete(&["index.json"]));
    assert!(indexed, "the index is made before the proxy");
}

/// An edit's preview reads a media's proxy, a quick read, where the proxy shows the frame as
/// the media does, and the media itself where a clip of it is grown past what its proxy has,
/// or may be. The proxy here is red and the media blue, so a frame says which was read.
#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn an_edits_preview_reads_a_proxy_where_it_shows_as_much() {
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }
    let directory = TempDir::new().unwrap();
    let color = |color: &str, size: &str, file: &Path| {
        let status = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi"])
            .args([
                "-i",
                &format!("color=c={color}:size={size}:rate=30:duration=2"),
            ])
            .args([
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(file)
            .status()
            .unwrap();
        assert!(status.success());
    };
    let wide = directory.path().join("wide.mp4");
    color("blue", "1280x720", &wide);
    let cache = kerf_engine::media::derivatives::DerivativeCache::new(directory.path());
    let proxy = kerf_engine::make_proxy(&wide, &cache, &kerf_engine::CancellationToken::new())
        .unwrap()
        .expect("a picture wider than a proxy has one");
    let red = directory.path().join("red.mp4");
    color("red", "960x540", &red);
    std::fs::rename(&red, &proxy).unwrap();
    std::fs::write(
        directory.path().join("project.kerf"),
        "kerf 1
project name=\"Proxied\"
media m1 path=\"wide.mp4\" rate=30 dur=00:00:02:00 video=1280x720
sequence s1 rate=30 size=1280x720
  track V1 video
    clip c1 media=m1 at=00:00:00:00 dur=00:00:02:00
sequence s2 rate=30 size=1280x720
  track V1 video
    clip n1 seq=s1 src=0f at=0f dur=00:00:02:00
sequence s3 rate=30 size=1280x720
  track V1 video
    clip d1 media=m1 at=00:00:00:00 dur=00:00:01:00
      set scale=3
    clip d2 media=m1 src=00:00:01:00 at=00:00:01:00 dur=00:00:01:00
",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(directory.path(), Some(&kerfd));
    // Red or blue, in the middle of a sheet's first frame; nothing where no frame shows what
    // the edit changed.
    let read = |side: &Value| {
        if side["empty"] == true {
            return "nothing";
        }
        let pixel = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(side["path"].as_str().unwrap())
            .args(["-vf", "crop=40:40:300:150,scale=1:1"])
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .output()
            .unwrap();
        match pixel.stdout[..] {
            [r, _, b] if r > 200 && b < 60 => "proxy",
            [r, _, b] if b > 200 && r < 60 => "media",
            _ => panic!(
                "neither red nor blue: {:?} in {}",
                pixel.stdout, side["path"]
            ),
        }
    };
    for (script, was, is) in [
        // Grown three times, the picture is 1440 pixels across a frame of 480, and the proxy
        // has 960.
        ("set c1 scale=3", "proxy", "media"),
        // And a kernel effect may warp or grow it.
        (
            "fx c1 add kernel.fx@1 stdlib=\"optics.lens_distort\"",
            "proxy",
            "media",
        ),
        // A transition draws each picture where it lands, past its clip's ends too.
        (
            "split c1 at=1s as=c2\ntransition add from=c1 to=c2 fx=kernel.transition@1 dur=10f",
            "proxy",
            "proxy",
        ),
        // Where it is drawn only past its end, after the cut, `d1` is as grown as ever.
        (
            "transition add from=d1 to=d2 fx=kernel.transition@1 dur=10f align=start",
            "nothing",
            "media",
        ),
        // How large a sequence nested in another draws it is not told.
        ("set n1 opacity=0.9", "media", "media"),
    ] {
        let proposal = ok(&router, "edit", json!({"script": script}));
        let (before, after) = (
            &proposal["preview"]["before"],
            &proposal["preview"]["after"],
        );
        assert_eq!(read(before), was, "{script}: {}", before["path"]);
        assert_eq!(read(after), is, "{script}: {}", after["path"]);
        router
            .runtime()
            .reject_proposal(proposal["proposal"].as_str().unwrap())
            .unwrap();
    }
}

#[test]
fn scripts_anchor_to_clips_and_caption_only_what_was_heard() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let appended = ok(
        &router,
        "edit",
        json!({"script": "insert media=m1 src=1s dur=1s at=end on=V1,A1 as=c2,a2"}),
    );
    let diff = appended["diff"].as_str().unwrap();
    assert!(
        diff.contains("clip c2 media=m1 src=00:00:01:00 at=00:00:04:00"),
        "{diff}"
    );
    // Extending keeps both scripts as they were written.
    let extended = ok(
        &router,
        "edit",
        json!({"script": "marker add at=c2.end as=done", "extend": appended["proposal"]}),
    );
    let Some(kerf_runtime::PendingProposal::Pending { script, source, .. }) =
        router.runtime().get_state().unwrap().pending_proposal
    else {
        panic!("expected a pending proposal");
    };
    assert_eq!(
        source,
        "insert media=m1 src=1s dur=1s at=end on=V1,A1 as=c2,a2\nmarker add at=c2.end as=done"
    );
    assert!(script.contains("marker add as=done at="), "{script}");
    router
        .runtime()
        .reject_proposal(extended["proposal"].as_str().unwrap())
        .unwrap();

    // An extension that would act otherwise after the operations it follows
    // is refused, and the proposal it extends stays.
    let two = ok(
        &router,
        "edit",
        json!({"script": "sequence add s2 rate=30 size=320x180\nuse s1\nmarker add at=0f as=k1"}),
    );
    let elsewhere = error(
        &router,
        "edit",
        json!({
            "script": "sequence add s3 rate=30 size=320x180\ntrack add V8 video",
            "extend": two["proposal"],
        }),
    );
    assert_eq!(elsewhere["code"], "SCRIPT_REFUSED");
    assert!(
        elsewhere["message"]
            .as_str()
            .unwrap()
            .contains("use <sequence>"),
        "{elsewhere}"
    );
    router
        .runtime()
        .reject_proposal(two["proposal"].as_str().unwrap())
        .unwrap();

    let unheard = error(
        &router,
        "edit",
        json!({"script": "track add S1 subtitle\ncaptions c1 on=S1"}),
    );
    assert_eq!(unheard["code"], "SCRIPT_REFUSED");
    let message = unheard["message"].as_str().unwrap();
    assert!(message.contains(" 2:1: no transcript of `m1`"), "{message}");
    let unknown = error(
        &router,
        "edit",
        json!({"script": "track add S1 subtitle\ncaptions c1 on=S1 size=2"}),
    );
    assert!(unknown["message"]
        .as_str()
        .unwrap()
        .contains("unknown key `size`"));
}

#[test]
fn edits_snap_to_what_the_index_found() {
    let Some((_directory, router)) = router() else {
        return;
    };
    // The footage cuts from red to blue at 2s and falls silent after 3s;
    // looking at it makes its index.
    ok(&router, "look", json!({"media": "m1"}));
    let split = ok(
        &router,
        "edit",
        json!({"script": "split c1 at=00:00:01:25 snap=cut as=c1b"}),
    );
    let script = split["script"].as_str().unwrap();
    assert!(script.contains("split c1 at=00:00:02:00"), "{script}");
    // An edge that moved is said, with how far and onto what.
    assert_eq!(
        split["snapped"],
        json!(["the split of `c1` went 5 frames later, to 00:00:02:00: onto the cut of `m1` at 00:00:02:00"]),
    );
    router
        .runtime()
        .reject_proposal(split["proposal"].as_str().unwrap())
        .unwrap();
    let trimmed = ok(
        &router,
        "edit",
        json!({"script": "trim c1 out to=00:00:02:15 snap=pause within=1s"}),
    );
    // Asked for 2s 15f, the out point lands in the pause after 3s, far enough
    // into it to leave the tone its decay.
    let script = trimmed["script"].as_str().unwrap();
    let shortened: i64 = script
        .split_once("trim c1 out -")
        .and_then(|(_, rest)| rest.split_once('f'))
        .and_then(|(frames, _)| frames.parse().ok())
        .unwrap_or_else(|| panic!("{script}"));
    assert!((24..=26).contains(&shortened), "{script}");
    let snapped = trimmed["snapped"][0].as_str().unwrap_or_default();
    assert!(
        snapped.starts_with("the out of `c1` went ") && snapped.contains(" pause of `m1` at "),
        "{trimmed}"
    );
    router
        .runtime()
        .reject_proposal(trimmed["proposal"].as_str().unwrap())
        .unwrap();

    // Starting a frame before the cut shows a sliver of the red shot.
    let sliver = ok(
        &router,
        "edit",
        json!({"script": "trim c1 in to=00:00:01:29"}),
    );
    let findings = sliver["check"]["findings"].as_array().unwrap();
    assert!(
        findings
            .iter()
            .any(|finding| finding["code"] == "cut.near_scene_cut"),
        "{sliver}"
    );
}

#[test]
fn edits_are_checked_like_an_editor_would() {
    let Some((_directory, router)) = router() else {
        return;
    };
    // Lifting the first second leaves nothing on screen there.
    let lifted = ok(&router, "edit", json!({"script": "lift from=0f to=1s"}));
    let findings = lifted["check"]["findings"].as_array().unwrap();
    let black = findings
        .iter()
        .find(|finding| finding["code"] == "picture.black")
        .unwrap_or_else(|| panic!("{lifted}"));
    assert!(
        black["message"]
            .as_str()
            .unwrap()
            .contains("from 00:00:00:00 to 00:00:01:00"),
        "{black}"
    );
    assert_eq!(lifted["check"]["valid"], true, "a warning: {lifted}");
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn any_sequence_can_be_seen_and_rendered() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let script = "sequence add s2 rate=30 size=180x320
use s2
track add VS2 video
insert media=m1 src=1s dur=1s at=0f on=VS2 as=v2";
    let proposal = ok(&router, "edit", json!({"script": script}));
    let id = proposal["proposal"].as_str().unwrap().to_owned();
    assert_eq!(proposal["preview"]["sequence"], "s2", "{proposal}");
    assert!(has_image(&proposal["preview"]["after"]), "{proposal}");
    // A wide picture in a tall frame leaves its edges black.
    let edges = proposal["check"]["findings"]
        .as_array()
        .unwrap()
        .iter()
        .find(|finding| finding["code"] == "picture.edges")
        .unwrap_or_else(|| panic!("{proposal}"))
        .clone();
    assert_eq!(edges["entity"], "v2", "{edges}");

    let frames = ok(
        &router,
        "look",
        json!({"at": ["15f"], "sequence": "s2", "proposal": id}),
    );
    assert_eq!(frames["sequence"], "s2");
    assert!(has_image(&frames["frames"][0]), "{frames}");
    let unknown = error(&router, "look", json!({"at": ["0f"], "sequence": "s9"}));
    assert_eq!(unknown["code"], "UNKNOWN_SEQUENCE");
    let mixed = error(&router, "look", json!({"media": "m1", "sequence": "s2"}));
    assert_eq!(mixed["code"], "INVALID_ARGUMENTS");

    let started = ok(
        &router,
        "render",
        json!({"sequence": "s2", "proposal": id, "quality": "full"}),
    );
    assert_eq!(started["sequence"], "s2");
    let finished = finish(&router, started["job"].as_str().unwrap());
    assert_eq!(finished["status"], "completed", "{finished}");
    let probe = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0"])
        .args(["-show_entries", "stream=width,height", "-of", "csv=p=0"])
        .arg(finished["output"].as_str().unwrap())
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&probe.stdout).trim(), "180,320");
}

#[test]
fn look_hears_what_the_sequence_says() {
    if std::env::var_os("KERF_WHISPER_MODEL").is_none() {
        eprintln!("skipping: KERF_WHISPER_MODEL is not set");
        return;
    }
    let Some((_directory, router)) = router() else {
        return;
    };
    let heard = ok(
        &router,
        "look",
        json!({"transcript": true, "from": "1s", "to": "3s"}),
    );
    assert_eq!(heard["sequence"], "s1");
    assert_eq!(heard["from"], "00:00:01:00");
    assert_eq!(heard["to"], "00:00:03:00");
    assert!(heard["transcript"].is_array(), "{heard}");
    // 91 frames of sound are 48,533⅓ samples to a transcriber, mixed as the 48,533 whole ones
    // that end a little before the range does: it is heard to its end all the same.
    let odd = ok(&router, "look", json!({"transcript": true, "to": "91f"}));
    assert_eq!(odd["to"], "00:00:03:01");
    assert!(odd["transcript"].is_array(), "{odd}");
    let mixed = error(&router, "look", json!({"transcript": true, "at": ["1s"]}));
    assert_eq!(mixed["code"], "INVALID_ARGUMENTS");
}

#[test]
fn a_transcript_nothing_here_can_make_is_refused_before_any_work() {
    // With a model set, the test above hears the sequence.
    if std::env::var_os("KERF_WHISPER_MODEL").is_some() {
        return;
    }
    let Some((directory, router)) = router() else {
        return;
    };
    for arguments in [
        json!({"transcript": true}),
        json!({"media": "m1", "transcript": true}),
    ] {
        let refused = error(&router, "look", arguments);
        assert_eq!(refused["code"], "CAPABILITY_UNAVAILABLE", "{refused}");
        assert_eq!(refused["details"]["capability"], "transcription");
    }
    // The program's sound was not rendered for a transcript nobody could make of it.
    let rendered: Vec<String> = std::fs::read_dir(directory.path().join(".kerf/cache/derived"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| name.starts_with("program-sound"))
        .collect();
    assert!(rendered.is_empty(), "{rendered:?}");
}

#[test]
fn look_counts_the_cuts_of_a_sequences_sound() {
    let Some((_directory, router)) = router() else {
        return;
    };
    // a1 plays the whole of its media: nothing is cut into, and with no transcript nothing is
    // said of pauses. Asking indexes the media, whose tone holds one level.
    let whole = ok(&router, "look", json!({"cuts": true}));
    assert_eq!(whole["sequence"], "s1");
    assert_eq!(whole["summary"]["cuts"], 0, "{whole}");
    assert_eq!(whole["media"][0]["media"], "m1", "{whole}");
    assert_eq!(whole["media"][0]["judged"], false, "{whole}");
    assert!(
        whole["words"].as_str().unwrap().contains("no transcript"),
        "{whole}"
    );
    // As a proposal would make it: one cut, into a tone that tells no word from a pause.
    let proposal = ok(
        &router,
        "edit",
        json!({"script": "trim a1 out to=00:00:02:00"}),
    );
    let cut = ok(
        &router,
        "look",
        json!({"cuts": true, "proposal": proposal["proposal"]}),
    );
    assert_eq!(cut["summary"]["cuts"], 1, "{cut}");
    assert_eq!(cut["summary"]["notMeasured"], 1, "{cut}");
    assert_eq!(cut["summary"]["tookMore"], 0, "{cut}");
    // A part of it, with pauses listed from the length the edit names: the cut is in the
    // part that holds it and not in the one after.
    let part = |from: &str, to: &str| {
        ok(
            &router,
            "look",
            json!({"cuts": {"pauses": 0.5}, "from": from, "to": to,
                "proposal": proposal["proposal"]}),
        )
    };
    let first = part("00:00:01:00", "00:00:02:00");
    assert_eq!(first["from"], "00:00:01:00", "{first}");
    assert_eq!(first["summary"]["cuts"], 1, "{first}");
    assert_eq!(first["joins"]["count"], 0, "{first}");
    assert_eq!(part("00:00:02:00", "00:00:03:00")["summary"]["cuts"], 0);
    // It is of a sequence's sound and nothing else, and a pause shorter than a third of a
    // second is how anybody speaks.
    let refused = error(&router, "look", json!({"cuts": true, "media": "m1"}));
    assert_eq!(refused["code"], "INVALID_ARGUMENTS");
    let refused = error(&router, "look", json!({"cuts": {"pauses": 0.1}}));
    assert_eq!(refused["code"], "INVALID_ARGUMENTS");
    assert!(
        refused["message"].as_str().unwrap().contains("0.3 or more"),
        "{refused}"
    );
}

#[test]
fn look_says_how_loud_the_sequence_plays() {
    let Some((_directory, router)) = router() else {
        return;
    };
    // A 440 Hz tone an eighth of full scale high, for three of four seconds.
    let heard = ok(&router, "look", json!({"loudness": true}));
    assert_eq!(heard["sequence"], "s1");
    let loudness = &heard["loudness"];
    let integrated = loudness["integrated"].as_f64().unwrap();
    assert!((-24.0..-18.0).contains(&integrated), "{heard}");
    assert_eq!(loudness["target"], -23.0);
    let peak = loudness["truePeak"].as_f64().unwrap();
    // Mono 0.125 (-18.06 dBFS) panned center in stereo (-3.01 dB equal-power pan law) has a
    // theoretical true peak of -21.07 dBTP (~-20.8 dBTP with FFmpeg 9.1's `nmr` AAC coder,
    // up to ~-19.1 dBTP with FFmpeg 9.0's `twoloop` coder ringing at the 3 s cut).
    assert!((-21.5..-17.0).contains(&peak), "{heard}");
    assert_eq!(loudness["limit"], -1.0);
    assert!(loudness["momentaryMax"]["lufs"].is_number(), "{heard}");
    assert!(loudness["momentaryMax"]["ends"].is_string(), "{heard}");
    assert_eq!(loudness["seconds"], 4.0);
    // Asked again of the same revision, it is not measured again.
    assert_eq!(ok(&router, "look", json!({"loudness": true})), heard);

    // What a proposal would make of it: twelve decibels down, as it says.
    let proposal = ok(&router, "edit", json!({"script": "set a1 gain=-12"}));
    let quieter = ok(
        &router,
        "look",
        json!({"loudness": true, "proposal": proposal["proposal"]}),
    );
    let down = quieter["loudness"]["integrated"].as_f64().unwrap();
    assert!((down - (integrated - 12.0)).abs() < 0.3, "{quieter}");
    assert!(
        (quieter["loudness"]["truePeak"].as_f64().unwrap() - (peak - 12.0)).abs() < 0.3,
        "{quieter}"
    );

    // It is of a whole sequence: a media's own is in its fact sheet.
    for arguments in [
        json!({"loudness": true, "media": "m1"}),
        json!({"loudness": true, "at": ["1s"]}),
        json!({"loudness": true, "from": "1s", "to": "2s"}),
    ] {
        let refused = error(&router, "look", arguments);
        assert_eq!(refused["code"], "INVALID_ARGUMENTS", "{refused}");
    }
}

fn finish(router: &KerfMcpRouter, job: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let status = ok(router, "render", json!({"job": job}));
        if status["status"] == "completed" || status["status"] == "failed" {
            return status;
        }
        assert!(Instant::now() < deadline, "render did not finish: {status}");
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[test]
fn a_proposal_can_be_seen_extended_and_rendered() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let first = ok(
        &router,
        "edit",
        json!({"script": "trim c1 out -30f ripple"}),
    );
    let first_id = first["proposal"].as_str().unwrap().to_owned();

    // `look` with the proposal sees what it would make of the project.
    let document = ok(&router, "look", json!({"proposal": first_id}));
    assert_eq!(document["proposal"], first_id.as_str());
    let text = document["document"].as_str().unwrap();
    assert!(text.contains("at=00:00:00:00 dur=00:00:03:00"), "{text}");
    assert!(text.contains('#'), "annotated: {text}");
    let index = ok(
        &router,
        "look",
        json!({"media": "m1", "proposal": first_id}),
    );
    assert_eq!(index["uses"][0]["out"], "00:00:03:00", "{index}");
    let frames = ok(
        &router,
        "look",
        json!({"at": ["00:00:02:15"], "proposal": first_id, "width": 160}),
    );
    assert!(has_image(&frames["frames"][0]), "{frames}");
    // The proposal is three seconds long; the project is still four.
    let beyond = error(
        &router,
        "look",
        json!({"at": ["00:00:03:15"], "proposal": first_id}),
    );
    assert_eq!(beyond["code"], "INVALID_ARGUMENTS");
    ok(
        &router,
        "look",
        json!({"at": ["00:00:03:15"], "width": 160}),
    );

    // `extend` runs more lines on what the proposal makes; the two become
    // one proposal, and the preview shows only this step.
    let extended = ok(
        &router,
        "edit",
        json!({"script": "trim c1 in +15f ripple", "extend": first_id}),
    );
    let id = extended["proposal"].as_str().unwrap().to_owned();
    assert_ne!(id, first_id);
    let script = extended["script"].as_str().unwrap();
    let lines = script.lines().collect::<Vec<_>>();
    assert_eq!(lines.len(), 2, "{script}");
    assert!(lines[0].starts_with("trim c1 out"), "{script}");
    assert!(lines[1].starts_with("trim c1 in"), "{script}");
    let diff = extended["diff"].as_str().unwrap();
    assert!(
        diff.contains("+    clip c1 media=m1 src=00:00:00:15 at=00:00:00:00 dur=00:00:02:15"),
        "{diff}"
    );
    assert_eq!(extended["preview"]["to"], "00:00:03:00", "{extended}");
    assert!(has_image(&extended["preview"]["before"]), "{extended}");
    assert!(has_image(&extended["preview"]["after"]), "{extended}");
    // It is the proposal's second version; the first can still be seen.
    assert_eq!(extended["version"], 2, "{extended}");
    assert_eq!(extended["supersedes"], first_id.as_str());
    let earlier = ok(&router, "look", json!({"proposal": first_id}));
    let text = earlier["document"].as_str().unwrap();
    assert!(text.contains("at=00:00:00:00 dur=00:00:03:00"), "{text}");
    let context = kerf_mcp::harness::context(router.runtime()).unwrap();
    assert!(
        context.contains(&format!("Proposal {id} (v2, by Kerf,")),
        "{context}"
    );
    assert!(
        context.contains(&format!("Earlier versions: v1 {first_id}.")),
        "{context}"
    );
    let both = error(
        &router,
        "edit",
        json!({"script": "trim c1 in +1f", "extend": id, "revise": id}),
    );
    assert_eq!(both["code"], "INVALID_ARGUMENTS");
    // Built on the first version again, a script would leave out what the
    // second added and become the newest all the same: it is refused, and
    // told which to build on. Nothing is staged.
    let superseded = error(
        &router,
        "edit",
        json!({"script": "trim c1 in +1f", "extend": first_id}),
    );
    assert_eq!(superseded["code"], "PROPOSAL_SUPERSEDED", "{superseded}");
    let message = superseded["message"].as_str().unwrap();
    assert!(
        message.starts_with(&format!(
            "proposal {first_id} is version 1 of a proposal now at version 2"
        )),
        "{message}"
    );
    assert!(
        message.contains(&format!("pass the newest, {id}, as `extend`")),
        "{message}"
    );
    let open = router.runtime().get_state().unwrap().proposals;
    assert_eq!(open[0].proposal_id, id, "{open:#?}");
    assert_eq!(open[0].versions.len(), 2, "{open:#?}");

    // `render` with the proposal renders what it would make.
    let started = ok(
        &router,
        "render",
        json!({"proposal": id, "from": "0f", "to": "1s"}),
    );
    assert_eq!(started["proposal"], id.as_str());
    let finished = finish(&router, started["job"].as_str().unwrap());
    assert_eq!(finished["status"], "completed", "{finished}");
    assert!(Path::new(finished["output"].as_str().unwrap()).is_file());
    let beyond = error(
        &router,
        "render",
        json!({"proposal": id, "from": "0f", "to": "3s"}),
    );
    assert!(
        beyond["message"].as_str().unwrap().contains("2.500s"),
        "{beyond}"
    );

    // Once the project changes, the proposal is stale until it is revised.
    let revision = router.runtime().get_state().unwrap().revision;
    router
        .runtime()
        .apply_script_request("ui", "ui-1", "set c1 opacity=0.5", revision)
        .unwrap();
    for (name, arguments) in [
        ("look", json!({"proposal": id})),
        ("render", json!({"proposal": id})),
        ("edit", json!({"script": "trim c1 in +1f", "extend": id})),
    ] {
        assert_eq!(error(&router, name, arguments)["code"], "PROPOSAL_STALE");
    }
    ok(
        &router,
        "edit",
        json!({"script": "trim c1 out -30f ripple", "revise": id}),
    );
}

#[test]
fn a_stale_proposal_is_brought_forward_as_its_next_version() {
    let Some((_directory, router)) = router() else {
        return;
    };
    // A cut three seconds into the one clip.
    let staged = ok(
        &router,
        "edit",
        json!({"script": "split c1 at=00:00:03:00"}),
    );
    let id = staged["proposal"].as_str().unwrap().to_owned();
    // On the revision it was made on there is nowhere to bring it.
    let current = error(&router, "edit", json!({"forward": id}));
    assert_eq!(current["code"], "PROPOSAL_NOT_STALE", "{current}");

    // The person puts a second of colour at the head: the clip is where it
    // was cut from, a second later.
    let revision = router.runtime().get_state().unwrap().revision;
    router
        .runtime()
        .apply_script_request(
            "ui",
            "ui-head",
            "insert gen=solid at=0f dur=30f on=V1 as=g1",
            revision,
        )
        .unwrap();
    let context = kerf_mcp::harness::context(router.runtime()).unwrap();
    assert!(
        context.contains(
            "The project has changed since, so the user cannot accept it: bring it \
             forward with `tx` `mode: \"forward\"` and its id, or `revise` it."
        ),
        "{context}"
    );
    // `forward` runs the proposal's own operations, so it takes no script.
    let with_script = error(
        &router,
        "edit",
        json!({"forward": id, "script": "trim c1 in +1f"}),
    );
    assert_eq!(with_script["code"], "INVALID_ARGUMENTS", "{with_script}");

    let forwarded = ok(&router, "edit", json!({"forward": id}));
    assert_eq!(forwarded["forwarded"], id.as_str());
    assert_eq!(forwarded["version"], 2, "{forwarded}");
    assert_eq!(forwarded["supersedes"], id.as_str());
    assert_eq!(forwarded["status"], "awaiting_review");
    assert_eq!(forwarded["baseRevision"], revision + 1);
    // The cut is in the clip where it was, which is a second later.
    assert_eq!(forwarded["script"], "split c1 at=00:00:04:00\n");
    let diff = forwarded["diff"].as_str().unwrap();
    assert!(diff.contains("at=00:00:04:00 dur=00:00:01:00"), "{diff}");
    assert!(forwarded["check"].is_object(), "{forwarded}");
    let v2 = forwarded["proposal"].as_str().unwrap().to_owned();
    assert_ne!(v2, id);
    let state = router.runtime().get_state().unwrap();
    assert_eq!(state.revision, revision + 1, "nothing was accepted");
    assert_eq!(state.proposals[0].proposal_id, v2);
    assert_eq!(
        state.proposals[0].freshness,
        kerf_runtime::ProposalFreshness::Current
    );
    let context = kerf_mcp::harness::context(router.runtime()).unwrap();
    assert!(
        context.contains(&format!(
            "Proposal {v2} (v2, by Kerf, from revision {})",
            revision + 1
        )),
        "{context}"
    );
    assert!(
        context.contains(&format!("Earlier versions: v1 {id}.")),
        "{context}"
    );
    assert!(
        !context.contains("The project has changed since"),
        "{context}"
    );
    // What it would make can be looked at again before it is accepted.
    let shown = ok(&router, "look", json!({"proposal": v2}));
    let text = shown["document"].as_str().unwrap();
    assert!(text.contains("at=00:00:01:00 dur=00:00:03:00"), "{text}");

    // The clip is cut since: the line is not the edit it was, and says so
    // by the clip's name. The proposal waits as it was.
    router
        .runtime()
        .apply_script_request("ui", "ui-cut", "trim c1 out -15f", revision + 1)
        .unwrap();
    let refused = error(&router, "edit", json!({"forward": v2}));
    assert_eq!(refused["code"], "PROPOSAL_NOT_FORWARDED", "{refused}");
    let message = refused["message"].as_str().unwrap();
    assert!(
        message.contains("1:1: clip `c1` was cut since this was proposed"),
        "{message}"
    );
    assert!(
        message.contains(&format!(
            "proposal {v2} waits as it was; pass it as `revise`"
        )),
        "{message}"
    );
    let state = router.runtime().get_state().unwrap();
    assert_eq!(state.proposals[0].proposal_id, v2);
    assert_eq!(state.proposals[0].version, 2);
    assert_eq!(
        state.proposals[0].freshness,
        kerf_runtime::ProposalFreshness::Stale
    );
    // An earlier version, or a proposal that is not waiting, is not brought anywhere.
    assert_eq!(
        error(&router, "edit", json!({"forward": id}))["code"],
        "PROPOSAL_SUPERSEDED"
    );
    assert_eq!(
        error(&router, "edit", json!({"forward": "proposal-none"}))["code"],
        "NOT_PENDING"
    );
    // It is revised, as before.
    let revised = ok(
        &router,
        "edit",
        json!({"script": "split c1 at=00:00:03:00", "revise": v2}),
    );
    assert_eq!(revised["version"], 3, "{revised}");
}

#[test]
fn look_shows_no_more_frames_than_a_model_receives() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let at = (0..=kerf_providers::MAX_TOOL_RESULT_IMAGES)
        .map(|frame| format!("{frame}f"))
        .collect::<Vec<_>>();
    let refused = error(&router, "look", json!({"media": "m1", "at": at}));
    assert_eq!(refused["code"], "INVALID_ARGUMENTS");
    let accepted = ok(
        &router,
        "look",
        json!({"media": "m1", "at": &at[1..], "width": 64}),
    );
    assert_eq!(
        accepted["frames"].as_array().unwrap().len(),
        kerf_providers::MAX_TOOL_RESULT_IMAGES
    );
}

#[test]
fn scopes_read_the_program_and_what_a_proposal_would_make_of_it() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let read = |arguments: Value| {
        let result = ok(&router, "look", arguments);
        assert!(result.get("frames").is_none(), "numbers, not pictures");
        result["readings"][0]["scopes"].clone()
    };
    let before = read(json!({"at": ["1s"], "scopes": true}));
    assert!(before["luma"]["mean"].as_f64().unwrap() > 1.0, "{before}");
    assert_eq!(before["histogram"].as_array().unwrap().len(), 16);
    assert!(before["zones"]["midtones"].as_f64().is_some());
    assert!(before["chroma"]["saturation"].as_f64().is_some());
    assert!(before["clipped"]["white"].as_array().is_some());

    let edit = ok(
        &router,
        "edit",
        json!({"script": "fx c1 add kernel.fx@1 stdlib=\"grade.basic\" p2=0"}),
    );
    let proposal = edit["proposal"]["id"]
        .as_str()
        .or_else(|| edit["proposal"].as_str())
        .unwrap_or_else(|| panic!("{edit}"));
    let after = read(json!({"at": ["1s"], "scopes": true, "proposal": proposal}));
    let saturation = |reading: &Value| reading["chroma"]["saturation"].as_f64().unwrap();
    assert!(
        saturation(&after) < saturation(&before) - 50.0,
        "{before} {after}"
    );
    // Of a proposal, each reading has what the project reads there beside it: a grade is
    // compared in one look. Of the project there is nothing to put beside it.
    let both = ok(
        &router,
        "look",
        json!({"at": ["1s"], "scopes": true, "proposal": proposal}),
    );
    assert_eq!(both["readings"][0]["before"], before, "{both}");
    let alone = ok(&router, "look", json!({"at": ["1s"], "scopes": true}));
    assert!(alone["readings"][0].get("before").is_none(), "{alone}");
    // An edit reads them itself where it is asked to: the grade and its numbers in one call.
    let graded = ok(
        &router,
        "edit",
        json!({"revise": proposal, "script": "fx c1 add kernel.fx@1 stdlib=\"grade.basic\" p2=0", "scopes": ["1s"]}),
    );
    assert_eq!(graded["scopes"][0]["at"], "1s", "{graded}");
    assert_eq!(graded["scopes"][0]["scopes"], after, "{graded}");
    assert_eq!(graded["scopes"][0]["before"], before, "{graded}");
    // A position that is not on the sequence is said, and the edit still stands.
    let off = ok(
        &router,
        "edit",
        json!({"revise": graded["proposal"], "script": "fx c1 add kernel.fx@1 stdlib=\"grade.basic\" p2=0", "scopes": ["99s"]}),
    );
    assert!(
        off["scopes"]["unavailable"]
            .as_str()
            .is_some_and(|why| why.contains("outside sequence")),
        "{off}"
    );
    assert_eq!(off["status"], "awaiting_review", "{off}");

    for refused in [
        json!({"scopes": true}),
        json!({"scopes": true, "at": ["1s"], "media": "m1"}),
        json!({"scopes": true, "at": ["1s"], "transcript": true}),
        json!({"scopes": true, "at": ["99s"]}),
    ] {
        assert_eq!(
            error(&router, "look", refused.clone())["code"],
            "INVALID_ARGUMENTS",
            "{refused}"
        );
    }
}

#[test]
fn look_follows_a_point_and_gives_a_line_that_makes_a_clip_follow_it() {
    let Some((_directory, router)) = router() else {
        return;
    };
    // A white square crossing the picture, and a null to follow it, over the first second.
    let added = ok(
        &router,
        "edit",
        json!({"script": "track add V2 video\ntrack add V3 video\noverwrite gen=solid dur=30f at=0f on=V2 as=sq\nset sq color=#ffffff scale=0.1 x={0f:-0.2 30f:0.2}\noverwrite gen=null dur=30f at=0f on=V3 as=n1"}),
    );
    let proposal = added["proposal"]["id"]
        .as_str()
        .or_else(|| added["proposal"].as_str())
        .unwrap_or_else(|| panic!("{added}"));
    // Its top-left corner at the start: a tenth of the frame wide, centered, moved a fifth left.
    let followed = ok(
        &router,
        "look",
        json!({
            "track": {"x": 0.25, "y": 0.45, "clip": "n1"},
            "from": "0f",
            "to": "24f",
            "proposal": proposal,
        }),
    );
    assert!(followed["lostAt"].is_null(), "{followed}");
    assert_eq!(followed["frames"], 25);
    let points = followed["points"].as_array().unwrap();
    let last = points.last().unwrap();
    // It moved 0.4 of the frame over 30 frames, so 0.32 over 24.
    assert!(
        (last["x"].as_f64().unwrap() - 0.57).abs() < 0.02,
        "{followed}"
    );
    assert!(
        (last["y"].as_f64().unwrap() - 0.45).abs() < 0.02,
        "{followed}"
    );
    // A straight move is few keyframes, not one a frame.
    assert!(points.len() < 10, "{followed}");
    let script = followed["script"].as_str().unwrap();
    assert!(script.starts_with("set n1 x={0f:"), "{script}");
    // The line is one the language takes.
    ok(
        &router,
        "edit",
        json!({"extend": proposal, "script": format!("{script}\nset sq parent=n1")}),
    );

    for refused in [
        json!({"track": {"x": 0.5, "y": 0.5}, "from": "0f"}),
        json!({"track": {"x": 1.5, "y": 0.5}, "from": "0f", "to": "2f"}),
        json!({"track": {"x": 0.5, "y": 0.5}, "from": "4f", "to": "2f"}),
        json!({"track": {"x": 0.5, "y": 0.5, "clip": "nobody"}, "from": "0f", "to": "2f"}),
        json!({"track": {"x": 0.5, "y": 0.5}, "from": "0f", "to": "2f", "media": "m1"}),
    ] {
        assert_eq!(
            error(&router, "look", refused.clone())["code"],
            "INVALID_ARGUMENTS",
            "{refused}"
        );
    }
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn look_follows_a_surface_and_gives_lines_that_pin_and_mask_to_it() {
    let Some((directory, router)) = router() else {
        return;
    };
    // A textured picture panning right to left, 4 pixels a frame.
    let pan = directory.path().join("pan.mp4");
    let made = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
        .arg("mandelbrot=s=480x180:r=30:start_scale=0.6:end_scale=0.6:end_pts=1,crop=320:180:x='n*4':y=0,trim=duration=1")
        .args(["-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p"])
        .arg(&pan)
        .status()
        .expect("ffmpeg");
    assert!(made.success());
    let added = ok(
        &router,
        "edit",
        json!({"script": "media add p path=\"pan.mp4\" rate=30 dur=30f video=320x180\ntrack add V2 video\ntrack add V3 video\noverwrite media=p src=0f dur=30f at=0f on=V2 as=plate\noverwrite gen=solid dur=30f at=0f on=V3 as=sq\nset sq color=#ffffff"}),
    );
    let proposal = added["proposal"]["id"]
        .as_str()
        .or_else(|| added["proposal"].as_str())
        .unwrap_or_else(|| panic!("{added}"));
    // Hide the white square for the tracking: it is what will be pinned.
    let hidden = ok(
        &router,
        "edit",
        json!({"extend": proposal, "script": "set sq opacity=0"}),
    );
    let proposal = hidden["proposal"]["id"]
        .as_str()
        .or_else(|| hidden["proposal"].as_str())
        .unwrap_or(proposal);
    let corners = [[0.4, 0.3], [0.7, 0.3], [0.7, 0.7], [0.4, 0.7]];
    let followed = ok(
        &router,
        "look",
        json!({
            "track": {"corners": corners, "clip": "sq"},
            "from": "0f",
            "to": "20f",
            "proposal": proposal,
        }),
    );
    assert!(followed["lostAt"].is_null(), "{followed}");
    assert_eq!(followed["frames"], 21);
    // 80 pixels of 320 to the left by frame 20.
    let quads = followed["quads"].as_array().unwrap();
    let last = quads.last().unwrap();
    assert_eq!(last["frame"], 20);
    let found = last["corners"].as_array().unwrap();
    for (found, start) in found.iter().zip(corners) {
        let (x, y) = (found[0].as_f64().unwrap(), found[1].as_f64().unwrap());
        assert!((x - (start[0] - 0.25)).abs() < 0.01, "{followed}");
        assert!((y - start[1]).abs() < 0.01, "{followed}");
    }
    // A straight move is few keyframes.
    assert!(quads.len() < 8, "{followed}");
    // The lines are ones the language takes.
    let script = followed["script"].as_str().unwrap();
    assert!(
        script.starts_with("set sq three_d=true z=0 ") && script.contains(" x={0f:"),
        "{script}"
    );
    let outline = followed["outline"].as_str().unwrap();
    ok(
        &router,
        "edit",
        json!({"extend": proposal, "script": format!("{script}\nmask plate add k1 points={outline} mode=none")}),
    );
    for refused in [
        json!({"track": {"corners": corners, "x": 0.5, "y": 0.5}, "from": "0f", "to": "2f"}),
        json!({"track": {"x": 0.5}, "from": "0f", "to": "2f"}),
        json!({"track": {"corners": [[0.1, 0.1], [2.0, 0.1], [0.9, 0.9], [0.1, 0.9]]}, "from": "0f", "to": "2f"}),
    ] {
        assert_eq!(
            error(&router, "look", refused.clone())["code"],
            "INVALID_ARGUMENTS",
            "{refused}"
        );
    }
}

#[test]
fn look_reads_an_hdr_sequences_scopes_by_its_signal() {
    let Some((_directory, router)) = router() else {
        return;
    };
    // A white solid is SDR white in a sequence of either kind, which only one of them can say.
    let script =
        "track add V2 video\noverwrite gen=solid dur=12f at=0f on=V2 as=w\nset w color=#ffffff";
    let added = ok(&router, "edit", json!({"script": script}));
    let proposal = added["proposal"]["id"]
        .as_str()
        .or_else(|| added["proposal"].as_str())
        .unwrap_or_else(|| panic!("{added}"));
    let read = |proposal: &str| {
        ok(
            &router,
            "look",
            json!({"scopes": true, "at": ["2f"], "proposal": proposal}),
        )["readings"][0]["scopes"]
            .clone()
    };
    let sdr = read(proposal);
    assert_eq!(sdr["luma"]["max"], 100.0, "{sdr}");
    assert!(sdr.get("hdr").is_none(), "{sdr}");
    let extended = ok(
        &router,
        "edit",
        json!({"extend": proposal, "script": "sequence set s1 color=rec2100-pq"}),
    );
    let proposal = extended["proposal"]
        .as_str()
        .unwrap_or_else(|| panic!("{extended}"));
    let hdr = read(proposal);
    let held = &hdr["hdr"];
    assert!(
        (hdr["luma"]["max"].as_f64().unwrap() - 58.07).abs() < 1.0,
        "{hdr}"
    );
    assert!(
        (held["peakNits"].as_f64().unwrap() - 203.0).abs() < 5.0,
        "{hdr}"
    );
    assert!(
        (held["referenceWhite"].as_f64().unwrap() - 58.07).abs() < 0.1,
        "{hdr}"
    );
    assert_eq!(held["outsideBt709"], 0.0, "{hdr}");
    // And a push past white reads as light a monitor's picture could not say.
    let extended = ok(
        &router,
        "edit",
        json!({"extend": proposal, "script": "fx w add kernel.fx@1 stdlib=\"grade.exposure\" p0=1"}),
    );
    let proposal = extended["proposal"]
        .as_str()
        .unwrap_or_else(|| panic!("{extended}"));
    let pushed = read(proposal);
    assert!(
        pushed["hdr"]["peakNits"].as_f64().unwrap() > 300.0,
        "{pushed}"
    );
    assert_eq!(pushed["hdr"]["overWhite"], 1.0, "{pushed}");
}

/// A title an edit adds that reveals itself and fades out shows none of
/// itself at its first frame and its last: its preview shows it where it has
/// come in as well.
#[test]
fn an_edits_preview_shows_a_title_it_adds_where_it_has_come_in() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let title = |keys: &str| {
        format!(
            "track add V2 video\noverwrite gen=title dur=90f at=0f on=V2 as=t\n\
             set t text=\"OPENING\" size=0.25 color=#ffffff{keys}"
        )
    };
    let added = ok(
        &router,
        "edit",
        json!({"script": title(" reveal={6f:0 40f:1} opacity={0f:1 74f:1 89f:0}")}),
    );
    let preview = &added["preview"];
    assert!(has_image(&preview["after"]), "{preview}");
    // Whole from 40f to 74f, it is seen nearest its middle, between its first
    // frame and its last.
    assert_eq!(
        preview["after"]["frames"],
        json!(["00:00:00:00", "00:00:01:15", "00:00:02:29", "00:00:03:00"]),
        "{preview}"
    );
    // There it is whole: the frame reads as the same title with nothing keyed
    // does, as its first frame does not.
    let whole = ok(&router, "edit", json!({"script": title(" reveal=1")}));
    let read = |proposal: &Value, at: &str| {
        let read = ok(
            &router,
            "look",
            json!({"at": [at], "scopes": true, "proposal": proposal}),
        );
        read["readings"][0]["scopes"].clone()
    };
    let (added, whole) = (&added["proposal"], &whole["proposal"]);
    assert_eq!(read(added, "00:00:01:15"), read(whole, "00:00:01:15"));
    assert_ne!(read(added, "00:00:00:00"), read(whole, "00:00:00:00"));
}

#[test]
fn look_says_which_text_is_too_faint_from_the_frames() {
    let Some((_directory, router)) = router() else {
        return;
    };
    // The shot is red and then blue: a white title reads over both, and a red one over the red not at all.
    let added = ok(
        &router,
        "edit",
        json!({"script": "track add V2 video\noverwrite gen=title dur=30f at=0f on=V2 as=fine\nset fine text=\"Plain\" color=#ffffff\noverwrite gen=title dur=30f at=30f on=V2 as=lost\nset lost text=\"Plain\" color=#ff0000"}),
    );
    let proposal = added["proposal"]["id"]
        .as_str()
        .or_else(|| added["proposal"].as_str())
        .unwrap_or_else(|| panic!("{added}"));
    let read = ok(
        &router,
        "look",
        json!({"contrast": true, "proposal": proposal}),
    );
    assert_eq!(
        (read["read"].as_u64(), read["of"].as_u64()),
        (Some(2), Some(2)),
        "{read}"
    );
    let found = read["contrast"].as_array().unwrap();
    assert_eq!(found.len(), 1, "{read}");
    assert_eq!(found[0]["code"], "text.contrast");
    assert_eq!(found[0]["entity"], "lost");
    // Where it was read is said as a position a script takes: a timecode of the sequence, on a
    // frame, and not the moment between two frames that was looked at, in flicks.
    let said = found[0]["message"].as_str().unwrap_or_default();
    assert!(said.contains("does not show at 00:00:01:03:"), "{said}");
    assert!(!said.contains("fl:"), "{said}");
    // Only where it was asked.
    let early = ok(
        &router,
        "look",
        json!({"contrast": true, "proposal": proposal, "from": "0f", "to": "20f"}),
    );
    assert_eq!(early["of"], 1, "{early}");
    assert_eq!(early["contrast"].as_array().unwrap().len(), 0, "{early}");
    for refused in [
        json!({"contrast": true, "at": ["0f"]}),
        json!({"contrast": true, "media": "m1"}),
        json!({"contrast": true, "sheet": 4}),
    ] {
        assert_eq!(
            error(&router, "look", refused.clone())["code"],
            "INVALID_ARGUMENTS",
            "{refused}"
        );
    }
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn look_gives_a_fact_sheet_of_media_and_says_what_it_leaves_out() {
    let Some((directory, router)) = router() else {
        return;
    };
    let sheet = ok(&router, "look", json!({"media": "m1", "facts": true}));
    let facts = &sheet["facts"];
    // A flat red and a flat blue, cut at 2 seconds, with a tone that stops at 3.
    let shots = facts["shots"]
        .as_array()
        .unwrap_or_else(|| panic!("{sheet}"));
    assert_eq!(shots.len(), 2, "{sheet}");
    assert_eq!(shots[0]["camera"], json!(["unknown"]), "{sheet}");
    assert_eq!(facts["cuts"], 1, "{sheet}");
    assert_eq!(facts["pauses"]["count"], 1, "{sheet}");
    assert!(facts["loudness"]["integrated"].is_number(), "{sheet}");
    assert!(facts["loudness"]["truePeak"].is_number(), "{sheet}");
    assert_eq!(facts["sound"]["rate"], 48000, "{sheet}");
    assert_eq!(facts["picture"]["width"], 320, "{sheet}");
    for left_out in ["faces", "subject", "onScreenText"] {
        assert!(
            facts["notMeasured"][left_out].is_string(),
            "{left_out}: {sheet}"
        );
    }
    // The second look reads what the first found.
    let again = ok(&router, "look", json!({"media": "m1", "facts": true}));
    assert_eq!(again["facts"], sheet["facts"]);
    // Without asking, it is as it was.
    let plain = ok(&router, "look", json!({"media": "m1"}));
    assert!(plain.get("facts").is_none(), "{plain}");
    // A window going right over a test pattern, at 40 pixels a second of 320, an eighth of the frame.
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args([
            "-f",
            "lavfi",
            "-i",
            "color=black:size=640x360:rate=30:duration=3,geq=lum='128+60*sin(X*0.21)*sin(Y*0.13)+40*sin(X*0.07+Y*0.11)':cb=128:cr=128",
        ])
        .args(["-vf", "crop=320:180:x='t*40':y=90"])
        .arg(directory.path().join("pan.mp4"))
        .status()
        .unwrap();
    assert!(status.success());
    let added = ok(
        &router,
        "edit",
        json!({"script": "media add m2 path=\"pan.mp4\" rate=30 dur=90f video=320x180"}),
    );
    let proposal = added["proposal"]["id"]
        .as_str()
        .or_else(|| added["proposal"].as_str())
        .unwrap_or_else(|| panic!("{added}"));
    let panning = ok(
        &router,
        "look",
        json!({"media": "m2", "facts": true, "proposal": proposal}),
    );
    let facts = &panning["facts"];
    let shots = facts["shots"]
        .as_array()
        .unwrap_or_else(|| panic!("{panning}"));
    assert_eq!(shots.len(), 1, "{panning}");
    assert_eq!(shots[0]["camera"][0], "pan right", "{panning}");
    let pan = shots[0]["pan"].as_f64().unwrap();
    assert!((pan - 0.125).abs() < 0.02, "{pan}: {panning}");
    assert!(facts.get("loudness").is_none(), "{panning}");
    assert!(facts.get("sound").is_none(), "{panning}");
    assert_eq!(
        error(&router, "look", json!({"facts": true}))["code"],
        "INVALID_ARGUMENTS"
    );
}

#[test]
fn look_measures_how_soft_an_objects_edge_is_at_each_corner() {
    let Some((_directory, router)) = router() else {
        return;
    };
    // A white clip over the red shot, cut by a mask that is sharp on its left and falls off over a tenth
    // of the frame on its right.
    let added = ok(
        &router,
        "edit",
        json!({"script": "track add V2 video\noverwrite gen=solid dur=12f at=0f on=V2 as=sq\nset sq color=#ffffff\nmask sq add soft points=\"0.3,0.25,0 0.7,0.25,64 0.7,0.75,64 0.3,0.75,0\""}),
    );
    let proposal = added["proposal"]["id"]
        .as_str()
        .or_else(|| added["proposal"].as_str())
        .unwrap_or_else(|| panic!("{added}"));
    let followed = ok(
        &router,
        "look",
        json!({
            "track": {"inside": [[0.45, 0.5]], "outside": [[0.05, 0.05]], "clip": "sq"},
            "from": "0f",
            "to": "4f",
            "proposal": proposal,
        }),
    );
    assert!(followed["lostAt"].is_null(), "{followed}");
    // With a clip the outline is in the line that masks it, and nowhere else.
    assert!(followed.get("outline").is_none(), "{followed}");
    let script = followed["script"].as_str().unwrap();
    let outline = script.split_once("points=").unwrap().1;
    let last = outline
        .trim_matches(['{', '}'])
        .split(' ')
        .next_back()
        .and_then(|key| key.split(':').nth(1))
        .unwrap();
    let corners: Vec<[f64; 3]> = last
        .split(';')
        .map(|corner| {
            let values: Vec<f64> = corner.split(',').map(|v| v.parse().unwrap()).collect();
            [values[0], values[1], values[2]]
        })
        .collect();
    // The corners down its left side and down its right: the left, straight and as hard all the way,
    // is the two at its ends.
    let mean = |wanted: &dyn Fn(f64) -> bool| {
        let widths: Vec<f64> = corners
            .iter()
            .filter(|corner| wanted(corner[0]))
            .map(|corner| corner[2])
            .collect();
        assert!(!widths.is_empty(), "{corners:?}");
        widths.iter().sum::<f64>() / widths.len() as f64
    };
    let (left, right) = (mean(&|x| x < 0.31), mean(&|x| x > 0.65));
    assert!(corners.len() < 40, "{corners:?}");
    assert!(left < 12.0, "{left}: {corners:?}");
    assert!(right > 40.0, "{right}: {corners:?}");
    // What it gives is a line a document takes.
    ok(
        &router,
        "edit",
        json!({"extend": proposal, "script": script}),
    );
}

#[test]
fn look_cuts_out_an_object_and_gives_a_line_that_masks_it() {
    let Some((_directory, router)) = router() else {
        return;
    };
    // A white square crossing the red shot.
    let added = ok(
        &router,
        "edit",
        json!({"script": "track add V2 video\noverwrite gen=solid dur=30f at=0f on=V2 as=sq\nset sq color=#ffffff scale=0.3 x={0f:-0.2 30f:0.2}"}),
    );
    let proposal = added["proposal"]["id"]
        .as_str()
        .or_else(|| added["proposal"].as_str())
        .unwrap_or_else(|| panic!("{added}"));
    let followed = ok(
        &router,
        "look",
        json!({
            "track": {"inside": [[0.3, 0.5]], "outside": [[0.05, 0.05]], "clip": "sq"},
            "from": "0f",
            "to": "24f",
            "proposal": proposal,
        }),
    );
    assert!(followed["lostAt"].is_null(), "{followed}");
    assert_eq!(followed["frames"], 25);
    // A square 0.3 of the frame each way covers 0.09 of it.
    let area = followed["area"].as_f64().unwrap();
    assert!((area - 0.09).abs() < 0.01, "{followed}");
    let script = followed["script"].as_str().unwrap();
    assert!(
        script.starts_with("mask sq add object points={0f:"),
        "{script}"
    );
    // A square with hard edges says nothing of how soft they are, and its document stays as it was.
    let first_corner = script.split(['{', ';']).nth(1).unwrap();
    assert_eq!(first_corner.matches(',').count(), 1, "{first_corner}");
    ok(
        &router,
        "edit",
        json!({"extend": proposal, "script": script}),
    );
    // A square is the corners by its own, the same ones in each keyframe, and not the forty it
    // was followed by; and its outline is given once, in the line.
    assert!(followed.get("outline").is_none(), "{followed}");
    let outline = script.split_once("points=").unwrap().1;
    let counts: Vec<usize> = outline
        .trim_matches(['{', '}'])
        .split(' ')
        .map(|key| key.split(';').count())
        .collect();
    assert_eq!(followed["corners"], counts[0], "{followed}");
    assert!(counts[0] <= 12, "{counts:?}");
    assert!(counts.iter().all(|count| *count == counts[0]), "{counts:?}");
    assert_eq!(followed["keyframes"], counts.len(), "{followed}");
    // Without a clip it is `outline`, the same.
    let alone = ok(
        &router,
        "look",
        json!({
            "track": {"inside": [[0.3, 0.5]], "outside": [[0.05, 0.05]]},
            "from": "0f",
            "to": "24f",
            "proposal": proposal,
        }),
    );
    assert!(alone.get("script").is_none(), "{alone}");
    assert_eq!(alone["outline"].as_str(), Some(outline), "{alone}");
    // Where it ends, it has moved with the square: 0.32 of the frame to the right, at its middle.
    let last = outline
        .trim_matches(['{', '}'])
        .split(' ')
        .next_back()
        .and_then(|key| key.split(':').nth(1))
        .unwrap();
    let corners: Vec<[f64; 2]> = last
        .split(';')
        .map(|corner| {
            let (x, y) = corner.split_once(',').unwrap();
            [x.parse().unwrap(), y.parse().unwrap()]
        })
        .collect();
    let middle = corners.iter().map(|c| c[0]).sum::<f64>() / corners.len() as f64;
    assert!((middle - 0.62).abs() < 0.02, "{middle}: {followed}");
    for refused in [
        json!({"track": {"inside": [[0.5, 0.5]], "x": 0.5, "y": 0.5}, "from": "0f", "to": "2f"}),
        json!({"track": {"outside": [[0.5, 0.5]]}, "from": "0f", "to": "2f"}),
        json!({"track": {"inside": [[1.5, 0.5]]}, "from": "0f", "to": "2f"}),
        // No model stands behind the cut: one is a recipe's, and makes a matte as a file.
        json!({"track": {"inside": [[0.5, 0.5]], "model": "mobilesam"}, "from": "0f", "to": "2f"}),
    ] {
        assert_eq!(
            error(&router, "look", refused.clone())["code"],
            "INVALID_ARGUMENTS",
            "{refused}"
        );
    }
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn look_lines_recordings_up_by_their_sound_and_gives_a_multicam() {
    let Some((directory, router)) = router() else {
        return;
    };
    // The same claps recorded by two cameras of different colors, the second begun 1.5 s later.
    let camera = |name: &str, color: &str, start: f64, duration: f64| {
        let made = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
            .arg(format!("color=c={color}:s=160x90:r=30:d={duration}"))
            .args(["-f", "lavfi", "-i"])
            .arg(format!(
                "aevalsrc='0.8*sin(2*PI*700*t)*(lt(mod(t+{start}\\,1.3)\\,0.05)+lt(mod(t+{start}\\,1.7)\\,0.03))':s=48000:d={duration}"
            ))
            .args(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest"])
            .arg(directory.path().join(name))
            .output()
            .expect("ffmpeg");
        assert!(
            made.status.success(),
            "{}",
            String::from_utf8_lossy(&made.stderr)
        );
    };
    camera("a.mp4", "red", 0.0, 8.0);
    camera("b.mp4", "blue", 1.5, 5.0);
    let added = ok(
        &router,
        "edit",
        json!({"script": "media add ma path=\"a.mp4\" rate=30 dur=240f video=160x90 audio=1ch@48000\nmedia add mb path=\"b.mp4\" rate=30 dur=150f video=160x90 audio=1ch@48000"}),
    );
    let proposal = added["proposal"]["id"]
        .as_str()
        .or_else(|| added["proposal"].as_str())
        .unwrap_or_else(|| panic!("{added}"));
    let found = ok(
        &router,
        "look",
        json!({"sync": ["ma", "mb"], "proposal": proposal}),
    );
    let rows = found["recordings"].as_array().unwrap();
    assert_eq!(rows[0]["at"], "0f", "{found}");
    assert!(
        (rows[1]["offset"].as_f64().unwrap() - 1.5).abs() < 0.04,
        "{found}"
    );
    assert_eq!(rows[1]["at"], "45f", "{found}");
    assert!(rows[1]["confidence"].as_f64().unwrap() > 0.2, "{found}");
    assert_eq!(found["sequence"], "multicam");
    // Five seconds is one stretch, and one stretch says nothing of drift or of a step: the
    // camera is placed by the whole of it, as it always was.
    assert_eq!(rows[1]["course"], "unknown", "{found}");
    assert_eq!(rows[1]["of"], 1, "{found}");
    assert!(rows[1].get("notPlaced").is_none(), "{found}");
    // What it gives builds the sequence, and a clip of it shows one camera, then the other.
    let script = found["script"].as_str().unwrap();
    // It writes how the second lines up with the first on the second's own line.
    let written: f64 = script
        .split_once("media sync mb with=ma@")
        .and_then(|(_, rest)| rest.split_once('s'))
        .and_then(|(seconds, _)| seconds.parse().ok())
        .unwrap_or_else(|| panic!("{script}"));
    assert_eq!(Some(written), rows[1]["offset"].as_f64(), "{script}");
    let slips = |answer: &Value| -> Vec<String> {
        answer["check"]["findings"]
            .as_array()
            .unwrap_or_else(|| panic!("{answer}"))
            .iter()
            .filter(|finding| finding["code"] == "sync.slipped")
            .map(|finding| finding["message"].as_str().unwrap_or_default().to_owned())
            .collect()
    };
    let built = ok(
        &router,
        "edit",
        json!({"extend": proposal, "script": format!("{script}\nuse s1\ntrack add V9 video\noverwrite seq=multicam src=60f at=0f dur=30f on=V9 as=cam\nset cam angle=V1\nsplit cam at=15f as=cam2\nset cam2 angle=V2")}),
    );
    assert!(built.get("proposal").is_some(), "{built}");
    // As built, the two cameras are in step by what the document now says of them.
    assert_eq!(slips(&built), Vec::<String>::new(), "{built}");
    // The same two laid by hand, and the second then moved a third of a second with its own
    // sound: a check holds them to the line, and says once how far out the camera is.
    let newest = built["proposal"]["id"]
        .as_str()
        .or_else(|| built["proposal"].as_str())
        .unwrap_or_else(|| panic!("{built}"));
    let moved = ok(
        &router,
        "edit",
        json!({"extend": newest, "script": "sequence add by-hand rate=30 size=160x90\nuse by-hand\ntrack add V1 video\ntrack add A1 audio\noverwrite media=ma src=0f at=0f dur=240f on=V1,A1 as=va,aa\ntrack add V2 video\ntrack add A2 audio\noverwrite media=mb src=0f at=45f dur=150f on=V2,A2 as=vb,ab\nmedia sync mb with=ma@1.5s\nmove vb by=+10f"}),
    );
    let said = slips(&moved);
    assert_eq!(said.len(), 1, "{moved}");
    assert!(
        said[0].starts_with(
            "clip `vb` plays 10 frames later than `va`, which plays beside it: `mb` begins 1.5 s \
             into `ma` (`sync=`)"
        ),
        "{moved}"
    );
    for refused in [
        json!({"sync": ["ma"]}),
        json!({"sync": ["ma", "nobody"], "proposal": proposal}),
    ] {
        assert_eq!(
            error(&router, "look", refused.clone())["code"],
            "INVALID_ARGUMENTS",
            "{refused}"
        );
    }
}

/// A WAV file of `seconds` of claps at irregular times, 0.35 to 2.55 s apart and the same in
/// every file, over a little noise of the file's own. `moment` is the moment of them the
/// recorder has at its own second `t`, as its clock and its stops have it.
fn write_claps(path: &Path, seconds: f64, moment: impl Fn(f64) -> f64, seed: u32) {
    const RATE: u32 = 8000;
    let next = |state: &mut u32| {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        f64::from(*state % 1000) / 1000.0
    };
    let (mut state, mut at, mut claps) = (0x2545_f491u32, -30.0, Vec::new());
    while at < seconds + 120.0 {
        at += 0.35 + next(&mut state) * 2.2;
        claps.push(at);
    }
    let mut noise = seed | 1;
    let frames = (seconds * f64::from(RATE)) as u32;
    let mut bytes = Vec::with_capacity(44 + frames as usize * 2);
    bytes.extend(b"RIFF");
    bytes.extend((36 + frames * 2).to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16u32.to_le_bytes());
    // PCM, one channel, 16 bits.
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(RATE.to_le_bytes());
    bytes.extend((RATE * 2).to_le_bytes());
    bytes.extend(2u16.to_le_bytes());
    bytes.extend(16u16.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend((frames * 2).to_le_bytes());
    for frame in 0..frames {
        let t = moment(f64::from(frame) / f64::from(RATE));
        let mut value = (next(&mut noise) - 0.5) * 0.01;
        let last = claps.partition_point(|clap| *clap <= t);
        let since = last
            .checked_sub(1)
            .map_or(f64::INFINITY, |clap| t - claps[clap]);
        if since < 0.15 {
            value += (since * 900.0 * std::f64::consts::TAU).sin() * (-since * 30.0).exp() * 0.6;
        }
        bytes.extend(((value * 30_000.0) as i16).to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

#[test]
#[ignore = "slow e2e: kerfd + multi-recording audio sync"]
fn look_says_when_no_one_offset_lines_two_recordings_up() {
    let Some((directory, router)) = router() else {
        return;
    };
    let file = |name: &str| directory.path().join(name);
    write_claps(&file("first.wav"), 160.0, |t| t, 11);
    // Began 7.25 s in and kept time.
    write_claps(&file("steady.wav"), 120.0, |t| t + 7.25, 23);
    // Its clock is slow by one part in 2000: 30 ms a minute.
    write_claps(&file("drifts.wav"), 150.0, |t| t * 1.0005 + 3.0, 37);
    // Lost half a second of what happened at 70 s of itself.
    write_claps(
        &file("jumps.wav"),
        150.0,
        |t| if t < 70.0 { t + 5.0 } else { t + 5.5 },
        41,
    );
    let added = ok(
        &router,
        "edit",
        json!({"script": "media add first path=\"first.wav\" rate=30 dur=160s audio=1ch@8000\nmedia add steady path=\"steady.wav\" rate=30 dur=120s audio=1ch@8000\nmedia add drifts path=\"drifts.wav\" rate=30 dur=150s audio=1ch@8000\nmedia add jumps path=\"jumps.wav\" rate=30 dur=150s audio=1ch@8000"}),
    );
    let proposal = added["proposal"]["id"]
        .as_str()
        .or_else(|| added["proposal"].as_str())
        .unwrap_or_else(|| panic!("{added}"));
    let found = ok(
        &router,
        "look",
        json!({"sync": ["first", "steady", "drifts", "jumps"], "proposal": proposal}),
    );
    let rows = found["recordings"].as_array().unwrap();
    let number = |value: &Value| value.as_f64().unwrap_or_else(|| panic!("{found}"));

    let steady = &rows[1];
    assert_eq!(steady["course"], "steady", "{found}");
    assert!((number(&steady["offset"]) - 7.25).abs() < 0.003, "{found}");
    assert_eq!(
        (&steady["read"], &steady["of"]),
        (&json!(4), &json!(4)),
        "{found}"
    );
    assert!(number(&steady["within"]) < 0.003, "{found}");
    // 7.25 s is frame 217.5 at 30 a second, and it goes on a frame beside that.
    assert!(steady["at"] == "217f" || steady["at"] == "218f", "{found}");

    // Read in four stretches of 37.5 s, the middle of the first 113 s before that of the last.
    let drifts = &rows[2];
    assert_eq!(drifts["course"], "drift", "{found}");
    // Two minutes is little to tell a rate by: it is told to a tenth or so.
    assert!(
        (number(&drifts["drift"]["msPerMinute"]) - 30.0).abs() < 4.0,
        "{found}"
    );
    assert!(
        (number(&drifts["drift"]["from"]) - 3.009).abs() < 0.004,
        "{found}"
    );
    assert!(
        (number(&drifts["drift"]["to"]) - 3.066).abs() < 0.004,
        "{found}"
    );
    // 28 ms either side of the nearest offset is more than half a frame of 33 ms.
    let why = drifts["notPlaced"]
        .as_str()
        .unwrap_or_else(|| panic!("{found}"));
    assert!(
        why.starts_with("its offset drifts ") && why.contains(" ms a minute"),
        "{why}"
    );
    assert!(drifts.get("at").is_none(), "{found}");

    let jumps = &rows[3];
    assert_eq!(jumps["course"], "jump", "{found}");
    let jump = &jumps["jumps"][0];
    assert!(
        number(&jump["after"]) <= 70.0 && number(&jump["before"]) >= 70.0,
        "{found}"
    );
    assert!(
        number(&jump["before"]) - number(&jump["after"]) < 10.0,
        "{found}"
    );
    assert!(
        (number(&jump["to"]) - number(&jump["from"]) - 0.5).abs() < 0.003,
        "{found}"
    );
    let why = jumps["notPlaced"]
        .as_str()
        .unwrap_or_else(|| panic!("{found}"));
    assert!(
        why.starts_with("its offset steps by 0.5 s between "),
        "{why}"
    );

    // The script places the two that one offset fits, and neither of the others.
    let script = found["script"]
        .as_str()
        .unwrap_or_else(|| panic!("{found}"));
    assert!(
        script.contains("overwrite media=first src=0f at=0f "),
        "{script}"
    );
    assert!(
        script.contains("overwrite media=steady src=0f at=21"),
        "{script}"
    );
    assert!(
        script.contains("media sync steady with=first@7.2"),
        "{script}"
    );
    assert!(
        !script.contains("drifts") && !script.contains("jumps"),
        "{script}"
    );
    let built = ok(
        &router,
        "edit",
        json!({"extend": proposal, "script": script}),
    );
    assert!(built.get("proposal").is_some(), "{built}");

    // With none that one offset fits beside the first, there is nothing to build.
    let found = ok(
        &router,
        "look",
        json!({"sync": ["first", "jumps"], "proposal": proposal}),
    );
    assert!(
        found.get("script").is_none() && found.get("sequence").is_none(),
        "{found}"
    );
    assert_eq!(found["recordings"][1]["course"], "jump", "{found}");
}

#[test]
fn kernel_effects_are_looked_up_checked_and_previewed() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let kfx = ok(&router, "look", json!({"effect": "kernel.fx"}));
    assert_eq!(kfx["engine"], "kerf", "{kfx}");
    assert_eq!(kfx["category"], "Kernel", "{kfx}");
    assert!(
        kfx["reference"].as_str().unwrap().contains("`stdlib"),
        "{kfx}"
    );
    assert_eq!(ok(&router, "look", json!({"effect": "kernel.fx@1"})), kfx);
    assert_eq!(
        error(&router, "look", json!({"effect": "kernel.nothing"}))["code"],
        "INVALID_ARGUMENTS"
    );
    // Effects and transitions are found by keyword search.
    let found = ok(&router, "look", json!({"effects": "kernel blur"}));
    assert_eq!(found["effects"][0]["id"], "kernel.fx", "{found}");
    let tr_found = ok(&router, "look", json!({"effects": "transition dissolve"}));
    assert_eq!(
        tr_found["effects"][0]["id"], "kernel.transition",
        "{tr_found}"
    );
    let ktr = ok(&router, "look", json!({"effect": "kernel.transition"}));
    assert_eq!(ktr["engine"], "kerf", "{ktr}");
    assert_eq!(
        ok(&router, "look", json!({"effect": "kernel.transition@1"})),
        ktr
    );
    let newer = message(&error(&router, "look", json!({"effect": "kernel.fx@9"})));
    assert!(newer.contains("newer than this Kerf"), "{newer}");
    let bad = message(&error(&router, "look", json!({"effect": "kernel.fx@x"})));
    assert!(bad.contains("whole version"), "{bad}");
    assert!(
        ktr["reference"]
            .as_str()
            .unwrap()
            .contains("transition.dissolve"),
        "{ktr}"
    );

    let proposal = ok(
        &router,
        "edit",
        json!({"script": "fx c1 add kernel.fx@1 stdlib=\"grade.filmic\"\n"}),
    );
    assert_eq!(proposal["check"]["valid"], true, "{proposal}");
    assert!(
        !proposal["check"]["findings"]
            .to_string()
            .contains("unrenderable"),
        "{proposal}"
    );
    assert!(has_image(&proposal["preview"]["after"]), "{proposal}");
}

/// An MCP server for `router` whose client said it is `client`.
fn served(router: &KerfMcpRouter, client: &str) -> McpServer {
    let server = McpServer::new(router.clone());
    let initialized = server
        .handle(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05",
                       "clientInfo": {"name": client, "version": "1.0.0"}}}))
        .unwrap();
    assert_eq!(initialized["result"]["serverInfo"]["name"], "kerf-mcp");
    server
}

/// Call `name` through `server` as its client would.
fn call(server: &McpServer, name: &str, arguments: Value) -> Value {
    let response = server
        .handle(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": name, "arguments": arguments}}))
        .unwrap();
    let structured = response["result"]["structuredContent"].clone();
    assert_eq!(structured["ok"], true, "{name}: {structured}");
    structured["result"].clone()
}

#[test]
fn an_mcp_clients_proposals_are_by_the_client_and_keep_their_versions() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let server = served(&router, "claude-code");
    let revision = revision_of(&router);
    // MCP initialize sets the client author on the router; internal `tx` (called by `kpy` inside
    // `python` or internal clients) attributes proposals to that client.
    let first = ok(
        &router,
        "tx",
        json!({"baseRevision": revision, "ops": [{"op": "script", "script": "trim c1 out -30f ripple"}]}),
    );
    assert_eq!(first["detail"]["author"], "Claude Code", "{first}");
    let first_id = first["proposal"].as_str().unwrap().to_owned();

    // Kerf's own agent, or another client, proposes beside it.
    let kerf = router_on(router.directory(), None);
    let beside = ok(&kerf, "edit", json!({"script": "trim c1 in +5f"}));
    assert_eq!(beside["author"], "Kerf");
    let beside_id = beside["proposal"].as_str().unwrap().to_owned();
    let cursor = router_on(router.directory(), None);
    let _cursor_server = served(&cursor, "cursor-vscode");
    let third = ok(
        &cursor,
        "tx",
        json!({"baseRevision": revision, "ops": [{"op": "script", "script": "set c1 opacity=0.8"}]}),
    );
    assert_eq!(third["detail"]["author"], "Cursor");

    // Claude Code revises its proposal, which is no longer the newest.
    let revised = ok(
        &router,
        "tx",
        json!({"baseRevision": revision, "mode": "revise", "proposal": first_id,
               "ops": [{"op": "script", "script": "trim c1 out -32f ripple"}]}),
    );
    assert_eq!(revised["detail"]["version"], 2, "{revised}");
    assert_eq!(revised["detail"]["supersedes"], first_id.as_str());
    let revised_id = revised["proposal"].as_str().unwrap().to_owned();

    let state = router.runtime().get_state().unwrap();
    let open: Vec<_> = state
        .proposals
        .iter()
        .filter(|entry| entry.status.as_str() == "pending")
        .collect();
    assert_eq!(open.len(), 3, "{open:#?}");
    let claude = open
        .iter()
        .find(|entry| entry.proposal_id == revised_id)
        .expect("the revised proposal is open");
    assert_eq!(claude.author.kind.as_str(), "mcp");
    assert_eq!(claude.author.name, "Claude Code");
    assert_eq!(claude.author.id.as_deref(), Some("claude-code"));
    assert_eq!(claude.version, 2);
    assert_eq!(claude.versions.len(), 2);
    assert_eq!(claude.versions[0].proposal_id, first_id);
    let by = |id: &str| {
        open.iter()
            .find(|entry| entry.proposal_id == id)
            .map(|entry| {
                (
                    entry.author.kind.as_str().to_owned(),
                    entry.author.name.clone(),
                )
            })
    };
    assert_eq!(by(&beside_id), Some(("kerf".into(), "Kerf".into())));
    assert_eq!(
        by(third["proposal"].as_str().unwrap()),
        Some(("mcp".into(), "Cursor".into()))
    );

    // Extending the proposal Kerf made, though another is newer.
    let extended = ok(
        &kerf,
        "edit",
        json!({"script": "trim c1 in +1f", "extend": beside_id}),
    );
    assert_eq!(extended["version"], 2, "{extended}");
    // And v1 of Claude Code's is still the user's to see and accept.
    let v1 = call(
        &server,
        "observe",
        json!({"op": "state", "proposal": first_id, "include": ["document"]}),
    );
    assert!(
        v1["document"]
            .as_str()
            .unwrap()
            .contains("at=00:00:00:00 dur=00:00:03:00"),
        "{v1}"
    );
}

/// Lossless footage of `surfaces` through `shots`, and a project of one sequence that shows it.
fn filmed(
    surfaces: &[scene::Surface],
    shots: &[scene::Shot],
    (width, height): (usize, usize),
) -> Option<(TempDir, KerfMcpRouter)> {
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not installed");
        return None;
    }
    let directory = TempDir::new().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "FFmpeg encoding a test's footage, waited on"
    )]
    let mut encoder = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-r", "30"])
        .args(["-s", &format!("{width}x{height}"), "-i", "-"])
        .args(["-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p"])
        .arg(directory.path().join("shot.mp4"))
        .stdin(std::process::Stdio::piped())
        .spawn()
        .expect("ffmpeg");
    let mut stdin = encoder.stdin.take().unwrap();
    for shot in shots {
        stdin
            .write_all(&scene::picture(surfaces, shot, width, height))
            .unwrap();
    }
    drop(stdin);
    assert!(encoder.wait().unwrap().success());
    let frames = shots.len();
    std::fs::write(
        directory.path().join("project.kerf"),
        format!(
            "kerf 1\nproject name=\"Filmed\"\nmedia m1 path=\"shot.mp4\" rate=30 dur={frames}f video={width}x{height}\nsequence s1 rate=30 size={width}x{height}\n  track V1 video\n    clip plate media=m1 at=0f dur={frames}f\n"
        ),
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(directory.path(), Some(&kerfd));
    Some((directory, router))
}

/// The middle of what is pure magenta in a frame of the sequence.
fn marker_at(project: &kerf_model::Project, at: i64) -> Option<[f64; 2]> {
    let frame = kerf_engine::render::still::draw_frame(
        project,
        Some("s1"),
        kerf_model::Rate::FPS_30.time_of(at),
        1.0,
    )
    .unwrap();
    let (mut x, mut y, mut count) = (0.0, 0.0, 0.0);
    for (index, pixel) in frame.rgba.as_chunks::<4>().0.iter().enumerate() {
        if pixel[0] > 200 && pixel[1] < 90 && pixel[2] > 200 {
            x += (index % frame.width as usize) as f64 + 0.5;
            y += (index / frame.width as usize) as f64 + 0.5;
            count += 1.0;
        }
    }
    (count > 0.0).then(|| [x / count, y / count])
}

#[test]
#[ignore = "slow e2e: kerfd + FFmpeg + 3D camera solve"]
fn look_solves_a_shots_camera_and_a_clip_stays_where_it_is_pinned() {
    let (width, height) = (480, 270);
    let (w, h) = (width as f64, height as f64);
    // Wide, far from the 40 degrees a document's camera starts at.
    let focal = 260.0;
    let shots = scene::across_the_room(36, focal);
    let room = scene::room();
    let Some((directory, router)) = filmed(&room, &shots, (width, height)) else {
        return;
    };
    let started = Instant::now();
    let solved = ok(
        &router,
        "look",
        json!({"track": {"camera": true}, "from": "0f", "to": "36f"}),
    );
    eprintln!(
        "look took {:.0} ms a frame: {}",
        started.elapsed().as_secs_f64() * 1000.0 / 36.0,
        solved["fit"]
    );
    assert_eq!(solved["solved"], true, "{solved}");
    assert_eq!(solved["frames"], 36, "{solved}");
    assert!(solved["lostAt"].is_null(), "{solved}");
    assert_eq!(solved["solvedFrames"], 36, "{solved}");
    assert_eq!(solved["lensKnown"], true, "{solved}");
    let true_fov = (2.0 * (h / 2.0 / focal).atan()).to_degrees();
    let fov = solved["fov"].as_f64().unwrap();
    assert!((fov - true_fov).abs() < 1.0, "{fov} not {true_fov}");
    assert!(solved["fit"]["error"].as_f64().unwrap() < 0.4, "{solved}");
    assert!(
        solved["fit"]["agreeing"].as_f64().unwrap() > 0.6,
        "{solved}"
    );
    // Few keyframes for a smooth move, and every one of its channels is in the document.
    assert!(solved["keyframes"].as_i64().unwrap() < 36, "{solved}");
    let script = solved["script"].as_str().unwrap();
    assert!(script.contains("gen=camera@1"), "{script}");
    for name in ["x", "y", "z", "pan", "tilt", "roll"] {
        assert!(script.contains(&format!(" {name}={{0f:")), "{script}");
    }
    assert!(script.contains(" fov="), "{script}");

    // A place it found, which stays in view, on a spot of the scene that is known.
    let spot_of = |place: &Value| {
        let at = [
            (place["at"][0].as_f64().unwrap() - 0.5) * w,
            (place["at"][1].as_f64().unwrap() - 0.5) * h,
        ];
        scene::point_at(&room, &shots[0], at)
    };
    let in_view = |spot: [f64; 3]| {
        shots.iter().all(|shot| {
            shot.shows(spot)
                .is_some_and(|at| at[0].abs() < w / 2.0 - 12.0 && at[1].abs() < h / 2.0 - 12.0)
        })
    };
    let points = solved["points"].as_array().unwrap();
    assert!(points.len() >= 10, "{solved}");
    let place = points
        .iter()
        .filter(|place| place["frame"] == 0 && place["lastFrame"] == 35)
        .find(|place| spot_of(place).is_some_and(in_view))
        .unwrap_or_else(|| panic!("nothing stays in view: {solved}"));
    let spot = spot_of(place).unwrap();

    // On a clip, keyframes count from its start, and the range need not be all of it.
    let part = ok(
        &router,
        "look",
        json!({"track": {"camera": true, "clip": "plate"}, "from": "6f", "to": "30f"}),
    );
    assert_eq!(part["frames"], 25, "{part}");
    let line = part["script"].as_str().unwrap();
    assert!(line.starts_with("set plate x={6f:"), "{line}");

    let camera = ok(&router, "edit", json!({ "script": script }));
    let proposal = camera["proposal"]["id"]
        .as_str()
        .or_else(|| camera["proposal"].as_str())
        .unwrap_or_else(|| panic!("{camera}"));
    let pinned = ok(
        &router,
        "edit",
        json!({
            "extend": proposal,
            "script": format!(
                "track add V3 video\noverwrite gen=solid dur=36f at=0f on=V3 as=pin\nset pin color=#ff00ff scale=0.025 three_d=true x={} y={} z={}",
                place["x"], place["y"], place["z"]
            ),
        }),
    );
    let proposal = pinned["proposal"]["id"]
        .as_str()
        .or_else(|| pinned["proposal"].as_str())
        .unwrap_or(proposal);
    let document = ok(&router, "look", json!({ "proposal": proposal }));
    let text = document["document"]
        .as_str()
        .unwrap_or_else(|| panic!("{document}"));
    let mut project = kerf_lang::parse_document(text, kerf_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    kerf_runtime::resolve_media_paths(&mut project, directory.path());

    // On each frame the clip is where the known spot shows through the known camera.
    let mut worst = 0.0f64;
    for frame in (0..36).step_by(5) {
        let found = marker_at(&project, frame as i64)
            .unwrap_or_else(|| panic!("no marker on frame {frame}"));
        let known = shots[frame].shows(spot).unwrap();
        let known = [known[0] + w / 2.0, known[1] + h / 2.0];
        let off = (found[0] - known[0]).hypot(found[1] - known[1]);
        worst = worst.max(off);
    }
    eprintln!("the pinned clip was at worst {worst:.2} pixels off");
    assert!(worst < 1.5, "at worst {worst} pixels off");
}

#[test]
#[ignore = "slow e2e: kerfd + FFmpeg + zooming lens camera solve"]
fn look_solves_a_lens_that_zooms_and_a_clip_stays_where_it_is_pinned() {
    let (width, height) = (480, 270);
    let (w, h) = (width as f64, height as f64);
    let mut shots = scene::across_the_room(36, 260.0);
    for (frame, shot) in shots.iter_mut().enumerate() {
        let t = frame as f64 / 35.0;
        shot.focal = 220.0 * (1.6f64).powf(t * t * (3.0 - 2.0 * t));
    }
    let room = scene::room();
    let Some((directory, router)) = filmed(&room, &shots, (width, height)) else {
        return;
    };
    let solved = ok(
        &router,
        "look",
        json!({"track": {"camera": true}, "from": "0f", "to": "36f"}),
    );
    assert_eq!(solved["solved"], true, "{solved}");
    assert_eq!(solved["zooms"], true, "{solved}");
    assert!(solved["zoomOrPush"].is_null(), "{solved}");
    let true_fov = (2.0 * (h / 2.0 / 220.0).atan()).to_degrees();
    let fov = solved["fov"].as_f64().unwrap();
    assert!((fov - true_fov).abs() < 2.0, "{fov} not {true_fov}");
    let script = solved["script"].as_str().unwrap();
    assert!(script.contains(" fov={0f:"), "{script}");

    let spot_of = |place: &Value| {
        let at = [
            (place["at"][0].as_f64().unwrap() - 0.5) * w,
            (place["at"][1].as_f64().unwrap() - 0.5) * h,
        ];
        scene::point_at(&room, &shots[0], at)
    };
    let in_view = |spot: [f64; 3]| {
        shots.iter().all(|shot| {
            shot.shows(spot)
                .is_some_and(|at| at[0].abs() < w / 2.0 - 12.0 && at[1].abs() < h / 2.0 - 12.0)
        })
    };
    let place = solved["points"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|place| place["frame"] == 0 && place["lastFrame"] == 35)
        .find(|place| spot_of(place).is_some_and(in_view))
        .unwrap_or_else(|| panic!("nothing stays in view: {solved}"));
    let spot = spot_of(place).unwrap();
    let camera = ok(&router, "edit", json!({ "script": script }));
    let proposal = camera["proposal"]["id"]
        .as_str()
        .or_else(|| camera["proposal"].as_str())
        .unwrap_or_else(|| panic!("{camera}"));
    let pinned = ok(
        &router,
        "edit",
        json!({
            "extend": proposal,
            "script": format!(
                "track add V3 video\noverwrite gen=solid dur=36f at=0f on=V3 as=pin\nset pin color=#ff00ff scale=0.025 three_d=true x={} y={} z={}",
                place["x"], place["y"], place["z"]
            ),
        }),
    );
    let proposal = pinned["proposal"]["id"]
        .as_str()
        .or_else(|| pinned["proposal"].as_str())
        .unwrap_or(proposal);
    let document = ok(&router, "look", json!({ "proposal": proposal }));
    let text = document["document"]
        .as_str()
        .unwrap_or_else(|| panic!("{document}"));
    let mut project = kerf_lang::parse_document(text, kerf_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    kerf_runtime::resolve_media_paths(&mut project, directory.path());
    let mut worst = 0.0f64;
    for frame in (0..36).step_by(5) {
        let found = marker_at(&project, frame as i64)
            .unwrap_or_else(|| panic!("no marker on frame {frame}"));
        let known = shots[frame].shows(spot).unwrap();
        let known = [known[0] + w / 2.0, known[1] + h / 2.0];
        worst = worst.max((found[0] - known[0]).hypot(found[1] - known[1]));
    }
    eprintln!("the pinned clip was at worst {worst:.2} pixels off, under a zoom");
    assert!(worst < 2.5, "at worst {worst} pixels off");
}

#[test]
#[ignore = "slow e2e: kerfd + FFmpeg + keyframed camera solve"]
fn look_keeps_a_solved_camera_on_the_picture_between_its_keyframes() {
    let (width, height) = (480, 270);
    let (w, h) = (width as f64, height as f64);
    // A camera walking straight across the room and turning at a steady rate. Each of its numbers
    // runs straight from its first to its last, so two keyframes would say them all, but between
    // two keyframes a camera written with `geodesic=true` is drawn on the shortest way in SE(3),
    // which bows away from that straight walk: it takes more keyframes to hold it to the picture.
    let frames = 36;
    let shots: Vec<scene::Shot> = (0..frames)
        .map(|frame| {
            let t = frame as f64 / (frames - 1) as f64;
            let (sin, cos) = (16.0 - 34.0 * t).to_radians().sin_cos();
            scene::Shot {
                turn: [[cos, 0.0, -sin], [0.0, 1.0, 0.0], [sin, 0.0, cos]],
                place: [-2.5 + 5.0 * t, -0.5, -2.0 + 1.2 * t],
                focal: 260.0,
            }
        })
        .collect();
    let room = scene::room();
    let Some((directory, router)) = filmed(&room, &shots, (width, height)) else {
        return;
    };
    let solved = ok(
        &router,
        "look",
        json!({"track": {"camera": true}, "from": "0f", "to": "36f"}),
    );
    assert_eq!(solved["solved"], true, "{solved}");
    assert_eq!(solved["solvedFrames"], 36, "{solved}");
    let script = solved["script"].as_str().unwrap();
    assert!(script.contains(" geodesic=true"), "{script}");

    let spot_of = |place: &Value| {
        let at = [
            (place["at"][0].as_f64().unwrap() - 0.5) * w,
            (place["at"][1].as_f64().unwrap() - 0.5) * h,
        ];
        scene::point_at(&room, &shots[0], at)
    };
    let in_view = |spot: [f64; 3]| {
        shots.iter().all(|shot| {
            shot.shows(spot)
                .is_some_and(|at| at[0].abs() < w / 2.0 - 12.0 && at[1].abs() < h / 2.0 - 12.0)
        })
    };
    let place = solved["points"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|place| place["frame"] == 0 && place["lastFrame"] == 35)
        .find(|place| spot_of(place).is_some_and(in_view))
        .unwrap_or_else(|| panic!("nothing stays in view: {solved}"));
    let spot = spot_of(place).unwrap();
    let camera = ok(&router, "edit", json!({ "script": script }));
    let proposal = camera["proposal"]["id"]
        .as_str()
        .or_else(|| camera["proposal"].as_str())
        .unwrap_or_else(|| panic!("{camera}"));
    let pinned = ok(
        &router,
        "edit",
        json!({
            "extend": proposal,
            "script": format!(
                "track add V3 video\noverwrite gen=solid dur=36f at=0f on=V3 as=pin\nset pin color=#ff00ff scale=0.025 three_d=true x={} y={} z={}",
                place["x"], place["y"], place["z"]
            ),
        }),
    );
    let proposal = pinned["proposal"]["id"]
        .as_str()
        .or_else(|| pinned["proposal"].as_str())
        .unwrap_or(proposal);
    let document = ok(&router, "look", json!({ "proposal": proposal }));
    let text = document["document"]
        .as_str()
        .unwrap_or_else(|| panic!("{document}"));
    let mut project = kerf_lang::parse_document(text, kerf_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    kerf_runtime::resolve_media_paths(&mut project, directory.path());

    // On every frame, those between keyframes too, the clip is where the known spot shows.
    let mut worst = (0.0f64, 0);
    for (frame, shot) in shots.iter().enumerate() {
        let found = marker_at(&project, frame as i64)
            .unwrap_or_else(|| panic!("no marker on frame {frame}"));
        let known = shot.shows(spot).unwrap();
        let known = [known[0] + w / 2.0, known[1] + h / 2.0];
        let off = (found[0] - known[0]).hypot(found[1] - known[1]);
        if off > worst.0 {
            worst = (off, frame);
        }
    }
    eprintln!(
        "{} keyframes: the pinned clip was at worst {:.2} pixels off, on frame {}",
        solved["keyframes"], worst.0, worst.1
    );
    assert!(
        worst.0 < 1.5,
        "at worst {} pixels off, on frame {}, with {} keyframes",
        worst.0,
        worst.1,
        solved["keyframes"]
    );
}

#[test]
fn look_says_when_a_shot_cannot_tell_a_zoom_from_a_push_in() {
    let (width, height) = (480, 270);
    let shots: Vec<scene::Shot> = (0..30)
        .map(|frame| {
            let t = frame as f64 / 29.0;
            scene::Shot::looking([0.0, 0.0, 3.0 * t], [0.0, 0.0, 10.0], 0.0, 300.0)
        })
        .collect();
    let Some((_directory, router)) = filmed(&scene::wall(), &shots, (width, height)) else {
        return;
    };
    let solved = ok(
        &router,
        "look",
        json!({"track": {"camera": true}, "from": "0f", "to": "30f"}),
    );
    assert_eq!(solved["solved"], true, "{solved}");
    assert_eq!(solved["zooms"], false, "{solved}");
    let said = solved["zoomOrPush"]
        .as_str()
        .unwrap_or_else(|| panic!("{solved}"));
    assert!(said.contains("cannot tell a zoom from a push in"), "{said}");
}

#[test]
fn look_says_plainly_when_a_shot_cannot_be_solved() {
    let (width, height) = (320, 180);
    // A camera on a tripod, panning across a flat wall and then a room.
    let pan = |frame: usize| {
        let a = -0.25 + 0.5 * frame as f64 / 23.0;
        scene::Shot::looking(
            [0.0, 0.0, 0.0],
            [10.0 * f64::sin(a), 0.0, 10.0 * f64::cos(a)],
            0.0,
            260.0,
        )
    };
    let shots: Vec<scene::Shot> = (0..24).map(pan).collect();
    let Some((_directory, router)) = filmed(&scene::wall(), &shots, (width, height)) else {
        return;
    };
    let turned = ok(
        &router,
        "look",
        json!({"track": {"camera": true}, "from": "0f", "to": "24f"}),
    );
    assert_eq!(turned["solved"], false, "{turned}");
    assert!(
        turned["reason"].as_str().unwrap().contains("only turns"),
        "{turned}"
    );
    assert!(turned["script"].is_null(), "{turned}");

    let held = vec![pan(0); 12];
    let Some((_directory, router)) = filmed(&scene::room(), &held, (width, height)) else {
        return;
    };
    let still = ok(
        &router,
        "look",
        json!({"track": {"camera": true}, "from": "0f", "to": "12f"}),
    );
    assert_eq!(still["solved"], false, "{still}");
    assert!(
        still["reason"].as_str().unwrap().contains("moves"),
        "{still}"
    );

    for refused in [
        json!({"track": {"camera": true, "x": 0.5, "y": 0.5}, "from": "0f", "to": "2f"}),
        json!({"track": {"camera": true}, "from": "0f"}),
        json!({"track": {"camera": true, "clip": "nobody"}, "from": "0f", "to": "2f"}),
        json!({"track": {"camera": true, "fov": 0.2}, "from": "0f", "to": "2f"}),
        json!({"track": {"x": 0.5, "y": 0.5, "fov": 40.0}, "from": "0f", "to": "2f"}),
    ] {
        assert_eq!(
            error(&router, "look", refused.clone())["code"],
            "INVALID_ARGUMENTS",
            "{refused}"
        );
    }
}

/// A router on a folder with footage and a document of `lines` under one video track.
fn router_with(lines: &str) -> Option<(TempDir, KerfMcpRouter)> {
    let (directory, router) = router()?;
    drop(router);
    std::fs::write(
        directory.path().join("project.kerf"),
        format!(
            "kerf 1
project name=\"Harness\"
media m1 path=\"shot.mp4\" rate=30 dur=00:00:04:00 video=320x180 audio=1ch@48000
sequence s1 rate=30 size=320x180
  track V1 video
{lines}"
        ),
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(directory.path(), Some(&kerfd));
    Some((directory, router))
}

fn message(value: &Value) -> String {
    value["message"].as_str().unwrap_or_default().to_owned()
}

/// A media that still names a recipe file, as projects made before steps were the document's do:
/// an agent is told its steps are in that file and how they come into the document, and nothing
/// is made of it until they do. Carried, it is a media its steps make, named for `make`.
#[test]
fn a_media_whose_steps_are_in_a_recipe_file_is_named_for_carrying() {
    if !ffmpeg_available() {
        return;
    }
    let directory = TempDir::new().unwrap();
    std::fs::create_dir(directory.path().join("shots")).unwrap();
    std::fs::write(
        directory.path().join("shots/open.kerfrecipe"),
        "kerf-recipe 1\nrender s1 {out}\n",
    )
    .unwrap();
    std::fs::write(
        directory.path().join("project.kerf"),
        "kerf 1\nproject name=\"Harness\"\nmedia m1 path=\"shots/open.mp4\" rate=30 dur=00:00:04:00 video=320x180 recipe=\"shots/open.kerfrecipe\"\nsequence s1 rate=30 size=320x180\n",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(directory.path(), Some(&kerfd));
    let looked = ok(&router, "look", json!({}));
    let to_make = &looked["toMake"];
    assert_eq!(to_make.as_array().map(Vec::len), Some(1), "{looked}");
    assert_eq!(to_make[0]["media"], json!("m1"));
    assert_eq!(to_make[0]["recipe"], json!("shots/open.kerfrecipe"));
    assert_eq!(
        to_make[0]["why"],
        json!("its steps are in a recipe file, and a media is made from the steps under its line")
    );
    assert!(
        to_make[0]["carry"]
            .as_str()
            .is_some_and(|carry| carry.contains("`edit` with `carry: [\"m1\"]`")),
        "{to_make}"
    );
    assert!(to_make[0].get("make").is_none(), "{to_make}");
    let unmade = ok(&router, "look", json!({"media": "m1"}));
    assert_eq!(
        unmade["analysis"],
        "unavailable: `shots/open.mp4` is not made yet, and its steps are in the recipe file `shots/open.kerfrecipe`: `edit` with `carry: [\"m1\"]` writes them under the media, and `make` then makes it"
    );
    let refused = error(&router, "make", json!({"media": "m1"}));
    assert!(message(&refused).contains("`carry: [\"m1\"]`"), "{refused}");
    // Carried, it is made from its steps, and a person is asked to.
    let carried = ok(&router, "edit", json!({"carry": ["m1"]}));
    let to_make = &carried["toMake"][0];
    assert_eq!(to_make["media"], json!("m1"), "{carried}");
    assert_eq!(to_make["why"], json!("its file is not there yet"));
    assert!(to_make.get("recipe").is_none(), "{to_make}");
}

/// What a waiting proposal would have made is said with the proposal, as it is with the project,
/// and a making asked of a media that is still in one says which, and what it waits for.
#[test]
fn a_waiting_proposal_says_what_it_would_have_made() {
    let directory = TempDir::new().unwrap();
    std::fs::write(
        directory.path().join("project.kerf"),
        "kerf 1\nproject name=\"Harness\"\nsequence s1 rate=30 size=320x180\n",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(directory.path(), Some(&kerfd));
    let staged = ok(
        &router,
        "edit",
        json!({
            "script": "media add m1 path=\"shots/open.mp4\" rate=30 dur=00:00:04:00 video=320x180\nstep m1 add render s1 {out}",
        }),
    );
    assert_eq!(staged["status"], "awaiting_review", "{staged}");
    let id = staged["proposal"].as_str().unwrap().to_owned();
    // The edit says what it would have made, and that the proposal comes first.
    assert_eq!(staged["toMake"][0]["media"], json!("m1"), "{staged}");
    let hint = staged["toMake"][0]["make"].as_str().unwrap_or_default();
    assert!(
        hint.contains("once this proposal is accepted") && hint.contains("`make`"),
        "{staged}"
    );
    // Looked at again, by the proposal alone, it says the same.
    let looked = ok(&router, "look", json!({"proposal": id}));
    assert_eq!(looked["toMake"][0]["media"], json!("m1"), "{looked}");
    assert_eq!(
        looked["toMake"][0]["why"],
        json!("its file is not there yet"),
        "{looked}"
    );
    // The project has nothing to make until the proposal is accepted.
    let project = ok(&router, "look", json!({}));
    assert!(project.get("toMake").is_none(), "{project}");
    // So a making asked for now says where the media is and what it waits for.
    let refused = error(&router, "make", json!({"media": "m1"}));
    assert_eq!(refused["code"], json!("CANNOT_MAKE"), "{refused}");
    let said = message(&refused);
    assert!(said.contains(&id) && said.contains("accepted"), "{refused}");
    // A media that is nowhere is still only that.
    let nowhere = error(&router, "make", json!({"media": "m9"}));
    assert!(!message(&nowhere).contains("proposal"), "{nowhere}");
}

/// A media its steps made: an agent sees its takes and which one the media is, and is told what
/// the steps read that has changed since, by name.
#[cfg(unix)]
#[test]
fn a_medias_takes_are_listed_and_what_changed_since_is_named() {
    if !ffmpeg_available() {
        return;
    }
    let directory = TempDir::new().unwrap();
    let dir = directory.path();
    footage(dir);
    std::fs::create_dir(dir.join("shots")).unwrap();
    let document = |path: &str| {
        format!(
            "kerf 1\nproject name=\"Harness\"\nmedia m0 path=\"shot.mp4\" rate=30 dur=00:00:04:00 video=320x180 audio=1ch@48000\nmedia m1 path=\"{path}\" rate=30 dur=00:00:01:00 video=160x90\n  render s1 {{out}} size=160x90\nsequence s1 rate=30 size=320x180\n  track V1 video\n    clip c1 media=m0 at=00:00:00:00 dur=00:00:01:00\n"
        )
    };
    // A person makes it twice, and the media is the first take.
    let unmade =
        kerf_lang::parse_document(&document("shots/open.mp4"), kerf_model::Catalog::builtin())
            .unwrap()
            .project;
    let models = kerf_generate::Generator::default();
    let token = kerf_engine::CancellationToken::new();
    let make = || {
        let plan = kerf_engine::recipe::plan(&unmade, dir, "m1", &models).unwrap();
        kerf_engine::recipe::make(&unmade, dir, &plan, &models, &token, |_| {}).unwrap()
    };
    let (first, second) = (make(), make());
    std::fs::write(dir.join("project.kerf"), document(&first.stored)).unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir, Some(&kerfd));
    assert!(ok(&router, "look", json!({})).get("toMake").is_none());
    let looked = ok(&router, "look", json!({"media": "m1"}));
    assert!(looked.get("recipe").is_none(), "{looked}");
    // The take the media is not has the line that has the media be it, whole: its path alone
    // is not a line, since a take need not be as long as the one before it.
    let line = format!(
        "media replace m1 path={:?} rate=30 dur=30f video=160x90",
        second.stored
    );
    assert_eq!(
        looked["takes"]["made"],
        json!([
            {"take": 1, "path": first.stored, "chosen": true, "kept": true},
            {"take": 2, "path": second.stored, "chosen": false, "kept": true, "use": line},
        ])
    );
    assert!(
        looked["takes"]["choose"]
            .as_str()
            .is_some_and(|choose| choose.contains("a take's `use`")),
        "{looked}"
    );
    // And it runs as it is, where the path alone is refused.
    let staged = ok(&router, "edit", json!({"script": line}));
    assert!(
        staged["diff"]
            .as_str()
            .is_some_and(|diff| diff.contains(&format!("+media m1 path={:?}", second.stored))),
        "{staged}"
    );
    router
        .runtime()
        .reject_proposal(staged["proposal"].as_str().unwrap())
        .unwrap();
    let short = error(
        &router,
        "edit",
        json!({"script": format!("media replace m1 path={:?}", second.stored)}),
    );
    assert!(message(&short).contains("missing `rate=`"), "{short}");
    // What the steps read changes, the footage the sequence they draw plays: the media wants
    // making, and says for what.
    std::fs::write(dir.join("shot.mp4"), "other footage").unwrap();
    let looked = ok(&router, "look", json!({}));
    assert_eq!(
        looked["toMake"][0]["why"],
        json!("sequence s1 changed after its file was made")
    );
    let looked = ok(&router, "look", json!({"media": "m1"}));
    assert_eq!(
        looked["takes"]["made"][0]["changedSince"],
        json!(["sequence s1"])
    );
}

/// Steps that read, and that a person could still not run: an agent is told what would refuse
/// them when it looks, and when it proposes the media, not after someone has tried to make it.
#[cfg(unix)]
#[test]
fn what_would_refuse_a_making_is_said_before_anyone_is_asked_to_make_it() {
    if !crate::alone(
        "harness::what_would_refuse_a_making_is_said_before_anyone_is_asked_to_make_it",
    ) {
        return;
    }
    if !ffmpeg_available() {
        return;
    }
    // No models a person has set up are read.
    kerf_generate::Generator::use_file("/no-such-kerf-generation.json");
    let Some((directory, router)) = router() else {
        return;
    };
    // Proposed with steps that draw a sequence the project has not: the edit is staged, and
    // says what a making of it would be refused for.
    let staged = ok(
        &router,
        "edit",
        json!({"script": "media add m9 path=\"shots/open.mp4\" rate=30 dur=4s video=320x180\nstep m9 add render s7 {out}"}),
    );
    let to_make = &staged["toMake"][0];
    assert_eq!(to_make["media"], "m9", "{staged}");
    assert_eq!(to_make["why"], "its file is not there yet");
    assert_eq!(
        to_make["cannot"],
        "the steps render sequence `s7`, which this project has not"
    );
    assert!(
        to_make["make"]
            .as_str()
            .is_some_and(|make| make.starts_with("it cannot be made as it is")),
        "{to_make}"
    );
    let revision = router.runtime().get_state().unwrap().revision;
    router
        .runtime()
        .accept_proposal(
            staged["proposal"].as_str().unwrap(),
            "ui",
            "accept-m9",
            revision,
        )
        .unwrap();
    let step = |line: &str| {
        let staged = ok(
            &router,
            "edit",
            json!({"script": format!("step m9 set 1 {line}")}),
        );
        let revision = router.runtime().get_state().unwrap().revision;
        router
            .runtime()
            .accept_proposal(staged["proposal"].as_str().unwrap(), "ui", line, revision)
            .unwrap();
    };

    // The same when it looks. A model that is not set up, without where the person keeps
    // their models:
    step("generate model=dawn prompt=\"a boat\"");
    let said = "no model `dawn` is set up: none is; a person sets one up in Settings ▸ Generation";
    let looked = ok(&router, "look", json!({}));
    assert_eq!(looked["toMake"][0]["cannot"], said);
    // So it is where the graph of how it is made says it, and where it is asked to be made.
    let graph = ok(&router, "look", json!({"graph": "m9"}));
    assert_eq!(graph["cannot"], said, "{graph}");
    let make = error(&router, "make", json!({"media": "m9"}));
    assert_eq!(message(&make), said, "{make}");
    // Mended, it can be made, and a person is asked to.
    step("render s1 {out}");
    let looked = ok(&router, "look", json!({}));
    let to_make = &looked["toMake"][0];
    assert!(to_make.get("cannot").is_none(), "{to_make}");
    assert!(
        to_make["make"]
            .as_str()
            .is_some_and(|make| make.contains("they are asked and run `kerf make m9`")),
        "{to_make}"
    );
    // A media that is not made yet says so, not what the file system said.
    let unmade = ok(&router, "look", json!({"media": "m9"}));
    assert_eq!(
        unmade["analysis"],
        "unavailable: `shots/open.mp4` is not made yet; `produce` `make` makes it from its steps (`kerf make m9` where the person is asked)"
    );
    drop(directory);
}

/// A fresh folder: footage beside the document, and nothing in it yet.
#[test]
fn a_fresh_folder_says_what_footage_it_could_add_and_how() {
    if !ffmpeg_available() {
        return;
    }
    let directory = TempDir::new().unwrap();
    footage(directory.path());
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(directory.path(), Some(&kerfd));
    // What is there and not in the document.
    let looked = ok(&router, "look", json!({}));
    assert_eq!(looked["unplaced"], json!(["shot.mp4"]), "{looked}");
    // The line to add it, measured from the file, with what a person has no way to guess.
    let file = ok(&router, "look", json!({"file": "shot.mp4"}));
    let line = file["add"].as_str().unwrap_or_default().to_owned();
    assert!(
        line.starts_with("media add shot path=\"shot.mp4\" rate=30"),
        "{file}"
    );
    assert!(line.contains("video=320x180"), "{line}");
    assert!(line.contains("audio="), "{line}");
    assert_eq!(file["seconds"], json!(4.0), "{file}");
    // Every frame of it: four seconds at 30 a second.
    assert!(line.contains(" dur=120f "), "{line}");
    // And it runs as it is.
    let staged = ok(&router, "edit", json!({"script": line}));
    assert!(staged["proposal"].is_string(), "{staged}");
    // A file that is not there says so.
    let missing = error(&router, "look", json!({"file": "nothing.mp4"}));
    assert!(message(&missing).contains("nothing.mp4"), "{missing}");
    // Footage in `media` is listed too, and a folder is looked at in one go: each file with
    // its line, under an id no other has, and the lines together as a script that runs.
    let media = directory.path().join("media");
    std::fs::create_dir(&media).unwrap();
    std::fs::copy(directory.path().join("shot.mp4"), media.join("shot.mp4")).unwrap();
    std::fs::copy(
        directory.path().join("shot.mp4"),
        media.join("wide shot.mp4"),
    )
    .unwrap();
    std::fs::write(media.join("notes.txt"), "not footage").unwrap();
    let looked = ok(&router, "look", json!({}));
    assert_eq!(
        looked["unplaced"],
        json!(["shot.mp4", "media/shot.mp4", "media/wide shot.mp4"]),
        "{looked}"
    );
    let folder = ok(&router, "look", json!({"file": "media"}));
    let files = folder["files"].as_array().unwrap();
    assert_eq!(files.len(), 2, "{folder}");
    assert_eq!(files[0]["file"], "media/shot.mp4");
    assert_eq!(files[0]["seconds"], json!(4.0), "{folder}");
    let script = folder["script"].as_str().unwrap();
    let lines: Vec<&str> = script.lines().collect();
    assert_eq!(lines.len(), 2, "{script}");
    assert!(
        lines[0].starts_with("media add shot path=\"media/shot.mp4\" rate=30 dur=120f"),
        "{script}"
    );
    assert!(
        lines[1].starts_with("media add wide_shot path=\"media/wide shot.mp4\""),
        "{script}"
    );
    let staged = ok(&router, "edit", json!({"script": script}));
    assert!(staged["proposal"].is_string(), "{staged}");
    // The project's own folder is `.`, and two files of one name get two ids.
    std::fs::create_dir(directory.path().join("more")).unwrap();
    std::fs::copy(
        directory.path().join("shot.mp4"),
        directory.path().join("more/shot.mp4"),
    )
    .unwrap();
    let own = ok(&router, "look", json!({"file": "."}));
    assert_eq!(own["files"][0]["file"], "shot.mp4", "{own}");
    // With the line left short, the refusal says where the rest comes from.
    let short = error(
        &router,
        "edit",
        json!({"script": "media add m9 path=\"shot.mp4\""}),
    );
    assert!(message(&short).contains("`look` with `file`"), "{short}");
}

/// A refused edit says what to do next, not only what is wrong.
#[test]
fn a_refused_edit_says_what_to_do() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let refused = |script: &str| message(&error(&router, "edit", json!({"script": script})));
    let track = refused("overwrite gen=solid at=0f dur=24f on=V9");
    assert!(track.contains("V1"), "names the tracks it has: {track}");
    assert!(track.contains("track add V9 video"), "{track}");
    let audio = refused("overwrite media=m1 at=0f dur=24f on=A7");
    assert!(audio.contains("track add A7 audio"), "{audio}");
    let generator = refused("overwrite gen=solidd at=0f dur=24f on=V1");
    assert!(generator.contains("`solid`"), "{generator}");
    let transition = refused("transition add from=c1 to=c1 fx=kernel.transitio dur=4f");
    assert!(transition.contains("`kernel.transition`"), "{transition}");
    let effect = refused("fx c1 add kernel.f");
    assert!(effect.contains("`kernel.fx`"), "{effect}");
    let nothing_near = refused("fx c1 add zzzzzz");
    assert!(
        nothing_near.contains("`look` with `effects`"),
        "{nothing_near}"
    );
    let clip = refused("set c2 opacity=0.5");
    assert!(clip.contains("`c1`"), "{clip}");
    let sequence = refused("sequence add s1 rate=24 size=320x180");
    assert!(sequence.contains("sequence set s1"), "{sequence}");
}

/// What only a pending proposal has is found by saying so, wherever an agent trips on it.
#[test]
fn what_a_pending_proposal_holds_is_pointed_to() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let staged = ok(
        &router,
        "edit",
        json!({"script": "media add m2 path=\"shot.mp4\" rate=30 dur=4s video=320x180\noverwrite gen=solid at=4s dur=30f on=V1 as=later"}),
    );
    let id = staged["proposal"].as_str().unwrap().to_owned();
    // Building on it without saying so.
    let on = message(&error(
        &router,
        "edit",
        json!({"script": "set later opacity=0.5"}),
    ));
    assert!(on.contains(&id) && on.contains("`extend`"), "{on}");
    let media = message(&error(
        &router,
        "edit",
        json!({"script": "overwrite media=m2 at=0f dur=30f on=V1"}),
    ));
    assert!(media.contains(&id) && media.contains("`extend`"), "{media}");
    // Named as a position's anchor, and in an operation the language passes on as it is.
    for script in [
        "overwrite gen=solid at=later.end dur=30f on=V1",
        "overwrite gen=solid at=later@0f dur=30f on=V1",
        "delete later",
    ] {
        let named = message(&error(&router, "edit", json!({"script": script})));
        assert!(
            named.contains(&id) && named.contains("`extend`"),
            "{script}: {named}"
        );
    }
    // Looking at it without saying so.
    let looked = message(&error(&router, "look", json!({"media": "m2"})));
    assert!(
        looked.contains(&id) && looked.contains("`proposal`"),
        "{looked}"
    );
    let frame = message(&error(&router, "look", json!({"at": ["4.5s"]})));
    assert!(
        frame.contains(&id) && frame.contains("`proposal`"),
        "{frame}"
    );
    // At how its media is made and at its takes, and reading a signal from its clip.
    for asked in [
        json!({"graph": "m2"}),
        json!({"takes": "m2"}),
        json!({"signal": {"of": "later", "clip": "later"}}),
    ] {
        let shot = message(&error(&router, "look", asked.clone()));
        assert!(
            shot.contains(&id) && shot.contains("`proposal`"),
            "{asked}: {shot}"
        );
    }
    // `revise` starts again from the project, which is not what it looks like from here.
    let revising = message(&error(
        &router,
        "edit",
        json!({"script": "set later opacity=0.5", "revise": id}),
    ));
    assert!(
        revising.contains(&id) && revising.contains("`extend`"),
        "{revising}"
    );
    // Nor does an `extend` said as `null` build on it.
    let unsaid = message(&error(
        &router,
        "edit",
        json!({"script": "set later opacity=0.5", "extend": null}),
    ));
    assert!(
        unsaid.contains(&id) && unsaid.contains("`extend`"),
        "{unsaid}"
    );
    // With `extend` the same line goes through.
    let extended = ok(
        &router,
        "edit",
        json!({"script": "set later opacity=0.5", "extend": id}),
    );
    assert!(extended["proposal"].is_string(), "{extended}");
}

#[test]
fn rendering_nothing_is_refused_and_says_where_the_cut_is() {
    if !ffmpeg_available() {
        return;
    }
    let directory = TempDir::new().unwrap();
    footage(directory.path());
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(directory.path(), Some(&kerfd));
    let empty = message(&error(&router, "render", json!({})));
    assert!(empty.contains("empty"), "{empty}");
    let staged = ok(
        &router,
        "edit",
        json!({"script": "track add V1 video\noverwrite gen=solid at=0f dur=30f on=V1"}),
    );
    let id = staged["proposal"].as_str().unwrap();
    let pending = message(&error(&router, "render", json!({})));
    assert!(
        pending.contains(id) && pending.contains("`proposal`"),
        "{pending}"
    );
}

/// A title with a character no font installed here has is warned of in the edit's check: it
/// would show as an empty box. Text every character of which some font draws is not.
#[test]
fn the_check_warns_of_text_no_font_draws() {
    let Some((_directory, router)) = router_with(
        "    clip c1 media=m1 at=00:00:00:00 dur=00:00:04:00
",
    ) else {
        return;
    };
    let last = std::cell::RefCell::new(None::<String>);
    let missing = |script: &str| {
        let mut arguments = json!({"script": script});
        if let Some(id) = last.borrow().as_ref() {
            arguments["revise"] = json!(id);
        }
        let staged = ok(&router, "edit", arguments);
        *last.borrow_mut() = staged["proposal"].as_str().map(str::to_owned);
        staged["check"]["findings"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|finding| finding["code"] == "text.missing_glyphs")
            .collect::<Vec<Value>>()
    };
    // U+10FFFD is private use, in no font: in a title and in a caption.
    let found = missing(
        "track add V2 video\noverwrite gen=title at=0f dur=30f on=V2 text=\"Bold \u{10FFFD} move\" weight=900 as=t1",
    );
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0]["severity"], "warning");
    assert_eq!(found[0]["entity"], "t1");
    let message = found[0]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("U+10FFFD") && message.contains("`font`"),
        "{message}"
    );
    let found = missing(
        "track add S1 subtitle\ninsert caption=\"oh \u{10FFFD}\" at=0f dur=30f on=S1 as=cap",
    );
    assert_eq!(found.len(), 1, "{found:?}");
    // Letters any font has, and an emoji that a font here draws or one that does not: only what
    // nothing draws is said.
    assert!(missing(
        "track add V2 video\noverwrite gen=title at=0f dur=30f on=V2 text=\"Day One\" as=t1"
    )
    .is_empty());
    kerf_text::fonts::scan_system();
    let emoji_drawn = kerf_text::fonts::all_faces()
        .iter()
        .any(|face| face.covers('\u{1F480}'));
    let found = missing(
        "track add V2 video\noverwrite gen=title at=0f dur=30f on=V2 text=\"\u{1F480}\" as=t1",
    );
    assert_eq!(found.is_empty(), emoji_drawn, "{found:?}");
}

/// `look` takes a face's own name for its family, and says which face it named.
#[test]
fn look_finds_a_font_by_the_name_of_a_face() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let bold = ok(&router, "look", json!({"font":"Inter Bold"}));
    assert_eq!(bold["found"], true);
    assert_eq!(bold["font"], "Inter");
    assert_eq!(bold["style"], "Bold");
    // A face installed here or not, Inter Black is Inter's heaviest it has.
    let black = ok(&router, "look", json!({"font":"Inter Black"}));
    assert_eq!(black["found"], true, "{black}");
    assert_eq!(black["font"], "Inter");
    assert!(
        matches!(black["style"].as_str(), Some("Black" | "Bold")),
        "{black}"
    );
    assert!(black["faces"]
        .as_array()
        .unwrap()
        .iter()
        .any(|face| face["weight"] == 700));
}

/// What is set and can do nothing is said in the check, as information, without failing anything.
#[test]
fn the_check_says_what_does_nothing() {
    let Some((_directory, router)) = router_with(
        "    clip c1 media=m1 at=00:00:00:00 dur=00:00:04:00
  track V2 video
    clip s1a gen=solid@1 at=00:00:00:00 dur=00:00:04:00
",
    ) else {
        return;
    };
    // Each in place of the last, since only so many proposals may wait.
    let last = std::cell::RefCell::new(None::<String>);
    let run = |script: &str| {
        let mut arguments = json!({"script": script});
        if let Some(id) = last.borrow().as_ref() {
            arguments["revise"] = json!(id);
        }
        let staged = ok(&router, "edit", arguments);
        *last.borrow_mut() = staged["proposal"].as_str().map(str::to_owned);
        staged
    };
    let says = |script: &str, wanted: &str| {
        let staged = run(script);
        let findings = staged["check"]["findings"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let found = findings.iter().find(|finding| {
            finding["code"] == "no_effect"
                && finding["message"]
                    .as_str()
                    .unwrap_or_default()
                    .contains(wanted)
        });
        assert!(
            found.is_some(),
            "`{script}` should say `{wanted}`: {findings:?}"
        );
        assert_eq!(found.unwrap()["severity"], "info", "{script}");
        assert_eq!(staged["check"]["valid"], true, "{script}");
    };
    says("set s1a z=0.5", "`three_d`");
    says("set s1a three_d=true bevel=0.02", "`depth`");
    says("set s1a three_d=true depth=0.1 bevel=0.08", "half");
    says(
        "set s1a three_d=true depth=0.1 bevel_profile=round",
        "`bevel`",
    );
    says("set s1a along={0f:0 30f:1}", "`path`");
    says("set s1a path=\"0,0 0.1,0.1\"", "`along`");
    says("set s1a orient=true", "`path`");
    says("set s1a rotation={0f:0 500f:90}", "past");
    says(
        "track add V3 video\noverwrite gen=light at=0f dur=30f on=V3 kind=ambient shadow=0.5 as=lamp",
        "`shadow`",
    );
    says(
        "track add V3 video\noverwrite gen=light at=0f dur=30f on=V3 size=3 as=lamp",
        "`size`",
    );
    says(
        "track add V3 video\noverwrite gen=light at=0f dur=30f on=V3 image=V1 as=lamp",
        "`image`",
    );
    says(
        "track add V3 video\noverwrite gen=camera at=0f dur=30f on=V3 focus=0.5 as=lens",
        "`focus`",
    );
    says(
        "track add V3 video\noverwrite gen=camera at=0f dur=30f on=V3 aperture=0.03 as=lens",
        "in depth",
    );
    says(
        "track add V3 video\noverwrite gen=camera at=0f dur=30f on=V3 as=lens\nmask lens add k1 rect=0,0,1,1",
        "draws nothing",
    );
    // A feature the title's font has not, by the font's name; one turned off asks nothing of it.
    says(
        "track add V3 video\noverwrite gen=title at=0f dur=30f on=V3 text=\"No. 10\" features=\"tnum smcp\" as=word",
        "Inter has no `smcp`",
    );
    // A null is somewhere in depth for the clips in depth that move with it, and for nothing
    // else: alone, and with a flat clip, which is told that it stays on the frame.
    let rig = "track add V3 video\noverwrite gen=null at=0f dur=30f on=V3 as=rig\n";
    says(&format!("{rig}set rig z=0.5"), "`z` on a null");
    says(
        &format!("{rig}set rig rotate_y={{0f:0 20f:90}}"),
        "`rotate_y` on a null",
    );
    says(
        &format!("{rig}set rig three_d=true"),
        "`three_d` does nothing on a null",
    );
    says(
        &format!("{rig}set rig z=0.5\nset s1a parent=rig"),
        "`z` on a null",
    );
    says(
        &format!("{rig}set rig z=0.5 rotate_y=20\nset s1a parent=rig"),
        "`s1a`: the `z`, `rotate_y` of `rig`, which it moves with, does nothing to it",
    );
    // And so is a clip in depth that draws, for what moves with it.
    says(
        "set c1 three_d=true rotate_x=10\nset s1a parent=c1",
        "the `rotate_x` of `c1`",
    );
    // None of that is said of a rig that works: a null, or a clip in depth, with a clip in
    // depth, a camera, or a light on it, however far up the null is.
    let unsaid = |script: &str| {
        let staged = run(script);
        let findings = staged["check"]["findings"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let said: Vec<&Value> = findings
            .iter()
            .filter(|finding| finding["code"] == "no_effect")
            .collect();
        assert!(said.is_empty(), "`{script}` should say nothing: {said:?}");
    };
    unsaid(&format!(
        "{rig}set rig z=0.5 rotate_x=5 rotate_y=20\nset s1a three_d=true parent=rig"
    ));
    // Through a flat clip, which is told that it stays behind, to one in depth, which does not.
    let through = format!("{rig}set rig z=0.5\nset s1a parent=rig\nset c1 three_d=true parent=s1a");
    says(&through, "`s1a`: the `z` of `rig`");
    let findings = run(&through)["check"]["findings"].to_string();
    assert!(
        !findings.contains("on a null") && !findings.contains("`c1`: the `z`"),
        "{findings}"
    );
    unsaid("set c1 three_d=true z=0.5 rotate_y=20\nset s1a three_d=true parent=c1");
    unsaid(&format!("{rig}set rig rotate_y=20\ntrack add V4 video\noverwrite gen=camera at=0f dur=30f on=V4 as=lens\nset lens parent=rig\nset c1 three_d=true"));
    // A mesh is in depth without saying so: a light falls on it, and a parent takes it.
    unsaid(&format!("{rig}set rig z=0.5\ntrack add V4 video\noverwrite gen=mesh at=0f dur=30f on=V4 as=thing\nset thing parent=rig\ntrack add V5 video\noverwrite gen=light at=0f dur=30f on=V5 as=lamp"));
    // A scene that means what it says has none of them.
    let clean = run("set c1 three_d=true z=0.4\nset s1a three_d=true depth=0.1 bevel=0.02 bevel_profile=round\ntrack add V3 video\noverwrite gen=light at=0f dur=30f on=V3 kind=directional shadow=0.5 size=3 as=lamp\ntrack add V4 video\noverwrite gen=camera at=0f dur=30f on=V4 aperture=0.03 focus=0.1 as=lens\ntrack add V5 video\noverwrite gen=title at=0f dur=30f on=V5 text=\"No. 10\" features=\"tnum -smcp\" as=word");
    let findings = clean["check"]["findings"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        !findings
            .iter()
            .any(|finding| finding["code"] == "no_effect"),
        "{findings:?}"
    );
    // Nor has one whose only thing in depth is a mesh, which is in depth without saying so:
    // its light falls on the mesh, and its camera's aperture blurs it.
    let meshes = run("track add V3 video\noverwrite gen=mesh at=0f dur=30f on=V3 kind=sphere z=1 as=ball\ntrack add V4 video\noverwrite gen=light at=0f dur=30f on=V4 kind=point z=-1 as=lamp\ntrack add V5 video\noverwrite gen=camera at=0f dur=30f on=V5 aperture=0.03 focus=0.1 as=lens");
    let findings = meshes["check"]["findings"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        !findings
            .iter()
            .any(|finding| finding["code"] == "no_effect"),
        "{findings:?}"
    );
}

/// `look` says who draws a frame, why, and what it costs.
#[test]
fn look_says_who_draws_a_frame_and_what_it_costs() {
    let Some((_directory, router)) = router_with(
        "    clip c1 media=m1 at=00:00:00:00 dur=00:00:02:00
      fx kernel.fx@1 stdlib=\"grade.exposure\" p0=0.2
    clip c2 media=m1 src=00:00:02:00 at=00:00:02:00 dur=00:00:02:00
      fx kernel.fx@1 op=blur p0=2.0
",
    ) else {
        return;
    };
    let costs = ok(&router, "look", json!({"cost": true, "at": ["10f", "70f"]}));
    assert!(
        (costs["frameMs"].as_f64().unwrap() - 1000.0 / 30.0).abs() < 0.1,
        "{costs}"
    );
    let rows = costs["costs"].as_array().unwrap();
    assert_eq!(rows.len(), 2, "{costs}");
    assert_eq!(rows[0]["at"], "10f");
    for row in rows {
        assert!(row["ms"].as_f64().unwrap() > 0.0, "{row}");
    }
    if rows[0]["draws"] == "gpu" {
        assert_eq!(rows[0]["because"], json!([]), "{row}", row = rows[0]);
        assert_eq!(rows[1]["draws"], "gpu", "{}", rows[1]);
        assert_eq!(rows[1]["because"], json!([]), "{row}", row = rows[1]);
    } else {
        // A machine with no GPU says that.
        assert!(
            rows[0]["because"].to_string().contains("no GPU"),
            "{}",
            rows[0]
        );
    }
    // Where it is not asked for sensibly, it says how.
    let alone = message(&error(&router, "look", json!({"cost": true})));
    assert!(alone.contains("`at`"), "{alone}");
    let on_media = message(&error(
        &router,
        "look",
        json!({"cost": true, "at": ["0f"], "media": "m1"}),
    ));
    assert!(on_media.contains("program"), "{on_media}");
}

/// `look` says what shows of each clip on a frame, and what hides it.
#[test]
fn look_says_what_shows_of_each_clip_and_what_hides_it() {
    // A floor higher than the foot of what stands on it, as a guide once had.
    let Some((_directory, router)) = router_with(
        "    clip sky gen=solid@1 at=0f dur=60f
      set color=#88aaff
  track V2 video
    clip floor gen=solid@1 at=0f dur=60f
      set color=#404040 three_d=true rotate_x=-80 y=0.1 z=0 scale=3
  track V3 video
    clip car gen=solid@1 at=0f dur=60f
      set color=#ff0000 three_d=true scale=0.2 y=0.2 z=0.5
  track V4 video
    clip cam gen=camera@1 at=0f dur=60f
",
    ) else {
        return;
    };
    let shows = ok(&router, "look", json!({"shows": true, "at": ["10f"]}));
    assert_eq!(shows["sequence"], "s1", "{shows}");
    let frame = &shows["frames"][0];
    assert_eq!(frame["at"], "10f");
    let clips = frame["clips"].as_array().unwrap();
    assert_eq!(
        clips.iter().map(|clip| &clip["clip"]).collect::<Vec<_>>(),
        ["sky", "floor", "car"],
        "{frame}"
    );
    let car = &clips[2];
    assert!(car["hidden"].as_f64().unwrap() > 0.5, "{car}");
    assert_eq!(car["by"][0]["clip"], "floor", "{car}");
    assert_eq!(car["box"].as_array().map(Vec::len), Some(4), "{car}");
    assert!(
        frame["issues"].as_array().is_some_and(|issues| {
            issues
                .iter()
                .any(|i| i["kind"] == "heavily_occluded" && i["clips"] == json!(["car", "floor"]))
        }),
        "expected heavily_occluded framing issue in `look(shows)`: {frame}"
    );
    assert_eq!(clips[0]["edges"], json!(["left", "top", "right", "bottom"]));
    assert!(
        car.get("opacity").is_none() && car.get("edges").is_none(),
        "{car}"
    );
    // Where it is not asked for sensibly, it says how.
    let alone = message(&error(&router, "look", json!({"shows": true})));
    assert!(alone.contains("`at`"), "{alone}");
    let on_media = message(&error(
        &router,
        "look",
        json!({"shows": true, "at": ["0f"], "media": "m1"}),
    ));
    assert!(on_media.contains("program"), "{on_media}");
}

/// `look` says what each clip in depth stands on, and the line it gives sets a clip down.
#[test]
fn look_says_what_stands_on_what_and_its_line_sets_a_clip_down() {
    // The floor the skill lays, a crate hung over it, a post let into it, a ball thrown,
    // and a card through a wall: each placed roughly, as an agent places them.
    let Some((_directory, router)) = router_with(
        "    clip sky gen=solid@1 at=0f dur=60f
      set color=#88aaff
  track V2 video
    clip road gen=solid@1 at=0f dur=60f
      set color=#404448 three_d=true rotate_x=-84 y=0.75 z=4 scale=16
  track V3 video
    clip crate gen=mesh@1 at=0f dur=60f
      set kind=box width=0.3 height=0.2 length=0.4 x=-0.2 y=0.83 z=2
  track V4 video
    clip post gen=mesh@1 at=0f dur=60f
      set kind=tube width=0.05 height=0.4 length=0.05 x=0.2 y=0.8 z=2
  track V5 video
    clip ball gen=mesh@1 at=0f dur=60f
      set kind=sphere width=0.1 height=0.1 length=0.1 z=3 y=0.2
  track V6 video
    clip wall gen=solid@1 at=0f dur=60f
      set color=#808080 three_d=true scale=0.4 z=3 x=0.4 y=0.656
  track V7 video
    clip sign gen=solid@1 at=0f dur=60f
      set color=#ff0000 three_d=true scale=0.1 rotate_y=90 z=3 x=0.4 y=0.6
  track V8 video
    clip cam gen=camera@1 at=0f dur=60f
  track V9 video
    clip sun gen=light@1 at=0f dur=60f
      set kind=ambient
",
    ) else {
        return;
    };
    let read = |arguments: Value| ok(&router, "look", arguments);
    let said = read(json!({"stands": true}));
    assert_eq!(said["sequence"], "s1", "{said}");
    let stands = &said["stands"];
    assert_eq!(
        (&stands["frames"], &stands["ground"]),
        (&json!(60), &json!("road")),
        "{stands}"
    );
    let clips = stands["clips"].as_array().unwrap();
    let of = |id: &str| -> Vec<&Value> { clips.iter().filter(|clip| clip["clip"] == id).collect() };
    // A camera, a light, the sky out of depth, and the ground have no entry.
    assert_eq!(
        clips
            .iter()
            .map(|clip| clip["clip"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["crate", "post", "ball", "wall", "sign"],
        "{stands}"
    );
    // The crate hangs over the road, which leans; the post's foot is all in it.
    let crate_ = of("crate")[0];
    assert_eq!(
        (&crate_["on"], &crate_["floats"], &crate_["slope"]),
        (&json!("road"), &json!(0.009), &json!(6.0)),
        "{crate_}"
    );
    assert_eq!(
        (&crate_["frames"], &crate_["script"]),
        (&json!([0, 59]), &json!("set crate y=0.839")),
        "{crate_}"
    );
    let post = of("post")[0];
    assert_eq!(
        (&post["sunk"], &post["share"], &post["script"]),
        (&json!(0.042), &json!(1.0), &json!("set post y=0.758")),
        "{post}"
    );
    // The ball is in the air over the road, and no line brings it down.
    let ball = of("ball")[0];
    assert_eq!(
        (&ball["air"], &ball["over"]),
        (&json!(true), &json!("road")),
        "{ball}"
    );
    assert!(
        ball.get("script").is_none() && ball.get("frames").is_none(),
        "{ball}"
    );
    // The wall rests, and the sign goes through it: the wall's own edges pass the sign by.
    assert_eq!(
        of("wall")[0],
        &json!({"clip": "wall", "on": "road", "slope": 6.0})
    );
    let through = &of("sign")[0]["through"][0];
    assert_eq!(
        (&through["clip"], &through["share"]),
        (&json!("wall"), &json!(0.5)),
        "{through}"
    );
    assert_eq!(
        stands["notMeasured"],
        json!(["`sky`, out of depth: it is nowhere in the scene"])
    );

    // The lines, run as one edit, set both down: the proposal reads as resting.
    let script = format!(
        "{}\n{}",
        crate_["script"].as_str().unwrap(),
        post["script"].as_str().unwrap()
    );
    let proposal = ok(&router, "edit", json!({"script": script}));
    let id = proposal["proposal"].as_str().unwrap();
    let after = read(json!({"stands": true, "proposal": id}));
    let clips = after["stands"]["clips"].as_array().unwrap();
    assert_eq!(
        clips[0],
        json!({"clip": "crate", "on": "road", "slope": 6.0, "gap": 0.042}),
        "{after}"
    );
    assert_eq!(
        clips[1],
        json!({"clip": "post", "on": "road", "slope": 6.0, "gap": 0.005}),
        "{after}"
    );
    // A media whose steps draw the sequence is told of it before it is made: what floats,
    // is sunk, or goes through, and not the ball, which is in the air.
    let staged = ok(
        &router,
        "edit",
        json!({"script": "media add m9 path=\"shots/open.mp4\" rate=30 dur=2s video=320x180\nstep m9 add render s1 {out}"}),
    );
    let notes = staged["toMake"][0]["notes"]
        .as_array()
        .unwrap_or_else(|| panic!("{staged}"));
    assert_eq!(notes.len(), 1, "{staged}");
    let note = notes[0].as_str().unwrap();
    assert!(
        note.starts_with("in sequence `s1`, on its first, middle, and last frame, `crate` floats 0.009 over `road`, `post` is sunk 0.042 in `road`, `sign` goes through `wall`, in frame heights: `observe` `measure` with `stands`"),
        "{note}"
    );
    assert!(!note.contains("ball"), "{note}");
    // On the frames asked for alone, and with what shows on them in one answer.
    let both = read(json!({"stands": true, "shows": true, "at": ["0f", "30f"]}));
    assert_eq!(both["stands"]["frames"], 2, "{both}");
    assert_eq!(both["frames"].as_array().map(Vec::len), Some(2), "{both}");
    assert_eq!(
        both["stands"]["clips"][0]["frames"],
        json!([0, 30]),
        "{both}"
    );
    // Where it is not asked for sensibly, it says how.
    let on_media = message(&error(
        &router,
        "look",
        json!({"stands": true, "media": "m1"}),
    ));
    assert!(on_media.contains("in depth"), "{on_media}");
    let outside = message(&error(
        &router,
        "look",
        json!({"stands": true, "at": ["600f"]}),
    ));
    assert!(outside.contains("outside sequence"), "{outside}");
}

/// Two seconds of a red box 64 by 36 on a dark ground 320 by 180, its left edge at `left`: a
/// take of a guide that has a box a fifth of the frame each way.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn take_with_a_box(file: &Path, left: u32) {
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
        .arg(format!(
            "color=c=0x203850:size=320x180:rate=24:duration=2,drawbox=x={left}:y=72:w=64:h=36:color=0xff2010:t=fill"
        ))
        .args(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"])
        .arg(file)
        .status()
        .expect("ffmpeg");
    assert!(status.success());
}

/// `look` says where the eye is either side of a cut between two shots: by their guides
/// before either is made, and by their takes once their files are there.
#[test]
fn look_says_where_the_eye_is_either_side_of_a_cut() {
    if !ffmpeg_available() {
        return;
    }
    // Two shots, each with a guide that has a box in the frame's middle, cut together.
    let shot = |id: &str, guide: &str, subject: &str| {
        format!(
            "media {id} path=\"shots/{id}.mp4\" rate=24 dur=48f video=320x180\n  render {guide} {{guide.mp4}}\n  generate model=shot prompt=\"a red box\" guide={{guide.mp4}} moves={subject}\n"
        )
    };
    let guide = |id: &str, subject: &str| {
        format!(
            "sequence {id} rate=24 size=320x180\n  track V1 video\n    clip ground_{id} gen=solid@1 at=0f dur=48f\n      set color=#203850\n  track V2 video\n    clip {subject} gen=solid@1 at=0f dur=48f\n      set color=#ff2010 scale=0.2\n"
        )
    };
    let directory = TempDir::new().unwrap();
    std::fs::create_dir(directory.path().join("shots")).unwrap();
    std::fs::write(
        directory.path().join("project.kerf"),
        format!(
            "kerf 1\nproject name=\"Harness\"\n{}{}sequence s1 rate=24 size=320x180\n  track V1 video\n    clip c1 media=m1 at=0f dur=48f\n    clip c2 media=m2 at=48f dur=48f\n{}{}",
            shot("m1", "g1", "box1"),
            shot("m2", "g2", "box2"),
            guide("g1", "box1"),
            guide("g2", "box2"),
        ),
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(directory.path(), Some(&kerfd));
    let read = |arguments: Value| ok(&router, "look", arguments);
    let near = |value: &Value, wanted: &[f64], by: f64| {
        let given: Vec<f64> = value
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_f64().unwrap())
            .collect();
        given.len() == wanted.len() && given.iter().zip(wanted).all(|(a, b)| (a - b).abs() <= by)
    };

    // Nothing is made: the guides say the box is in one place either side, and no take is read.
    let said = read(json!({"eye": true}));
    assert_eq!(said["sequence"], "s1", "{said}");
    let eye = &said["eye"];
    assert_eq!(
        eye["summary"],
        json!({"cuts": 1, "read": 1, "held": 1, "jumps": 0, "reversed": 0, "takes": 0, "notMeasured": 0}),
        "{eye}"
    );
    let cut = &eye["cuts"][0];
    assert_eq!(
        (&cut["at"], &cut["from"], &cut["to"], &cut["on"]),
        (
            &json!("00:00:02:00"),
            &json!("c1"),
            &json!("c2"),
            &json!(["box1", "box2"])
        ),
        "{cut}"
    );
    assert_eq!(
        cut["guide"],
        json!({"out": [0.4, 0.4, 0.6, 0.6], "in": [0.4, 0.4, 0.6, 0.6], "jump": 0.0, "across": 0.0, "down": 0.0, "size": 1.0, "going": ["still", "still"]}),
        "{cut}"
    );
    assert!(
        cut.get("take").is_none() && cut.get("notMeasured").is_none(),
        "{cut}"
    );

    // The shots are made. The first take has the box where its guide does, and the second
    // has it a tenth of the frame's width to the right: the guides hold, and the takes jump.
    take_with_a_box(&directory.path().join("shots/m1.mp4"), 128);
    take_with_a_box(&directory.path().join("shots/m2.mp4"), 160);
    let made = read(json!({"eye": {}}));
    assert_eq!(made["eye"]["summary"]["takes"], 1, "{made}");
    let cut = &made["eye"]["cuts"][0];
    assert_eq!(cut["guide"]["jump"], 0.0, "{cut}");
    let take = &cut["take"];
    assert!(near(&take["out"], &[0.4, 0.4, 0.6, 0.6], 0.02), "{take}");
    assert!(near(&take["in"], &[0.5, 0.4, 0.7, 0.6], 0.02), "{take}");
    let across = take["across"].as_f64().unwrap();
    assert!(
        (across - 0.1 * 16.0 / 9.0).abs() < 0.03 && take["jump"].as_f64().unwrap() > 0.1,
        "{take}"
    );

    // A proposal that moves the second guide's box to where its take has it reads as its
    // take does, before it is accepted.
    let proposal = ok(&router, "edit", json!({"script": "use g2\nset box2 x=0.1"}));
    let id = proposal["proposal"].as_str().unwrap();
    let moved = read(json!({"eye": true, "proposal": id}));
    let cut = &moved["eye"]["cuts"][0];
    assert!(
        near(&cut["guide"]["in"], &[0.5, 0.4, 0.7, 0.6], 0.005),
        "{cut}"
    );
    assert!(
        near(&cut["take"]["in"], &[0.5, 0.4, 0.7, 0.6], 0.02),
        "{cut}"
    );
    assert_eq!(moved["eye"]["summary"]["jumps"], 1, "{moved}");

    // What the eye is on can be named, and a clip the shot's guide is not drawn from says so.
    let named = read(json!({"eye": {"subjects": {"m2": "ground_g2"}}}));
    assert_eq!(
        named["eye"]["cuts"][0]["on"],
        json!(["box1", "ground_g2"]),
        "{named}"
    );
    let elsewhere = read(json!({"eye": {"subjects": {"m2": "box1"}}}));
    assert_eq!(
        elsewhere["eye"]["cuts"][0]["notMeasured"],
        "`box1` is a clip of `g1`, which no `render` step of `m2` draws",
        "{elsewhere}"
    );
    assert_eq!(elsewhere["eye"]["summary"]["notMeasured"], 1, "{elsewhere}");
    // Within a range, the cuts that start in it.
    let before = read(json!({"eye": true, "from": "0f", "to": "1s"}));
    assert_eq!(before["eye"]["summary"]["cuts"], 0, "{before}");
    let around = read(json!({"eye": true, "from": "1s"}));
    assert_eq!(around["eye"]["summary"]["cuts"], 1, "{around}");
    // Where it is not asked for sensibly, it says how.
    let on_media = message(&error(&router, "look", json!({"eye": true, "media": "m1"})));
    assert!(on_media.contains("used alone"), "{on_media}");
    let with_shows = message(&error(
        &router,
        "look",
        json!({"eye": true, "shows": true, "at": ["0f"]}),
    ));
    assert!(
        with_shows.contains("`eye`") && with_shows.contains("used alone"),
        "{with_shows}"
    );
    let no_media = message(&error(
        &router,
        "look",
        json!({"eye": {"subjects": {"m9": "box1"}}}),
    ));
    assert!(no_media.contains("`m9`"), "{no_media}");
    let misnamed = message(&error(&router, "look", json!({"eye": {"clips": ["box1"]}})));
    assert!(misnamed.contains("`eye` is `true`"), "{misnamed}");
    // Not asked for, it is not read.
    let unasked = read(json!({"eye": false, "sequence": "s1"}));
    assert!(unasked.get("eye").is_none(), "{unasked}");
}

/// A glTF file of one triangle 2 across and 1 up, with a camera 5 before it that goes 2 to the
/// right in a second, and another that holds still and has no perspective.
fn set_with_a_camera(folder: &std::path::Path) {
    let mut bytes = Vec::new();
    for value in [-1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        bytes.extend(value.to_le_bytes());
    }
    for value in [0.0f32, 1.0] {
        bytes.extend(value.to_le_bytes());
    }
    for value in [0.0f32, 0.5, 5.0, 2.0, 0.5, 5.0] {
        bytes.extend(value.to_le_bytes());
    }
    let mut json = concat!(
        "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0,1,2]}],",
        "\"nodes\":[{\"mesh\":0},{\"camera\":0,\"translation\":[0,0.5,5]},{\"camera\":1}],",
        "\"cameras\":[{\"name\":\"shot\",\"type\":\"perspective\",\"perspective\":{\"yfov\":0.5,\"znear\":0.1}},",
        "{\"name\":\"plan\",\"type\":\"orthographic\",\"orthographic\":{\"xmag\":1,\"ymag\":1,\"znear\":0.1,\"zfar\":9}}],",
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0}}]}],",
        "\"animations\":[{\"name\":\"dolly\",\"channels\":[{\"sampler\":0,\"target\":{\"node\":1,\"path\":\"translation\"}}],",
        "\"samplers\":[{\"input\":1,\"output\":2}]}],",
        "\"buffers\":[{\"byteLength\":68}],",
        "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},",
        "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":8},{\"buffer\":0,\"byteOffset\":44,\"byteLength\":24}],",
        "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},",
        "{\"bufferView\":1,\"componentType\":5126,\"count\":2,\"type\":\"SCALAR\"},",
        "{\"bufferView\":2,\"componentType\":5126,\"count\":2,\"type\":\"VEC3\"}]}",
    )
    .as_bytes()
    .to_vec();
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
    let mut file = b"glTF".to_vec();
    file.extend(2u32.to_le_bytes());
    file.extend((12 + 8 + json.len() as u32 + 8 + bytes.len() as u32).to_le_bytes());
    file.extend((json.len() as u32).to_le_bytes());
    file.extend(b"JSON");
    file.extend(&json);
    file.extend((bytes.len() as u32).to_le_bytes());
    file.extend(b"BIN\0");
    file.extend(&bytes);
    std::fs::write(folder.join("set.glb"), file).unwrap();
}

/// `look` holds a media that is a take's depth to the guide a sequence draws, clip by clip. How
/// far a take is off is `kerf-engine`'s to say (`tests/follows.rs`); this is that it is asked.
#[test]
fn look_holds_a_takes_depth_to_its_guide_by_the_clip() {
    let Some((_directory, router)) = router_with(
        "    clip sky gen=solid@1 at=0f dur=60f
  track V2 video
    clip road gen=solid@1 at=0f dur=60f
      set three_d=true rotate_x=-84 y=0.75 z=4 scale=16
  track V3 video
    clip car gen=shape@1 at=0f dur=60f
      set kind=rect width=0.5 height=0.3 three_d=true depth=0.4 y=0.8 z=2
",
    ) else {
        return;
    };
    // The media is four seconds of a test picture, which is no depth of this scene: each
    // clip in depth is read on the sequence's two seconds of it, and the sky is not.
    let held = ok(&router, "look", json!({"follows": "m1"}));
    assert_eq!(held["sequence"], "s1", "{held}");
    assert_eq!(held["frames"], 60, "{held}");
    let clips = held["clips"].as_array().unwrap();
    let names: Vec<&str> = clips
        .iter()
        .map(|clip| clip["clip"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["road", "car"], "{held}");
    for clip in clips {
        assert_eq!(clip["frames"], 60, "{clip}");
        let off = clip["off"].as_f64().unwrap();
        assert!(off > 0.05 && off < 1.0, "{clip}");
        assert!(clip["worst"]["off"].as_f64().unwrap() >= off, "{clip}");
    }
    assert!(held["order"].as_f64().unwrap() < 0.9, "{held}");
    let said = |input: Value| message(&error(&router, "look", input));
    let none = said(json!({"follows": "take"}));
    assert!(none.contains("no media `take`"), "{none}");
    let with = said(json!({"follows": "m1", "at": ["0f"]}));
    assert!(with.contains("used alone"), "{with}");
}

/// `look` says where a take has the subject of one of its guide's clips. How far that is is
/// `kerf-engine`'s to say (`tests/placed.rs`); this is that it is asked.
#[test]
#[ignore = "slow e2e: kerfd + FFmpeg + take subject tracking"]
fn look_says_where_a_take_has_a_clips_subject() {
    let Some((_directory, router)) = router_with(
        "    clip sky gen=solid@1 at=0f dur=60f
      set color=#88aaff
  track V2 video
    clip road gen=solid@1 at=0f dur=60f
      set three_d=true rotate_x=-84 y=0.75 z=4 scale=16
  track V3 video
    clip car gen=shape@1 at=0f dur=60f
      set kind=rect width=0.5 height=0.3 fill=#c02020 three_d=true depth=0.4 y=0.8 z=2
",
    ) else {
        return;
    };
    // The media is a test picture, which is no take of this scene: whatever is where the
    // guide has the car is followed, or nothing is and that is said.
    let response = router.call("look", json!({"placed": {"take": "m1", "clip": "car"}}));
    if response["ok"] == true {
        let placed = &response["result"];
        assert_eq!(placed["sequence"], "s1", "{placed}");
        assert_eq!(placed["clip"], "car", "{placed}");
        assert_eq!(placed["shown"], 60, "{placed}");
        assert!(placed["frames"].as_u64().unwrap() <= 60, "{placed}");
        assert!(placed["off"].as_f64().unwrap() >= 0.0, "{placed}");
    } else {
        let nothing = message(&response["error"]);
        assert!(nothing.contains("nothing to follow"), "{nothing}");
    }
    // Both readings at once, of the clips named as subjects: the car is held by its depth
    // and its place, from 0 to 1, with one number for the take.
    let held = ok(
        &router,
        "look",
        json!({"held": {"take": "m1", "depth": "m1", "clips": ["car"]}}),
    );
    assert_eq!(held["frames"], 60, "{held}");
    let subjects = held["clips"].as_array().unwrap();
    assert_eq!(subjects.len(), 1, "{held}");
    assert_eq!(subjects[0]["clip"], "car", "{held}");
    let one = subjects[0]["held"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&one), "{held}");
    assert_eq!(held["held"].as_f64().unwrap(), one, "{held}");
    assert!(
        subjects[0]["depth"]["off"].as_f64().unwrap() > 0.0,
        "{held}"
    );
    assert!(
        subjects[0]["place"]["overlap"].as_f64().unwrap() <= 1.0,
        "{held}"
    );
    let said = |input: Value| message(&error(&router, "look", input));
    let no_depth = said(json!({"held": {"take": "m1", "depth": "depths", "clips": ["car"]}}));
    assert!(no_depth.contains("no media `depths`"), "{no_depth}");
    let flat = said(json!({"held": {"take": "m1", "depth": "m1", "clips": ["sky"]}}));
    assert!(flat.contains("no clip `sky` in depth"), "{flat}");
    let nobody = said(json!({"held": {"take": "m1", "depth": "m1", "clips": []}}));
    assert!(nobody.contains("its subjects"), "{nobody}");
    let none = said(json!({"placed": {"take": "take", "clip": "car"}}));
    assert!(none.contains("no media `take`"), "{none}");
    let other = said(json!({"placed": {"take": "m1", "clip": "truck"}}));
    assert!(other.contains("draws no clip `truck`"), "{other}");
    let with = said(json!({"placed": {"take": "m1", "clip": "car"}, "at": ["0f"]}));
    assert!(with.contains("used alone"), "{with}");
}

/// `look` writes a camera a model found, which a mesh's file does not hold, from the file that
/// says where it was.
#[test]
fn look_writes_a_camera_from_a_file_that_says_where_it_was() {
    let Some((directory, router)) = router_with(
        "    clip set gen=mesh@1 at=30f dur=60f
      set file=\"set.glb\" height=0.5
",
    ) else {
        return;
    };
    set_with_a_camera(directory.path());
    // A lens alone is the camera a set was seen by: at its file's origin, which is half a
    // unit under the middle of this one, a quarter of the frame's height.
    std::fs::write(directory.path().join("lens.txt"), "40\n").unwrap();
    let lens = ok(
        &router,
        "look",
        json!({"mesh": {"clip": "set", "from": "lens.txt"}}),
    );
    assert_eq!(lens["moves"], false, "{lens}");
    assert_eq!(
        lens["from"],
        json!({"frames": 1, "placed": 1, "fov": [40.0, 40.0]})
    );
    assert_eq!(
        lens["script"],
        "track add V2 video\noverwrite gen=camera@1 at=30f dur=60f on=V2 as=camera1\nset camera1 x=0 y=0.25 z=1.37374 pan=0 tilt=0 roll=0 fov=40"
    );
    // A path: three frames, the camera going a unit to its right and then a unit back. At
    // 15 frames a second each is two of the sequence's, and it holds still after.
    let row = |x: f64, z: f64| {
        format!(
            "[[1., 0., 0., {}], [0., 1., 0., 0.], [0., 0., 1., {}]]",
            -x, -z
        )
    };
    std::fs::write(
        directory.path().join("cameras.txt"),
        format!(
            "{{'extrinsics': tensor([[{}, {}, {}]]), 'intrinsics': tensor([[{lens}, {lens}, {lens}]])}}",
            row(0.0, 0.0),
            row(1.0, 0.0),
            row(1.0, -1.0),
            lens = "[[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]]"
        ),
    )
    .unwrap();
    let path = ok(
        &router,
        "look",
        json!({"mesh": {"clip": "set", "from": "cameras.txt", "rate": 15}}),
    );
    assert_eq!(path["moves"], true, "{path}");
    assert_eq!(path["from"]["frames"], 3);
    assert_eq!(path["from"]["placed"], 5);
    assert!(
        path["note"].as_str().unwrap().contains("5 of the 60"),
        "{path}"
    );
    let script = path["script"].as_str().unwrap();
    assert!(
        script.contains(" x={0f:0 2f:0.28125 4f:0.28125} "),
        "{script}"
    );
    assert!(
        script.contains(" z={0f:1.37374 2f:1.37374 4f:0.87374} "),
        "{script}"
    );
    assert!(script.ends_with(" fov=53.13"), "{script}");
    ok(&router, "edit", json!({"script": script}));
    // The set as the second frame saw it has that frame's camera at the origin, and twice
    // the size has the path go twice as far.
    let second = ok(
        &router,
        "look",
        json!({"mesh": {"clip": "set", "from": "cameras.txt", "frame": 1, "scale": 2}}),
    );
    let script = second["script"].as_str().unwrap();
    assert!(script.contains(" x={0f:-0.5625 1f:0 2f:0} "), "{script}");
    // The path counts its places from its first frame, which is said, and said again where
    // another frame is asked for: a set of the same reading is in the first one's space.
    assert_eq!(path["from"]["anchor"], 0, "{path}");
    assert!(
        !path["note"].as_str().unwrap().contains("counts its places"),
        "{path}"
    );
    let note = second["note"].as_str().unwrap();
    assert!(
        note.contains("counts its places from frame 0, and `frame` is 1"),
        "{note}"
    );
    assert!(note.contains("holds still after"), "{note}");
    // What cannot be done says why.
    let said = |input: Value| message(&error(&router, "look", input));
    let both = said(json!({"mesh": {"clip": "set", "camera": 0, "from": "lens.txt"}}));
    assert!(both.contains("give one"), "{both}");
    let none = said(json!({"mesh": {"clip": "set", "from": "nothing.txt"}}));
    assert!(none.contains("cannot be read"), "{none}");
    std::fs::write(directory.path().join("other.txt"), "a camera").unwrap();
    let other = said(json!({"mesh": {"clip": "set", "from": "other.txt"}}));
    assert!(other.contains("no camera a model wrote"), "{other}");
    let far = said(json!({"mesh": {"clip": "set", "from": "cameras.txt", "frame": 7}}));
    assert!(far.contains("no frame 7"), "{far}");
    // A size is given, or found from the footage the path is of, and not both; and there is
    // none to find for a camera that stands still.
    let both =
        said(json!({"mesh": {"clip": "set", "from": "cameras.txt", "scale": 2, "fits": "m1"}}));
    assert!(both.contains("give one"), "{both}");
    let none = said(json!({"mesh": {"clip": "set", "from": "cameras.txt", "fits": "footage"}}));
    assert!(none.contains("no media `footage`"), "{none}");
    let still = said(json!({"mesh": {"clip": "set", "from": "lens.txt", "fits": "m1"}}));
    assert!(
        still.contains("no `extrinsics`") || still.contains("does not move"),
        "{still}"
    );
    let wide = said(json!({"mesh": {"clip": "set", "from": "lens.txt", "lens": 200}}));
    assert!(wide.contains("between 0 and 180"), "{wide}");
    // `beside` is of two meshes, and is not asked with a camera.
    let alone = said(json!({"mesh": {"clip": "set", "beside": "set", "from": "lens.txt"}}));
    assert!(alone.contains("ask for one"), "{alone}");
    let same = ok(
        &router,
        "look",
        json!({"mesh": {"clip": "set", "beside": "set"}}),
    );
    assert_eq!(same["script"], "set set height=0.5 x=0 y=0 z=0", "{same}");
    // A lens given is the camera's, whatever the file's is.
    let lens = ok(
        &router,
        "look",
        json!({"mesh": {"clip": "set", "from": "lens.txt", "lens": 25}}),
    );
    assert!(
        lens["script"].as_str().unwrap().ends_with(" fov=25"),
        "{lens}"
    );
}

/// Where a project has more than one sequence, the lines `look` writes for a new camera say
/// which sequence they are for, and name the camera as no clip of any sequence is named.
#[test]
fn a_camera_from_a_file_is_written_for_its_meshes_sequence_among_several() {
    // The first sequence has more tracks than the set's, and the cameras `camera1` and
    // `camera2`; the set's own has a clip `camera4`.
    let Some((directory, router)) = router_with(
        "    clip camera1 gen=camera@1 at=0f dur=60f
  track V2 video
    clip camera2 gen=camera@1 at=0f dur=60f
  track V3 video
  track V4 video
sequence s2 rate=30 size=320x180
  track V1 video
    clip set gen=mesh@1 at=30f dur=60f
      set file=\"set.glb\" height=0.5
  track V2 video
    clip camera4 gen=camera@1 at=30f dur=60f
",
    ) else {
        return;
    };
    set_with_a_camera(directory.path());
    std::fs::write(directory.path().join("lens.txt"), "40\n").unwrap();
    let lens = ok(
        &router,
        "look",
        json!({"mesh": {"clip": "set", "from": "lens.txt"}}),
    );
    // The first track free in the set's sequence, and the first camera free in the project.
    let placed = "x=0 y=0.25 z=1.37374 pan=0 tilt=0 roll=0 fov=40";
    assert_eq!(
        lens["script"],
        format!("use s2\ntrack add V3 video\noverwrite gen=camera@1 at=30f dur=60f on=V3 as=camera3\nset camera3 {placed}"),
        "{lens}"
    );
    // They run as they are, and in the set's sequence.
    let script = lens["script"].as_str().unwrap();
    let proposal = ok(&router, "edit", json!({"script": script}));
    assert_eq!(proposal["preview"]["sequence"], "s2", "{proposal}");
    // Without the line that says which sequence, they are refused and not run on another.
    let (_, rest) = script.split_once('\n').unwrap();
    let refused = error(&router, "edit", json!({"script": rest}));
    assert!(message(&refused).contains("several sequences"), "{refused}");
    // A path is written the same way.
    let row = |x: f64| format!("[[1., 0., 0., {}], [0., 1., 0., 0.], [0., 0., 1., 0.]]", -x);
    std::fs::write(
        directory.path().join("cameras.txt"),
        format!(
            "{{'extrinsics': tensor([[{}, {}]]), 'intrinsics': tensor([[{lens}, {lens}]])}}",
            row(0.0),
            row(1.0),
            lens = "[[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]]"
        ),
    )
    .unwrap();
    let path = ok(
        &router,
        "look",
        json!({"mesh": {"clip": "set", "from": "cameras.txt"}}),
    );
    let script = path["script"].as_str().unwrap();
    assert!(
        script.starts_with("use s2\ntrack add V3 video\noverwrite gen=camera@1 at=30f dur=60f on=V3 as=camera3\nset camera3 x={0f:0 1f:0.28125} "),
        "{script}"
    );
    // Onto a camera there is, a clip's name is the project's, and no sequence is named.
    let onto = ok(
        &router,
        "look",
        json!({"mesh": {"clip": "set", "from": "lens.txt", "as": "camera4"}}),
    );
    assert_eq!(onto["script"], format!("set camera4 {placed}"), "{onto}");
    ok(&router, "edit", json!({"script": onto["script"]}));
}

/// `look` says what a mesh's file holds, and writes a camera of it as a camera clip's keys.
#[test]
fn look_says_what_a_meshes_file_holds_and_writes_its_camera() {
    let Some((directory, router)) = router_with(
        "    clip set gen=mesh@1 at=30f dur=60f
      set file=\"set.glb\" height=0.5 animation=\"dolly\"
  track V2 video
    clip still gen=mesh@1 at=0f dur=30f
      set file=\"set.glb\" height=0.5
    clip plain gen=mesh@1 at=30f dur=30f
  track V3 video
    clip lens gen=camera@1 at=0f dur=90f
",
    ) else {
        return;
    };
    set_with_a_camera(directory.path());
    let held = ok(&router, "look", json!({"mesh": {"clip": "set"}}));
    assert_eq!(held["triangles"], 1, "{held}");
    assert_eq!(held["size"], json!([2.0, 1.0, 0.0]));
    assert_eq!(
        held["animations"],
        json!([{"number": 0, "name": "dolly", "seconds": 1.0}])
    );
    assert_eq!(held["playing"], 0);
    assert_eq!(held["cameras"][0]["name"], "shot");
    assert_eq!(held["cameras"][0]["fov"], 28.648);
    assert_eq!(held["cameras"][1]["fov"], Value::Null);
    assert!(held.get("script").is_none(), "{held}");
    // A unit of the file is half the frame's height here, 0.28125 of its width: the camera
    // goes 2 of them to the right over the animation's second, and starts again. It is 5 of
    // them before the mesh, less how far back a sequence's own camera stands.
    let shot = ok(
        &router,
        "look",
        json!({"mesh": {"clip": "set", "camera": "shot"}}),
    );
    assert_eq!(shot["moves"], true, "{shot}");
    assert_eq!(
        shot["script"],
        "track add V4 video\noverwrite gen=camera@1 at=30f dur=60f on=V4 as=camera1\nset camera1 x={0f:0 30f:0.5625 31f:0.01875 59f:0.54375} y=0 z=-1.12626 pan=0 tilt=0 roll=0 fov=28.648"
    );
    // On a camera clip that is there, by number, its keys count from that clip's first frame.
    let onto = ok(
        &router,
        "look",
        json!({"mesh": {"clip": "set", "camera": 0, "as": "lens"}}),
    );
    assert!(
        onto["script"]
            .as_str()
            .unwrap()
            .starts_with("set lens x={30f:0 60f:0.5625 61f:0.01875 89f:0.54375} y=0 "),
        "{onto}"
    );
    // The lines are ones an edit runs.
    ok(&router, "edit", json!({"script": shot["script"]}));
    ok(&router, "edit", json!({"script": onto["script"]}));
    // A clip that plays no animation has its camera at rest, and is told how to have it move.
    let rest = ok(
        &router,
        "look",
        json!({"mesh": {"clip": "still", "camera": "shot"}}),
    );
    assert_eq!(rest["moves"], false, "{rest}");
    assert!(
        rest["script"]
            .as_str()
            .unwrap()
            .contains(" x=0 y=0 z=-1.12626 "),
        "{rest}"
    );
    assert!(
        rest["note"].as_str().unwrap().contains("animation="),
        "{rest}"
    );
    // What cannot be done is said.
    let said = |arguments: Value| message(&error(&router, "look", arguments));
    let none = said(json!({"mesh": {"clip": "set", "camera": "crane"}}));
    assert!(none.contains("it has 0 `shot`, 1 `plan`"), "{none}");
    let flat = said(json!({"mesh": {"clip": "set", "camera": "plan"}}));
    assert!(flat.contains("no perspective"), "{flat}");
    let solid = said(json!({"mesh": {"clip": "plain"}}));
    assert!(solid.contains("it is of no file"), "{solid}");
    let other = said(json!({"mesh": {"clip": "set", "camera": 0, "as": "still"}}));
    assert!(other.contains("is not a camera"), "{other}");
    let with = said(json!({"mesh": {"clip": "set"}, "at": ["0f"]}));
    assert!(with.contains("used alone"), "{with}");
}

/// `look` writes a signal's keys from the onsets of a sound on the timeline, and the edit that
/// runs them has the signal follow it.
#[test]
fn look_writes_a_signals_keys_from_a_sounds_onsets() {
    // The footage's tone starts on its first frame, which the clip plays a second in.
    let Some((_directory, router)) = router_with(
        "    clip c1 media=m1 at=00:00:00:00 dur=00:00:04:00
  track V2 video
    clip cue gen=signal@1 at=0f dur=120f
  track A1 audio
    clip a1 media=m1 at=00:00:01:00 dur=00:00:02:00
",
    ) else {
        return;
    };
    let read = ok(
        &router,
        "look",
        json!({"signal": {"of": "a1", "clip": "cue"}}),
    );
    assert_eq!(
        read["script"], "set cue value={0f:0:hold 30f:1:hold 33f:0:hold}",
        "{read}"
    );
    assert_eq!((&read["onsets"], &read["outside"]), (&json!(1), &json!(0)));
    // A longer hold, for a model that makes fewer frames.
    let held = ok(
        &router,
        "look",
        json!({"signal": {"of": "a1", "clip": "cue", "hold": 6}}),
    );
    assert_eq!(
        held["script"],
        "set cue value={0f:0:hold 30f:1:hold 36f:0:hold}"
    );
    // The line is one an edit runs, and the document then holds the keys.
    ok(&router, "edit", json!({"script": read["script"]}));
    // What cannot be read is said.
    let wrong = |arguments: Value| message(&error(&router, "look", arguments));
    assert!(wrong(json!({"signal": {"of": "a1", "clip": "c1"}})).contains("is not a signal"));
    assert!(wrong(json!({"signal": {"of": "cue", "clip": "cue"}})).contains("plays no media"));
    assert!(wrong(json!({"signal": {"of": "a9", "clip": "cue"}})).contains("no clip `a9`"));
    assert!(
        wrong(json!({"signal": {"of": "a1", "clip": "cue", "hold": 0}})).contains("from 1 to 240")
    );
    assert!(
        wrong(json!({"signal": {"of": "a1", "clip": "cue"}, "at": ["0f"]})).contains("used alone")
    );
}

/// Looking something up by what it does reaches what the clip properties and generators can do.
#[test]
fn look_finds_what_is_in_properties_and_parameters() {
    let Some((_directory, router)) = router() else {
        return;
    };
    let found = |words: &str| ok(&router, "look", json!({"effects": words}));
    let ids = |value: &Value, list: &str| -> Vec<String> {
        value[list]
            .as_array()
            .map(|rows| {
                rows.iter()
                    .map(|row| row["id"].as_str().unwrap_or_default().to_owned())
                    .collect()
            })
            .unwrap_or_default()
    };
    let bevel = found("bevel");
    assert!(
        ids(&bevel, "properties").contains(&"bevel".to_owned()),
        "{bevel}"
    );
    let shadow = found("shadow");
    assert!(
        ids(&shadow, "effects").contains(&"light".to_owned()),
        "{shadow}"
    );
    let focus = found("depth of field");
    assert!(
        ids(&focus, "effects").contains(&"camera".to_owned()),
        "{focus}"
    );
    // A property is looked up as an effect is.
    let property = ok(&router, "look", json!({"effect": "bevel"}));
    assert_eq!(property["property"], "bevel", "{property}");
    assert!(
        property["reference"]
            .as_str()
            .unwrap_or_default()
            .contains("`bevel=0`"),
        "{property}"
    );
    // A name near one says so.
    let near = message(&error(&router, "look", json!({"effect": "solidd"})));
    assert!(near.contains("`solid`"), "{near}");
}

/// What the person lets an agent do on its own: accept its edits, and run what it asks to have
/// made, up to a limit; else it is asked for, in the review, and listed for a terminal.
#[test]
fn a_making_is_asked_for_or_runs_as_the_persons_permissions_say() {
    use kerf_mcp::permissions::{Mode, Permissions};
    let Some((directory, router)) = router() else {
        return;
    };
    let dir = directory.path();
    let given = |mode: Mode, makes: u32| {
        router.set_permissions(Some(Permissions {
            mode,
            makes,
            ..Permissions::default()
        }))
    };
    given(Mode::AcceptEdits, 0);
    let revision = router.runtime().get_state().unwrap().revision;
    let edited = ok(
        &router,
        "edit",
        json!({
            "script": "media add m9 path=\"shots/open.mp4\" rate=30 dur=4s video=320x180\nstep m9 add render s1 {out} size=160x90",
        }),
    );
    assert_eq!(edited["status"], "accepted", "{edited}");
    assert_eq!(edited["permissions"], "accept-edits");
    assert_eq!(edited["revision"], revision + 1);

    // Asked for: what it would run, and the person is asked in the review.
    let asked = ok(
        &router,
        "make",
        json!({"media": "m9", "why": "the first take"}),
    );
    assert_eq!(asked["status"], "asked", "{asked}");
    assert_eq!(asked["take"], 1);
    assert!(asked["steps"][0]
        .as_str()
        .is_some_and(|step| step.starts_with("Kerf renders sequence s1 at 160x90")));
    // What the person is asked comes back for the agent to say.
    let ask = asked["ask"].as_str().unwrap();
    assert!(ask.starts_with("Asks to make m9, as take 1"), "{ask}");
    assert!(ask.contains("the first take\n1. Kerf renders"), "{ask}");
    // Its parts are kept for an editor to show as they are, not read back out of the words,
    // for the ask those words are, whole or as a summary cuts them short.
    let kept = kerf_mcp::kept_ask(dir, "m9", ask).expect("the ask's parts are kept");
    assert_eq!(kept.why.as_deref(), Some("the first take"));
    assert_eq!(json!(kept.steps), asked["steps"]);
    assert_eq!((kept.take, kept.rolls), (1, 1));
    assert_eq!(kept.text(), ask);
    let cut = format!("{}…", &ask[..ask.find("1. Kerf").unwrap()]);
    assert_eq!(kerf_mcp::kept_ask(dir, "m9", &cut), Some(kept));
    assert_eq!(
        kerf_mcp::kept_ask(dir, "m9", "Asks to make m9, as take 7"),
        None
    );
    assert_eq!(kerf_mcp::kept_ask(dir, "m1", ask), None);
    assert!(!dir.join("shots/open.takes/001.mp4").exists());

    // Let through: it runs, and the media is the take once it is made. Whoever watches the
    // session's makings, as an editor does to show them, is told from its start to its end.
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    router.watch_makings({
        let seen = seen.clone();
        std::sync::Arc::new(move |event| {
            use kerf_mcp::MakingEvent::{Began, Failed, Made, Said, Stopped};
            let said = match event {
                Began { media, take, .. } => format!("began {media} {take}"),
                Said { media, .. } => format!("said {media}"),
                Made { media, take } => format!("made {media} {take}"),
                Stopped { media } => format!("stopped {media}"),
                Failed { media, why } => format!("failed {media}: {why}"),
            };
            seen.lock().unwrap().push(said);
        })
    });
    given(Mode::Auto, 1);
    let made = ok(&router, "make", json!({"media": "m9", "wait": true}));
    assert_eq!(made["status"], "made", "{made}");
    {
        let seen = seen.lock().unwrap();
        assert_eq!(
            seen.first().map(String::as_str),
            Some("began m9 1"),
            "{seen:?}"
        );
        assert_eq!(
            seen.last().map(String::as_str),
            Some("made m9 1"),
            "{seen:?}"
        );
        assert!(seen.iter().any(|said| said == "said m9"), "{seen:?}");
    }
    assert_eq!(made["take"], 1);
    assert_eq!(made["path"], "shots/open.takes/001.mp4");
    assert!(dir.join("shots/open.takes/001.mp4").is_file());
    let document = router.runtime().get_state().unwrap().document;
    assert!(
        document.contains("path=\"shots/open.takes/001.mp4\""),
        "{document}"
    );
    // Past the limit, it is asked for again.
    let past = ok(&router, "make", json!({"media": "m9"}));
    assert_eq!(past["status"], "asked", "{past}");
    assert!(past["why"]
        .as_str()
        .is_some_and(|why| why.contains("the 1 its person lets")));

    // A making that is stopped leaves no take, and the media as it was. This one draws ten
    // minutes of a large picture, which it is stopped long before it is through.
    given(Mode::Auto, 5);
    ok(
        &router,
        "edit",
        json!({"script": "sequence add s9 rate=30 size=1920x1080\nuse s9\ntrack add V1 video\ninsert gen=solid@1 at=0f dur=600s on=V1\nstep m9 set 1 render s9 {out} size=1920x1080"}),
    );
    let making = ok(&router, "make", json!({"media": "m9"}));
    assert_eq!(making["status"], "making", "{making}");
    let job = making["job"].clone();
    let busy = error(&router, "make", json!({"media": "m9"}));
    assert_eq!(busy["code"], "MAKING", "{busy}");
    let started = Instant::now();
    let stopped = ok(&router, "make", json!({"job": job, "cancel": true}));
    assert_eq!(stopped["status"], "stopped", "{stopped}");
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "{:?}",
        started.elapsed()
    );
    assert!(!dir.join("shots/open.takes/002.mp4").exists());
    assert!(!dir.join("shots/open.takes/002.work").exists());
    {
        // One asked for is not a making, and was not said to be; the one stopped was.
        let seen = seen.lock().unwrap();
        let after: Vec<&str> = seen
            .iter()
            .skip_while(|said| *said != "made m9 1")
            .skip(1)
            .map(String::as_str)
            .filter(|said| *said != "said m9")
            .collect();
        assert_eq!(after, ["began m9 2", "stopped m9"], "{seen:?}");
    }
    let document = router.runtime().get_state().unwrap().document;
    assert!(
        document.contains("path=\"shots/open.takes/001.mp4\""),
        "{document}"
    );
    assert_eq!(router.running_makings(), 0);

    // Another take, of other steps: the take before is chosen again by its line, which leaves
    // the steps as they are, so that it wants making; going back to its steps, it does not.
    ok(
        &router,
        "edit",
        json!({"script": "step m9 set 1 render s1 {out} size=96x54"}),
    );
    let made = ok(&router, "make", json!({"media": "m9", "wait": true}));
    assert_eq!(made["path"], "shots/open.takes/002.mp4", "{made}");
    let looked = ok(&router, "look", json!({"media": "m9"}));
    let first = &looked["takes"]["made"][0];
    assert!(
        first["use"].as_str().is_some_and(|line| line
            .starts_with("media replace m9 path=\"shots/open.takes/001.mp4\"")
            && !line.contains("recipe=")),
        "{looked}"
    );
    assert_eq!(
        first["steps"],
        json!(["render s1 {out} size=160x90"]),
        "{looked}"
    );
    let revision = router.runtime().get_state().unwrap().revision;
    let state = router
        .runtime()
        .replace_media_request(
            "ui",
            "use-first",
            "m9",
            "shots/open.takes/001.mp4",
            revision,
        )
        .unwrap();
    assert!(
        state.document.contains("path=\"shots/open.takes/001.mp4\"")
            && state.document.contains("  render s1 {out} size=96x54\n"),
        "{}",
        state.document
    );
    let looked = ok(&router, "look", json!({}));
    assert_eq!(
        looked["toMake"][0]["why"], "its steps changed after its file was made",
        "{looked}"
    );
    let back = ok(
        &router,
        "edit",
        json!({"restoreTake": {"media": "m9", "take": 1}}),
    );
    assert_eq!(back["status"], "accepted", "{back}");
    assert!(ok(&router, "look", json!({})).get("toMake").is_none());

    let unknown = error(&router, "make", json!({"job": "make-none"}));
    assert_eq!(unknown["code"], "UNKNOWN_JOB");
}

#[test]
fn an_agent_adds_to_the_cast_and_asks_for_several_takes() {
    use kerf_mcp::permissions::{Mode, Permissions};
    let Some((directory, router)) = router() else {
        return;
    };
    let dir = directory.path();
    let given = |mode: Mode, makes: u32| {
        router.set_permissions(Some(Permissions {
            mode,
            makes,
            ..Permissions::default()
        }))
    };
    given(Mode::AcceptEdits, 0);
    // Who a step of the edit shows that the project has not said is added with it.
    let edited = ok(
        &router,
        "edit",
        json!({
            "script": "media add m9 path=\"shots/open.mp4\" rate=30 dur=4s video=320x180\nstep m9 add render s1 {out} size=160x90",
            "cast": ["cast Ada \"an old keeper\"", "style film \"35mm\""],
        }),
    );
    assert_eq!(edited["status"], "accepted", "{edited}");
    assert_eq!(edited["cast"], json!(["cast Ada", "style film"]));
    assert_eq!(
        std::fs::read_to_string(dir.join("cast.kerfcast")).unwrap(),
        "kerf-cast 1\ncast Ada \"an old keeper\"\nstyle film \"35mm\"\n"
    );
    let said = ok(&router, "look", json!({}));
    assert_eq!(said["cast"][0]["name"], "Ada");
    // One the file has is the person's to change, and what is there stays.
    let twice = error(
        &router,
        "edit",
        json!({"cast": ["cast Ada \"a young keeper\""]}),
    );
    assert_eq!(twice["code"], "INVALID_CAST", "{twice}");
    assert!(twice["message"]
        .as_str()
        .is_some_and(|message| message.contains("has a cast `Ada` already")));
    // Alone, lines for ones it has not are a proposal of their own, which writes the file
    // when it is accepted.
    let alone = ok(
        &router,
        "edit",
        json!({"cast": ["cast lamp \"a lamp room\""]}),
    );
    assert_eq!(alone["status"], "accepted", "{alone}");
    assert_eq!(alone["cast"], json!(["cast lamp"]));
    assert!(std::fs::read_to_string(dir.join("cast.kerfcast"))
        .unwrap()
        .contains("cast lamp \"a lamp room\""));

    // Several takes are asked of the person as one making of that many.
    let asked = ok(&router, "make", json!({"media": "m9", "rolls": 3}));
    assert_eq!(asked["status"], "asked", "{asked}");
    assert_eq!(asked["takes"], json!([1, 2, 3]));
    let ask = asked["ask"].as_str().unwrap();
    assert!(
        ask.contains("as takes 1 to 3") && ask.contains("`kerf make m9 --rolls 3`"),
        "{ask}"
    );
    for rolls in [0, 9] {
        let refused = error(&router, "make", json!({"media": "m9", "rolls": rolls}));
        assert_eq!(refused["code"], "INVALID_ARGUMENTS", "{refused}");
    }
    // Each roll is a making the person's limit counts: more than it lets is asked for whole.
    given(Mode::Auto, 2);
    let over = ok(&router, "make", json!({"media": "m9", "rolls": 3}));
    assert_eq!(over["status"], "asked", "{over}");
    assert!(!dir.join("shots/open.takes/001.mp4").exists());
    // Within it, they run one after another, and the media is the last.
    let made = ok(
        &router,
        "make",
        json!({"media": "m9", "rolls": 2, "wait": true}),
    );
    assert_eq!(made["status"], "made", "{made}");
    assert_eq!(made["takes"], json!([1, 2]));
    assert_eq!(made["take"], 2);
    assert_eq!(made["path"], "shots/open.takes/002.mp4");
    assert!(dir.join("shots/open.takes/001.mp4").is_file());
    assert!(dir.join("shots/open.takes/002.mp4").is_file());
    // The limit is spent: one more is asked for.
    let past = ok(&router, "make", json!({"media": "m9"}));
    assert_eq!(past["status"], "asked", "{past}");
}

#[test]
fn direct_solves_3d_launch_velocity_and_tracking_camera_scripts() {
    let dir = TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("project.kerf"),
        "kerf 1
project name=\"Director\"
sequence s1 rate=24 size=320x180 audio=48000
  track V1 video
    clip ball gen=mesh@1 at=0f dur=48f
      set kind=sphere width=0.14 height=0.14 length=0.14 color=#ff9933 x=-0.3 y=-0.1 z=0.0 physics=dynamic world_gravity=2.4 linear_drag=0.4
  track V2 video
    clip sun gen=light@1 at=0f dur=48f
      set kind=directional x=-0.4 y=-0.5 z=1
",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    router.set_permissions(Some(kerf_mcp::permissions::Permissions {
        mode: kerf_mcp::permissions::Mode::Auto,
        ..kerf_mcp::permissions::Permissions::default()
    }));

    // 1. Solve launch velocity so `ball` arrives at [0.22, -0.05, 0.25] at 1s (frame 24).
    let solved = ok(
        &router,
        "look",
        json!({"direct": {"clip": "ball", "target": [0.22, -0.05, 0.25], "at": "1s"}}),
    );
    assert!(
        solved["error"].as_f64().unwrap() < 1e-3,
        "director shooting error too high: {solved}"
    );
    let launch_script = solved["script"].as_str().unwrap();
    let applied = ok(&router, "edit", json!({"script": launch_script}));
    assert_eq!(applied["status"], "accepted", "{applied}");

    // Verify through the actual compositor that the ball lands at the requested target at 1s.
    let (_, doc) = router.runtime().get_document(false).unwrap();
    let project = kerf_lang::parse_document(&doc, kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    let comp = kerf_compose::Compositor::new(
        &project,
        kerf_model::Catalog::builtin(),
        &kerf_compose::ComposeOptions::default(),
    )
    .unwrap();
    let world = comp.in_depth(kerf_model::Rate::FPS_24.time_of(24));
    let ball = world.clips.iter().find(|c| c.clip == "ball").expect("ball");
    let center = |axis: usize| {
        let lo = ball
            .corners
            .iter()
            .map(|c| c[axis])
            .fold(f64::INFINITY, f64::min);
        let hi = ball
            .corners
            .iter()
            .map(|c| c[axis])
            .fold(f64::NEG_INFINITY, f64::max);
        (lo + hi) * 0.5
    };
    let aspect = 320.0 / 180.0;
    assert!(
        (center(0) / aspect - 0.22).abs() < 2e-3,
        "x landed at {}",
        center(0) / aspect
    );
    assert!(
        (center(1) - (-0.05)).abs() < 2e-3,
        "y landed at {}",
        center(1)
    );
    assert!((center(2) - 0.25).abs() < 2e-3, "z landed at {}", center(2));

    // 2. Plan a smooth SE(3) tracking camera following `ball` and apply its script.
    let cam = ok(
        &router,
        "look",
        json!({"direct": {"follow": "ball", "camera": "cam", "smoothing": 0.35, "every": 6}}),
    );
    let cam_script = cam["script"].as_str().unwrap();
    assert!(
        cam_script.contains("overwrite gen=camera@1"),
        "{cam_script}"
    );
    let cam_applied = ok(&router, "edit", json!({"script": cam_script}));
    assert_eq!(cam_applied["status"], "accepted", "{cam_applied}");
    assert_eq!(cam_applied["check"]["valid"], true, "{cam_applied}");
}

#[test]
fn match_grade_solves_cdl_via_dual_ad_and_applies_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    // Two identical multi-tone clips back-to-back: `ref_clip` (0..24f) has a strong warm CDL grade,
    // `raw_clip` (24..48f) is ungraded. `look({matchGrade})` solves a CDL for `raw_clip` to match
    // `ref_clip` via `kerf_kernel::dual::Dual` forward-mode AD and emits an executable `fx` script.
    std::fs::write(
        dir.path().join("project.kerf"),
        "kerf 1
project name=\"autograde\"
sequence s1 rate=24 size=320x180 audio=48000
  track V1 video
    clip ref_clip gen=shape@1 at=0f dur=24f
      set width=2 height=2 fill_kind=corners fill=#1e3a5f fill_2=#c86030 fill_3=#2a8050 fill_4=#d8c8a0
      fx kernel.fx@1 stdlib=\"grade.cdl\" p0=1.22 p1=0.96 p2=0.78 p3=0.05 p4=-0.02 p5=-0.03 p6=1.04 p7=1.25
    clip raw_clip gen=shape@1 at=24f dur=24f
      set width=2 height=2 fill_kind=corners fill=#1e3a5f fill_2=#c86030 fill_3=#2a8050 fill_4=#d8c8a0
",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    router.set_permissions(Some(kerf_mcp::permissions::Permissions {
        mode: kerf_mcp::permissions::Mode::Auto,
        ..kerf_mcp::permissions::Permissions::default()
    }));

    let matched = ok(
        &router,
        "look",
        json!({"matchGrade": {"clip": "raw_clip", "at": "36f", "targetAt": "12f"}}),
    );
    let before = matched["beforeRms"].as_f64().unwrap();
    let after = matched["afterRms"].as_f64().unwrap();
    assert!(
        before > 0.05,
        "expected distinct initial grade gap: {matched}"
    );
    assert!(
        after < 0.015,
        "expected Dual-AD auto-grade to converge tightly: {matched}"
    );
    let script = matched["script"].as_str().unwrap();
    assert!(
        script.starts_with("fx raw_clip add kernel.fx@1 stdlib=\"grade.cdl\" "),
        "{script}"
    );

    let applied = ok(&router, "edit", json!({"script": script}));
    assert_eq!(applied["status"], "accepted", "{applied}");
    assert_eq!(applied["check"]["valid"], true, "{applied}");

    // Render both graded clips via Compositor and confirm real pixel RMS matches tightly.
    let (_, doc) = router.runtime().get_document(false).unwrap();
    let project = kerf_lang::parse_document(&doc, kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    let comp = kerf_compose::Compositor::new(
        &project,
        kerf_model::Catalog::builtin(),
        &kerf_compose::ComposeOptions::default(),
    )
    .unwrap();
    let f_ref = comp.frame(kerf_model::Rate::FPS_24.time_of(12), 1.0);
    let f_new = comp.frame(kerf_model::Rate::FPS_24.time_of(36), 1.0);
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for (a, b) in f_ref
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(f_new.rgba.as_chunks::<4>().0.iter())
    {
        for ch in 0..3 {
            let d = (f64::from(a[ch]) - f64::from(b[ch])) / 255.0;
            sum_sq += d * d;
            count += 1;
        }
    }
    let pixel_rms = (sum_sq / count as f64).sqrt();
    assert!(
        pixel_rms < 0.02,
        "rendered auto-graded frame RMS too high: {pixel_rms:.4} (match output: {matched})"
    );
}

#[test]
fn look_flicker_separates_cuts_from_global_flicker_and_local_shimmer() {
    let dir = tempfile::tempdir().unwrap();
    // Two steady clips separated by a hard cut at frame 12: unrender's raw RMS spikes on the cut,
    // while Kerf's cut-aware TCSF & Lagrangian decomposition stays stable.
    std::fs::write(
        dir.path().join("project.kerf"),
        "kerf 1
project name=\"flicker_qc\"
sequence s1 rate=24 size=160x90 audio=48000
  track V1 video
    clip dark gen=shape@1 at=0f dur=12f
      set width=2 height=2 fill=#303030
    clip bright gen=shape@1 at=12f dur=12f
      set width=2 height=2 fill=#c8c8c8
",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    router.set_permissions(Some(kerf_mcp::permissions::Permissions {
        mode: kerf_mcp::permissions::Mode::Auto,
        ..kerf_mcp::permissions::Permissions::default()
    }));

    let manual = ok(&router, "look", json!({"help": "stability"}));
    assert_eq!(manual["topic"], "stability");

    let clean = ok(&router, "look", json!({"flicker": true}));
    let fl = &clean["flicker"];
    assert_eq!(
        fl["verdict"], "stable",
        "hard cut must not trigger flicker: {clean}"
    );
    assert_eq!(
        fl["cuts"],
        json!([12]),
        "editorial cut should be detected: {clean}"
    );
    assert!(
        fl["unrenderRmsU8"].as_f64().unwrap() > 15.0,
        "baseline unrender RMS should spike on hard cut: {clean}"
    );
    assert!(
        fl["tcsfRmsLstar"].as_f64().unwrap() < 0.05,
        "cut-aware TCSF should remain near zero: {clean}"
    );

    // Replace with a single oscillating brightness clip (global flicker at ~12 Hz).
    let applied = ok(
        &router,
        "edit",
        json!({
            "script": "delete bright\ntrim dark out to=24f\nfx dark add kernel.fx@1 stdlib=\"grade.exposure\" p0={0f:-0.6 1f:0.6 2f:-0.6 3f:0.6 4f:-0.6 5f:0.6 6f:-0.6 7f:0.6 8f:-0.6 9f:0.6 10f:-0.6 11f:0.6 12f:-0.6 13f:0.6 14f:-0.6 15f:0.6 16f:-0.6 17f:0.6 18f:-0.6 19f:0.6 20f:-0.6 21f:0.6 22f:-0.6 23f:0.6}"
        }),
    );
    assert_eq!(applied["status"], "accepted", "{applied}");

    let flick = ok(&router, "look", json!({"flicker": {"maxFrames": 24}}));
    let fl2 = &flick["flicker"];
    assert_eq!(
        fl2["verdict"], "global_flicker",
        "oscillating clip must be flagged as global_flicker: {flick}"
    );
    assert!(
        fl2["tcsfRmsLstar"].as_f64().unwrap() > 1.0,
        "expected strong TCSF flicker response: {flick}"
    );
    assert!(
        fl2["localShimmerLstar"].as_f64().unwrap() < 0.1,
        "uniform global flicker must have near-zero orthogonal local shimmer: {flick}"
    );

    // Animated grain on a steady frame has zero global drift but strong orthogonal local shimmer.
    let shimmer_edit = ok(
        &router,
        "edit",
        json!({
            "script": "fx dark remove kernel.fx\nfx dark add kernel.fx@1 stdlib=\"grade.film_grain\" p0=0.35 p1=1.0 p2=1.0"
        }),
    );
    assert_eq!(shimmer_edit["status"], "accepted", "{shimmer_edit}");
    let shim = ok(
        &router,
        "look",
        json!({"flicker": {"maxFrames": 16, "compensateCamera": false}}),
    );
    let fl3 = &shim["flicker"];
    assert_eq!(
        fl3["verdict"], "local_shimmer",
        "animated grain must be flagged as local_shimmer: {shim}"
    );
    assert!(fl3["localShimmerLstar"].as_f64().unwrap() > 1.25);

    // `flicker: false` beside `help` should be stripped cleanly.
    let help_with_false = ok(
        &router,
        "look",
        json!({"help": "stability", "flicker": false}),
    );
    assert_eq!(help_with_false["topic"], "stability");
}

#[test]
fn match_sensor_solves_psf_and_grain_and_closes_compositor_gap() {
    let dir = tempfile::tempdir().unwrap();
    // `ref_clip` (0..24f) simulates filmed footage: optical blur (sigma=1.5 px) +
    // sensor grain (`grade.film_grain`). `cg_clip` (24..48f) is clean synthetic CG of the same shape.
    std::fs::write(
        dir.path().join("project.kerf"),
        "kerf 1
project name=\"sensor_match\"
sequence s1 rate=24 size=320x240 audio=48000
  track V1 video
    clip bg_ref gen=shape@1 at=0f dur=24f
      set width=2 height=2 fill=#3c3c3c
    clip bg_cg gen=shape@1 at=24f dur=24f
      set width=2 height=2 fill=#3c3c3c
  track V2 video
    clip ref_clip gen=shape@1 at=0f dur=24f
      set width=0.55 height=0.85 rotation=12 fill=#c8c8c8
      fx kernel.fx@1 op=blur p0=1.5
      fx kernel.fx@1 stdlib=\"grade.film_grain\" p0=0.12 p1=1.0 p2=0.2
    clip cg_clip gen=shape@1 at=24f dur=24f
      set width=0.55 height=0.85 rotation=12 fill=#c8c8c8
",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    router.set_permissions(Some(kerf_mcp::permissions::Permissions {
        mode: kerf_mcp::permissions::Mode::Auto,
        ..kerf_mcp::permissions::Permissions::default()
    }));

    // Incompatible combination (`matchSensor` + `flicker`) must be rejected.
    let bad = error(
        &router,
        "look",
        json!({"matchSensor": {"clip": "cg_clip", "at": "36f", "targetAt": "12f"}, "flicker": true}),
    );
    assert_eq!(
        bad["code"], "INVALID_ARGUMENTS",
        "matchSensor + flicker must fail: {bad}"
    );

    // Apply grain to bg_ref as well so the full reference frame has camera sensor noise.
    let prep = ok(
        &router,
        "edit",
        json!({
            "script": "fx bg_ref add kernel.fx@1 stdlib=\"grade.film_grain\" p0=0.12 p1=1.0 p2=0.2"
        }),
    );
    assert_eq!(prep["status"], "accepted", "{prep}");

    let before = ok(
        &router,
        "look",
        json!({"matchSensor": {"clip": "cg_clip", "at": "36f", "targetAt": "12f"}}),
    );
    let script = before["script"].as_str().unwrap();
    assert!(
        script.contains("fx cg_clip add kernel.fx@1 op=blur p0="),
        "expected kernel.fx@1 op=blur in sensor match script: {before}"
    );
    assert!(
        script.contains("fx cg_clip add kernel.fx@1 stdlib=\"grade.film_grain\" p0="),
        "expected kernel.fx@1 stdlib=\"grade.film_grain\" in sensor match script: {before}"
    );
    let src_noise_before = before["source"]["lumaHighpassU8"].as_f64().unwrap();
    let dst_noise = before["targetFingerprint"]["lumaHighpassU8"]
        .as_f64()
        .unwrap();
    let src_psf_before = before["source"]["edge"]["psfSigmaPx"].as_f64().unwrap();
    let dst_psf = before["targetFingerprint"]["edge"]["psfSigmaPx"]
        .as_f64()
        .unwrap();
    assert!(
        dst_noise > src_noise_before + 2.0,
        "expected clear initial noise gap: {before}"
    );
    assert!(
        dst_psf > src_psf_before + 0.4,
        "expected clear initial PSF blur gap: {before}"
    );

    // Apply the solved optical + grain stack to both cg_clip and bg_cg (for full-frame sensor check).
    let bg_grain_line = script
        .lines()
        .find(|l| l.contains("grade.film_grain"))
        .unwrap()
        .replace("fx cg_clip ", "fx bg_cg ");
    let full_script = format!("{script}\n{bg_grain_line}");
    let applied = ok(&router, "edit", json!({"script": full_script}));
    assert_eq!(applied["status"], "accepted", "{applied}");

    let after = ok(
        &router,
        "look",
        json!({"matchSensor": {"clip": "cg_clip", "at": "36f", "targetAt": "12f"}}),
    );
    let src_noise_after = after["source"]["lumaHighpassU8"].as_f64().unwrap();
    let src_psf_after = after["source"]["edge"]["psfSigmaPx"].as_f64().unwrap();
    let noise_gap_before = (dst_noise - src_noise_before).abs();
    let noise_gap_after = (dst_noise - src_noise_after).abs();
    let psf_gap_before = (dst_psf - src_psf_before).abs();
    let psf_gap_after = (dst_psf - src_psf_after).abs();
    assert!(
        noise_gap_after < 0.35 * noise_gap_before,
        "noise gap must drop sharply after applying matchSensor script: before={noise_gap_before:.2}, after={noise_gap_after:.2}\n{after}"
    );
    assert!(
        psf_gap_after < 0.40 * psf_gap_before,
        "PSF blur gap must drop sharply after applying matchSensor script: before={psf_gap_before:.2}, after={psf_gap_after:.2}\n{after}"
    );

    // Matching a clip against itself with `stage: true` emits an empty script and reports `unchanged`.
    let noop = ok(
        &router,
        "look",
        json!({"matchSensor": {"clip": "ref_clip", "at": "12f", "targetAt": "12f", "stage": true}}),
    );
    assert_eq!(noop["script"], "");
    assert_eq!(noop["staged"]["status"], "unchanged", "{noop}");
}

#[test]
fn tools_tolerate_null_optional_fields_and_single_string_lists() {
    let directory = TempDir::new().unwrap();
    std::fs::write(
        directory.path().join("project.kerf"),
        "kerf 1\nproject name=\"Nulls\"\n\
         sequence s1 rate=24 size=64x64 audio=48000\n\
         \x20 track V1 video\n\
         \x20   clip g1 gen=solid@1 at=0f dur=24f\n",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(directory.path(), Some(&kerfd));
    // Explicit nulls on bool/Vec/Option fields should not fail deserialization.
    let doc = ok(
        &router,
        "look",
        json!({
            "media": null,
            "presets": null,
            "at": null,
            "transcript": null,
            "scopes": null,
            "proposal": null
        }),
    );
    assert!(doc["document"].as_str().is_some(), "{doc}");
    // Standalone checks (`effects`, `presets`) must ignore top-level null keys.
    let fx = ok(
        &router,
        "look",
        json!({"effects": "glow", "area": null, "media": null}),
    );
    assert!(fx.is_object(), "{fx}");
    let presets = ok(&router, "look", json!({"presets": true, "media": null}));
    assert!(presets.is_object(), "{presets}");
    // Single-string `at` coerces to a one-element list.
    let scope = ok(&router, "look", json!({"at": "0f", "scopes": true}));
    assert!(scope["readings"].is_array(), "{scope}");
    // `edit` accepts explicit nulls on unused optional fields and single-string `scopes`.
    let edited = ok(
        &router,
        "edit",
        json!({
            "script": "set g1 opacity=0.5",
            "extend": null,
            "revise": null,
            "bindings": null,
            "texts": null,
            "carry": null,
            "cast": null,
            "scopes": "0f"
        }),
    );
    assert_eq!(edited["status"], "awaiting_review", "{edited}");
    assert!(edited["scopes"].is_array(), "{edited}");
}

#[test]
#[ignore = "slow e2e: kerfd + proxy fit and trust video render"]
fn proxy_look_measures_coverage_refs_fits_and_writes_trust_video() {
    let dir = TempDir::new().unwrap();

    // Render a ground-truth binary matte video (`matte.mp4`) from a white box at the target car
    // pose via Kerf's own renderer so `proxy.fit` has to recover `(x, y, z, scale, rotate_y)`.
    let truth_doc = "kerf 1\n\
        project name=\"truth\"\n\
        media m_matte path=\"matte.mp4\" rate=16 dur=16f video=320x180\n  \
          render s1 {out} size=320x180 rate=16\n\
        sequence s1 rate=16 size=320x180 audio=48000\n  \
          track V1 video\n    \
            clip car gen=mesh@1 at=0f dur=16f\n      \
              set kind=box width=0.7 height=0.35 length=0.4 color=#ffffff x=0.14 y=-0.04 z=2.2 scale=1.12 rotate_y=18\n";
    let truth_proj = kerf_lang::parse_document(truth_doc, kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    let empty_gen = kerf_generate::Generator::read(&dir.path().join("no_models.json")).unwrap();
    let plan = kerf_engine::recipe::plan(&truth_proj, dir.path(), "m_matte", &empty_gen).unwrap();
    let made = kerf_engine::recipe::make(
        &truth_proj,
        dir.path(),
        &plan,
        &empty_gen,
        &kerf_engine::CancellationToken::new(),
        |_| {},
    )
    .unwrap();
    std::fs::copy(dir.path().join(&made.stored), dir.path().join("matte.mp4")).unwrap();

    // Project with coarsely misplaced car + orbiting camera so `refs` sees multiple viewpoints.
    std::fs::write(
        dir.path().join("project.kerf"),
        "kerf 1\n\
         project name=\"proxy-mcp\"\n\
         sequence s1 rate=16 size=320x180 audio=48000\n  \
           track V1 video\n    \
             clip floor gen=solid@1 at=0f dur=16f\n      \
               set color=#333333 three_d=true rotate_x=-86 y=0.65 z=3 scale=14\n  \
           track V2 video\n    \
             clip car gen=mesh@1 at=0f dur=16f\n      \
               set kind=box width=0.7 height=0.35 length=0.4 color=#cc3030 x=-0.10 y=0.12 z=3.0 scale=0.80 rotate_y=0\n",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    router.set_permissions(Some(kerf_mcp::permissions::Permissions {
        mode: kerf_mcp::permissions::Mode::Auto,
        ..kerf_mcp::permissions::Permissions::default()
    }));

    // 1. Novel-view coverage probe.
    let cov = ok(
        &router,
        "look",
        json!({"proxy": {"coverage": true, "focusDepth": 2.2}}),
    );
    assert_eq!(
        cov["coverage"]["views"].as_array().unwrap().len(),
        5,
        "{cov}"
    );
    assert!(
        cov["coverage"]["minCovered"].as_f64().unwrap() > 0.1,
        "{cov}"
    );

    // 2. Silhouette IoU before fitting.
    let sil = ok(
        &router,
        "look",
        json!({"proxy": {"matte": "matte.mp4", "clips": ["car"]}}),
    );
    let initial_iou = sil["silhouette"]["meanIou"].as_f64().unwrap();
    assert!(initial_iou < 0.35, "expected poor initial IoU: {sil}");

    // 3. Bilevel continuous pose/scale fit + apply emitted script.
    let fit = ok(
        &router,
        "look",
        json!({"proxy": {"fit": "car", "matte": "matte.mp4", "frames": 3}}),
    );
    let after_iou = fit["fit"]["after"]["meanIou"].as_f64().unwrap();
    assert!(
        after_iou > initial_iou + 0.45 && after_iou > 0.80,
        "bilevel fit should recover tight IoU: {fit}"
    );
    let script = fit["fit"]["script"].as_str().unwrap();
    let applied = ok(&router, "edit", json!({"script": script}));
    assert_eq!(applied["status"], "accepted", "{applied}");

    // 4. Submodular multi-view reference selection + recipeArgs formatting.
    let refs = ok(
        &router,
        "look",
        json!({"proxy": {"refs": 4, "clips": ["car"], "media": "footage/car.mp4"}}),
    );
    let frames = refs["refs"]["frames"].as_array().unwrap();
    assert_eq!(frames[0].as_i64(), Some(0), "{refs}");
    let recipe_args = refs["refs"]["recipeArgs"].as_str().unwrap();
    assert!(
        recipe_args.starts_with("first=footage/car.mp4@0f")
            && recipe_args.contains("ref=footage/car.mp4@"),
        "{recipe_args}"
    );

    // 5. Epistemic precision trust video generation.
    let trust = ok(
        &router,
        "look",
        json!({"proxy": {"matte": "matte.mp4", "clips": ["car"], "trustOut": "guides/trust.mp4"}}),
    );
    let trust_file = dir.path().join("guides/trust.mp4");
    assert!(trust_file.is_file(), "trust video not written: {trust}");
    assert!(
        std::fs::metadata(&trust_file).unwrap().len() > 200,
        "trust video unexpectedly tiny"
    );
    assert!(
        trust["trust"]["confirmedShare"].as_f64().unwrap() > 0.01,
        "{trust}"
    );
}

#[test]
fn direct_camera_path_anchors_frame0_and_cbf_separates_crossing_actors() {
    let dir = TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("project.kerf"),
        "kerf 1\n\
         project name=\"proxy-direct\"\n\
         sequence s1 rate=24 size=320x180 audio=48000\n  \
           track V1 video\n    \
             clip a1 gen=mesh@1 at=0f dur=24f\n      \
               set kind=tube width=0.3 height=0.8 length=0.3 x={0f:-0.5 24f:0.5} y=0 z=2.0\n  \
           track V2 video\n    \
             clip a2 gen=mesh@1 at=0f dur=24f\n      \
               set kind=tube width=0.3 height=0.8 length=0.3 x={0f:0.5 24f:-0.5} y=0 z=2.0\n  \
           track V3 video\n    \
             clip cam gen=camera@1 at=0f dur=24f\n      \
               set x=0.15 y=-0.1 z=0.4 pan=12 tilt=-5 roll=0 fov=42\n",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    router.set_permissions(Some(kerf_mcp::permissions::Permissions {
        mode: kerf_mcp::permissions::Mode::Auto,
        ..kerf_mcp::permissions::Permissions::default()
    }));

    // 1. Frame-0-anchored orbit camera path preserves exact Frame 0 pose.
    let cam = ok(
        &router,
        "look",
        json!({"direct": {"cameraPath": "orbit", "degrees": 60.0, "focusDepth": 2.0}}),
    );
    assert_eq!(cam["anchoredAtFrame0"], true, "{cam}");
    assert_eq!(cam["frame0Pose"]["x"], 0.15, "{cam}");
    assert_eq!(cam["frame0Pose"]["pan"], 12.0, "{cam}");
    let cam_script = cam["script"].as_str().unwrap();
    assert!(cam_script.contains("geodesic=true"), "{cam_script}");
    assert!(cam_script.contains("0f:0.15"), "{cam_script}");
    assert!(cam_script.contains("0f:12"), "{cam_script}");
    let cam_edit = ok(&router, "edit", json!({"script": cam_script}));
    assert_eq!(cam_edit["status"], "accepted", "{cam_edit}");
    assert_eq!(cam_edit["check"]["valid"], true, "{cam_edit}");

    // 2. CBF multi-actor collision avoidance eliminates crossing penetration while keeping Frame 0 locked.
    let sep = ok(
        &router,
        "look",
        json!({"direct": {"separate": ["a1", "a2"], "radius": 0.25, "margin": 0.05}}),
    );
    assert!(
        sep["minClearanceBefore"].as_f64().unwrap() < -0.35,
        "expected nominal crossing overlap: {sep}"
    );
    assert!(
        sep["minClearanceAfter"].as_f64().unwrap() >= -1e-3,
        "CBF must guarantee non-penetration: {sep}"
    );
    let sep_script = sep["script"].as_str().unwrap();
    assert!(
        sep_script.contains("0f:-0.5") && sep_script.contains("0f:0.5"),
        "{sep_script}"
    );
    let sep_edit = ok(&router, "edit", json!({"script": sep_script}));
    assert_eq!(sep_edit["status"], "accepted", "{sep_edit}");
    assert_eq!(sep_edit["check"]["valid"], true, "{sep_edit}");
}

#[test]
#[ignore = "slow e2e: kerfd + 3D proxy lift and track fit"]
fn proxy_lift_and_fit_track_sketch_moving_car_and_room_in_3d() {
    let dir = TempDir::new().unwrap();

    // Render a moving ground-truth white `kind=box` matte video (`moving_matte.mp4`).
    let truth_doc = "kerf 1\n\
        project name=\"dyn_matte\"\n\
        media m_matte path=\"moving_matte.mp4\" rate=16 dur=16f video=320x180\n  \
          render s1 {out} size=320x180 rate=16\n\
        sequence s1 rate=16 size=320x180 audio=48000\n  \
          track V1 video\n    \
            clip car gen=mesh@1 at=0f dur=16f\n      \
              set kind=box width=0.75 height=0.40 length=1.2 color=#ffffff x={0f:-0.32 15f:0.32} y=0.08 z={0f:2.6 15f:2.0} scale=1.0 rotate_y={0f:55 15f:75}\n";
    let truth_proj = kerf_lang::parse_document(truth_doc, kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    let empty_gen = kerf_generate::Generator::read(&dir.path().join("no_models.json")).unwrap();
    let plan = kerf_engine::recipe::plan(&truth_proj, dir.path(), "m_matte", &empty_gen).unwrap();
    let made = kerf_engine::recipe::make(
        &truth_proj,
        dir.path(),
        &plan,
        &empty_gen,
        &kerf_engine::CancellationToken::new(),
        |_| {},
    )
    .unwrap();
    std::fs::copy(
        dir.path().join(&made.stored),
        dir.path().join("moving_matte.mp4"),
    )
    .unwrap();

    // Project with 1-line `kind=box` enclosure + coarsely static `kind=box`.
    std::fs::write(
        dir.path().join("project.kerf"),
        "kerf 1\n\
         project name=\"coarse_sketch\"\n\
         sequence s1 rate=16 size=320x180 audio=48000\n  \
           track V1 video\n    \
             clip room gen=mesh@1 at=0f dur=16f\n      \
               set kind=box width=8 height=3.2 length=12 color=#445060 z=2.5\n  \
           track V2 video\n    \
             clip car gen=mesh@1 at=0f dur=16f\n      \
               set kind=box width=0.75 height=0.40 length=1.2 color=#cc3030 x=0.0 y=0.22 z=3.4 scale=0.78 rotate_y=40\n",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    router.set_permissions(Some(kerf_mcp::permissions::Permissions {
        mode: kerf_mcp::permissions::Mode::Auto,
        ..kerf_mcp::permissions::Permissions::default()
    }));

    // 1. 1-line `kind=box` maintains high novel-view 3D coverage across ±90° orbits.
    let cov = ok(
        &router,
        "look",
        json!({"proxy": {"coverage": true, "focusDepth": 2.5}}),
    );
    assert!(
        cov["coverage"]["minCovered"].as_f64().unwrap() > 0.70,
        "1-line kind=box should provide high multi-view coverage: {cov}"
    );

    // 2. Zero-model 2D->3D projective ray-ground lifting + apply script.
    let lifted = ok(
        &router,
        "look",
        json!({
            "proxy": {
                "lift": {
                    "clip": "car",
                    "groundY": 0.55,
                    "smooth": 4.0,
                    "points": [
                        {"frame": 0, "u": 0.32, "v": 0.68, "heightShare": 0.14},
                        {"frame": 5, "u": 0.44, "v": 0.70, "heightShare": 0.15},
                        {"frame": 10, "u": 0.56, "v": 0.73, "heightShare": 0.17},
                        {"frame": 15, "u": 0.68, "v": 0.76, "heightShare": 0.19}
                    ]
                }
            }
        }),
    );
    let lift_script = lifted["lift"]["script"].as_str().unwrap();
    assert!(lift_script.starts_with("set car x={"), "{lifted}");
    let lift_applied = ok(&router, "edit", json!({"script": lift_script}));
    assert_eq!(lift_applied["status"], "accepted", "{lift_applied}");

    // 3. Dynamic multi-knot Bilevel spline fitting refines moving car tightly to matte video.
    let fit = ok(
        &router,
        "look",
        json!({"proxy": {"fitTrack": "car", "matte": "moving_matte.mp4", "knots": 2, "frames": 4}}),
    );
    let after_iou = fit["fitTrack"]["after"]["meanIou"].as_f64().unwrap();
    assert!(
        after_iou > 0.75,
        "dynamic fitTrack should align moving car tightly (>0.75 IoU): {fit}"
    );
    let fit_script = fit["fitTrack"]["script"].as_str().unwrap();
    let fit_applied = ok(&router, "edit", json!({"script": fit_script}));
    assert_eq!(fit_applied["status"], "accepted", "{fit_applied}");
    assert_eq!(fit_applied["check"]["valid"], true, "{fit_applied}");
}

#[test]
#[ignore = "slow e2e: kerfd + footage horizon and auto-block solve"]
fn proxy_horizon_and_auto_block_sketch_from_footage_in_one_call() {
    if !ffmpeg_available() {
        return;
    }
    let dir = TempDir::new().unwrap();

    // Render a real synthetic footage video (bright room + moving red car) as `footage.mp4`.
    let footage_doc = "kerf 1\n\
        project name=\"footage_src\"\n\
        media m_src path=\"footage.mp4\" rate=16 dur=10f video=320x180\n  \
          render s1 {out} size=320x180 rate=16\n\
        sequence s1 rate=16 size=320x180 audio=48000\n  \
          track V1 video\n    \
            clip bg gen=solid@1 at=0f dur=10f\n      \
              set color=#d8dee8\n  \
          track V2 video\n    \
            clip curb_l gen=mesh@1 at=0f dur=10f\n      \
              set kind=box width=0.14 height=0.10 length=7.5 color=#26303d x=-0.95 y=0.52 z=4.0\n  \
          track V3 video\n    \
            clip curb_r gen=mesh@1 at=0f dur=10f\n      \
              set kind=box width=0.14 height=0.10 length=7.5 color=#26303d x=0.95 y=0.52 z=4.0\n  \
          track V4 video\n    \
            clip car gen=mesh@1 at=0f dur=10f\n      \
              set kind=box width=0.60 height=0.60 length=0.60 color=#d42420 x={0f:-0.28 9f:0.24} y=0.22 z={0f:2.5 9f:2.1} rotate_y={0f:65 9f:80}\n";
    let src_proj = kerf_lang::parse_document(footage_doc, kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    let empty_gen = kerf_generate::Generator::read(&dir.path().join("no_models.json")).unwrap();
    let plan = kerf_engine::recipe::plan(&src_proj, dir.path(), "m_src", &empty_gen).unwrap();
    let made = kerf_engine::recipe::make(
        &src_proj,
        dir.path(),
        &plan,
        &empty_gen,
        &kerf_engine::CancellationToken::new(),
        |_| {},
    )
    .unwrap();
    std::fs::copy(
        dir.path().join(&made.stored),
        dir.path().join("footage.mp4"),
    )
    .unwrap();

    // Fresh project containing ONLY the raw 2D footage (zero 3D proxy clips, zero matte files!).
    std::fs::write(
        dir.path().join("project.kerf"),
        "kerf 1\n\
         project name=\"raw_footage\"\n\
         media m1 path=\"footage.mp4\" rate=16 dur=10f video=320x180\n\
         sequence s1 rate=16 size=320x180 audio=48000\n  \
           track V1 video\n    \
             clip src media=m1 at=0f dur=10f\n",
    )
    .unwrap();

    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    router.set_permissions(Some(kerf_mcp::permissions::Permissions {
        mode: kerf_mcp::permissions::Mode::Auto,
        ..kerf_mcp::permissions::Permissions::default()
    }));

    // 1. Standalone projective horizon check on the raw 2D footage.
    let hz = ok(&router, "look", json!({"proxy": {"horizon": true}}));
    let hv = hz["horizon"]["v"].as_f64().unwrap();
    assert!(
        (hv - 0.50).abs() < 0.12,
        "raw footage horizon should lie near center: {hz}"
    );

    // 2. One-shot zero-model autoBlock: tracks car, writes matte+trust, lifts+fits 3D proxy, returns script!
    let ab = ok(
        &router,
        "look",
        json!({
            "proxy": {
                "autoBlock": {
                    "kind": "box",
                    "clip": "hero_car",
                    "box": [0.16, 0.42, 0.58, 0.78],
                    "groundY": 0.45,
                    "knots": 2,
                    "addRoom": true,
                    "matteOut": "guides/matte.mp4",
                    "trustOut": "guides/trust.mp4"
                }
            }
        }),
    );
    let block = &ab["autoBlock"];
    assert_eq!(block["trackedFrames"], 10, "{ab}");
    assert!(dir.path().join("guides/matte.mp4").is_file());
    assert!(dir.path().join("guides/trust.mp4").is_file());
    assert!(
        block["fit"]["after"]["meanIou"].as_f64().unwrap() > 0.65,
        "one-shot zero-model autoBlock should fit moving car cleanly: {ab}"
    );
    let script = block["script"].as_str().unwrap();
    let applied = ok(&router, "edit", json!({"script": script}));
    assert_eq!(applied["status"], "accepted", "{applied}");
    assert_eq!(applied["check"]["valid"], true, "{applied}");
}

/// Multi-turn `AgentSession` + real `KerfMcpRouter` + bundled `proxy-scene` skill end-to-end
/// verification: starts from raw 2D footage (zero 3D clips/metadata), inspects media, calls
/// zero-model `autoBlock`, applies the 3D proxy script, adds a Frame-0 anchored 20° camera orbit,
/// picks submodular multi-view references, and wires the `wan-vace` `spectral_rms` shot recipe.
#[test]
#[ignore = "slow e2e: full agent session autoblock + camera + spectral render"]
fn agent_session_autoblocks_raw_footage_orbits_camera_and_wires_spectral_render() {
    use kerf_providers::{
        AgentSession, LlmProvider, OpenAiApiMode, ProviderChunk, ProviderError, ProviderName,
        ProviderRequest,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    if !ffmpeg_available() {
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    // Create unseen 2D driving video (bright street + moving red sedan) and drop ONLY the MP4
    // into a fresh project with zero 3D proxies or matte files.
    let footage_doc = "kerf 1\n\
        project name=\"footage_src\"\n\
        media m_src path=\"footage.mp4\" rate=16 dur=10f video=320x180\n  \
          render s1 {out} size=320x180 rate=16\n\
        sequence s1 rate=16 size=320x180 audio=48000\n  \
          track V1 video\n    \
            clip bg gen=solid@1 at=0f dur=10f\n      \
              set color=#d8dee8\n  \
          track V2 video\n    \
            clip curb_l gen=mesh@1 at=0f dur=10f\n      \
              set kind=box width=0.14 height=0.10 length=7.5 color=#26303d x=-0.95 y=0.52 z=4.0\n  \
          track V3 video\n    \
            clip curb_r gen=mesh@1 at=0f dur=10f\n      \
              set kind=box width=0.14 height=0.10 length=7.5 color=#26303d x=0.95 y=0.52 z=4.0\n  \
          track V4 video\n    \
            clip car gen=mesh@1 at=0f dur=10f\n      \
              set kind=box width=0.60 height=0.60 length=0.60 color=#d42420 x={0f:-0.28 9f:0.24} y=0.22 z={0f:2.5 9f:2.1} rotate_y={0f:65 9f:80}\n";
    let src_proj = kerf_lang::parse_document(footage_doc, kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    let empty_gen = kerf_generate::Generator::read(&dir.path().join("no_models.json")).unwrap();
    let plan = kerf_engine::recipe::plan(&src_proj, dir.path(), "m_src", &empty_gen).unwrap();
    let made = kerf_engine::recipe::make(
        &src_proj,
        dir.path(),
        &plan,
        &empty_gen,
        &kerf_engine::CancellationToken::new(),
        |_| {},
    )
    .unwrap();
    std::fs::copy(
        dir.path().join(&made.stored),
        dir.path().join("footage.mp4"),
    )
    .unwrap();

    std::fs::write(
        dir.path().join("project.kerf"),
        "kerf 1\n\
         project name=\"AgentE2E\"\n\
         media m1 path=\"footage.mp4\" rate=16 dur=10f video=320x180\n\
         sequence s1 rate=16 size=320x180 audio=48000\n  \
           track V1 video\n    \
             clip src media=m1 at=0f dur=10f\n",
    )
    .unwrap();

    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    router.set_permissions(Some(kerf_mcp::permissions::Permissions {
        mode: kerf_mcp::permissions::Mode::Auto,
        ..kerf_mcp::permissions::Permissions::default()
    }));

    // Load bundled skills (including `proxy-scene`) and real MCP tools from the router.
    let empty_dirs: [&std::path::Path; 0] = [];
    let skills = kerf_skills::load_skills_with_bundled(&empty_dirs).unwrap();
    assert!(
        skills.iter().any(|s| s.name == "proxy-scene"),
        "bundled skills must include proxy-scene"
    );

    /// Reactive multi-turn agent driver: parses actual MCP tool results from `request.messages`
    /// and feeds what `solve` returned (`autoBlock`'s patch and files, `cameraPath`'s patch,
    /// `refs.recipeArgs`) into the `tx` calls that stage and accept it.
    struct ProxySceneAgent {
        turn: AtomicUsize,
    }

    fn last_tool_json(request: &ProviderRequest, tool_use_id: &str) -> Option<Value> {
        for msg in request.messages.iter().rev() {
            if let Some(arr) = msg["content"].as_array() {
                for block in arr {
                    if block["type"] == "tool_result" && block["tool_use_id"] == tool_use_id {
                        if let Some(s) = block["content"].as_str() {
                            return serde_json::from_str(s).ok();
                        }
                        if let Some(items) = block["content"].as_array() {
                            for item in items {
                                if let Some(s) = item["text"].as_str()
                                    && let Ok(v) = serde_json::from_str(s)
                                {
                                    return Some(v);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    impl LlmProvider for ProxySceneAgent {
        fn name(&self) -> ProviderName {
            ProviderName::Anthropic
        }
        fn default_model(&self) -> &'static str {
            "proxy-scene-harness"
        }
        fn stream(&self, request: &ProviderRequest) -> Result<Vec<ProviderChunk>, ProviderError> {
            assert!(
                request.system.contains("proxy-scene") && request.system.contains("autoBlock"),
                "system prompt must advertise proxy-scene autoBlock workflow"
            );
            let step = self.turn.fetch_add(1, Ordering::SeqCst);
            let use_tool = |id: &str, name: &str, input: Value| json!({"type": "tool_use", "id": id, "name": name, "input": input});
            let (stop_reason, content) = match step {
                0 => (
                    "tool_use",
                    vec![
                        use_tool("call_state", "observe", json!({"op": "state"})),
                        use_tool(
                            "call_media",
                            "observe",
                            json!({"op": "measure", "media": "m1"}),
                        ),
                        use_tool(
                            "call_autoblock",
                            "solve",
                            json!({
                                "proxy": {
                                    "autoBlock": {
                                        "kind": "box",
                                        "clip": "hero_car",
                                        "box": [0.16, 0.42, 0.58, 0.78],
                                        "groundY": 0.45,
                                        "knots": 2,
                                        "addRoom": true,
                                        "matteOut": "guides/matte.mp4",
                                        "trustOut": "guides/trust.mp4"
                                    }
                                }
                            }),
                        ),
                    ],
                ),
                // What `solve` found is staged as one transaction, with the files it wrote.
                1 => {
                    let state = last_tool_json(request, "call_state").expect("state JSON");
                    let ab =
                        last_tool_json(request, "call_autoblock").expect("autoBlock JSON result");
                    assert!(
                        ab["patch"][0]["script"].as_str().is_some(),
                        "autoBlock returned a patch: {ab}"
                    );
                    let attachments: Vec<Value> = ab["casArtifacts"]
                        .as_array()
                        .expect("autoBlock named the files it wrote")
                        .iter()
                        .map(|artifact| json!({"path": artifact["path"], "from": artifact["from"]}))
                        .collect();
                    (
                        "tool_use",
                        vec![use_tool(
                            "call_stage_proxy",
                            "tx",
                            // Staged by name, to be accepted in the next turn.
                            json!({
                                "baseRevision": state["revision"],
                                "mode": "stage",
                                "attachments": attachments,
                                "ops": ab["patch"],
                            }),
                        )],
                    )
                }
                2 => {
                    let staged = last_tool_json(request, "call_stage_proxy").expect("tx JSON");
                    (
                        "tool_use",
                        vec![
                            use_tool(
                                "call_accept_proxy",
                                "tx",
                                json!({
                                    "baseRevision": staged["revision"],
                                    "mode": "accept",
                                    "proposal": staged["proposal"],
                                }),
                            ),
                            use_tool(
                                "call_orbit",
                                "solve",
                                json!({
                                    "direct": {
                                        "cameraPath": "orbit",
                                        "degrees": 20.0,
                                        "focusDepth": 2.5
                                    }
                                }),
                            ),
                            use_tool(
                                "call_refs",
                                "solve",
                                json!({"proxy": {"refs": 3, "media": "footage.mp4"}}),
                            ),
                        ],
                    )
                }
                3 => {
                    let accepted =
                        last_tool_json(request, "call_accept_proxy").expect("accept JSON");
                    assert_eq!(accepted["status"], "accepted", "{accepted}");
                    let orbit = last_tool_json(request, "call_orbit").expect("orbit JSON");
                    let cam_script = orbit["patch"][0]["script"]
                        .as_str()
                        .expect("cameraPath script");
                    let refs = last_tool_json(request, "call_refs").expect("refs JSON");
                    let recipe_args = refs["metrics"]["refs"]["recipeArgs"]
                        .as_str()
                        .expect("refs recipeArgs");
                    assert!(
                        recipe_args.contains("first=footage.mp4@0f"),
                        "submodular refs must anchor Frame 0: {recipe_args}"
                    );
                    let final_script = format!(
                        "{cam_script}\n\
                         media add shot_orbit path=\"shots/orbit.mp4\" rate=16 dur=10f video=320x180\n\
                         step shot_orbit add render s1 {{clay.mp4}} size=320x180 rate=16 pass=clay\n\
                         step shot_orbit add generate model=wan-vace prompt=\"cinematic crimson car 20 degree orbit\" guide={{clay.mp4}} {recipe_args} guide_trust=guides/trust.mp4 trust_mode=spectral_rms seconds=0.625 seed=7"
                    );
                    (
                        "tool_use",
                        vec![use_tool(
                            "call_stage_final",
                            "tx",
                            json!({
                                "baseRevision": accepted["revision"],
                                "mode": "stage",
                                "ops": [{"op": "script", "script": final_script}],
                            }),
                        )],
                    )
                }
                4 => {
                    let staged = last_tool_json(request, "call_stage_final").expect("tx JSON");
                    (
                        "tool_use",
                        vec![use_tool(
                            "call_accept_final",
                            "tx",
                            json!({
                                "baseRevision": staged["revision"],
                                "mode": "accept",
                                "proposal": staged["proposal"],
                            }),
                        )],
                    )
                }
                _ => (
                    "end_turn",
                    vec![json!({
                        "type": "text",
                        "text": "Fitted an authored 3D proxy to the footage via zero-model autoBlock, added Frame-0 anchored 20-degree orbit camera, and wired wan-vace spectral_rms render steps."
                    })],
                ),
            };
            Ok(vec![ProviderChunk::MessageEnd {
                stop_reason: stop_reason.to_owned(),
                content,
            }])
        }
    }

    let mut session = AgentSession::from_provider(
        Box::new(ProxySceneAgent {
            turn: AtomicUsize::new(0),
        }),
        None,
        None,
        skills,
        router.agent_tools(),
        8,
        OpenAiApiMode::Chat,
        None,
    );

    let outcome = session
        .run("Take footage.mp4, sketch a 3D car proxy without external models, orbit the camera 20 degrees, and wire a wan-vace spectral_rms neural render.")
        .expect("AgentSession completed multi-turn proxy-scene workflow");

    assert!(outcome.contains("spectral_rms"), "{outcome}");
    assert!(dir.path().join("guides/matte.mp4").is_file());
    assert!(dir.path().join("guides/trust.mp4").is_file());

    // Verify the committed project.kerf contains the auto-blocked 3D proxy, geodesic Frame-0
    // orbit camera, clay pass, Frame-0 anchor, guide_trust, and trust_mode=spectral_rms.
    let doc = std::fs::read_to_string(dir.path().join("project.kerf")).unwrap();
    assert!(doc.contains("kind=box"), "{doc}");
    assert!(doc.contains("kind=box"), "{doc}");
    assert!(doc.contains("geodesic=true"), "{doc}");
    assert!(doc.contains("pass=clay"), "{doc}");
    assert!(doc.contains("first=footage.mp4@0f"), "{doc}");
    assert!(doc.contains("guide_trust=guides/trust.mp4"), "{doc}");
    assert!(doc.contains("trust_mode=spectral_rms"), "{doc}");
}

#[test]
fn reynolds_adjoint_gradient_matches_fd_and_solves_7dof_pose() {
    use kerf_engine::analysis::adjoint_fit::{
        eval_reynolds_adjoint, fit_rigid_adjoint, pose_mesh_7dof, AdjointCamera, LocalMesh,
        RigidFitOptions, RigidPose7, TargetSdf,
    };

    // 1. Mechanical mathematical invariant: analytical Reynolds-Transport boundary-integral gradient
    //    matches central finite differences across translations, scale, pitch, yaw, and roll.
    let local_box = LocalMesh::proxy("box", 0.9, 1.4, 0.6).unwrap();
    let cam = AdjointCamera::resting(160, 120, 39.597_75);
    let gt_pose = RigidPose7 {
        x: 0.10,
        y: 0.04,
        z: 1.4,
        scale: 1.15,
        rotate_x: 24.0,
        rotate_y: -30.0,
        rotation: 20.0,
    };
    let (gt_w, gt_j) = pose_mesh_7dof(&local_box, 0.55, cam.aspect(), gt_pose);
    let empty_sdf = TargetSdf::from_mask(&kerf_engine::analysis::proxy::BinaryMask {
        width: 160,
        height: 120,
        fg: vec![false; 160 * 120],
    });
    let gt_mask =
        eval_reynolds_adjoint(&gt_w, &gt_j, 7, &local_box.triangles, &cam, &empty_sdf).mask;
    let target_sdf = TargetSdf::from_mask(&gt_mask);

    let probe = RigidPose7 {
        x: -0.04,
        y: -0.05,
        z: 1.85,
        scale: 0.90,
        rotate_x: 5.0,
        rotate_y: -5.0,
        rotation: -5.0,
    };
    let (pw, pj) = pose_mesh_7dof(&local_box, 0.55, cam.aspect(), probe);
    let analytic = eval_reynolds_adjoint(&pw, &pj, 7, &local_box.triangles, &cam, &target_sdf).grad;
    let eps = [0.015, 0.015, 0.04, 0.03, 2.0, 2.0, 2.0];
    let mut fd = [0.0f64; 7];
    let base_arr = probe.to_array();
    for k in 0..7 {
        let mut p_hi = base_arr;
        let mut p_lo = base_arr;
        p_hi[k] += eps[k];
        p_lo[k] -= eps[k];
        let (wh, jh) = pose_mesh_7dof(&local_box, 0.55, cam.aspect(), RigidPose7::from_array(p_hi));
        let (wl, jl) = pose_mesh_7dof(&local_box, 0.55, cam.aspect(), RigidPose7::from_array(p_lo));
        let eh = eval_reynolds_adjoint(&wh, &jh, 7, &local_box.triangles, &cam, &target_sdf).energy;
        let el = eval_reynolds_adjoint(&wl, &jl, 7, &local_box.triangles, &cam, &target_sdf).energy;
        fd[k] = (eh - el) / (2.0 * eps[k]);
    }
    let dot: f64 = analytic.iter().zip(&fd).map(|(a, b)| a * b).sum();
    let na: f64 = analytic.iter().map(|a| a * a).sum::<f64>().sqrt();
    let nb: f64 = fd.iter().map(|b| b * b).sum::<f64>().sqrt();
    let cos_sim = dot / (na * nb).max(1e-12);
    assert!(
        cos_sim > 0.92,
        "Reynolds boundary-integral gradient must align with central FD (cos={cos_sim:.4}, analytic={analytic:?}, fd={fd:?})"
    );

    // 2. 7-DoF rigid fit recovers tilted+rolled 3D pose accurately and beats 5-DoF no-tilt fit.
    let fit_7 = fit_rigid_adjoint(
        &local_box,
        &cam,
        &target_sdf,
        &RigidFitOptions {
            clip_id: "c_tilt",
            clip_height: 0.55,
            init: probe,
            iterations: 60,
            allow_tilt_roll: true,
        },
    );
    let fit_5 = fit_rigid_adjoint(
        &local_box,
        &cam,
        &target_sdf,
        &RigidFitOptions {
            clip_id: "c_tilt",
            clip_height: 0.55,
            init: probe,
            iterations: 60,
            allow_tilt_roll: false,
        },
    );
    assert!(
        fit_7.after.iou > fit_7.before.iou + 0.35 && fit_7.after.iou > 0.85,
        "7-DoF Reynolds fit must accurately align tilted/rolled pose (before={:.3}, after={:.3})",
        fit_7.before.iou,
        fit_7.after.iou
    );
    assert!(
        fit_7.after.iou > fit_5.after.iou + 0.04,
        "7-DoF tilt+roll fit ({:.3}) must outperform 5-DoF no-tilt fit ({:.3}) on tilted silhouette",
        fit_7.after.iou,
        fit_5.after.iou
    );
}

#[test]
fn adjoint_4d_direct_fit_multi_yaw_censored_crop_and_kpb_bundle() {
    use kerf_engine::analysis::adjoint_fit::{
        fit_rigid_adjoint, pose_mesh_7dof, AdjointCamera, BorderCensor, LocalMesh, RigidFitOptions,
        RigidPose7, TargetSdf,
    };
    use kerf_engine::analysis::proxy::BinaryMask;
    use kerf_engine::render::still::read_multipass_bundle;

    // 1. Multi-yaw basin rescue + projective gauge fixing on a thin triangular sail initialized
    //    edge-on (90 deg off). Without 8-way yaw screening, edge-on local minima trap IoU < 0.2.
    let sail_pts: [[f64; 3]; 6] = [
        [-0.02, 0.0, 0.0],
        [-0.02, -1.0, 0.0],
        [-0.02, -0.05, 0.55],
        [0.02, 0.0, 0.0],
        [0.02, -1.0, 0.0],
        [0.02, -0.05, 0.55],
    ];
    let sail_tris: [[u32; 3]; 8] = [
        [0, 1, 2],
        [3, 5, 4],
        [0, 3, 4],
        [0, 4, 1],
        [1, 4, 5],
        [1, 5, 2],
        [2, 5, 3],
        [2, 3, 0],
    ];
    let mesh = LocalMesh::from_kerf_tris(&sail_pts, &sail_tris).unwrap();
    let cam = AdjointCamera::resting(160, 96, 40.0);
    let gt = RigidPose7 {
        x: 0.08,
        y: -0.04,
        z: 2.1,
        scale: 1.05,
        rotate_x: 0.0,
        rotate_y: 82.0,
        rotation: 0.0,
    };
    let (gt_w, gt_j) = pose_mesh_7dof(&mesh, 0.55, cam.aspect(), gt);
    let dummy = TargetSdf::from_mask(&BinaryMask {
        width: 160,
        height: 96,
        fg: vec![false; 160 * 96],
    });
    let gt_mask = kerf_engine::analysis::adjoint_fit::eval_reynolds_adjoint(
        &gt_w,
        &gt_j,
        7,
        &mesh.triangles,
        &cam,
        &dummy,
    )
    .mask;
    let target = TargetSdf::from_mask(&gt_mask);
    let edge_on_init = RigidPose7 {
        x: 0.05,
        y: -0.02,
        z: 2.0,
        scale: 1.0,
        rotate_x: 0.0,
        rotate_y: 0.0, // edge-on!
        rotation: 0.0,
    };
    let res = fit_rigid_adjoint(
        &mesh,
        &cam,
        &target,
        &RigidFitOptions {
            clip_id: "sail1",
            clip_height: 0.55,
            init: edge_on_init,
            iterations: 40,
            allow_tilt_roll: true,
        },
    );
    assert!(
        res.after.iou > 0.72 && res.after.iou > res.before.iou + 0.35,
        "8-way multi-yaw basin search must rescue edge-on sail (before={:.3}, after={:.3}, pose={:?})",
        res.before.iou,
        res.after.iou,
        res.pose
    );
    assert!(
        res.pose.scale < 2.2 && res.pose.z < 5.0,
        "gauge fixing must prevent (z, scale) runaway: {:?}",
        res.pose
    );

    // 2. Right-censored bottom-cropped medium shot detection & anthropometric upper-body init.
    let mut cropped = BinaryMask {
        width: 160,
        height: 96,
        fg: vec![false; 160 * 96],
    };
    for y in 16..96 {
        for x in 60..104 {
            cropped.fg[y * 160 + x] = true;
        }
    }
    let censor = BorderCensor::from_mask(&cropped);
    assert!(
        censor.bottom && !censor.top,
        "expected bottom crop: {censor:?}"
    );

    // 3. Relocated `look(fit=...)` 4D adjoint fit and `render(bundle=...)` single-batch `.kpb` bundle.
    let dir = TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("project.kerf"),
        concat!(
            "kerf 1\n",
            "project name=\"adjoint_4d\"\n",
            "sequence s1 rate=16 size=320x192\n",
            "  track V_bg video\n",
            "    clip bg gen=solid@1 at=0f dur=9f\n",
            "      set color=#182028\n",
            "  track V_src video\n",
            "    clip actor_src gen=mesh@1 at=0f dur=9f\n",
            "      set kind=box height=0.65 color=#e08030 x={0f:-0.12 8f:0.12} y=0.05 z=1.9\n",
        ),
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));

    let edit_res = ok(
        &router,
        "edit",
        json!({
            "script": concat!(
                "track add V_3d video\n",
                "overwrite gen=mesh@1 at=0f dur=9f on=V_3d as=col1\n",
                "set col1 kind=box height=0.55 x=0.0 y=0.0 z=2.5\n",
            )
        }),
    );
    let prop_id = edit_res["proposal"].as_str().unwrap().to_owned();

    // Relocated `look(fit=...)` runs 7-DoF rigid adjoint fitting on the proposed clip.
    let fit_res = ok(
        &router,
        "look",
        json!({
            "proposal": prop_id,
            "fit": {
                "clip": "col1",
                "box": [0.28, 0.20, 0.56, 0.78],
                "at": "0f",
                "iterations": 20
            }
        }),
    );
    assert_eq!(fit_res["fit"]["clip"], json!("col1"), "{fit_res}");
    assert!(
        fit_res["fit"]["script"]
            .as_str()
            .unwrap()
            .starts_with("set col1 "),
        "{fit_res}"
    );

    // Single-pass lossless KPB1 G-buffer bundle on the proposed 4D scene via `render(bundle=...)`.
    let bun_res = ok(
        &router,
        "render",
        json!({
            "proposal": prop_id,
            "bundle": {
                "out": "assets/passes.kpb",
                "width": 160,
                "height": 96,
                "fps": 16,
                "frames": 5
            }
        }),
    );
    assert_eq!(bun_res["bundle"]["frames"], json!(5), "{bun_res}");
    let kpb = read_multipass_bundle(&dir.path().join("assets/passes.kpb")).unwrap();
    assert_eq!(kpb.passes.len(), 5);
}

#[test]
fn adjoint_proxy_lod_preserves_rigid_fit_accuracy() {
    use kerf_engine::analysis::adjoint_fit::{
        eval_reynolds_adjoint, fit_rigid_adjoint, pose_mesh_7dof, AdjointCamera, LocalMesh,
        RigidFitOptions, RigidPose7, TargetSdf,
    };
    use kerf_engine::analysis::proxy::BinaryMask;

    let cam = AdjointCamera::resting(160, 96, 40.0);
    let dummy = TargetSdf::from_mask(&BinaryMask {
        width: 160,
        height: 96,
        fg: vec![false; 160 * 96],
    });

    // Rossignac-Borrel Proxy LOD decimation preserves rigid fitting accuracy on high-poly meshes.
    let (segs, rings) = (44usize, 36usize);
    let mut pts = Vec::with_capacity((segs + 1) * (rings + 1));
    let mut tris = Vec::with_capacity(segs * rings * 2);
    for r in 0..=rings {
        let phi = std::f64::consts::PI * (r as f64) / (rings as f64);
        let (sp, cp) = phi.sin_cos();
        for s in 0..=segs {
            let theta = std::f64::consts::TAU * (s as f64) / (segs as f64);
            let (st, ct) = theta.sin_cos();
            pts.push([0.65 * sp * ct, -0.40 * cp, 0.28 * sp * st]);
        }
    }
    let stride = (segs + 1) as u32;
    for r in 0..rings as u32 {
        for s in 0..segs as u32 {
            let a = r * stride + s;
            let b = a + stride;
            if r > 0 {
                tris.push([a, b, a + 1]);
            }
            if r + 1 < rings as u32 {
                tris.push([a + 1, b, b + 1]);
            }
        }
    }
    let hi_mesh = LocalMesh::from_kerf_tris(&pts, &tris).unwrap();
    assert!(
        hi_mesh.triangles.len() > 2500,
        "expected >2500 tris before LOD, got {}",
        hi_mesh.triangles.len()
    );
    let lod = hi_mesh.decimate_for_fit(1800);
    assert!(
        lod.triangles.len() <= 1800 && !lod.triangles.is_empty(),
        "proxy LOD must decimate cleanly to <=1800 tris, got {}",
        lod.triangles.len()
    );
    let gt_r = RigidPose7 {
        x: 0.10,
        y: -0.05,
        z: 1.9,
        scale: 1.0,
        rotate_x: 0.0,
        rotate_y: 18.0,
        rotation: 0.0,
    };
    let (rw, rj) = pose_mesh_7dof(&hi_mesh, 0.5, cam.aspect(), gt_r);
    let r_mask = eval_reynolds_adjoint(&rw, &rj, 7, &hi_mesh.triangles, &cam, &dummy).mask;
    let r_fit = fit_rigid_adjoint(
        &hi_mesh,
        &cam,
        &TargetSdf::from_mask(&r_mask),
        &RigidFitOptions {
            clip_id: "hi_blob",
            clip_height: 0.5,
            init: RigidPose7 {
                x: -0.04,
                y: 0.04,
                z: 2.1,
                scale: 0.9,
                rotate_x: 0.0,
                rotate_y: 0.0,
                rotation: 0.0,
            },
            iterations: 35,
            allow_tilt_roll: false,
        },
    );
    assert!(
        r_fit.after.iou > 0.85,
        "LOD-accelerated rigid adjoint fit must reach >0.85 IoU (got {:.3})",
        r_fit.after.iou
    );
}

#[test]
fn moving_camera_pgl3_homography_and_interior_flow_adjoint() {
    use kerf_engine::analysis::adjoint_fit::{
        fit_rigid_adjoint_with_interior, pose_mesh_7dof, rasterize_zbuf, AdjointCamera, LocalMesh,
        RigidFitOptions, RigidPose7, TargetSdf,
    };
    use kerf_engine::analysis::homography_motion::{compute_motion_envelope, MotionBackgroundMode};
    use kerf_engine::analysis::interior_flow::{
        eval_interior_motion_adjoint, InteriorMotionPair, InteriorPrevState,
    };
    use kerf_engine::analysis::proxy::BinaryMask;

    // 1. Track 5A: PGL(3) homography stabilization collapses moving-camera border MAD while
    //    preserving the moving foreground subject (zero ML).
    let (w, h) = (160usize, 100usize);
    let mut frames = Vec::with_capacity(9);
    for f in 0..9usize {
        let pan_x = (f as f64 - 4.0) * 3.5;
        let pan_y = (f as f64 - 4.0) * 1.2;
        let subj_cx = 65.0 + (f as f64) * 4.5;
        let mut rgba = vec![255u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let wx = x as f64 + pan_x;
                let wy = y as f64 + pan_y;
                let off = (y * w + x) * 4;
                if (x as f64 - subj_cx).abs() < 12.0 && (y as f64 - 52.0).abs() < 16.0 {
                    rgba[off] = 240;
                    rgba[off + 1] = 60;
                    rgba[off + 2] = 40;
                } else {
                    rgba[off] = (110.0
                        + 60.0 * (wx * 0.21).sin() * (wy * 0.19).cos()
                        + 35.0 * (wx * 0.08 + wy * 0.13).sin())
                    .clamp(20.0, 235.0) as u8;
                    rgba[off + 1] =
                        (115.0 + 55.0 * (wx * 0.17 - wy * 0.23).cos() + 30.0 * (wx * 0.11).sin())
                            .clamp(20.0, 235.0) as u8;
                    rgba[off + 2] =
                        (120.0 + 50.0 * (wx * 0.25 + wy * 0.15).sin()).clamp(20.0, 235.0) as u8;
                }
            }
        }
        frames.push((w, h, rgba));
    }
    let me = compute_motion_envelope(&frames, [0.30, 0.30, 0.72, 0.75])
        .expect("panning camera should stabilize via PGL(3) homography");
    assert_eq!(me.mode, MotionBackgroundMode::HomographyCompensated);
    assert!(me.raw_border_mad > 12.0);
    assert!(
        me.comp_border_mad < 4.5,
        "homography must quiet border MAD, got {:.2}",
        me.comp_border_mad
    );

    // Helper: render local-space non-periodic textured 3D mesh + binary mask.
    let render_textured = |local_mesh: &LocalMesh,
                           world_verts: &[[f64; 3]],
                           cam: &AdjointCamera|
     -> (Vec<f32>, BinaryMask) {
        let (cw, ch) = (cam.width, cam.height);
        let proj: Vec<Option<[f64; 3]>> = world_verts.iter().map(|&p| cam.project(p)).collect();
        let mut zbuf = vec![f64::INFINITY; cw * ch];
        let mut luma = vec![0.12f32; cw * ch];
        let mut fg = vec![false; cw * ch];
        let local_albedo = |p: [f64; 3]| -> f32 {
            let ramp = 0.50 + 0.22 * (p[0] * 3.2 + 0.4).sin() + 0.14 * (p[1] * 2.7 - 0.3).cos();
            let spot1 = (-((p[0] - 0.14).powi(2) + (p[1] - 0.16).powi(2) + (p[2] + 0.22).powi(2))
                / (0.14 * 0.14))
                .exp();
            let spot2 = (-((p[0] + 0.16).powi(2) + (p[1] + 0.18).powi(2) + (p[2] + 0.20).powi(2))
                / (0.15 * 0.15))
                .exp();
            let band = (-((p[1] - 0.02 + 0.25 * p[0]).powi(2)) / (0.09 * 0.09)).exp();
            (ramp + 0.34 * spot1 - 0.32 * spot2 + 0.18 * band).clamp(0.12, 0.94) as f32
        };
        for &[ia, ib, ic] in &local_mesh.triangles {
            let (va, vb, vc) = (ia as usize, ib as usize, ic as usize);
            let (Some(a), Some(b), Some(c)) = (proj[va], proj[vb], proj[vc]) else {
                continue;
            };
            let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if area.abs() < 1e-6 {
                continue;
            }
            let inv_area = 1.0 / area;
            let min_x = a[0].min(b[0]).min(c[0]).floor().max(0.0) as usize;
            let max_x = a[0].max(b[0]).max(c[0]).ceil().min((cw - 1) as f64) as usize;
            let min_y = a[1].min(b[1]).min(c[1]).floor().max(0.0) as usize;
            let max_y = a[1].max(b[1]).max(c[1]).ceil().min((ch - 1) as f64) as usize;
            if min_x > max_x || min_y > max_y {
                continue;
            }
            let (iz0, iz1, iz2) = (1.0 / a[2], 1.0 / b[2], 1.0 / c[2]);
            for py in min_y..=max_y {
                for px in min_x..=max_x {
                    let (sx, sy) = (px as f64 + 0.5, py as f64 + 0.5);
                    let w0 = ((c[0] - b[0]) * (sy - b[1]) - (c[1] - b[1]) * (sx - b[0])) * inv_area;
                    let w1 = ((a[0] - c[0]) * (sy - c[1]) - (a[1] - c[1]) * (sx - c[0])) * inv_area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
                        let iz = w0 * iz0 + w1 * iz1 + w2 * iz2;
                        if iz > 1e-9 {
                            let z = 1.0 / iz;
                            let idx = py * cw + px;
                            if z < zbuf[idx] {
                                zbuf[idx] = z;
                                fg[idx] = true;
                                let (pw0, pw1, pw2) = (w0 * iz0 / iz, w1 * iz1 / iz, w2 * iz2 / iz);
                                let lp = [
                                    pw0 * local_mesh.points[va][0]
                                        + pw1 * local_mesh.points[vb][0]
                                        + pw2 * local_mesh.points[vc][0],
                                    pw0 * local_mesh.points[va][1]
                                        + pw1 * local_mesh.points[vb][1]
                                        + pw2 * local_mesh.points[vc][1],
                                    pw0 * local_mesh.points[va][2]
                                        + pw1 * local_mesh.points[vb][2]
                                        + pw2 * local_mesh.points[vc][2],
                                ];
                                luma[idx] = local_albedo(lp);
                            }
                        }
                    }
                }
            }
        }
        (
            luma,
            BinaryMask {
                width: cw,
                height: ch,
                fg,
            },
        )
    };

    // 2. Track 5B: Moving `gen=camera@1` evaluated via `Compositor::camera_at(at)` locks a
    //    world-stationary 3D object's true world X across pan + dolly.
    let doc = "kerf 1\n\
        project name=\"cam4d\"\n\
        sequence s1 rate=24 size=320x180 audio=48000\n  \
          track V_cam video\n    \
            clip cam1 gen=camera@1 at=0f dur=12f\n      \
              set fov=40.0 pan={0f:0.0 11f:12.0} x={0f:0.0 11f:-0.10}\n";
    let proj = kerf_lang::parse_document(doc, kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    let drawer = kerf_engine::render::still::drawer(&proj, None).unwrap();
    let cam0 = AdjointCamera::from_scene_camera(
        drawer.camera_at(kerf_model::Time::ZERO).unwrap(),
        160,
        90,
    );
    let cam1 = AdjointCamera::from_scene_camera(
        drawer
            .camera_at(proj.sequences[0].rate.time_of(11))
            .unwrap(),
        160,
        90,
    );
    let box_mesh = LocalMesh::proxy("box", 0.6, 0.8, 0.5).unwrap();
    let gt_box = RigidPose7 {
        x: 0.06,
        y: 0.02,
        z: 1.50,
        scale: 1.0,
        rotate_x: 0.0,
        rotate_y: 22.0,
        rotation: 0.0,
    };
    let (wb0, _) = pose_mesh_7dof(&box_mesh, 0.55, cam0.aspect(), gt_box);
    let (_, mb1) = render_textured(&box_mesh, &wb0, &cam1);
    let tb1 = TargetSdf::from_mask(&mb1);
    let wrong_static = fit_rigid_adjoint_with_interior(
        &box_mesh,
        &cam0,
        &tb1,
        &RigidFitOptions {
            clip_id: "b",
            clip_height: 0.55,
            init: gt_box,
            iterations: 45,
            allow_tilt_roll: false,
        },
        None,
    );
    let exact_moving = fit_rigid_adjoint_with_interior(
        &box_mesh,
        &cam1,
        &tb1,
        &RigidFitOptions {
            clip_id: "b",
            clip_height: 0.55,
            init: RigidPose7 { x: -0.05, ..gt_box },
            iterations: 50,
            allow_tilt_roll: false,
        },
        None,
    );
    assert!((wrong_static.pose.x - gt_box.x).abs() > 0.15);
    assert!(
        (exact_moving.pose.x - gt_box.x).abs() < 0.04,
        "moving camera must recover world X, got {:.3}",
        exact_moving.pose.x
    );

    // 3. Track 7: Visible-surface material-point pullback adjoint FD exactness (`cos > 0.995`),
    //    +28 deg silhouette-invariant textured cylinder spin (`err < 4 deg`), and `mask_iou=1.0`
    //    self-occluding interior arm swing recovery.
    let cam = AdjointCamera::resting(140, 100, 40.0);
    let cyl_mesh = LocalMesh::proxy("cylinder", 0.70, 0.85, 0.70).unwrap();
    let p0 = RigidPose7 {
        x: 0.0,
        y: 0.0,
        z: 1.4,
        scale: 1.0,
        rotate_x: 0.0,
        rotate_y: 0.0,
        rotation: 0.0,
    };
    let p1_gt = RigidPose7 {
        rotate_y: 28.0,
        ..p0
    };
    let (wc0, _) = pose_mesh_7dof(&cyl_mesh, 0.55, cam.aspect(), p0);
    let (wc1, _) = pose_mesh_7dof(&cyl_mesh, 0.55, cam.aspect(), p1_gt);
    let (lc0, mc0) = render_textured(&cyl_mesh, &wc0, &cam);
    let (lc1, mc1) = render_textured(&cyl_mesh, &wc1, &cam);
    let tc1 = TargetSdf::from_mask(&mc1);
    let cyl_pair = InteriorMotionPair::build(&lc0, &lc1, mc0.fg.clone(), 140, 100).unwrap();
    let cyl_int = InteriorPrevState::build(&wc0, &cyl_mesh.triangles, &cam, &cyl_pair, 0.25, 0.06);

    // 3A. Exact analytical vs central FD cosine check across all 7 DoFs.
    let test_p = RigidPose7 {
        rotate_y: 12.0,
        ..p0
    };
    let (wt, jt) = pose_mesh_7dof(&cyl_mesh, 0.55, cam.aspect(), test_p);
    let zt = rasterize_zbuf(&wt, &cyl_mesh.triangles, &cam);
    let ana = eval_interior_motion_adjoint(&cyl_int, &wt, &jt, 7, &cam, &zt);
    let eps = [1e-4, 1e-4, 1e-4, 1e-4, 1e-2, 1e-2, 1e-2];
    let base_arr = test_p.to_array();
    let mut fd = [0.0f64; 7];
    for k in 0..7 {
        let (mut pa, mut pb) = (base_arr, base_arr);
        pa[k] += eps[k];
        pb[k] -= eps[k];
        let (wa, ja) = pose_mesh_7dof(&cyl_mesh, 0.55, cam.aspect(), RigidPose7::from_array(pa));
        let (wb, jb) = pose_mesh_7dof(&cyl_mesh, 0.55, cam.aspect(), RigidPose7::from_array(pb));
        let ea = eval_interior_motion_adjoint(&cyl_int, &wa, &ja, 7, &cam, &zt).energy;
        let eb = eval_interior_motion_adjoint(&cyl_int, &wb, &jb, 7, &cam, &zt).energy;
        fd[k] = (ea - eb) / (2.0 * eps[k]);
    }
    let dot: f64 = (0..7).map(|k| ana.grad[k] * fd[k]).sum();
    let na = (0..7).map(|k| ana.grad[k].powi(2)).sum::<f64>().sqrt();
    let nf = (0..7).map(|k| fd[k].powi(2)).sum::<f64>().sqrt();
    let cos = dot / (na * nf).max(1e-12);
    assert!(
        cos > 0.995,
        "interior adjoint FD cosine must exceed 0.995, got {cos}"
    );

    // 3B. Silhouette-invariant +28 deg spin recovery.
    let sil_only = fit_rigid_adjoint_with_interior(
        &cyl_mesh,
        &cam,
        &tc1,
        &RigidFitOptions {
            clip_id: "cyl",
            clip_height: 0.55,
            init: p0,
            iterations: 60,
            allow_tilt_roll: false,
        },
        None,
    );
    let with_int = fit_rigid_adjoint_with_interior(
        &cyl_mesh,
        &cam,
        &tc1,
        &RigidFitOptions {
            clip_id: "cyl",
            clip_height: 0.55,
            init: p0,
            iterations: 60,
            allow_tilt_roll: false,
        },
        Some(&cyl_int),
    );
    assert!((sil_only.pose.rotate_y - 28.0).abs() > 20.0);
    assert!(
        (with_int.pose.rotate_y - 28.0).abs() < 4.0,
        "Track 7 must recover +28 deg spin, got {:.2}",
        with_int.pose.rotate_y
    );
}

/// Writes a bar with a cage of three handles (top, middle, bottom) as a skinned `.glb` has
/// one: 0.16 wide, 0.6 tall and 0.1 deep in glTF's axes, in rings a bend can show between.
fn cage_bar_glb(path: &Path) {
    const RINGS: usize = 25;
    let anchors = [0.25f32, 0.0, -0.25];
    let (mut positions, mut joints, mut weights) = (Vec::new(), Vec::new(), Vec::new());
    for ring in 0..RINGS {
        let y = 0.3 - 0.6 * ring as f32 / (RINGS - 1) as f32;
        // Each handle's hold falls off to nothing at the next one, and the three sum to one.
        let hold = anchors.map(|anchor| (1.0 - (y - anchor).abs() / 0.25).max(0.0));
        let hold = [
            if y > 0.25 { 1.0 } else { hold[0] },
            hold[1],
            if y < -0.25 { 1.0 } else { hold[2] },
        ];
        for (x, z) in [
            (-0.08f32, -0.05f32),
            (0.08, -0.05),
            (0.08, 0.05),
            (-0.08, 0.05),
        ] {
            positions.extend([x, y, z]);
            joints.extend([0u16, 1, 2, 0]);
            weights.extend([hold[0], hold[1], hold[2], 0.0]);
        }
    }
    let mut indices: Vec<u16> = Vec::new();
    for ring in 0..RINGS - 1 {
        for side in 0..4 {
            let (a, b) = ((4 * ring + side) as u16, (4 * ring + (side + 1) % 4) as u16);
            indices.extend([a, b, a + 4, b, b + 4, a + 4]);
        }
    }
    let last = (4 * (RINGS - 1)) as u16;
    indices.extend([0, 2, 1, 0, 3, 2]);
    indices.extend([last, last + 1, last + 2, last, last + 2, last + 3]);
    let binds: Vec<f32> = anchors
        .iter()
        .flat_map(|anchor| {
            let mut bind = [0.0f32; 16];
            (bind[0], bind[5], bind[10], bind[15]) = (1.0, 1.0, 1.0, 1.0);
            bind[13] = -anchor;
            bind
        })
        .collect();

    let mut binary: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut view = |bytes: Vec<u8>| {
        views.push(json!({"buffer": 0, "byteOffset": binary.len(), "byteLength": bytes.len()}));
        binary.extend(bytes);
        binary.resize(binary.len().next_multiple_of(4), 0);
    };
    let floats = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let shorts = |values: &[u16]| values.iter().flat_map(|v| v.to_le_bytes()).collect();
    view(floats(&positions));
    view(shorts(&indices));
    view(shorts(&joints));
    view(floats(&weights));
    view(floats(&binds));
    let corners = positions.len() / 3;
    world_glb(
        path,
        &json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 1, 2, 3]}],
            "nodes": [
                {"name": "handle_0_top", "translation": [0.0, anchors[0], 0.0]},
                {"name": "handle_1_mid"},
                {"name": "handle_2_bottom", "translation": [0.0, anchors[2], 0.0]},
                {"name": "bar", "mesh": 0, "skin": 0},
            ],
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 0, "JOINTS_0": 2, "WEIGHTS_0": 3},
                "indices": 1,
            }]}],
            "skins": [{"joints": [0, 1, 2], "inverseBindMatrices": 4}],
            "buffers": [{"byteLength": binary.len()}],
            "bufferViews": views,
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": corners, "type": "VEC3",
                    "min": [-0.08, -0.3, -0.05], "max": [0.08, 0.3, 0.05]},
                {"bufferView": 1, "componentType": 5123, "count": indices.len(), "type": "SCALAR"},
                {"bufferView": 2, "componentType": 5123, "count": corners, "type": "VEC4"},
                {"bufferView": 3, "componentType": 5126, "count": corners, "type": "VEC4"},
                {"bufferView": 4, "componentType": 5126, "count": 3, "type": "MAT4"},
            ],
        }),
        &binary,
    );
}

/// The silhouette of everything `project` draws on frame `frame`, at the sequence's own size.
fn drawn_silhouette(
    project: &kerf_model::Project,
    frame: i64,
) -> kerf_engine::analysis::proxy::BinaryMask {
    let compositor = kerf_compose::Compositor::new(
        project,
        kerf_model::Catalog::builtin(),
        &kerf_compose::ComposeOptions {
            pass: kerf_compose::Pass::Ids,
            hard_edges: true,
            ..kerf_compose::ComposeOptions::default()
        },
    )
    .unwrap();
    let at = project.sequences[0].rate.time_of(frame);
    kerf_engine::analysis::proxy::BinaryMask::from_ids(&compositor.frame(at, 1.0), &[])
}

/// The fit bends a mesh as the renderer does: the silhouette of the corners the fit places
/// for a pose and `handles` is the one the compositor draws of the clip that has them, where
/// the handles' turns are within a half turn of each other and where one is past it (which
/// is where a blend of turns has to say which way round it goes).
#[test]
fn a_cage_the_fit_bends_draws_the_silhouette_the_renderer_draws() {
    use kerf_engine::analysis::adjoint_fit::{
        eval_reynolds_adjoint, local_mesh_from_glb, AdjointCamera, RigidPose7, TargetSdf,
    };
    use kerf_engine::analysis::cage_fit::{pose_mesh_cage, HandleDelta};
    use kerf_engine::analysis::proxy::{score_masks, BinaryMask};

    let dir = TempDir::new().unwrap();
    let glb = dir.path().join("bar.glb");
    cage_bar_glb(&glb);
    let (mesh, why_not) = local_mesh_from_glb(&glb).unwrap();
    assert_eq!(why_not, None);
    let pose = RigidPose7 {
        x: 0.06,
        y: -0.03,
        z: 0.6,
        scale: 1.1,
        rotate_x: 8.0,
        rotate_y: 24.0,
        rotation: -6.0,
    };
    let cases = [
        (
            "0:0.05,-0.02,0.03,10,-15,40;2:-0.02,0.01,0,-5,20,-25",
            [
                HandleDelta {
                    by: [0.05, -0.02, 0.03],
                    turn: [10.0, -15.0, 40.0],
                },
                HandleDelta::default(),
                HandleDelta {
                    by: [-0.02, 0.01, 0.0],
                    turn: [-5.0, 20.0, -25.0],
                },
            ],
        ),
        (
            "0:0.02,0,0,0,0,200;1:0,0,0,0,0,10",
            [
                HandleDelta {
                    by: [0.02, 0.0, 0.0],
                    turn: [0.0, 0.0, 200.0],
                },
                HandleDelta {
                    by: [0.0; 3],
                    turn: [0.0, 0.0, 10.0],
                },
                HandleDelta::default(),
            ],
        ),
    ];
    for (text, handles) in cases {
        let doc = format!(
            concat!(
                "kerf 1\n",
                "project name=\"bent\"\n",
                "sequence s1 rate=16 size=960x540 audio=48000\n",
                "  track V1 video\n",
                "    clip bar gen=mesh@1 at=0f dur=2f\n",
                "      set file=\"{}\" height=0.7 unlit=true three_d=true x=0.06 y=-0.03 z=0.6",
                " scale=1.1 rotate_x=8 rotate_y=24 rotation=-6 handles=\"{}\"\n",
            ),
            glb.display(),
            text
        );
        let project = kerf_lang::parse_document(&doc, kerf_model::Catalog::builtin())
            .unwrap()
            .project;
        let drawn = drawn_silhouette(&project, 0);
        let drawer = kerf_engine::render::still::drawer(&project, None).unwrap();
        let cam = AdjointCamera::from_scene_camera(
            drawer.camera_at(kerf_model::Time::ZERO).unwrap(),
            drawn.width,
            drawn.height,
        );
        let (world, jac) = pose_mesh_cage(&mesh, 0.7, cam.aspect(), pose, &handles);
        let nothing = TargetSdf::from_mask(&BinaryMask {
            width: drawn.width,
            height: drawn.height,
            fg: vec![false; drawn.width * drawn.height],
        });
        let placed = eval_reynolds_adjoint(&world, &jac, 25, &mesh.triangles, &cam, &nothing).mask;
        let score = score_masks(&placed, &drawn);
        assert!(
            score.iou >= 0.99,
            "handles `{text}`: the fit's corners and the renderer's part at IoU {:.4}",
            score.iou
        );
    }
}

/// `look(fit)` with `cage: true` on a clip whose file has a cage bends the mesh to a matte
/// the pose alone cannot reach: its script sets `handles` on whole frames beside the pose,
/// `edit` takes it, and the clip then drawn is closer to the matte, in silhouette and in
/// picture, than the clip the rigid fit's script leaves. Unasked, or asked not to, the fit
/// is the rigid one.
#[test]
#[ignore = "slow e2e: kerfd + skinned mesh cage fitting"]
fn look_fit_with_cage_bends_a_skinned_clip_closer_to_its_matte_than_the_pose_alone() {
    let dir = TempDir::new().unwrap();
    let glb = dir.path().join("bar.glb");
    cage_bar_glb(&glb);
    let matte = dir.path().join("matte.mp4");

    // The matte: the bar bending and turning over nine frames, drawn by the renderer.
    let truth_doc = format!(
        concat!(
            "kerf 1\n",
            "project name=\"truth\"\n",
            "media m_matte path=\"matte.mp4\" rate=16 dur=9f video=320x180\n",
            "  render s1 {{out}} size=320x180 rate=16\n",
            "sequence s1 rate=16 size=320x180 audio=48000\n",
            "  track V1 video\n",
            "    clip bar gen=mesh@1 at=0f dur=9f\n",
            "      set file=\"{}\" height=0.7 unlit=true three_d=true x={{0f:0 8f:0.04}} y=0 z=0.5",
            " rotate_y={{0f:0 8f:12}}",
            " handles={{0f:0:0,0,0,0,0,0;2:0,0,0,0,0,0 8f:0:0.04,0,0,0,0,45;2:0,0,0,0,0,-20}}\n",
        ),
        glb.display()
    );
    let truth = kerf_lang::parse_document(&truth_doc, kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    let no_models = kerf_generate::Generator::read(&dir.path().join("no_models.json")).unwrap();
    let plan = kerf_engine::recipe::plan(&truth, dir.path(), "m_matte", &no_models).unwrap();
    let made = kerf_engine::recipe::make(
        &truth,
        dir.path(),
        &plan,
        &no_models,
        &kerf_engine::CancellationToken::new(),
        |_| {},
    )
    .unwrap();
    std::fs::copy(dir.path().join(&made.stored), &matte).unwrap();

    // The clip to fit: the same bar at rest over the matte as its plate.
    std::fs::write(
        dir.path().join("project.kerf"),
        format!(
            concat!(
                "kerf 1\n",
                "project name=\"cage-mcp\"\n",
                "media footage path=\"{}\" rate=16 dur=9f video=320x180\n",
                "sequence s1 rate=16 size=320x180 audio=48000\n",
                "  track V0 video\n",
                "    clip plate media=footage src=0f at=0f dur=9f\n",
                "  track V1 video\n",
                "    clip bar gen=mesh@1 at=0f dur=9f\n",
                "      set file=\"{}\" height=0.7 unlit=true three_d=true x=0 y=0 z=0.5\n",
            ),
            matte.display(),
            glb.display()
        ),
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    router.set_permissions(Some(kerf_mcp::permissions::Permissions {
        mode: kerf_mcp::permissions::Mode::Auto,
        ..kerf_mcp::permissions::Permissions::default()
    }));

    let fit = |cage: Option<bool>| {
        let mut asked = json!({
            "clip": "bar", "matte": "matte.mp4", "from": "0f", "to": "8f", "keyframes": 4,
        });
        if let Some(cage) = cage {
            asked["cage"] = json!(cage);
        }
        let mut found = ok(&router, "look", json!({"fit": asked}))["fit"].clone();
        found.as_object_mut().unwrap().remove("elapsedMs");
        found
    };
    let rigid = fit(None);
    assert_eq!(
        fit(Some(false)),
        rigid,
        "asked not to, the fit is the rigid one"
    );
    assert!(rigid.get("cage").is_none(), "{rigid}");
    assert!(
        !rigid["script"].as_str().unwrap().contains("handles"),
        "{rigid}"
    );

    let caged = fit(Some(true));
    assert_eq!(caged["cage"]["fitted"], json!(true), "{caged}");
    assert_eq!(
        caged["cage"]["handles"],
        json!(["handle_0_top", "handle_1_mid", "handle_2_bottom"]),
        "{caged}"
    );
    // The bend has no rigid motion left in it: the pose holds that.
    assert!(
        caged["cage"]["residual"]["moved"].as_f64().unwrap() < 1e-9,
        "{caged}"
    );
    assert!(
        caged["cage"]["residual"]["turned"].as_f64().unwrap() < 1e-9,
        "{caged}"
    );
    // Its keyframes are on whole frames, and the script keys the pose and the handles there.
    let frames: Vec<f64> = caged["keyframes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|key| key["atSecs"].as_f64().unwrap() * 16.0)
        .collect();
    assert_eq!(frames, [0.0, 3.0, 5.0, 8.0], "{caged}");
    let script = caged["script"].as_str().unwrap();
    assert!(
        script.contains(" handles={0f:0:") && script.contains(" 3f:0:"),
        "{script}"
    );
    assert!(
        script.contains(" x={0f:") && script.contains(" 5f:"),
        "{script}"
    );
    assert!(
        caged["keyframes"][3]["handles"]
            .as_str()
            .unwrap()
            .starts_with("0:"),
        "{caged}"
    );

    // Each script applied, the clip is drawn and held against the matte and the truth.
    let truth_picture = kerf_compose::Compositor::new(
        &truth,
        kerf_model::Catalog::builtin(),
        &kerf_compose::ComposeOptions::default(),
    )
    .unwrap();
    let drawn = |script: &str| {
        let applied = ok(&router, "edit", json!({"script": script}));
        assert_eq!(applied["status"], "accepted", "{applied}");
        let against = ok(
            &router,
            "look",
            json!({"proxy": {"matte": "matte.mp4", "clips": ["bar"]}}),
        );
        let saved = std::fs::read_to_string(dir.path().join("project.kerf")).unwrap();
        let mut project = kerf_lang::parse_document(&saved, kerf_model::Catalog::builtin())
            .unwrap()
            .project;
        project.sequences[0].tracks[0].clips[0].enabled = false;
        let picture = kerf_compose::Compositor::new(
            &project,
            kerf_model::Catalog::builtin(),
            &kerf_compose::ComposeOptions::default(),
        )
        .unwrap();
        let mut psnr = 0.0;
        for frame in 0..9 {
            let at = truth.sequences[0].rate.time_of(frame);
            let (ours, theirs) = (picture.frame(at, 1.0), truth_picture.frame(at, 1.0));
            let squared: f64 = ours
                .rgba
                .iter()
                .zip(&theirs.rgba)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                .sum();
            let mean = (squared / ours.rgba.len() as f64).max(1e-9);
            psnr += 10.0 * (255.0f64 * 255.0 / mean).log10() / 9.0;
        }
        (
            against["silhouette"]["meanIou"].as_f64().unwrap(),
            against["silhouette"]["minIou"].as_f64().unwrap(),
            psnr,
        )
    };
    let (rigid_iou, rigid_worst, rigid_psnr) = drawn(rigid["script"].as_str().unwrap());
    let (caged_iou, caged_worst, caged_psnr) = drawn(script);
    assert!(
        caged_iou > rigid_iou + 0.05 && caged_worst > rigid_worst + 0.05 && caged_iou > 0.93,
        "silhouette: rigid {rigid_iou:.4} (worst {rigid_worst:.4}), \
         with its cage {caged_iou:.4} (worst {caged_worst:.4})"
    );
    assert!(
        caged_psnr > rigid_psnr + 1.0,
        "picture: rigid {rigid_psnr:.2} dB, with its cage {caged_psnr:.2} dB"
    );
}

/// A clip with no cage to bend is fitted with `cage` as it is without: the same keyframes,
/// every number of every pose the same to the bit, the same script, and the reason said.
#[test]
fn a_clip_with_no_cage_is_fitted_with_cage_asked_exactly_as_without() {
    use kerf_engine::analysis::adjoint_fit::{
        fit_clip_cage_4d, fit_clip_rigid_4d, ClipRigid4dSpec, VideoTargetSource,
    };

    // A box moving over a dark ground, and a box to fit to it by the picture alone. Four
    // keyframes over nine frames fall between frames, where the rigid fit takes them.
    let doc = concat!(
        "kerf 1\n",
        "project name=\"no-cage\"\n",
        "sequence s1 rate=16 size=320x180 audio=48000\n",
        "  track V0 video\n",
        "    clip ground gen=solid@1 at=0f dur=9f\n",
        "      set color=#182028\n",
        "  track V1 video\n",
        "    clip actor gen=mesh@1 at=0f dur=9f\n",
        "      set kind=box height=0.6 color=#e08030 x={0f:-0.1 8f:0.1} y=0.05 z=1.9\n",
        "  track V2 video\n",
        "    clip crate gen=mesh@1 at=0f dur=9f\n",
        "      set kind=box height=0.55 x=0 y=0 z=2.4\n",
    );
    let project = kerf_lang::parse_document(doc, kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    let rate = project.sequences[0].rate;
    let spec = ClipRigid4dSpec {
        clip_id: "crate",
        source: VideoTargetSource::DirectBox {
            bbox: [0.2, 0.15, 0.8, 0.85],
            inside: &[],
            outside: &[],
        },
        from: rate.time_of(0),
        to: rate.time_of(8),
        keyframes: 4,
        allow_tilt_roll: true,
        iterations: 12,
    };
    let rigid = fit_clip_rigid_4d(&project, None, &spec).unwrap();
    let asked = fit_clip_cage_4d(&project, None, &spec).unwrap();
    assert_eq!(
        asked.no_cage.as_deref(),
        Some("the clip draws a built-in shape, which has no cage")
    );
    assert!(asked.handles.is_empty() && asked.gauge.is_empty());
    assert_eq!(asked.fit.script, rigid.script);
    assert_eq!(asked.fit.keyframes.len(), rigid.keyframes.len());
    for (with, without) in asked.fit.keyframes.iter().zip(&rigid.keyframes) {
        assert_eq!(with.at_secs.to_bits(), without.at_secs.to_bits());
        assert_eq!(
            with.pose.to_array().map(f64::to_bits),
            without.pose.to_array().map(f64::to_bits)
        );
        assert_eq!(with.after.iou.to_bits(), without.after.iou.to_bits());
    }
}

#[test]
fn render_bundle_clean_plate_and_look_track_camera_zero_model() {
    use kerf_engine::render::still::read_multipass_bundle;

    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../../target/debug/kerfd{}",
        std::env::consts::EXE_SUFFIX
    ));
    let open_doc = |doc: &str| -> (TempDir, KerfMcpRouter) {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("project.kerf"), doc).unwrap();
        let router = router_on(dir.path(), Some(&kerfd));
        (dir, router)
    };

    // 1. Track 10: `render.bundle` with `cleanPlate: true` erases a moving subject from `"bg"`
    //    and appends a 1-channel `"mask"` pass while keeping untouched exterior pixels bit-exact.
    let cp_doc = concat!(
        "kerf 1\n",
        "project name=\"clean_plate_mcp\"\n",
        "sequence s1 rate=24 size=240x144 audio=48000\n",
        "  track V_bg video\n",
        "    clip bg gen=solid@1 at=0f dur=16f\n",
        "      set color=#3a5572\n",
        "  track V_subj video\n",
        "    clip subj gen=shape@1 at=0f dur=16f\n",
        "      set kind=ellipse width=0.18 height=0.30 fill=#e64422 x={0f:-0.16 15f:0.16} y=0.05\n",
        "  track V_3d video\n",
        "    clip m1 gen=mesh@1 at=0f dur=16f\n",
        "      set kind=box width=0.22 height=0.28 length=0.22 x={0f:-0.16 15f:0.16} y=0.05 z=2.2\n",
    );
    let (dir_cp, router_cp) = open_doc(cp_doc);
    let raw_out = ok(
        &router_cp,
        "render",
        json!({
            "bundle": {
                "out": "passes/raw.kpb",
                "passes": ["clay", "ids"],
                "width": 160,
                "height": 96,
                "fps": 16,
                "frames": 7,
                "includeBg": true,
                "cleanPlate": false
            }
        }),
    );
    assert_eq!(raw_out["bundle"]["passes"], json!(["clay", "ids", "bg"]));
    let cp_out = ok(
        &router_cp,
        "render",
        json!({
            "bundle": {
                "out": "passes/clean.kpb",
                "passes": ["clay", "ids"],
                "width": 160,
                "height": 96,
                "fps": 16,
                "frames": 7,
                "cleanPlate": true
            }
        }),
    );
    assert_eq!(
        cp_out["bundle"]["passes"],
        json!(["clay", "ids", "bg", "mask"]),
        "cleanPlate=true must emit both bg and mask passes: {cp_out}"
    );
    let ghost_red = cp_out["bundle"]["cleanPlateGhostReduction"]
        .as_f64()
        .expect("cleanPlateGhostReduction present");
    assert!(
        ghost_red > 0.85,
        "expected ghost_reduction_ratio > 0.85, got {ghost_red}"
    );

    let raw_kpb = read_multipass_bundle(&dir_cp.path().join("passes/raw.kpb")).unwrap();
    let cln_kpb = read_multipass_bundle(&dir_cp.path().join("passes/clean.kpb")).unwrap();
    let raw_bg = raw_kpb.passes.iter().find(|p| p.name == "bg").unwrap();
    let cln_bg = cln_kpb.passes.iter().find(|p| p.name == "bg").unwrap();
    let cln_mask = cln_kpb.passes.iter().find(|p| p.name == "mask").unwrap();
    assert_eq!((cln_mask.channels, cln_mask.bytes_per_channel), (1, 1));
    let masked_px = cln_mask.data.iter().filter(|&&v| v > 0).count();
    assert!(masked_px > 400, "mask must capture moving subject pixels");

    // Bright red subject pixels (`R - B > 80`) present in raw `bg` must vanish in clean `bg`.
    let count_red = |rgb: &[u8]| -> usize {
        rgb.as_chunks::<3>()
            .0
            .iter()
            .filter(|px| i32::from(px[0]) - i32::from(px[2]) > 80)
            .count()
    };
    let raw_red = count_red(&raw_bg.data);
    let cln_red = count_red(&cln_bg.data);
    assert!(
        raw_red > 1_000,
        "sanity: raw bg has red subject ({raw_red})"
    );
    assert!(
        cln_red < raw_red / 20,
        "clean plate must erase red subject ghosts: raw={raw_red}, clean={cln_red}"
    );
    // Top-left untouched background corner must remain bit-exact verbatim.
    assert_eq!(&raw_bg.data[0..30], &cln_bg.data[0..30]);

    // 2. Track 11: `look.trackCamera` recovers both PureRotation and ParallaxSe3 trajectories
    //    via GRIC model selection and emits a valid `.kerf` edit script.
    let make_scene = |cam_set: &str| -> String {
        let mut s = String::from(
            "kerf 1\nproject name=\"cam_mcp\"\nsequence s1 rate=24 size=480x270 audio=48000\n  track V_bg video\n    clip bg gen=solid@1 at=0f dur=24f\n      set color=#223344\n",
        );
        let props: [(&str, &str, f64, f64, f64, f64, &str); 12] = [
            ("b1", "box", -0.75, -0.45, 2.0, 0.22, "#e05544"),
            ("b2", "tube", 0.05, -0.42, 2.4, 0.24, "#44cc77"),
            ("b3", "box", 0.72, -0.38, 1.9, 0.22, "#eeaa33"),
            ("b4", "box", -0.82, 0.32, 2.8, 0.26, "#5588ee"),
            ("b5", "tube", -0.25, 0.38, 1.7, 0.20, "#dd55bb"),
            ("b6", "box", 0.35, 0.34, 3.1, 0.28, "#44ddee"),
            ("b7", "box", 0.85, 0.30, 2.2, 0.22, "#bbdd44"),
            ("b8", "tube", -0.48, -0.05, 3.6, 0.30, "#ff7744"),
            ("b9", "box", 0.48, -0.08, 1.8, 0.18, "#8866ee"),
            ("b10", "box", -0.10, 0.08, 3.9, 0.32, "#ee6688"),
            ("b11", "box", -1.10, -0.10, 2.5, 0.26, "#77dd99"),
            ("b12", "tube", 1.10, -0.12, 2.6, 0.26, "#ffbb66"),
        ];
        for (i, (id, kind, x, y, z, h, col)) in props.iter().enumerate() {
            s.push_str(&format!(
                "  track V{i} video\n    clip {id} gen=mesh@1 at=0f dur=24f\n      set kind={kind} width={h} height={h} length={h} x={x} y={y} z={z} color={col} rotate_y={}\n",
                (i as i32 * 29) % 90
            ));
        }
        s.push_str(&format!(
            "  track V_cam_gt video\n    clip cam_gt gen=camera@1 at=0f dur=24f\n      set {cam_set}\n"
        ));
        s
    };

    // 2a. Pure rotation (pan 0->14, tilt 0->-6)
    let rot_doc = make_scene("fov=40 x=0 y=0 z=0 pan={0f:0 23f:14} tilt={0f:0 23f:-6} roll=0");
    let (_dir_rot, router_rot) = open_doc(&rot_doc);
    let rot_res = ok(
        &router_rot,
        "look",
        json!({
            "trackCamera": {
                "maxFrames": 10,
                "fov": 40.0,
                "track": "V_cam_est",
                "clip": "cam_est"
            }
        }),
    );
    let tc_rot = &rot_res["trackCamera"];
    assert_eq!(tc_rot["regime"], "pure_rotation", "{tc_rot}");
    let kfs_rot = tc_rot["keyframes"].as_array().unwrap();
    let last_rot = kfs_rot.last().unwrap();
    let pan_rot = last_rot["pan"].as_f64().unwrap();
    let tilt_rot = last_rot["tilt"].as_f64().unwrap();
    assert!(
        (pan_rot - 14.0).abs() < 1.5,
        "expected pure-rotation pan near 14 deg, got {pan_rot}"
    );
    assert!(
        (tilt_rot + 6.0).abs() < 1.2,
        "expected pure-rotation tilt near -6 deg, got {tilt_rot}"
    );
    assert!(
        tc_rot["meanReprojPx"].as_f64().unwrap() < 0.8,
        "expected tight sub-pixel reprojection: {tc_rot}"
    );
    let rot_script = tc_rot["script"].as_str().unwrap();
    assert!(rot_script.contains("gen=camera@1") && rot_script.contains("geodesic=true"));
    let applied_rot = ok(&router_rot, "edit", json!({"script": rot_script}));
    assert_eq!(applied_rot["check"]["valid"], true, "{applied_rot}");

    // 2b. Parallax SE(3) dolly + truck + orbit (x: 0->0.35, z: 0->0.22, pan: 0->-10)
    let par_doc = make_scene(
        "fov=40 x={0f:0 23f:0.35} y=0 z={0f:0 23f:0.22} pan={0f:0 23f:-10} tilt=0 roll=0",
    );
    let (_dir_par, router_par) = open_doc(&par_doc);
    let par_res = ok(
        &router_par,
        "look",
        json!({
            "trackCamera": {
                "maxFrames": 10,
                "fov": 40.0,
                "track": "V_cam_est",
                "clip": "cam_est"
            }
        }),
    );
    let tc_par = &par_res["trackCamera"];
    assert_eq!(tc_par["regime"], "parallax_se3", "{tc_par}");
    assert!(
        tc_par["gricEssential"].as_f64().unwrap() < tc_par["gricHomography"].as_f64().unwrap(),
        "GRIC must prefer Essential over Homography under 3D parallax: {tc_par}"
    );
    let last_par = tc_par["keyframes"].as_array().unwrap().last().unwrap();
    let pan_par = last_par["pan"].as_f64().unwrap();
    let est_dir = [
        last_par["x"].as_f64().unwrap() * 480.0,
        last_par["y"].as_f64().unwrap() * 270.0,
        last_par["z"].as_f64().unwrap() * 270.0,
    ];
    let gt_dir: [f64; 3] = [0.35 * 480.0, 0.0, 0.22 * 270.0];
    let est_n =
        (est_dir[0] * est_dir[0] + est_dir[1] * est_dir[1] + est_dir[2] * est_dir[2]).sqrt();
    let gt_n = (gt_dir[0] * gt_dir[0] + gt_dir[2] * gt_dir[2]).sqrt();
    let cos_sim = (est_dir[0] * gt_dir[0] + est_dir[2] * gt_dir[2]) / (est_n * gt_n).max(1e-9);
    assert!(
        (pan_par + 10.0).abs() < 1.5,
        "expected parallax pan near -10 deg, got {pan_par}"
    );
    assert!(
        cos_sim > 0.96,
        "expected 6-DoF SE(3) translation direction cosine > 0.96, got {cos_sim:.4} ({last_par})"
    );
    assert!(
        tc_par["meanReprojPx"].as_f64().unwrap() < 0.8,
        "expected sub-pixel SE(3) reprojection: {tc_par}"
    );
    assert_eq!(tc_rot["backgroundOnly"], false);
    assert_eq!(tc_par["backgroundOnly"], false);
}

fn open_test_doc(doc: &str) -> (TempDir, KerfMcpRouter) {
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join("project.kerf"), doc).unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    (dir, router)
}

#[test]
fn tool_schemas_are_openai_compatible_and_advertise_3d_4d_features() {
    let (_dir, router) = open_test_doc(
        "kerf 1\nproject name=\"Schema\"\nsequence s1 rate=24 size=320x180\n  track V1 video\n    clip bg gen=solid@1 at=0f dur=24f\n",
    );
    let tools = router.list_tools();
    assert!(!tools.is_empty());

    fn assert_no_boolean_items(value: &Value, path: &str) {
        match value {
            Value::Object(map) => {
                if let Some(items) = map.get("items") {
                    assert!(
                        items.is_object(),
                        "OpenAI rejects non-object JSON Schema `items` at {path}.items: {items}"
                    );
                }
                let array = match map.get("type") {
                    Some(Value::String(kind)) => kind == "array",
                    Some(Value::Array(kinds)) => kinds.iter().any(|kind| kind == "array"),
                    _ => false,
                };
                assert!(
                    !array || map.contains_key("items"),
                    "OpenAI rejects an array schema without `items` at {path}: {value}"
                );
                for (k, v) in map {
                    assert_no_boolean_items(v, &format!("{path}.{k}"));
                }
            }
            Value::Array(arr) => {
                for (i, v) in arr.iter().enumerate() {
                    assert_no_boolean_items(v, &format!("{path}[{i}]"));
                }
            }
            _ => {}
        }
    }

    for tool in &tools {
        assert_no_boolean_items(&tool.input_schema, &tool.name);
        let normalized = kerf_providers::NormalizedTool {
            name: tool.name.clone(),
            description: tool.description.clone(),
            input_schema: tool.input_schema.clone(),
        };
        let chat_schema = kerf_providers::to_openai_tool(&normalized);
        let resp_schema = kerf_providers::to_openai_responses_tool(&normalized);
        assert_no_boolean_items(&chat_schema, &format!("openai_chat.{}", tool.name));
        assert_no_boolean_items(&resp_schema, &format!("openai_responses.{}", tool.name));
    }

    for retired in ["synth", "solve", "tx", "script"] {
        assert!(
            tools.iter().all(|t| t.name != retired),
            "internal/retired `{retired}` tool must not be exposed on external MCP surface"
        );
    }

    let observe = tools.iter().find(|t| t.name == "observe").unwrap();
    let observe_props = &observe.input_schema["properties"];
    let pass_enum = observe_props["pass"]["enum"]
        .as_array()
        .expect("observe.pass enum");
    for expected in [
        "picture", "clay", "depth", "relative", "normals", "motion", "ids",
    ] {
        assert!(
            pass_enum.iter().any(|v| v == expected),
            "observe.pass missing `{expected}`: {pass_enum:?}"
        );
    }
    let python = tools.iter().find(|t| t.name == "python").unwrap();
    let python_props = &python.input_schema["properties"];
    assert!(python_props["script"].is_object());
    assert!(python_props["file"].is_object());
    assert!(python_props["timeoutSeconds"].is_object());

    let produce = tools.iter().find(|t| t.name == "produce").unwrap();
    let produce_props = &produce.input_schema["properties"];
    assert!(produce_props["bundle"]["properties"]["cleanPlate"].is_object());

    let preview_props = &produce_props["preview"]["properties"];
    assert!(preview_props["still"].is_object());
    assert!(preview_props["bgPreserve"].is_object());
    assert!(preview_props["cleanPlate"].is_object());
    assert!(preview_props["decode"].is_object());
}

#[test]
fn look_pass_renders_gbuffer_frames_and_sheets_and_validates_combinations() {
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }
    let doc = "kerf 1\nproject name=\"PassInspect\"\nsequence s1 rate=24 size=320x180\n  track V_bg video\n    clip bg gen=solid@1 at=0f dur=24f\n      set color=#224488\n  track V_3d video\n    clip box1 gen=mesh@1 at=0f dur=24f\n      set kind=box width=0.5 height=0.5 length=0.5 x=0 y=0 z=2.2 color=#ff2211 rotate_y=28\n";
    let (_dir, router) = open_test_doc(doc);

    let pic = ok(&router, "look", json!({"at": ["0f"], "width": 160}));
    assert!(pic.get("pass").is_none());
    let pic_b64 = pic["frames"][0]["imageBase64"].as_str().unwrap().to_owned();
    assert!(!pic_b64.is_empty());

    for pass_name in ["clay", "depth", "normals", "ids"] {
        let got = ok(
            &router,
            "look",
            json!({"at": ["0f"], "width": 160, "pass": pass_name}),
        );
        assert_eq!(got["pass"], pass_name, "{got}");
        let b64 = got["frames"][0]["imageBase64"].as_str().unwrap();
        assert!(!b64.is_empty());
        assert_ne!(
            b64, pic_b64,
            "look pass `{pass_name}` must render distinct G-buffer pixels from picture"
        );
    }

    let sheet = ok(
        &router,
        "look",
        json!({"sheet": 2, "width": 160, "pass": "clay"}),
    );
    assert_eq!(sheet["pass"], "clay", "{sheet}");
    assert!(!sheet["imageBase64"].as_str().unwrap().is_empty());

    // Invalid pass names and incompatible combinations fail cleanly.
    for bad in [
        json!({"at": ["0f"], "pass": "albedo"}),
        json!({"pass": "clay"}),
        json!({"at": ["0f"], "scopes": true, "pass": "clay"}),
        json!({"at": ["0f"], "shows": true, "pass": "clay"}),
    ] {
        let resp = router.call("look", bad.clone());
        assert_eq!(resp["ok"], false, "expected refusal for {bad}: {resp}");
        assert_eq!(resp["error"]["code"], "INVALID_ARGUMENTS", "{resp}");
    }
}

#[test]
fn look_track_camera_strips_3d_overlays_by_default_on_real_footage() {
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }
    // Render a real moving-camera footage clip (pure pan 0->12 deg across textured 3D landmarks).
    let mut bg_scene = String::from(
        "kerf 1\nproject name=\"PanSource\"\nsequence s1 rate=24 size=320x180 audio=48000\n  track V_bg video\n    clip bg gen=solid@1 at=0f dur=20f\n      set color=#1d293a\n",
    );
    let props: [(&str, f64, f64, f64, &str); 10] = [
        ("p1", -0.80, -0.35, 2.2, "#e05544"),
        ("p2", -0.20, -0.30, 2.5, "#44cc77"),
        ("p3", 0.45, -0.35, 2.1, "#eeaa33"),
        ("p4", 0.90, -0.25, 2.6, "#5588ee"),
        ("p5", -0.75, 0.25, 2.4, "#dd55bb"),
        ("p6", -0.15, 0.30, 2.0, "#44ddee"),
        ("p7", 0.50, 0.28, 2.7, "#bbdd44"),
        ("p8", 0.95, 0.20, 2.3, "#ff7744"),
        ("p9", -0.45, 0.0, 2.9, "#8866ee"),
        ("p10", 0.25, 0.02, 2.2, "#ee6688"),
    ];
    for (i, (id, x, y, z, col)) in props.iter().enumerate() {
        bg_scene.push_str(&format!(
            "  track V{i} video\n    clip {id} gen=mesh@1 at=0f dur=20f\n      set kind=box width=0.20 height=0.20 length=0.20 x={x} y={y} z={z} color={col} rotate_y={}\n",
            (i as i32 * 31) % 90
        ));
    }
    bg_scene.push_str(
        "  track V_cam video\n    clip c_gt gen=camera@1 at=0f dur=20f\n      set fov=40 x=0 y=0 z=0 pan={0f:0 19f:12} tilt=0 roll=0\n",
    );

    let dir = TempDir::new().unwrap();
    let parsed = kerf_lang::parse_document(&bg_scene, kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    let footage_mp4 = dir.path().join("plate.mp4");
    kerf_engine::render::still::write_guide_mp4(
        &parsed,
        Some("s1"),
        kerf_compose::Pass::Picture,
        (320, 180),
        24,
        20,
        &footage_mp4,
    )
    .expect("render background footage mp4");

    // Sequence with real media plate PLUS a huge static foreground 3D mesh blocking the center
    // and an unrelated static `gen=camera@1` clip.
    let proj_doc = "kerf 1\nproject name=\"OverlayTrack\"\nmedia m_plate path=\"plate.mp4\" rate=24 dur=20f video=320x180\nsequence s1 rate=24 size=320x180 audio=48000\n  track V1 video\n    clip plate media=m_plate src=0f at=0f dur=20f\n  track V_3d video\n    clip blocker gen=mesh@1 at=0f dur=20f\n      set kind=box width=1.8 height=1.8 length=0.3 x=0 y=0 z=1.1 color=#666666\n  track V_cam video\n    clip old_cam gen=camera@1 at=0f dur=20f\n      set fov=40 x=0 y=0 z=0 pan=0 tilt=0 roll=0\n";
    std::fs::write(dir.path().join("project.kerf"), proj_doc).unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));

    // Default `backgroundOnly` strips `gen=mesh` and `gen=camera` on real-footage sequences,
    // recovering the ~12 deg pan cleanly from `plate.mp4`.
    let stripped = ok(
        &router,
        "look",
        json!({"trackCamera": {"maxFrames": 8, "fov": 40.0}}),
    );
    let tc = &stripped["trackCamera"];
    assert_eq!(tc["backgroundOnly"], true, "{tc}");
    let last_pan = tc["keyframes"].as_array().unwrap().last().unwrap()["pan"]
        .as_f64()
        .unwrap();
    assert!(
        (last_pan - 12.0).abs() < 2.0,
        "expected ~12 deg pan from stripped background footage, got {last_pan} ({tc})"
    );
    assert_eq!(tc["shots"].as_array().map(Vec::len), Some(1), "{tc}");
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn look_track_camera_splits_multishot_real_footage_with_and_without_media_index() {
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }
    let dir = TempDir::new().unwrap();
    // Build a 2-shot single-file MP4 (48 frames = 2.0s @ 24fps):
    //   Shot 1 (0..24f): cool blue room panning +11 deg
    //   Shot 2 (24..48f): warm amber room panning -11 deg
    // Notice `maxFrames = 10` is far smaller than 48 frames so cut-first discovery must localize
    // the cut around 1.0s before allocating per-shot frame budgets.
    let make_shot_mp4 = |name: &str, bg: &str, pan_to: f64, palette: [&str; 6]| -> PathBuf {
        let mut doc = format!(
            "kerf 1\nproject name=\"{name}\"\nsequence s1 rate=24 size=320x180 audio=48000\n  track V_bg video\n    clip bg gen=solid@1 at=0f dur=24f\n      set color={bg}\n"
        );
        let coords: [(f64, f64, f64); 10] = [
            (-0.80, -0.34, 2.2),
            (-0.20, -0.30, 2.5),
            (0.45, -0.35, 2.1),
            (0.90, -0.25, 2.6),
            (-0.75, 0.25, 2.4),
            (-0.15, 0.30, 2.0),
            (0.50, 0.28, 2.7),
            (0.95, 0.20, 2.3),
            (-0.45, 0.02, 2.9),
            (0.25, -0.02, 2.2),
        ];
        for (i, (x, y, z)) in coords.iter().enumerate() {
            let col = palette[i % palette.len()];
            doc.push_str(&format!(
                "  track V{i} video\n    clip p{i} gen=mesh@1 at=0f dur=24f\n      set kind=box width=0.20 height=0.20 length=0.20 x={x} y={y} z={z} color={col} rotate_y={}\n",
                (i as i32 * 37) % 90
            ));
        }
        doc.push_str(&format!(
            "  track V_cam video\n    clip c_gt gen=camera@1 at=0f dur=24f\n      set fov=40 x=0 y=0 z=0 pan={{0f:0 23f:{pan_to}}} tilt=0 roll=0\n"
        ));
        let proj = kerf_lang::parse_document(&doc, kerf_model::Catalog::builtin())
            .unwrap()
            .project;
        let out = dir.path().join(format!("{name}.mp4"));
        kerf_engine::render::still::write_guide_mp4(
            &proj,
            Some("s1"),
            kerf_compose::Pass::Picture,
            (320, 180),
            24,
            24,
            &out,
        )
        .expect("render shot mp4");
        out
    };

    let s1_mp4 = make_shot_mp4(
        "shot1",
        "#122640",
        11.0,
        [
            "#e05544", "#44cc77", "#eeaa33", "#5588ee", "#dd55bb", "#44ddee",
        ],
    );
    let s2_mp4 = make_shot_mp4(
        "shot2",
        "#dcd0b8",
        -11.0,
        [
            "#882820", "#1e5838", "#203878", "#782868", "#884810", "#184858",
        ],
    );
    let combined_mp4 = dir.path().join("edit.mp4");
    let concat = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .arg("-i")
        .arg(&s1_mp4)
        .arg("-i")
        .arg(&s2_mp4)
        .args([
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&combined_mp4)
        .status()
        .expect("ffmpeg concat");
    assert!(concat.success());

    let proj_doc = "kerf 1\nproject name=\"MultiShotReal\"\nmedia m_edit path=\"edit.mp4\" rate=24 dur=48f video=320x180\nsequence s1 rate=24 size=320x180 audio=48000\n  track V1 video\n    clip plate media=m_edit src=0f at=0f dur=48f\n";
    std::fs::write(dir.path().join("project.kerf"), proj_doc).unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));

    // A. Without pre-cached MediaIndex: visual scan + binary-search localization finds the cut at ~1.0s.
    let res_vis = ok(
        &router,
        "look",
        json!({"trackCamera": {"maxFrames": 10, "fov": 40.0}}),
    );
    let tc_vis = &res_vis["trackCamera"];
    let shots_vis = tc_vis["shots"].as_array().expect("shots array");
    assert_eq!(
        shots_vis.len(),
        2,
        "expected 2 shots without cache: {tc_vis}"
    );
    assert_eq!(tc_vis["cutsDetected"], 1, "{tc_vis}");
    let cut_s = tc_vis["cutTimesSecs"][0].as_f64().unwrap();
    assert!(
        (cut_s - 1.0).abs() <= 0.1,
        "expected cut near 1.0s, got {cut_s} ({tc_vis})"
    );
    let p0 = shots_vis[0]["keyframes"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()["pan"]
        .as_f64()
        .unwrap();
    let p1 = shots_vis[1]["keyframes"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()["pan"]
        .as_f64()
        .unwrap();
    assert!((p0 - 11.0).abs() < 3.0, "shot 0 pan={p0} ({tc_vis})");
    assert!((p1 + 11.0).abs() < 3.0, "shot 1 pan={p1} ({tc_vis})");

    // Verify emitted multi-shot script parses & applies cleanly to the real project.
    let script = tc_vis["script"].as_str().unwrap();
    let base_proj = kerf_lang::parse_document(proj_doc, kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    let applied = kerf_lang::apply_script(&base_proj, kerf_model::Catalog::builtin(), script)
        .expect("multishot MCP script applies cleanly")
        .project;
    let cams: Vec<_> = applied.sequences[0]
        .tracks
        .iter()
        .flat_map(|t| &t.clips)
        .filter(
            |c| matches!(&c.content, kerf_model::Content::Generator { fx, .. } if fx == "camera"),
        )
        .collect();
    assert_eq!(cams.len(), 2, "{script}");

    // B. Now populate MediaIndex cache and re-run: cached `MediaIndex::cuts` fast path matches cleanly.
    let cache = kerf_engine::media::derivatives::DerivativeCache::new(dir.path());
    let index = kerf_engine::media_index(
        &combined_mp4,
        &cache,
        &kerf_engine::CancellationToken::new(),
    )
    .expect("index combined mp4");
    assert!(!index.cuts.is_empty(), "media_index should find the 1s cut");
    let res_idx = ok(
        &router,
        "look",
        json!({"trackCamera": {"maxFrames": 10, "fov": 40.0}}),
    );
    let tc_idx = &res_idx["trackCamera"];
    assert_eq!(
        tc_idx["shots"].as_array().map(Vec::len),
        Some(2),
        "cached MediaIndex path must produce 2 shots: {tc_idx}"
    );

    // C. Opting out via `splitCuts: false` keeps legacy single-shot output.
    let res_single = ok(
        &router,
        "look",
        json!({"trackCamera": {"maxFrames": 10, "fov": 40.0, "splitCuts": false}}),
    );
    assert_eq!(
        res_single["trackCamera"]["shots"].as_array().map(Vec::len),
        Some(1),
        "{res_single}"
    );
}

#[test]
fn make_preview_gates_permissions_uploads_kpb_and_returns_inline_images() {
    if !crate::alone(
        "harness::make_preview_gates_permissions_uploads_kpb_and_returns_inline_images",
    ) {
        return;
    }
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }

    use kerf_mcp::permissions::{Mode, Permissions};
    use std::collections::HashMap;
    use std::io::Read;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    let dir = TempDir::new().unwrap();
    // Create a 10-frame real background footage clip (moving bright patch on textured bg so
    // cleanPlate has real frames to process).
    let bg_src_doc = "kerf 1\nproject name=\"BgPlate\"\nsequence s1 rate=16 size=160x96\n  track V1 video\n    clip bg gen=solid@1 at=0f dur=10f\n      set color=#284a68\n  track V2 video\n    clip mover gen=solid@1 at=0f dur=10f\n      set color=#e66028 scale=0.22 x={0f:-0.3 9f:0.3} y=0\n";
    let bg_proj = kerf_lang::parse_document(bg_src_doc, kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    let plate_mp4 = dir.path().join("plate.mp4");
    kerf_engine::render::still::write_guide_mp4(
        &bg_proj,
        Some("s1"),
        kerf_compose::Pass::Picture,
        (160, 96),
        16,
        10,
        &plate_mp4,
    )
    .expect("render plate.mp4");

    // Pre-build a real 1-frame PNG and real short MP4 that our mock `/v1/preview` serves back.
    let sample_png_path = dir.path().join("_mock_sample.png");
    let sample_frame = kerf_compose::Compositor::new(
        &bg_proj,
        kerf_model::Catalog::builtin(),
        &kerf_compose::ComposeOptions::default(),
    )
    .unwrap()
    .frame(kerf_model::Time::ZERO, 1.0);
    kerf_engine::render::still::write_png(&sample_frame, &sample_png_path).unwrap();
    let sample_png_bytes = std::fs::read(&sample_png_path).unwrap();
    let sample_mp4_bytes = std::fs::read(&plate_mp4).unwrap();
    let _ = std::fs::remove_file(&sample_png_path);

    let sha_hex = |data: &[u8]| -> String {
        use sha2::Digest as _;
        hex::encode(sha2::Sha256::digest(data))
    };
    let png_sha = sha_hex(&sample_png_bytes);
    let mp4_sha = sha_hex(&sample_mp4_bytes);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();

    let seen_requests: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let uploaded: Arc<Mutex<HashMap<String, Vec<u8>>>> = Arc::new(Mutex::new(HashMap::from([
        (png_sha.clone(), sample_png_bytes),
        (mp4_sha.clone(), sample_mp4_bytes),
    ])));
    let preview_hits = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));

    let seen_c = seen_requests.clone();
    let uploaded_c = uploaded.clone();
    let hits_c = preview_hits.clone();
    let stop_c = stop.clone();
    let png_sha_c = png_sha.clone();
    let mp4_sha_c = mp4_sha.clone();

    let server_thread = std::thread::spawn(move || {
        fn read_req(stream: &mut std::net::TcpStream) -> (String, String, Vec<u8>) {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let mut header_end = None;
            let mut content_len = 0usize;
            loop {
                let n = stream.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if header_end.is_none()
                    && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    header_end = Some(pos + 4);
                    let head = String::from_utf8_lossy(&buf[..pos]);
                    for line in head.lines() {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("content-length")
                        {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                if let Some(end) = header_end
                    && buf.len() >= end + content_len
                {
                    break;
                }
            }
            let end = header_end.unwrap_or(buf.len());
            let head = String::from_utf8_lossy(&buf[..end]);
            let first = head.lines().next().unwrap_or_default();
            let mut parts = first.split_whitespace();
            (
                parts.next().unwrap_or_default().to_owned(),
                parts.next().unwrap_or_default().to_owned(),
                buf[end..].to_vec(),
            )
        }
        fn reply(stream: &mut std::net::TcpStream, status: &str, ct: &str, body: &[u8]) {
            let head = format!(
                "HTTP/1.1 {status}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(body);
            let _ = stream.flush();
        }
        while !stop_c.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let (method, path, body) = read_req(&mut stream);
                    if method == "GET" && path == "/v1/models" {
                        let body = json!({
                            "models": [{
                                "name": "wan-vace",
                                "reads": [
                                    "guide", "guide_bundle", "guide_depth",
                                    "guide_relative", "guide_normals", "guide_ids",
                                    "guide_motion", "guide_bg", "first", "ref"
                                ],
                                "size": [320, 192],
                                "rate": 16,
                                "seconds": 5.0,
                                "more": {
                                    "warm_start": true, "decode": "vae",
                                    "bg_preserve": "auto", "session": ""
                                }
                            }]
                        })
                        .to_string();
                        reply(&mut stream, "200 OK", "application/json", body.as_bytes());
                    } else if let Some(sha) = path.strip_prefix("/v1/files/") {
                        match method.as_str() {
                            "HEAD" => {
                                if uploaded_c.lock().unwrap().contains_key(sha) {
                                    reply(&mut stream, "200 OK", "application/octet-stream", b"");
                                } else {
                                    reply(&mut stream, "404 Not Found", "application/json", b"{}");
                                }
                            }
                            "PUT" => {
                                uploaded_c.lock().unwrap().insert(sha.to_owned(), body);
                                let resp = json!({"sha256": sha}).to_string();
                                reply(
                                    &mut stream,
                                    "201 Created",
                                    "application/json",
                                    resp.as_bytes(),
                                );
                            }
                            "GET" => {
                                if let Some(bytes) = uploaded_c.lock().unwrap().get(sha).cloned() {
                                    reply(
                                        &mut stream,
                                        "200 OK",
                                        "application/octet-stream",
                                        &bytes,
                                    );
                                } else {
                                    reply(&mut stream, "404 Not Found", "application/json", b"{}");
                                }
                            }
                            _ => reply(&mut stream, "405 Method Not Allowed", "text/plain", b""),
                        }
                    } else if method == "POST" && path == "/v1/preview" {
                        let req: Value = serde_json::from_slice(&body).unwrap_or_default();
                        let out_name = req["out"].as_str().unwrap_or_default().to_owned();
                        let decode = req["more"]["decode"].as_str().unwrap_or("vae").to_owned();
                        seen_c.lock().unwrap().push(req);
                        hits_c.fetch_add(1, Ordering::SeqCst);
                        let out_sha = if out_name.ends_with(".mp4") {
                            mp4_sha_c.clone()
                        } else {
                            png_sha_c.clone()
                        };
                        let resp = json!({
                            "out": out_sha,
                            "elapsed_ms": 142.5,
                            "stats": {
                                "warm_started": true,
                                "decode_mode": decode
                            }
                        })
                        .to_string();
                        reply(&mut stream, "200 OK", "application/json", resp.as_bytes());
                    } else {
                        reply(&mut stream, "404 Not Found", "application/json", b"{}");
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    let gen_file = dir.path().join("generation.json");
    std::fs::write(
        &gen_file,
        json!({"providers": {"mock": {"url": format!("http://{addr}")}}}).to_string(),
    )
    .unwrap();
    kerf_generate::give_key("mock", Some("test-key"));
    kerf_generate::Generator::use_file(&gen_file);

    let proj_doc = "kerf 1\nproject name=\"NeuralPreviewMcp\"\nmedia plate path=\"plate.mp4\" rate=16 dur=10f video=160x96\nsequence s1 rate=16 size=160x96\n  track V1 video\n    clip bg media=plate src=0f at=0f dur=10f\n  track V_3d video\n    clip cube gen=mesh@1 at=0f dur=10f\n      set kind=box width=0.4 height=0.4 length=0.4 x=0 y=0 z=2.4 color=#cc5544\n";
    std::fs::write(dir.path().join("project.kerf"), proj_doc).unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = KerfMcpRouter::new(dir.path(), Some(&kerfd)).unwrap();

    // Invariant 1: Ask and AcceptEdits modes MUST refuse `make.preview` before contacting the server.
    for blocked_mode in [Mode::Ask, Mode::AcceptEdits] {
        router.set_permissions(Some(Permissions {
            mode: blocked_mode,
            makes: 4,
            ..Permissions::default()
        }));
        let resp = router.call(
            "make",
            json!({"preview": {"prompt": "cinematic steel box"}}),
        );
        assert_eq!(
            resp["ok"], false,
            "expected refusal in {blocked_mode:?}: {resp}"
        );
        assert_eq!(resp["error"]["code"], "PERMISSIONS", "{resp}");
    }
    assert_eq!(preview_hits.load(Ordering::SeqCst), 0);

    // Combining `preview` with `media` is refused cleanly before hitting any model.
    let mixed = error(
        &router,
        "make",
        json!({"media": "plate", "preview": {"prompt": "conflict"}}),
    );
    assert_eq!(mixed["code"], "INVALID_ARGUMENTS", "{mixed}");

    // Invariant 2: Auto mode with `previews: 1` (independent of `makes`) runs 1 still preview,
    // uploads a real KPB1 bundle, returns an inline PNG image, saves to `out`, and blocks the
    // 2nd call when preview quota is reached.
    router.set_permissions(Some(Permissions {
        mode: Mode::Auto,
        makes: 0,
        previews: 1,
        ..Permissions::default()
    }));
    let still_res = ok(
        &router,
        "make",
        json!({
            "preview": {
                "prompt": "brushed titanium cube in studio light",
                "still": true,
                "at": "0f",
                "bgPreserve": true,
                "out": "assets/lookdev.png"
            }
        }),
    );
    let pv = &still_res["preview"];
    assert_eq!(pv["model"], "wan-vace", "{pv}");
    assert_eq!(pv["still"], true);
    assert_eq!(pv["warmStarted"], true);
    assert_eq!(pv["savedTo"], "assets/lookdev.png");
    assert_eq!(pv["mediaType"], "image/png");
    assert!(!pv["imageBase64"].as_str().unwrap().is_empty());
    assert!(dir.path().join("assets/lookdev.png").is_file());

    // Confirm `kerf_providers::take_inline_images` extracts the preview image for multimodal LLMs.
    let mut for_agent = still_res.clone();
    let extracted = kerf_providers::take_inline_images(&mut for_agent, "imageIndex");
    assert_eq!(extracted.len(), 1);
    assert_eq!(extracted[0].media_type, "image/png");

    // Verify the uploaded KPB1 bundle actually contained clay + depth + normals + ids + bg.
    let req0 = seen_requests.lock().unwrap()[0].clone();
    assert_eq!(req0["more"]["preview"], "true");
    assert_eq!(req0["more"]["bg_preserve"], "true");
    // What a preview asks for speed goes only to a model that says it takes it, and the
    // session it is kept warm by names no folder of this computer.
    for unsaid in ["steps", "warm_steps"] {
        assert!(req0["more"].get(unsaid).is_none(), "{unsaid}: {req0}");
    }
    let session = req0["more"]["session"].as_str().expect("a session");
    assert!(
        session.len() == 16 && session.chars().all(|c| c.is_ascii_hexdigit()),
        "{session}"
    );
    assert_eq!(
        pv["session"], session,
        "the result names the session it was kept warm by"
    );
    let kpb_sha = req0["guide"].as_str().unwrap();
    assert_eq!(req0["guides"]["bundle"].as_str(), Some(kpb_sha));
    let kpb_bytes = uploaded.lock().unwrap().get(kpb_sha).unwrap().clone();
    assert_eq!(&kpb_bytes[..4], b"KPB1");
    let kpb_tmp = dir.path().join("_verify_still.kpb");
    std::fs::write(&kpb_tmp, &kpb_bytes).unwrap();
    let decoded = kerf_engine::render::still::read_multipass_bundle(&kpb_tmp).unwrap();
    let pass_names: Vec<&str> = decoded.passes.iter().map(|p| p.name.as_str()).collect();
    for expected in ["clay", "depth", "relative", "normals", "ids", "bg"] {
        assert!(
            pass_names.contains(&expected),
            "still preview KPB1 missing `{expected}`: {pass_names:?}"
        );
    }

    // Quota exhaustion: 2nd preview with `previews: 1` MUST be refused without hitting `/v1/preview`.
    let quota_resp = router.call("make", json!({"preview": {"prompt": "second"}}));
    assert_eq!(quota_resp["ok"], false, "{quota_resp}");
    assert_eq!(quota_resp["error"]["code"], "PERMISSIONS", "{quota_resp}");
    assert_eq!(preview_hits.load(Ordering::SeqCst), 1);

    // Invariant 3: Short clip preview (`still: false`, `cleanPlate: true`) uploads a multi-frame
    // KPB1 bundle with clean-plate `bg` + `mask` and returns extracted inline PNG frames.
    router.set_permissions(Some(Permissions {
        mode: Mode::Auto,
        previews: 3,
        ..Permissions::default()
    }));
    let clip_res = ok(
        &router,
        "make",
        json!({
            "preview": {
                "prompt": "moving titanium cube",
                "still": false,
                "seconds": 0.5,
                "decode": "surrogate",
                "bgPreserve": true,
                "cleanPlate": true,
                "editLambda": 0.45,
                "regionLambdas": "2:0.85,5:0.15",
                "checkpointSteps": "4,8",
                "forkBranch": "lighting_v2",
                "reentryStep": 4,
                "codeOnly": true,
                "memoryBank": "jjk_cast",
                "memoryWrite": false,
                "memoryStrength": 0.42,
                "out": "assets/lookdev.mp4"
            }
        }),
    );
    let pv_clip = &clip_res["preview"];
    assert_eq!(pv_clip["still"], false);
    assert_eq!(pv_clip["decode"], "surrogate");
    assert_eq!(pv_clip["cleanPlate"], true);
    assert_eq!(pv_clip["savedTo"], "assets/lookdev.mp4");
    assert!(dir.path().join("assets/lookdev.mp4").is_file());
    let frames = pv_clip["frames"]
        .as_array()
        .expect("extracted video frames");
    assert!(!frames.is_empty());
    assert_eq!(frames[0]["mediaType"], "image/png");
    assert!(!frames[0]["imageBase64"].as_str().unwrap().is_empty());

    let req1 = seen_requests.lock().unwrap()[1].clone();
    assert_eq!(req1["more"]["edit_lambda"], "0.4500", "{req1}");
    assert_eq!(req1["more"]["region_lambdas"], "2:0.85,5:0.15", "{req1}");
    assert_eq!(req1["more"]["checkpoint_steps"], "4,8", "{req1}");
    assert_eq!(req1["more"]["fork_branch"], "lighting_v2", "{req1}");
    assert_eq!(req1["more"]["reentry_step"], "4", "{req1}");
    assert_eq!(req1["more"]["code_only"], "true", "{req1}");
    assert_eq!(req1["more"]["memory_bank"], "jjk_cast", "{req1}");
    assert_eq!(req1["more"]["memory_write"], "false", "{req1}");
    assert_eq!(req1["more"]["memory_strength"], "0.4200", "{req1}");
    let bad_lam = error(
        &router,
        "make",
        json!({"preview": {"prompt": "bad", "editLambda": 1.5}}),
    );
    assert_eq!(bad_lam["code"], "INVALID_ARGUMENTS", "{bad_lam}");
    let kpb1_sha = req1["guide"].as_str().unwrap();
    let kpb1_bytes = uploaded.lock().unwrap().get(kpb1_sha).unwrap().clone();
    let kpb1_tmp = dir.path().join("_verify_clip.kpb");
    std::fs::write(&kpb1_tmp, &kpb1_bytes).unwrap();
    let decoded1 = kerf_engine::render::still::read_multipass_bundle(&kpb1_tmp).unwrap();
    let pass_names1: Vec<&str> = decoded1.passes.iter().map(|p| p.name.as_str()).collect();
    for expected in ["clay", "depth", "normals", "ids", "motion", "bg", "mask"] {
        assert!(
            pass_names1.contains(&expected),
            "clip cleanPlate preview KPB1 missing `{expected}`: {pass_names1:?}"
        );
    }

    stop.store(true, Ordering::Relaxed);
    let _ = server_thread.join();
}

/// A preview through a program set up on this computer is handed the request's file, as a
/// take's `generate` step is: a program that reads what it is asked from `{request}` makes it.
#[test]
fn a_preview_through_a_program_on_this_computer_reads_its_request() {
    if !crate::alone("harness::a_preview_through_a_program_on_this_computer_reads_its_request") {
        return;
    }
    use kerf_mcp::permissions::{Mode, Permissions};

    let dir = TempDir::new().unwrap();
    // It copies the guide the request names to where the request says its file goes, and
    // names a blank of its own, `{steps}`: what a preview asks for speed, which a program
    // says it takes by its blank.
    let run = r#"["sh", "-c", "cp \"$(sed -n 's/.*\"guide\": \"\\(.*\\)\".*/\\1/p' \"$1\")\" \"$(sed -n 's/.*\"out\": \"\\(.*\\)\".*/\\1/p' \"$1\")\"", "model", "{request}", "{steps}"]"#;
    let gen_file = dir.path().join("generation.json");
    std::fs::write(
        &gen_file,
        format!(
            r#"{{"providers": {{"shot": {{"run": {run}, "takes": {{"about": "a shot that follows its guide", "reads": ["guide"]}}}}}}}}"#
        ),
    )
    .unwrap();
    kerf_generate::Generator::use_file(&gen_file);
    std::fs::write(
        dir.path().join("project.kerf"),
        "kerf 1\nproject name=\"LocalPreview\"\nsequence s1 rate=16 size=160x96\n  track V1 video\n    clip cube gen=mesh@1 at=0f dur=10f\n      set kind=box width=0.4 height=0.4 length=0.4 x=0 y=0 z=2.4 color=#cc5544\n",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = KerfMcpRouter::new(dir.path(), Some(&kerfd)).unwrap();
    router.set_permissions(Some(Permissions {
        mode: Mode::Auto,
        previews: 1,
        ..Permissions::default()
    }));

    let made = ok(
        &router,
        "make",
        json!({"preview": {"model": "shot", "prompt": "a cube", "still": true, "at": "0f", "out": "assets/local.png"}}),
    );
    assert_eq!(made["preview"]["model"], "shot", "{made}");
    assert_eq!(made["preview"]["savedTo"], "assets/local.png", "{made}");
    let saved = std::fs::read(dir.path().join("assets/local.png")).unwrap();
    assert_eq!(
        &saved[1..4],
        b"PNG",
        "the program made the guide it was asked for"
    );
}

#[test]
fn director_camera_path_z_rest_invariant_at_fov_60_and_multishot_selection() {
    // 1. Non-40° FOV (60°): every orbit keyframe evaluated through `kerf_geom::place::Camera::of`
    //    must keep the exact world focus point `(0, 0, focus_depth * height)` centered along
    //    `cam.forward` (fails by > 0.5 frame heights if `z_rest` wrongly uses `fov` instead of
    //    `Camera::RESTING_FOV`).
    let doc_fov60 = concat!(
        "kerf 1\n",
        "project name=\"fov60\"\n",
        "sequence s1 rate=24 size=1280x720 audio=48000\n",
        "  track V1 video\n",
        "    clip bg gen=solid@1 at=0f dur=24f\n",
        "  track V2 video\n",
        "    clip cam gen=camera@1 at=0f dur=24f\n",
        "      set x=0 y=0 z=0 pan=0 tilt=0 roll=0 fov=60\n",
    );
    let (_d1, router1) = open_test_doc(doc_fov60);
    let focus_depth = 2.0_f64;
    let out = ok(
        &router1,
        "look",
        json!({"direct": {"cameraPath": "orbit", "degrees": 90.0, "focusDepth": focus_depth, "every": 6}}),
    );
    assert_eq!(out["fov"], 60.0, "{out}");
    let script = out["script"].as_str().unwrap();
    let base_proj = kerf_lang::parse_document(doc_fov60, kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    let applied = kerf_lang::apply_script(&base_proj, kerf_model::Catalog::builtin(), script)
        .expect("orbit script applies")
        .project;
    let seq = &applied.sequences[0];
    let cam_clip = seq.tracks[1].clip("cam").expect("cam clip");
    let (w, h) = (1280.0_f64, 720.0_f64);
    let target_world = [0.0, 0.0, focus_depth * h];
    let read_num = |name: &str, t: kerf_model::Time| -> f64 {
        if let Some(p) = cam_clip.props.get(name)
            && let Some(v) = p.value_at(t).as_number()
        {
            return v;
        }
        if let kerf_model::Content::Generator { params, .. } = &cam_clip.content
            && let Some(p) = params.get(name)
            && let Some(v) = p.value_at(t).as_number()
        {
            return v;
        }
        0.0
    };
    for kf in [0_i64, 6, 12, 18, 24] {
        let t = seq.rate.time_of(kf);
        let lens = kerf_geom::place::Lens {
            at: [read_num("x", t), read_num("y", t), read_num("z", t)],
            pan: read_num("pan", t),
            tilt: read_num("tilt", t),
            roll: read_num("roll", t),
            fov: read_num("fov", t),
        };
        let cam = kerf_geom::place::Camera::of(&lens, (w, h), None);
        let to_target = [
            target_world[0] - cam.eye[0],
            target_world[1] - cam.eye[1],
            target_world[2] - cam.eye[2],
        ];
        let dist = (to_target[0].powi(2) + to_target[1].powi(2) + to_target[2].powi(2)).sqrt();
        let right_err = (to_target[0] * cam.right[0]
            + to_target[1] * cam.right[1]
            + to_target[2] * cam.right[2])
            .abs()
            / h;
        let down_err =
            (to_target[0] * cam.down[0] + to_target[1] * cam.down[1] + to_target[2] * cam.down[2])
                .abs()
                / h;
        assert!(
            right_err < 2e-3 && down_err < 2e-3,
            "frame {kf} drifted off world focus_depth={focus_depth} (right_err={right_err:.5}, down_err={down_err:.5}, z={:.4})",
            lens.at[2]
        );
        let expected_radius =
            focus_depth + 0.5 / (kerf_geom::place::Camera::RESTING_FOV.to_radians() * 0.5).tan();
        assert!(
            ((dist / h) - expected_radius).abs() < 2e-3,
            "frame {kf} orbit radius mismatch: got {:.5}, expected {expected_radius:.5}",
            dist / h
        );
    }

    // 2. Multi-shot & layered camera selection:
    //    - V2 holds shot-2 camera (`at=24f dur=24f`, pan=-30) BEFORE V3/V4 in track order.
    //    - V3 holds lower Frame-0 camera (`pan=5`).
    //    - V4 holds topmost enabled Frame-0 camera (`pan=22`).
    //    - V5 holds disabled Frame-0 camera (`pan=88`).
    //    - V6 holds camera on a disabled track (`pan=99`).
    let doc_multi = concat!(
        "kerf 1\n",
        "project name=\"multishot_cam\"\n",
        "sequence s1 rate=24 size=320x180 audio=48000\n",
        "  track V1 video\n",
        "    clip bg gen=solid@1 at=0f dur=48f\n",
        "  track V2 video\n",
        "    clip cam_shot2 gen=camera@1 at=24f dur=24f\n",
        "      set pan=-30 fov=52\n",
        "  track V3 video\n",
        "    clip cam_low gen=camera@1 at=0f dur=24f\n",
        "      set pan=5 fov=40\n",
        "  track V4 video\n",
        "    clip cam_top gen=camera@1 at=0f dur=24f\n",
        "      set pan=22 fov=48\n",
        "  track V5 video\n",
        "    clip cam_off gen=camera@1 at=0f dur=24f enabled=false\n",
        "      set pan=88 fov=70\n",
        "  track V6 video enabled=false\n",
        "    clip cam_track_off gen=camera@1 at=0f dur=24f\n",
        "      set pan=99 fov=75\n",
    );
    let (_d2, router2) = open_test_doc(doc_multi);
    let chosen = ok(
        &router2,
        "look",
        json!({"direct": {"cameraPath": "orbit", "degrees": 30.0, "every": 12}}),
    );
    assert_eq!(chosen["camera"], "cam_top", "{chosen}");
    assert_eq!(chosen["frame0Pose"]["pan"], 22.0, "{chosen}");
    assert_eq!(chosen["fov"], 48.0, "{chosen}");
    let chosen_script = chosen["script"].as_str().unwrap();
    assert!(
        chosen_script.contains("24f:") && !chosen_script.contains("48f:"),
        "shot-1 camera script must stay clip-local to 24f: {chosen_script}"
    );

    // Explicit `camera: "cam_shot2"` anchors at shot 2's start time with clip-local keys 0f..=24f.
    let shot2 = ok(
        &router2,
        "look",
        json!({"direct": {"cameraPath": "orbit", "camera": "cam_shot2", "degrees": 20.0, "every": 12}}),
    );
    assert_eq!(shot2["camera"], "cam_shot2", "{shot2}");
    assert_eq!(shot2["frame0Pose"]["pan"], -30.0, "{shot2}");
    assert_eq!(shot2["fov"], 52.0, "{shot2}");
    let shot2_script = shot2["script"].as_str().unwrap();
    assert!(
        shot2_script.starts_with("set cam_shot2 ") && !shot2_script.contains("48f:"),
        "{shot2_script}"
    );

    // 3. When NO enabled camera overlaps Frame 0, fall back cleanly to resting defaults (pan=0, fov=40)
    //    and spawn a fresh camera clip at `at=0f`.
    let doc_late = concat!(
        "kerf 1\n",
        "project name=\"late_cam\"\n",
        "sequence s1 rate=24 size=320x180 audio=48000\n",
        "  track V1 video\n",
        "    clip bg gen=solid@1 at=0f dur=48f\n",
        "  track V2 video\n",
        "    clip cam gen=camera@1 at=24f dur=24f\n",
        "      set pan=45 fov=65\n",
    );
    let (_d3, router3) = open_test_doc(doc_late);
    let fallback = ok(
        &router3,
        "look",
        json!({"direct": {"cameraPath": "orbit", "degrees": 15.0, "every": 24}}),
    );
    assert_eq!(fallback["frame0Pose"]["pan"], 0.0, "{fallback}");
    assert_eq!(fallback["fov"], 40.0, "{fallback}");
    assert_eq!(
        fallback["camera"], "cam2",
        "must not clobber late `cam`: {fallback}"
    );
    assert!(
        fallback["script"]
            .as_str()
            .unwrap()
            .contains("overwrite gen=camera@1 at=0f dur=48f"),
        "{fallback}"
    );
}

#[test]
fn director_plan_camera_emits_geodesic_and_cubic_flags() {
    let doc = concat!(
        "kerf 1\n",
        "project name=\"follow_se3\"\n",
        "sequence s1 rate=24 size=320x180 audio=48000\n",
        "  track V1 video\n",
        "    clip ball gen=mesh@1 at=0f dur=24f\n",
        "      set kind=sphere width=0.25 height=0.25 length=0.25 x=-0.3 y=0 z=2.0 physics=dynamic vel_x=0.6 vel_y=-0.2\n",
    );
    let (_dir, router) = open_test_doc(doc);
    router.set_permissions(Some(kerf_mcp::permissions::Permissions {
        mode: kerf_mcp::permissions::Mode::Auto,
        ..kerf_mcp::permissions::Permissions::default()
    }));

    // >= 3 keyframes: emits both `geodesic=true` and `cubic=true`.
    let spline = ok(
        &router,
        "look",
        json!({"direct": {"follow": "ball", "camera": "cam", "every": 6}}),
    );
    assert!(spline["frames"].as_u64().unwrap() >= 3, "{spline}");
    let spline_script = spline["script"].as_str().unwrap();
    assert!(
        spline_script.contains("geodesic=true") && spline_script.contains("cubic=true"),
        "expected geodesic=true cubic=true for >=3 keyframes: {spline_script}"
    );

    // 2 keyframes (`every: 24` on a 24f sequence -> [0, 24]): emits `geodesic=true` without `cubic=true`.
    let pair = ok(
        &router,
        "look",
        json!({"direct": {"follow": "ball", "camera": "cam", "every": 24}}),
    );
    assert_eq!(pair["frames"], 2, "{pair}");
    let pair_script = pair["script"].as_str().unwrap();
    assert!(
        pair_script.contains("geodesic=true") && !pair_script.contains("cubic=true"),
        "expected geodesic=true without cubic=true for 2 keyframes: {pair_script}"
    );

    // Spline script parses and applies cleanly through `edit`.
    let applied = ok(&router, "edit", json!({"script": spline_script}));
    assert_eq!(applied["status"], "accepted", "{applied}");
    assert_eq!(applied["check"]["valid"], true, "{applied}");
}

#[test]
fn solve_direct_reads_a_cloth_clip_as_it_is_simulated_over_rigid_bodies() {
    let doc = concat!(
        "kerf 1\n",
        "project name=\"drape\"\n",
        "sequence s1 rate=24 size=320x180 audio=48000\n",
        "  track V1 video\n",
        "    clip floor gen=solid@1 at=0f dur=72f\n",
        "      set color=#445566 three_d=true y=0.3 rotate_x=90 physics=static\n",
        "  track V2 video\n",
        "    clip ball gen=mesh@1 at=0f dur=72f\n",
        "      set kind=sphere width=0.24 height=0.24 length=0.24 y=0.05 z=0.3 physics=static friction=0.8\n",
        "  track V3 video\n",
        "    clip sheet gen=mesh@1 at=0f dur=72f\n",
        "      set kind=grid width=0.5 height=0.5 y=-0.15 z=0.3 rotate_x=90 physics=cloth cloth_pin=none stretch=120 bending=0.002 linear_drag=0.4\n",
    );
    let (_dir, router) = open_test_doc(doc);

    let solved = ok(&router, "solve", json!({"direct": {"clip": "sheet"}}));
    assert_eq!(
        solved["patch"],
        json!([]),
        "a reading stages nothing: {solved}"
    );
    let read = &solved["metrics"];
    assert_eq!(read["clip"], "sheet", "{read}");
    assert_eq!(read["vertices"], 289, "{read}");
    assert_eq!(read["pinned"], 0, "{read}");
    assert_eq!(read["obstacles"], 2, "{read}");
    let samples = read["samples"].as_array().unwrap();
    assert!(
        (2..=16).contains(&samples.len()),
        "the answer is bounded: {read}"
    );
    assert!(solved.to_string().len() < 4096, "{solved}");
    assert_eq!(samples[0]["at"], "0f");
    assert_eq!(samples[0]["drop"], 0.0, "{read}");
    let last = samples.last().unwrap();
    assert_eq!(last["at"], "72f");
    // The sheet lies on the ball (top at y = -0.07) and the floor (y = 0.3), under neither.
    let top = last["box"][0][1].as_f64().unwrap();
    let bottom = last["box"][1][1].as_f64().unwrap();
    assert!(top > -0.15 && top < -0.07, "{read}");
    assert!(bottom <= 0.2951, "{read}");
    assert!(last["touching"].as_u64().unwrap() > 0, "{read}");
    assert!(last["stretch"].as_f64().unwrap() < 0.5, "{read}");

    // `at` and `every` bound what is read, as they do for the other `direct` solvers.
    let early = ok(
        &router,
        "solve",
        json!({"direct": {"clip": "sheet", "at": "6f", "every": 3}}),
    );
    let ats: Vec<&str> = early["metrics"]["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|sample| sample["at"].as_str().unwrap())
        .collect();
    assert_eq!(ats, ["0f", "3f", "6f"]);
    assert_eq!(early["metrics"]["settled"], false, "{early}");

    // A clip that is no cloth is not read, and a cloth is not launched or followed.
    let rigid = error(&router, "solve", json!({"direct": {"clip": "ball"}}));
    assert_eq!(rigid["code"], "INVALID_ARGUMENTS", "{rigid}");
    assert!(
        rigid["message"].as_str().unwrap().contains("physics=cloth"),
        "{rigid}"
    );
    let both = error(
        &router,
        "solve",
        json!({"direct": {"clip": "sheet", "follow": "ball"}}),
    );
    assert_eq!(both["code"], "INVALID_ARGUMENTS", "{both}");

    // The manual says it (`solve` is internal, driven via `kpy.solve.direct` inside `python`).
    let manual = ok(
        &router,
        "observe",
        json!({"op": "catalog", "help": "direct"}),
    );
    assert!(
        manual.to_string().contains("Cloth drape reading"),
        "{manual}"
    );
}

#[test]
fn look_world_reads_compact_matrix_sheet_and_keeps_tool_names_locked() {
    let doc = concat!(
        "kerf 1\n",
        "project name=\"world_look\"\n",
        "sequence s1 rate=24 size=320x180 audio=48000\n",
        "  track V1 video\n",
        "    clip bg gen=solid@1 at=0f dur=24f\n",
    );
    let (dir, router) = open_test_doc(doc);

    // Strict invariant: top-level MCP tool list stays locked to the 3 code-first tools.
    let tool_names: Vec<String> = router.list_tools().into_iter().map(|t| t.name).collect();
    assert_eq!(tool_names, vec!["observe", "python", "produce"]);
    let observe_tool = router
        .list_tools()
        .into_iter()
        .find(|t| t.name == "observe")
        .unwrap();
    assert_eq!(
        observe_tool.input_schema["properties"]["world"]["type"],
        json!("boolean")
    );

    // No world in the folder -> clean structured `{"exists": false}`.
    let absent = ok(&router, "look", json!({"world": true}));
    assert_eq!(absent, json!({"exists": false}));

    // Combining `world: true` with unrelated arguments or multiple `at` timestamps is refused cleanly.
    let bad_multi = error(&router, "look", json!({"world": true, "at": ["0f", "12f"]}));
    assert_eq!(bad_multi["code"], "INVALID_ARGUMENTS", "{bad_multi}");
    let bad_extra = error(&router, "look", json!({"world": true, "transcript": true}));
    assert_eq!(bad_extra["code"], "INVALID_ARGUMENTS", "{bad_extra}");

    // A `world.json` manifest, which a world was saved as before its document held it, is
    // not read: the folder still holds no world.
    std::fs::write(
        dir.path().join("world.json"),
        r#"{"schema":"kerf.world.v1","matrix_sheet":{"schema":"kerf.world.sheet.v1","objects":[{"id":"bg_shell"}]}}"#,
    )
    .unwrap();
    assert_eq!(
        ok(&router, "look", json!({"world": true})),
        json!({"exists": false})
    );
}

/// Write a `.glb` of `json` and, where there is any, the `binary` its buffer is.
fn world_glb(path: &Path, json: &Value, binary: &[u8]) {
    let mut json = serde_json::to_vec(json).unwrap();
    json.resize(json.len().next_multiple_of(4), b' ');
    let mut chunks = (json.len() as u32).to_le_bytes().to_vec();
    chunks.extend(b"JSON");
    chunks.extend(&json);
    if !binary.is_empty() {
        chunks.extend((binary.len() as u32).to_le_bytes());
        chunks.extend(b"BIN\0");
        chunks.extend(binary);
    }
    let mut file = b"glTF".to_vec();
    file.extend(2u32.to_le_bytes());
    file.extend((12 + chunks.len() as u32).to_le_bytes());
    file.extend(chunks);
    std::fs::write(path, file).unwrap();
}

/// `look(world=true)` computes the sheet from the document the runtime holds and the `.glb`
/// files its clips name, as `kerf world sheet` does from the saved one (`kerf-cli`'s
/// `tests/terminal.rs` holds the two to the same answer, and checks a whole world).
#[test]
fn look_world_computes_the_sheet_from_the_document_and_glb_extras() {
    let doc = concat!(
        "kerf 1\n",
        "project name=\"world_look\"\n",
        "sequence main rate=24 size=640x360 audio=48000\n",
        "  track CAM video\n",
        "    clip cam gen=camera@1 at=0f dur=49f\n",
        "      set x=0.1 pan=5 fov=35\n",
        "  track V1 video\n",
        // World x 0.4, where its track has it.
        "    clip hero gen=mesh@1 at=0f dur=49f\n",
        "      set file=\"assets/hero_0123456789ab.glb\" height=0.5 x=0.225 y=-0.1 z=2 three_d=true unlit=true\n",
        "  track META video\n",
        "    clip world_meta gen=mesh@1 at=0f dur=49f enabled=false\n",
        "      set file=\"assets/world_0123456789ab.glb\"\n",
    );
    let (dir, router) = open_test_doc(doc);
    let assets = dir.path().join("assets");
    std::fs::create_dir_all(&assets).unwrap();
    let hero = assets.join("hero_0123456789ab.glb");
    // One triangle, as a model's file has thousands.
    let triangle: Vec<u8> = [-0.2f32, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.4, 0.0]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    world_glb(
        &hero,
        &json!({
            "asset": {"version": "2.0", "generator": "Scene3D"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "hero", "mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": 36}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
        }),
        &triangle,
    );
    // The anchor has no geometry: what it says, it says in its JSON.
    world_glb(
        &assets.join("world_0123456789ab.glb"),
        &json!({"asset": {"version": "2.0", "extras": {"kerf": {
            "schema": "kerf.world.v2",
            "camera_base_keys": [
                {"t": 0.0, "x": 0.0, "y": 0.0, "z": 0.0, "pan": 0.0, "tilt": 0.0, "roll": 0.0, "fov": 35.0},
            ],
            "objects": {"hero": {"base_track": [[0.0, {"t": [0.4, -0.1, 2.0], "euler_deg": [0, 0, 0], "q": [0, 0, 0, 1]}]]}},
        }}}}),
        &[],
    );
    // A manifest left from before the document held the world is not read beside one that does.
    std::fs::write(
        dir.path().join("world.json"),
        r#"{"schema":"kerf.world.v1","matrix_sheet":{"schema":"kerf.world.sheet.v1","objects":[{"id":"stale"}]}}"#,
    )
    .unwrap();

    let mut expected = json!({
        "schema": "kerf.world.sheet.v1",
        "size": [640, 360],
        "fps": 24.0,
        "duration_s": 2.0,
        "camera": {
            "keys": 1,
            "delta_applied": true,
            "t0": {"x": 0.1, "y": 0.0, "z": 0.0, "pan": 5.0, "tilt": 0.0, "roll": 0.0, "fov": 35.0, "eye": [0.178, 0.0, -1.374]},
        },
        "lights": [],
        // The anchor is where the world keeps what the document cannot say, not a thing in it.
        "objects": [{
            "id": "hero", "kind": "python_3d", "visible": true,
            "origin": [0.4, -0.1, 2.0], "rot_deg": [0.0, 0.0, 0.0], "height": 0.5,
            "material": "unlit_footage", "physics": "none",
        }],
    });
    assert_eq!(ok(&router, "look", json!({"world": true})), expected);

    // The document is the runtime's: an edit shows in the sheet as it is made, and what it
    // moved a thing by is how far the thing now is from the track the anchor keeps for it.
    router.set_permissions(Some(kerf_mcp::permissions::Permissions {
        mode: kerf_mcp::permissions::Mode::Auto,
        ..kerf_mcp::permissions::Permissions::default()
    }));
    let moved = ok(&router, "edit", json!({"script": "set hero x=0.28125"}));
    assert_eq!(moved["status"], "accepted", "{moved}");
    expected["objects"][0]["origin"] = json!([0.5, -0.1, 2.0]);
    expected["objects"][0]["se3_delta"] = json!([0.1, 0.0, 0.0]);
    assert_eq!(ok(&router, "look", json!({"world": true})), expected);

    // A file that is no `.glb` is refused by its name.
    let whole = std::fs::read(&hero).unwrap();
    std::fs::write(&hero, &whole[..whole.len() - 8]).unwrap();
    let refused = error(&router, "look", json!({"world": true}));
    assert_eq!(refused["code"], "HANDLER_FAILED", "{refused}");
    let said = refused["message"].as_str().unwrap();
    assert!(
        said.contains("hero_0123456789ab.glb") && said.contains("cut short"),
        "{said}"
    );
    // A file that is gone leaves its object in, still held to the track the anchor keeps.
    std::fs::remove_file(&hero).unwrap();
    let object = expected["objects"][0].as_object_mut().unwrap();
    object.insert("missing".into(), json!(true));
    assert_eq!(ok(&router, "look", json!({"world": true})), expected);
}

/// `world: false` asks for no sheet, and `look` reads it as `world` not given: alone it is a
/// look at the project, and beside an argument that is used alone it leaves that one alone.
#[test]
fn look_world_false_is_world_not_given() {
    let (_dir, router) = open_test_doc(concat!(
        "kerf 1\n",
        "project name=\"world_look\"\n",
        "sequence s1 rate=24 size=320x180 audio=48000\n",
        "  track V1 video\n",
        "    clip bg gen=solid@1 at=0f dur=24f\n",
    ));
    assert_eq!(
        ok(&router, "look", json!({"world": false})),
        ok(&router, "look", json!({}))
    );
    assert_eq!(
        ok(&router, "look", json!({"help": "cuts", "world": false})),
        ok(&router, "look", json!({"help": "cuts"}))
    );
    assert_eq!(
        ok(&router, "look", json!({"at": ["0f"], "world": false})),
        ok(&router, "look", json!({"at": ["0f"]}))
    );
}

#[test]
fn look_track_camera_exposes_cross_shot_relocalization_fields() {
    let mut doc = String::from(
        "kerf 1\nproject name=\"RelocFields\"\nsequence s1 rate=24 size=240x136 audio=48000\n  track V_bg video\n    clip bg gen=solid@1 at=0f dur=12f\n      set color=#182436\n",
    );
    let props = [
        (-0.6, -0.25, 2.1, "#e05544"),
        (-0.1, -0.20, 2.4, "#44cc77"),
        (0.45, -0.28, 2.2, "#eeaa33"),
        (-0.5, 0.25, 2.3, "#5588ee"),
        (0.15, 0.22, 2.0, "#dd55bb"),
        (0.6, 0.20, 2.5, "#44ddee"),
    ];
    for (i, (x, y, z, col)) in props.iter().enumerate() {
        doc.push_str(&format!(
            "  track V{i} video\n    clip p{i} gen=mesh@1 at=0f dur=12f\n      set kind=box width=0.22 height=0.22 length=0.22 x={x} y={y} z={z} color={col} rotate_y={}\n",
            (i * 29) % 90
        ));
    }
    doc.push_str(
        "  track V_cam video\n    clip c_gt gen=camera@1 at=0f dur=12f\n      set fov=40 pan={0f:0 11f:8}\n",
    );
    let (_dir, router) = open_test_doc(&doc);
    let res = ok(
        &router,
        "look",
        json!({"trackCamera": {"maxFrames": 6, "fov": 40.0}}),
    );
    let shot = &res["trackCamera"]["shots"].as_array().expect("shots array")[0];
    assert!(
        shot.get("pointsCount").and_then(Value::as_u64).is_some(),
        "{shot}"
    );
    assert_eq!(
        shot.get("shotGroup").and_then(Value::as_u64),
        Some(0),
        "{shot}"
    );
    assert!(shot.get("alignedToShot").is_some(), "{shot}");
    assert_eq!(
        shot.get("alignmentInliers").and_then(Value::as_u64),
        Some(0),
        "{shot}"
    );
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn python_available() -> bool {
    Command::new(kerf_mcp::script::python_exe(None))
        .arg("--version")
        .output()
        .is_ok()
}

/// The `kerf` this workspace builds, for a script an agent runs to call, with the Python that
/// runs the script: a test of what such a script may do never passes for want of either.
/// It is the one built for the same target folder and profile as this test: the nearest folder
/// above this test that holds a `kerf`, as Cargo puts a package's binaries in the profile's
/// folder and its tests below it (`deps/`, or `build/<package>/<hash>/`). It is another
/// package's, so Cargo names it no `CARGO_BIN_EXE_*`. `cargo test` and `cargo nextest run`
/// build it with the workspace; one package's tests alone do not
/// (`cargo build -p kerf-cli --bin kerf`, with the same profile).
fn kerf_a_script_calls() -> PathBuf {
    assert!(
        python_available(),
        "a script is run with Python 3: install it, as `python3` on the PATH"
    );
    let this = std::env::current_exe().expect("this test's own path");
    let name = format!("kerf{}", std::env::consts::EXE_SUFFIX);
    let kerf = this
        .ancestors()
        .skip(1)
        .map(|folder| folder.join(&name))
        .find(|kerf| kerf.is_file());
    kerf.unwrap_or_else(|| {
        panic!(
            "build kerf first: cargo build -p kerf-cli --bin kerf, with this test's profile \
             (no `{name}` in any folder above {})",
            this.display()
        )
    })
}

/// An agent with no shell of its own authors 3D by code: `run` keeps its Python script in the
/// project and runs it with the `kerf` SDK, but only where the person lets an agent act on
/// its own.
#[test]
fn run_keeps_a_python_script_and_runs_it_with_the_sdk_only_in_auto() {
    use kerf_mcp::permissions::{Mode, Permissions};
    if !python_available() {
        eprintln!("skipping: no Python to run scripts with");
        return;
    }
    let (dir, router) = open_test_doc(
        "kerf 1\nproject name=\"Run\"\nsequence s1 rate=24 size=320x180\n  track V1 video\n    clip bg gen=solid@1 at=0f dur=24f\n",
    );
    let script = concat!(
        "import os, sys\n",
        "from kpy import Material, Scene3D\n",
        "scene = Scene3D()\n",
        "scene.box(size=(1.0, 0.5, 1.0), mat=Material(color=\"#d08040\", roughness=0.4))\n",
        "scene.save(\"assets/prop.glb\")\n",
        "assert os.path.isabs(os.environ[\"KERF_PROJECT_DIR\"])\n",
        "print(\"built\", sys.argv[1])\n",
    );
    let call = json!({"script": script, "name": "prop", "args": ["crate"]});
    let prop = dir.path().join("assets/prop.glb");

    // Asking first: nothing is written into the project and nothing has run, until the
    // person's own `/run` keeps it in `scripts/` and runs it.
    let asked = ok(&router, "script", call.clone());
    assert_eq!(asked["status"], "asked", "{asked}");
    assert_eq!(asked["script"], "scripts/prop.py");
    assert!(
        !dir.path().join("scripts").exists(),
        "a script was written before the person's say"
    );
    assert!(!prop.exists(), "a script ran without the person's say");
    let request = kerf_mcp::script::person_request(dir.path(), "scripts/prop.py")
        .expect("what the person sends to run it");
    let person = kerf_mcp::script::asked_by_person(&request).unwrap();
    kerf_mcp::script::run_for_person(
        dir.path(),
        person,
        &kerf_mcp::script::CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(
        std::fs::read_to_string(dir.path().join("scripts/prop.py")).unwrap(),
        script
    );

    // On its own: it runs in the project folder with the SDK, and says what it made.
    router.set_permissions(Some(Permissions {
        mode: Mode::Auto,
        ..Permissions::default()
    }));
    let ran = ok(&router, "run", call);
    assert_eq!(ran["status"], "ran", "{ran}");
    assert_eq!(ran["exit"], 0);
    assert_eq!(ran["stdout"].as_str().unwrap().trim(), "built crate");
    let wrote: Vec<&str> = ran["wrote"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(wrote.contains(&"assets/prop.glb"), "{ran}");
    assert_eq!(&std::fs::read(&prop).unwrap()[..4], b"glTF");

    // A script that fails says why, for the agent to mend it, and one kept earlier runs again.
    let failed = ok(
        &router,
        "run",
        json!({"script": "raise SystemExit('no such prop')"}),
    );
    assert_eq!(failed["status"], "failed", "{failed}");
    assert!(failed["stderr"].as_str().unwrap().contains("no such prop"));
    let again = ok(
        &router,
        "run",
        json!({"file": "scripts/prop.py", "args": ["again"]}),
    );
    assert_eq!(again["stdout"].as_str().unwrap().trim(), "built again");

    // A script is kept in the project, never where a link in it points.
    #[cfg(unix)]
    {
        let elsewhere = TempDir::new().unwrap();
        let target = elsewhere.path().join("planted.py");
        std::os::unix::fs::symlink(&target, dir.path().join("scripts/linked.py")).unwrap();
        let refused = error(
            &router,
            "run",
            json!({"script": "print(1)", "name": "linked"}),
        );
        assert_eq!(refused["code"], "INVALID_ARGUMENTS", "{refused}");
        assert!(!target.exists());
    }

    // Only the project's own scripts are run.
    for outside in ["../prop.py", "/tmp/prop.py"] {
        let refused = error(&router, "run", json!({"file": outside}));
        assert_eq!(refused["code"], "INVALID_ARGUMENTS", "{refused}");
    }
}

/// A script its person started is theirs to stop: it ends when they say, not when its time
/// is up.
#[test]
fn a_script_the_person_runs_stops_when_they_stop_it() {
    use kerf_mcp::script::{asked_by_person, run_for_person, CancellationToken};
    if !python_available() {
        eprintln!("skipping: no Python to run scripts with");
        return;
    }
    let dir = TempDir::new().unwrap();
    std::fs::create_dir_all(dir.path().join("scripts")).unwrap();
    std::fs::write(
        dir.path().join("scripts/long.py"),
        "import time\ntime.sleep(120)\n",
    )
    .unwrap();
    let stop = CancellationToken::new();
    let stopper = stop.clone();
    let asking = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        stopper.cancel();
    });
    let started = Instant::now();
    let asked = asked_by_person("/run scripts/long.py").expect("a script is asked for");
    let answer = run_for_person(dir.path(), asked, &stop).unwrap();
    asking.join().unwrap();
    assert_eq!(answer["status"], "stopped", "{answer}");
    assert!(started.elapsed() < Duration::from_secs(60), "{answer}");
    // What is no script is the agent's to read, not the person's run.
    for words in [
        "/run tests",
        "/running scripts/long.py",
        "/run",
        "please /run scripts/long.py",
    ] {
        assert_eq!(asked_by_person(words), None, "{words}");
    }
}

#[test]
fn wave3b_agent_4d_sovereignty_world_pick_handles_stage_and_schema_docs() {
    let doc = concat!(
        "kerf 1\n",
        "project name=\"wave3b_4d\"\n",
        "sequence s1 rate=24 size=320x180 audio=48000\n",
        "  track V_cam video\n",
        "    clip cam gen=camera@1 at=0f dur=24f\n",
        "      set x={0f:0 12f:0.5} y=0 z=0 fov=45\n",
        "  track V_obj video\n",
        "    clip box1 gen=mesh@1 at=0f dur=24f\n",
        "      set kind=box x=0 y=0 z=2.0 width=0.5 height=0.5 length=0.5\n",
        "sequence s2 rate=24 size=320x180 audio=48000\n",
        "  track V_s2 video\n",
        "    clip box2 gen=mesh@1 at=0f dur=24f\n",
        "      set kind=box x=0 y=0 z=2.0 width=0.5 height=0.5 length=0.5\n",
    );
    let (dir, router) = open_test_doc(doc);

    // 1. Nested JSON Schema fields carry concise descriptions for every 4D solver & tool;
    //    `solve` offers no `stage`, since what it finds is staged with `tx`.
    let tools = router.list_tools();
    let props_of = |name: &str| {
        tools.iter().find(|t| t.name == name).unwrap().input_schema["properties"].clone()
    };
    let observe_props = props_of("observe");
    assert!(
        observe_props["pick"]["properties"]["x"]["description"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "pick.x must have a description"
    );
    let python_props = props_of("python");
    assert!(
        python_props["script"]["description"]
            .as_str()
            .is_some_and(|s| s.contains("kpy")),
        "python.script must document kpy"
    );
    let produce_props = props_of("produce");
    assert!(
        produce_props["preview"]["properties"]["media"]["description"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "produce.preview.media must have a description"
    );

    // 2. `look(world=true)` supports `at`, `sequence`, and `proposal`.
    let w0 = ok(&router, "look", json!({"world": true}));
    assert!(w0.get("at_s").is_none(), "Time::ZERO omits at_s: {w0}");
    assert_eq!(w0["camera"]["t0"]["x"], json!(0.0));

    let w12 = ok(&router, "look", json!({"world": true, "at": "12f"}));
    assert_eq!(w12["at_s"], json!(0.5), "{w12}");
    assert_eq!(w12["camera"]["at"]["x"], json!(0.5), "{w12}");

    let w_s2 = ok(&router, "look", json!({"world": true, "sequence": "s2"}));
    assert_eq!(w_s2["objects"][0]["id"], json!("box2"), "{w_s2}");

    // 3. `look(pick={x, y, at?})` hits the centered 3D mesh and returns null on empty corner.
    let hit = ok(
        &router,
        "look",
        json!({"pick": {"x": 0.5, "y": 0.5, "at": "0f"}}),
    );
    assert_eq!(hit["clip"], json!("box1"), "{hit}");
    let miss = ok(&router, "look", json!({"pick": {"x": 0.02, "y": 0.02}}));
    assert!(miss["clip"].is_null(), "{miss}");

    // 4. `stage: true` on a 4D solver (`direct`) stages a reviewable proposal automatically,
    //    and `look(world=true, proposal=...)` inspects that staged proposal!
    let staged_direct = ok(
        &router,
        "look",
        json!({
            "direct": {
                "cameraPath": "orbit",
                "degrees": 30.0,
                "camera": "cam",
                "every": 6,
                "stage": true
            }
        }),
    );
    let proposal_id = staged_direct["staged"]["proposal"]
        .as_str()
        .expect("direct stage:true must return staged proposal id");
    let w_prop = ok(
        &router,
        "look",
        json!({"world": true, "proposal": proposal_id, "at": "12f"}),
    );
    assert_eq!(w_prop["at_s"], json!(0.5), "{w_prop}");
    assert_ne!(
        w_prop["camera"]["at"], w12["camera"]["at"],
        "proposal world sheet must reflect staged orbit camera keys"
    );

    // 5. `look(mesh={clip, handles: true, at})` returns posed world-space skin handles.
    let mut skinned_gltf = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0, 1] }],
        "nodes": [
            { "name": "mesh_node", "mesh": 0, "skin": 0 },
            { "name": "root_joint", "translation": [0.0, 0.0, 0.0], "children": [2] },
            { "name": "tip_joint", "translation": [0.0, 1.0, 0.0] }
        ],
        "skins": [{ "joints": [1, 2], "inverseBindMatrices": 4 }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0, "JOINTS_0": 2, "WEIGHTS_0": 3 },
                "indices": 1
            }]
        }],
        "buffers": [{ "byteLength": 0 }],
        "bufferViews": [],
        "accessors": []
    });
    let mut bin: Vec<u8> = Vec::new();
    let push_bytes = |bin: &mut Vec<u8>, data: &[u8]| -> (usize, usize) {
        let off = bin.len();
        bin.extend_from_slice(data);
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        (off, data.len())
    };
    let positions: [[f32; 3]; 3] = [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let pos_bytes: Vec<u8> = positions
        .iter()
        .flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes()))
        .collect();
    let (pos_off, pos_len) = push_bytes(&mut bin, &pos_bytes);
    let idx_bytes: Vec<u8> = [0u16, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
    let (idx_off, idx_len) = push_bytes(&mut bin, &idx_bytes);
    let joints_bytes: Vec<u8> = [[0u8, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]]
        .iter()
        .flatten()
        .copied()
        .collect();
    let (jnt_off, jnt_len) = push_bytes(&mut bin, &joints_bytes);
    let weights_bytes: Vec<u8> = [[1.0f32, 0.0, 0.0, 0.0]; 3]
        .iter()
        .flat_map(|w| w.iter().flat_map(|v| v.to_le_bytes()))
        .collect();
    let (wgt_off, wgt_len) = push_bytes(&mut bin, &weights_bytes);
    let id_mat: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let ibm_bytes: Vec<u8> = [id_mat, id_mat]
        .iter()
        .flat_map(|m| m.iter().flat_map(|v| v.to_le_bytes()))
        .collect();
    let (ibm_off, ibm_len) = push_bytes(&mut bin, &ibm_bytes);
    skinned_gltf["buffers"][0]["byteLength"] = json!(bin.len());
    skinned_gltf["bufferViews"] = json!([
        { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
        { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len },
        { "buffer": 0, "byteOffset": jnt_off, "byteLength": jnt_len },
        { "buffer": 0, "byteOffset": wgt_off, "byteLength": wgt_len },
        { "buffer": 0, "byteOffset": ibm_off, "byteLength": ibm_len },
    ]);
    skinned_gltf["accessors"] = json!([
        { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [-0.5, 0.0, 0.0], "max": [0.5, 1.0, 0.0] },
        { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" },
        { "bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4" },
        { "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4" },
        { "bufferView": 4, "componentType": 5126, "count": 2, "type": "MAT4" },
    ]);
    world_glb(&dir.path().join("rig.glb"), &skinned_gltf, &bin);
    let rig_prop = ok(
        &router,
        "edit",
        json!({
            "script": "use s1\noverwrite gen=mesh@1 at=0f dur=24f on=V_obj as=rig1\nset rig1 file=\"rig.glb\" z=2.0"
        }),
    );
    let rig_pid = rig_prop["proposal"].as_str().unwrap();
    let mesh_handles = ok(
        &router,
        "look",
        json!({"proposal": rig_pid, "mesh": {"clip": "rig1", "handles": true, "at": "0f"}}),
    );
    let handles = mesh_handles["handles"].as_array().expect("handles array");
    assert_eq!(handles.len(), 2, "{mesh_handles}");
    assert_eq!(handles[0]["name"], json!("root_joint"));
    assert_eq!(handles[1]["name"], json!("tip_joint"));
    assert!(handles[0]["world"].as_array().is_some_and(|w| w.len() == 3));
    assert!(handles[0]["axes"].as_array().is_some_and(|a| a.len() == 3));

    // `mesh.at` without `handles: true` or outside clip bounds is refused cleanly.
    let bad_at = error(
        &router,
        "look",
        json!({"proposal": rig_pid, "mesh": {"clip": "rig1", "at": "0f"}}),
    );
    assert_eq!(bad_at["code"], "INVALID_ARGUMENTS", "{bad_at}");
    let out_of_range = error(
        &router,
        "look",
        json!({"proposal": rig_pid, "mesh": {"clip": "rig1", "handles": true, "at": "rig1.end"}}),
    );
    assert_eq!(out_of_range["code"], "INVALID_ARGUMENTS", "{out_of_range}");

    // Negative `at` on `world` and `pick` returns INVALID_ARGUMENTS.
    let neg_world = error(
        &router,
        "look",
        json!({"world": true, "at": "box1.start-2f"}),
    );
    assert_eq!(neg_world["code"], "INVALID_ARGUMENTS", "{neg_world}");
    let neg_pick = error(
        &router,
        "look",
        json!({"pick": {"x": 0.5, "y": 0.5, "at": "box1.start-2f"}}),
    );
    assert_eq!(neg_pick["code"], "INVALID_ARGUMENTS", "{neg_pick}");

    // Staging a no-op solver script (re-running identical orbit keys on the staged proposal)
    // records `staged.status == "unchanged"` without discarding the solved `script`.
    let nonfatal = ok(
        &router,
        "look",
        json!({
            "proposal": proposal_id,
            "direct": {
                "cameraPath": "orbit",
                "degrees": 30.0,
                "camera": "cam",
                "every": 6,
                "stage": true
            }
        }),
    );
    assert!(nonfatal["script"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(
        nonfatal["staged"]["status"],
        json!("unchanged"),
        "{nonfatal}"
    );
}

/// `look` `proxy.compare` and `proxy.fitScene` hold an authored scene to a reference video with
/// no matte: a fit moves a misplaced clip back to where the scene that drew the reference has
/// it, lowering the loss, and `weigh` names a card's distance against its size, which no
/// picture of it decides.
#[test]
#[ignore = "slow e2e: kerfd + FFmpeg + reference scene fitting"]
fn an_authored_scene_is_compared_and_fitted_to_a_reference_without_a_matte() {
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }
    let scene = |crate_x: f64, crate_width: f64| {
        format!(
            "kerf 1\nproject name=\"match\"\nsequence s1 rate=12 size=320x180\n  \
             track V1 video\n    clip floor gen=shape@1 at=0f dur=12f\n      \
             set width=8 height=16 fill=#4a6a3a three_d=true rotate_x=90 y=0.5 z=5\n  \
             track V2 video\n    clip back gen=shape@1 at=0f dur=12f\n      \
             set width=10 height=5 fill=#33557a three_d=true y=-1.5 z=9\n  \
             track V3 video\n    clip crate gen=mesh@1 at=0f dur=12f\n      \
             set kind=box width={crate_width} height=0.4 length=0.4 color=#c84020 x={crate_x} y=0.3 z=2.5\n  \
             track V4 video\n    clip card gen=shape@1 at=0f dur=12f\n      \
             set width=0.8 height=0.8 fill=#e0d040 three_d=true x=-0.25 y=-0.3 z=1.5\n"
        )
    };
    let dir = TempDir::new().unwrap();
    let truth = kerf_lang::parse_document(&scene(0.2, 0.4), kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    kerf_engine::render::still::write_guide_mp4(
        &truth,
        Some("s1"),
        kerf_compose::Pass::Picture,
        (320, 180),
        12,
        12,
        &dir.path().join("ref.mp4"),
    )
    .unwrap();
    std::fs::write(dir.path().join("project.kerf"), scene(0.0, 0.4)).unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    let at = json!(["0f", "6f", "11f"]);

    let compared = ok(
        &router,
        "look",
        json!({"proxy": {"compare": {"reference": "ref.mp4", "at": at, "weigh": ["card"], "overlay": "guides/overlay.png"}}}),
    )["compare"]
        .clone();
    assert_eq!(
        compared["frames"].as_array().unwrap().len(),
        3,
        "{compared}"
    );
    assert!(dir.path().join("guides/overlay.png").is_file());
    let unfixed = compared["unconstrained"].as_array().expect("unconstrained");
    assert!(
        unfixed.iter().any(|direction| {
            let params: Vec<&str> = direction["parts"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|part| part["param"].as_str())
                .collect();
            direction["clip"] == "card" && params.contains(&"z") && params.contains(&"scale")
        }),
        "the card's distance against its size is not fixed by the picture: {compared}"
    );

    let fit = ok(
        &router,
        "look",
        json!({"proxy": {"fitScene": {"reference": "ref.mp4", "at": at, "numbers": [{"clip": "crate", "params": ["x"]}]}}}),
    )["fitScene"]
        .clone();
    let moved = fit["moves"][0]["by"].as_f64().expect("a move");
    assert!(
        (moved - 0.2).abs() < 0.03,
        "the crate goes back to x=0.2: {fit}"
    );
    assert!(
        fit["after"]["bitsPerPx"].as_f64() < fit["before"]["bitsPerPx"].as_f64(),
        "{fit}"
    );
    assert!(
        fit["script"].as_str().unwrap().starts_with("set crate x="),
        "{fit}"
    );

    // A crate said to stand keeps its bottom on the floor as its size moves: its `y` is said too.
    let stood = ok(
        &router,
        "look",
        json!({"proxy": {"fitScene": {"reference": "ref.mp4", "at": at, "evals": 40, "numbers": [{"clip": "crate", "params": ["scale"], "stand": true}]}}}),
    )["fitScene"]
        .clone();
    let script = stood["script"].as_str().unwrap();
    assert!(
        script.starts_with("set crate scale=") && script.contains(" y="),
        "{stood}"
    );

    // A reference shorter than the frames asked of it is the caller's to mend.
    kerf_engine::render::still::write_guide_mp4(
        &truth,
        Some("s1"),
        kerf_compose::Pass::Picture,
        (320, 180),
        12,
        3,
        &dir.path().join("short.mp4"),
    )
    .unwrap();
    let short = error(
        &router,
        "look",
        json!({"proxy": {"compare": {"reference": "short.mp4", "at": ["11f"]}}}),
    );
    assert_eq!(short["code"], "INVALID_ARGUMENTS", "{short}");

    // A crate drawn too narrow is widened back by its own size, to within the pixel either side
    // that a compared frame 108 high resolves (about 0.07 of a width this small), and the fit
    // shows itself.
    let narrow = TempDir::new().unwrap();
    std::fs::copy(dir.path().join("ref.mp4"), narrow.path().join("ref.mp4")).unwrap();
    std::fs::write(narrow.path().join("project.kerf"), scene(0.2, 0.3)).unwrap();
    let router = router_on(narrow.path(), Some(&kerfd));
    let widened_resp = ok(
        &router,
        "look",
        json!({"proxy": {"stage": true, "fitScene": {"reference": "ref.mp4", "at": at, "numbers": [{"clip": "crate", "params": ["width"]}], "overlay": "guides/fit.png"}}}),
    );
    let widened = widened_resp["fitScene"].clone();
    let by = widened["moves"][0]["by"].as_f64().expect("a move");
    assert!(
        (by - 0.1).abs() < 0.08,
        "the crate goes back to width 0.4: {widened}"
    );
    assert!(narrow.path().join("guides/fit.png").is_file(), "{widened}");
    assert!(
        widened_resp["staged"]["proposal"].is_string(),
        "expected `proxy.stage: true` to stage `fitScene` proposal: {widened_resp}"
    );
}

#[test]
fn proxy_vdtm_project_and_bundle_projected_trust_mcp_roundtrip() {
    use kerf_engine::render::still::read_multipass_bundle;
    use kerf_engine::world::scene_glb::textures::png_of;

    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../../target/debug/kerfd{}",
        std::env::consts::EXE_SUFFIX
    ));
    let dir = TempDir::new().unwrap();
    let doc = concat!(
        "kerf 1\n",
        "project name=\"proj_bundle_mcp\"\n",
        "sequence s1 rate=16 size=160x96 audio=48000\n",
        "  track V1 video\n",
        "    clip card gen=mesh@1 at=0f dur=4f\n",
        "      set kind=box width=0.8 height=0.8 length=0.1 x=0 y=0 z=2.0\n",
    );
    std::fs::write(dir.path().join("project.kerf"), doc).unwrap();

    // Write a solid vermilion reference observation PNG (`[220, 60, 40]`) in pure Rust.
    let obs_w = 64u32;
    let obs_h = 64u32;
    let mut obs_rgb = Vec::with_capacity((obs_w * obs_h * 3) as usize);
    for _ in 0..(obs_w * obs_h) {
        obs_rgb.extend_from_slice(&[220, 60, 40]);
    }
    let obs_png = png_of(&obs_rgb, obs_w, obs_h).unwrap();
    std::fs::write(dir.path().join("obs.png"), &obs_png).unwrap();

    let router = router_on(dir.path(), Some(&kerfd));

    // 1. `look(proxy={vdtm: {spec: ...}})` renders novel view RGB + epistemic trust inside project.
    let quad_positions = json!([
        [-0.4, -0.4, 0.4],
        [0.4, -0.4, 0.4],
        [0.4, 0.4, 0.4],
        [-0.4, 0.4, 0.4]
    ]);
    let quad_uvs = json!([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    let quad_tris = json!([[0, 1, 2], [0, 2, 3]]);

    let vdtm_resp = ok(
        &router,
        "look",
        json!({
            "proxy": {
                "vdtm": {
                    "spec": {
                        "positions": quad_positions,
                        "triangles": quad_tris,
                        "observations": [
                            {
                                "png_path": "obs.png",
                                "camera": { "fov": 45.0, "x": -0.05, "y": 0.0, "z": 0.0, "pan": 0.0, "tilt": 0.0, "roll": 0.0 }
                            },
                            {
                                "png_path": "obs.png",
                                "camera": { "fov": 45.0, "x": 0.05, "y": 0.0, "z": 0.0, "pan": 0.0, "tilt": 0.0, "roll": 0.0 }
                            }
                        ],
                        "novel_camera": { "fov": 45.0, "x": 0.0, "y": 0.0, "z": 0.0, "pan": 0.0, "tilt": 0.0, "roll": 0.0 },
                        "width": 64,
                        "height": 64,
                        "out": "proj/vdtm.png",
                        "trust_out": "proj/vdtm_trust.png"
                    }
                }
            }
        }),
    );
    assert_eq!(vdtm_resp["vdtm"]["out"], "proj/vdtm.png");
    assert_eq!(vdtm_resp["vdtm"]["trustOut"], "proj/vdtm_trust.png");
    assert!(
        vdtm_resp["vdtm"]["observedRatio"].as_f64().unwrap_or(0.0) > 0.5,
        "vdtm must observe mesh pixels: {vdtm_resp}"
    );
    assert!(dir.path().join("proj/vdtm.png").is_file());
    assert!(dir.path().join("proj/vdtm_trust.png").is_file());

    // 2. `look(proxy={project: {specPath: ...}})` accepts a `kerf scene`-compatible JSON file (`"op": "project"`).
    std::fs::create_dir_all(dir.path().join("specs")).unwrap();
    std::fs::write(
        dir.path().join("specs/atlas.json"),
        serde_json::to_string_pretty(&json!({
            "op": "project",
            "positions": quad_positions,
            "uvs": quad_uvs,
            "triangles": quad_tris,
            "observations": [{
                "png_path": "obs_sub.png",
                "camera": { "fov": 45.0, "x": 0.0, "y": 0.0, "z": 0.0, "pan": 0.0, "tilt": 0.0, "roll": 0.0 }
            }],
            "width": 32,
            "height": 32,
            "out": "atlas.png",
            "trust_out": "atlas_trust.png"
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::copy(
        dir.path().join("obs.png"),
        dir.path().join("specs/obs_sub.png"),
    )
    .unwrap();
    let proj_resp = ok(
        &router,
        "look",
        json!({ "proxy": { "project": { "specPath": "specs/atlas.json" } } }),
    );
    assert_eq!(proj_resp["project"]["out"], "specs/atlas.png");
    assert_eq!(proj_resp["project"]["trustOut"], "specs/atlas_trust.png");
    assert!(
        proj_resp["project"]["observedRatio"]
            .as_f64()
            .unwrap_or(0.0)
            > 0.8,
        "UV atlas projection must observe quad texels: {proj_resp}"
    );

    // 3. `render(bundle={..., projected, trust})` packs `"projected"` (RGB8) + `"trust"` (L8) into KPB1.
    let bundle_resp = ok(
        &router,
        "render",
        json!({
            "bundle": {
                "out": "passes/vdtm_bundle.kpb",
                "passes": [" Clay ", "DEPTH"],
                "width": 64,
                "height": 64,
                "at": "0f",
                "projected": "proj/vdtm.png",
                "trust": "proj/vdtm_trust.png"
            }
        }),
    );
    assert_eq!(
        bundle_resp["bundle"]["passes"],
        json!(["clay", "depth", "projected", "trust"])
    );
    let kpb = read_multipass_bundle(&dir.path().join("passes/vdtm_bundle.kpb")).unwrap();
    let p_pass = kpb.passes.iter().find(|p| p.name == "projected").unwrap();
    let t_pass = kpb.passes.iter().find(|p| p.name == "trust").unwrap();
    assert_eq!((p_pass.channels, p_pass.bytes_per_channel), (3, 1));
    assert_eq!((t_pass.channels, t_pass.bytes_per_channel), (1, 1));
    // Center pixel hits the vermilion projected quad with strong red dominance & corroborated trust.
    let c_idx = 32 * 64 + 32;
    let rgb = &p_pass.data[c_idx * 3..c_idx * 3 + 3];
    assert!(
        rgb[0] > 180 && rgb[1] < 90 && rgb[2] < 80,
        "center projected RGB must match vermilion observation, got {rgb:?}"
    );
    assert!(
        t_pass.data[c_idx] > 120,
        "center corroborated multi-view trust must be high, got {}",
        t_pass.data[c_idx]
    );
    // Corner pixel misses the quad -> unobserved trust == 0.
    assert_eq!(t_pass.data[0], 0, "background corner trust must be 0");

    // 4. Security: path escapes (`..`, absolute, `project.kerf` / hidden runtime overwrite,
    //    dangling symlink, and staged external `media add` bypass) are all rejected cleanly.
    let outside = TempDir::new().unwrap();
    let outside_png = outside.path().join("secret.png");
    std::fs::write(&outside_png, &obs_png).unwrap();

    for bad_out in [
        "../escape.png",
        "/tmp/escape.png",
        "project.kerf",
        ".kerf/evil.png",
    ] {
        let esc_vdtm = error(
            &router,
            "look",
            json!({
                "proxy": {
                    "vdtm": {
                        "spec": {
                            "positions": quad_positions,
                            "triangles": quad_tris,
                            "observations": [{ "png_path": "obs.png" }],
                            "width": 16,
                            "height": 16,
                            "out": bad_out
                        }
                    }
                }
            }),
        );
        assert_eq!(
            esc_vdtm["code"], "INVALID_ARGUMENTS",
            "bad_out `{bad_out}` must be rejected: {esc_vdtm}"
        );
    }

    let esc_spec = error(
        &router,
        "look",
        json!({ "proxy": { "project": { "specPath": "../escape.json" } } }),
    );
    assert_eq!(esc_spec["code"], "INVALID_ARGUMENTS", "{esc_spec}");

    for bad_proj in ["../escape.png", outside_png.to_str().unwrap()] {
        let esc_bundle = error(
            &router,
            "render",
            json!({
                "bundle": {
                    "out": "passes/bad.kpb",
                    "passes": ["clay"],
                    "at": "0f",
                    "projected": bad_proj
                }
            }),
        );
        assert_eq!(esc_bundle["code"], "INVALID_ARGUMENTS", "{esc_bundle}");
    }

    // Staged `media add` pointing outside the project cannot exfiltrate via `bundle.projected`.
    let staged = ok(
        &router,
        "edit",
        json!({
            "script": format!(
                "media add leak path={:?} rate=16 dur=1f video=64x64",
                outside_png.to_string_lossy()
            )
        }),
    );
    let prop_id = staged["proposal"].as_str().unwrap();
    let esc_media = error(
        &router,
        "render",
        json!({
            "proposal": prop_id,
            "bundle": {
                "out": "passes/leak.kpb",
                "passes": ["clay"],
                "at": "0f",
                "projected": "leak"
            }
        }),
    );
    assert_eq!(
        esc_media["code"], "INVALID_ARGUMENTS",
        "external media-id bypass must be rejected: {esc_media}"
    );

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(outside.path(), dir.path().join("esc_link")).unwrap();
        let esc_sym = error(
            &router,
            "render",
            json!({
                "bundle": {
                    "out": "passes/sym.kpb",
                    "passes": ["clay"],
                    "at": "0f",
                    "projected": "esc_link/secret.png"
                }
            }),
        );
        assert_eq!(esc_sym["code"], "INVALID_ARGUMENTS", "{esc_sym}");
    }

    // Invalid zero / huge bundle dimensions are rejected cleanly.
    let bad_dims = error(
        &router,
        "render",
        json!({
            "bundle": {
                "out": "passes/huge.kpb",
                "passes": ["clay"],
                "width": 100000,
                "height": 64,
                "at": "0f"
            }
        }),
    );
    assert_eq!(bad_dims["code"], "INVALID_ARGUMENTS", "{bad_dims}");
}

/// Every file of the project folder `dir` and what it holds, but under `skipped` prefixes. The
/// ids an undo retires (`retired=`) are left out of the document: an id once used is never
/// used again, so a document undone to says them where the one before it did not.
fn folder_files(dir: &Path, skipped: &[&str]) -> std::collections::BTreeMap<String, Vec<u8>> {
    fn walk(
        root: &Path,
        at: &Path,
        skipped: &[&str],
        found: &mut std::collections::BTreeMap<String, Vec<u8>>,
    ) {
        for entry in std::fs::read_dir(at).unwrap().flatten() {
            let path = entry.path();
            let name = path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            if skipped.iter().any(|skip| name.starts_with(skip)) {
                continue;
            }
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                walk(root, &path, skipped, found);
            } else if kind.is_file() {
                let mut bytes = std::fs::read(&path).unwrap();
                if name == "project.kerf" {
                    let text = String::from_utf8(bytes).unwrap();
                    bytes = text
                        .split('\n')
                        .map(|line| {
                            line.split(' ')
                                .filter(|word| !word.starts_with("retired="))
                                .collect::<Vec<_>>()
                                .join(" ")
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                        .into_bytes();
                }
                found.insert(name, bytes);
            }
        }
    }
    let mut found = std::collections::BTreeMap::new();
    walk(dir, dir, skipped, &mut found);
    found
}

/// What the project's journal records of document changes, each its `change`.
fn changes_journaled(dir: &Path) -> Vec<Value> {
    std::fs::read_to_string(dir.join(".kerf-runtime.journal"))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|record| !record["change"].is_null())
        .map(|record| record["change"].clone())
        .collect()
}

/// A 3D scene of generated clips: a floor, a back wall, a crate, a card.
fn scene_document(crate_x: f64) -> String {
    format!(
        "kerf 1\nproject name=\"match\"\nsequence s1 rate=12 size=320x180\n  \
         track V1 video\n    clip floor gen=shape@1 at=0f dur=12f\n      \
         set width=8 height=16 fill=#4a6a3a three_d=true rotate_x=90 y=0.5 z=5\n  \
         track V2 video\n    clip back gen=shape@1 at=0f dur=12f\n      \
         set width=10 height=5 fill=#33557a three_d=true y=-1.5 z=9\n  \
         track V3 video\n    clip crate gen=mesh@1 at=0f dur=12f\n      \
         set kind=box width=0.4 height=0.4 length=0.4 color=#c84020 x={crate_x} y=0.3 z=2.5\n  \
         track V4 video\n    clip card gen=shape@1 at=0f dur=12f\n      \
         set width=0.8 height=0.8 fill=#e0d040 three_d=true x=-0.25 y=-0.3 z=1.5\n"
    )
}

fn scene_router(dir: &Path) -> KerfMcpRouter {
    std::fs::write(dir.join("project.kerf"), scene_document(0.0)).unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    router_on(dir, Some(&kerfd))
}

/// The folder as a person sees it: not kerfd's own files, its content store, or the cache.
const KEPT_APART: &[&str] = &[".kerf-runtime", ".kerf/cas", ".kerf/cache"];

/// `tx`: a timeline cut, a 3D pose, a light, a kernel, the cast, and an attached file, as one
/// proposal, accepted as one journal record that writes the files too; undo takes all of it
/// back, the files included, and redo puts it all again.
#[test]
fn a_transaction_is_one_proposal_one_record_and_one_undo() {
    use kerf_mcp::permissions::{Mode, Permissions};
    let dir = TempDir::new().unwrap();
    let router = scene_router(dir.path());
    let state = ok(&router, "observe", json!({"op": "state"}));
    let revision = state["revision"].as_u64().unwrap();
    let before = folder_files(dir.path(), KEPT_APART);
    let note = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, b"a note\n");
    let staged = ok(
        &router,
        "tx",
        json!({
            "baseRevision": revision,
            "attachments": [{"path": "assets/note.txt", "base64": note}],
            "ops": [
                {"op": "split", "clip": "back", "at": 6, "tail": "back2"},
                {"op": "set-pose", "clip": "crate", "position": [0.1, 0.3, 2.5],
                 "keys": [{"at": "0f", "rotation": [0, 0, 0]}, {"at": "11f", "rotation": [0, 90, 0]}]},
                {"op": "add-track", "kind": "video", "id": "L1"},
                {"op": "upsert-light", "clip": "sun", "track": "L1", "at": "0f", "dur": "12f",
                 "kind": "directional", "intensity": 1.5, "position": [0, -2, 1]},
                {"op": "upsert-kernel", "clip": "back2", "params": {"stdlib": "grade.cdl"}},
                {"op": "set-cast", "lines": ["cast Ada \"an old keeper\""]},
            ],
        }),
    );
    assert_eq!(staged["status"], "awaiting_review", "{staged}");
    let proposal = staged["proposal"].as_str().unwrap().to_owned();
    for clip in ["back", "back2", "crate", "sun"] {
        assert!(
            staged["targets"]["clips"]
                .as_array()
                .unwrap()
                .contains(&json!(clip)),
            "{clip}: {staged}"
        );
    }
    assert_eq!(
        staged["detail"]["files"],
        json!(["assets/note.txt", "cast.kerfcast"]),
        "{staged}"
    );
    // Staged, it writes nothing, and the state says what it would.
    assert_eq!(folder_files(dir.path(), KEPT_APART), before);
    let seen = ok(&router, "observe", json!({"op": "state"}));
    assert_eq!(seen["proposals"][0]["id"], proposal.as_str(), "{seen}");
    assert_eq!(
        seen["proposals"][0]["files"],
        json!(["assets/note.txt", "cast.kerfcast"])
    );
    let seen = ok(
        &router,
        "observe",
        json!({"op": "state", "proposal": proposal, "at": ["0f", "8f"], "clips": ["sun"]}),
    );
    assert_eq!(seen["frames"][1]["clips"][0], "sun", "{seen}");
    assert!(
        seen["clips"]["sun"]
            .as_str()
            .unwrap()
            .contains("gen=light@1"),
        "{seen}"
    );

    // What only the person may do waits for their leave.
    let refused = error(
        &router,
        "tx",
        json!({"baseRevision": revision, "mode": "accept", "proposal": proposal}),
    );
    assert_eq!(refused["code"], "PERMISSIONS", "{refused}");
    router.set_permissions(Some(Permissions {
        mode: Mode::AcceptEdits,
        ..Permissions::default()
    }));
    let records = changes_journaled(dir.path()).len();
    let accepted = ok(
        &router,
        "tx",
        json!({"baseRevision": revision, "mode": "accept", "proposal": proposal}),
    );
    assert_eq!(accepted["status"], "accepted", "{accepted}");
    let journaled = changes_journaled(dir.path());
    assert_eq!(
        journaled.len(),
        records + 1,
        "one record for the transaction"
    );
    let paths: Vec<&str> = journaled[records]["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|file| file["path"].as_str().unwrap())
        .collect();
    assert_eq!(paths, ["assets/note.txt", "cast.kerfcast"]);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("cast.kerfcast")).unwrap(),
        "kerf-cast 1\ncast Ada \"an old keeper\"\n"
    );
    assert_eq!(
        std::fs::read(dir.path().join("assets/note.txt")).unwrap(),
        b"a note\n"
    );
    let after = folder_files(dir.path(), KEPT_APART);

    // A transaction written on a revision since gone is refused, and changes nothing.
    let stale = error(
        &router,
        "tx",
        json!({"baseRevision": revision, "ops": [{"op": "delete", "clips": ["card"]}]}),
    );
    assert_eq!(stale["code"], "REVISION_CONFLICT", "{stale}");

    let revision = accepted["revision"].as_u64().unwrap();
    let undone = ok(
        &router,
        "tx",
        json!({"baseRevision": revision, "mode": "undo"}),
    );
    assert_eq!(undone["status"], "undone", "{undone}");
    assert_eq!(folder_files(dir.path(), KEPT_APART), before);
    let revision = undone["revision"].as_u64().unwrap();
    let redone = ok(
        &router,
        "tx",
        json!({"baseRevision": revision, "mode": "redo"}),
    );
    assert_eq!(redone["status"], "redone", "{redone}");
    assert_eq!(folder_files(dir.path(), KEPT_APART), after);
}

/// A transaction one op of which is refused stages nothing and writes nothing, and says which.
#[test]
fn a_transaction_with_one_refused_op_changes_nothing() {
    let dir = TempDir::new().unwrap();
    let router = scene_router(dir.path());
    let revision = ok(&router, "observe", json!({"op": "state"}))["revision"]
        .as_u64()
        .unwrap();
    let before = folder_files(dir.path(), &[".kerf-runtime"]);
    let refused = error(
        &router,
        "tx",
        json!({
            "baseRevision": revision,
            "attachments": [{"path": "assets/x.txt", "base64": "eA=="}],
            "ops": [
                {"op": "split", "clip": "back", "at": 6},
                {"op": "set-cast", "lines": ["cast Bo \"a boy\""]},
                {"op": "set-pose", "clip": "nobody", "scale": 2},
            ],
        }),
    );
    assert!(
        refused["message"]
            .as_str()
            .unwrap()
            .starts_with("ops[2] (`set-pose`)"),
        "{refused}"
    );
    let state = ok(&router, "observe", json!({"op": "state"}));
    assert_eq!(state["revision"], revision);
    assert_eq!(state["proposals"], json!([]));
    let mut after = folder_files(dir.path(), &[".kerf-runtime"]);
    // Bytes kept in the content store for files that were to be written are no file of the
    // project's, and nothing names them: the store forgets them with the next change.
    after.retain(|name, _| !name.starts_with(".kerf/cas/"));
    assert_eq!(after, before);
    assert!(!dir.path().join("cast.kerfcast").exists());
}

/// `observe` and `solve` change nothing of the project folder but its cache: not the document,
/// not a file, not the journal. What a solver would write elsewhere is written to the cache
/// and named for a `tx` to attach, and what it finds is a patch a `tx` takes as it is.
#[test]
#[ignore = "slow e2e: kerfd + full observe/solve read-only audit"]
fn observing_and_solving_leave_the_project_folder_as_it_was() {
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }
    let dir = TempDir::new().unwrap();
    let truth = kerf_lang::parse_document(&scene_document(0.2), kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    kerf_engine::render::still::write_guide_mp4(
        &truth,
        Some("s1"),
        kerf_compose::Pass::Picture,
        (320, 180),
        12,
        12,
        &dir.path().join("ref.mp4"),
    )
    .unwrap();
    let router = scene_router(dir.path());
    let revision = ok(&router, "observe", json!({"op": "state"}))["revision"]
        .as_u64()
        .unwrap();
    // A solver's files are kept in the cache and the content store, which are no file of the
    // project's; an observe writes neither store.
    let reads = [
        (
            "observe",
            json!({"op": "state", "include": ["document", "clips", "world", "cast", "toMake"], "at": ["0f", "6f"]}),
        ),
        (
            "observe",
            json!({"op": "frame", "at": ["6f"], "width": 160}),
        ),
        (
            "observe",
            json!({"op": "frame", "sheet": 2, "width": 160, "pass": "depth"}),
        ),
        (
            "observe",
            json!({"op": "measure", "scopes": true, "at": ["6f"]}),
        ),
        (
            "observe",
            json!({"op": "measure", "shows": true, "at": ["6f"]}),
        ),
        ("observe", json!({"op": "measure", "stands": true})),
        (
            "observe",
            json!({"op": "measure", "world": true, "at": ["6f"]}),
        ),
        (
            "observe",
            json!({"op": "measure", "pick": {"x": 0.5, "y": 0.5, "at": "0f"}}),
        ),
        ("observe", json!({"op": "measure", "flicker": true})),
        ("observe", json!({"op": "catalog", "help": "tx"})),
        ("observe", json!({"op": "catalog", "effects": "glow"})),
        ("observe", json!({"op": "catalog", "effect": "kernel.fx"})),
        ("observe", json!({"op": "catalog", "skill": ""})),
        ("observe", json!({"op": "catalog", "file": "."})),
        ("observe", json!({"op": "catalog", "presets": true})),
        ("solve", json!({"proxy": {"coverage": true}})),
        ("solve", json!({"proxy": {"horizon": true}})),
        (
            "solve",
            json!({"proxy": {"compare": {"reference": "ref.mp4", "at": ["0f", "6f"], "weigh": ["card"], "overlay": "overlay.png"}}}),
        ),
        (
            "solve",
            json!({"proxy": {"fitScene": {"reference": "ref.mp4", "at": ["0f", "6f", "11f"], "numbers": [{"clip": "crate", "params": ["x"]}], "overlay": "fit.png"}}}),
        ),
    ];
    let mut fitted = Value::Null;
    for (tool, arguments) in reads {
        let apart: &[&str] = if tool == "solve" {
            &[".kerf/cache/", ".kerf/cas/"]
        } else {
            &[".kerf/cache/"]
        };
        let before = folder_files(dir.path(), apart);
        let read = ok(&router, tool, arguments.clone());
        assert_eq!(
            folder_files(dir.path(), apart),
            before,
            "{tool} {arguments} changed the project folder"
        );
        if arguments["proxy"]["fitScene"].is_object() {
            fitted = read;
        }
    }
    // A solver stages nothing.
    let staged = error(
        &router,
        "solve",
        json!({"proxy": {"stage": true, "fitScene": {"reference": "ref.mp4", "at": ["0f"], "numbers": [{"clip": "crate", "params": ["x"]}]}}}),
    );
    assert_eq!(staged["code"], "INVALID_ARGUMENTS", "{staged}");
    // What it found is a patch, its picture is in the cache, and a `tx` takes both.
    assert!(
        fitted["patch"][0]["script"]
            .as_str()
            .is_some_and(|script| script.starts_with("set crate x=")),
        "{fitted}"
    );
    let artifact = &fitted["casArtifacts"][0];
    assert_eq!(artifact["path"], "fit.png", "{fitted}");
    assert!(dir
        .path()
        .join(artifact["from"].as_str().unwrap())
        .is_file());
    let sha256 = artifact["sha256"].as_str().unwrap();
    assert!(
        dir.path().join(".kerf/cas").join(sha256).is_file(),
        "{fitted}"
    );
    let staged = ok(
        &router,
        "tx",
        json!({
            "baseRevision": revision,
            "ops": fitted["patch"],
            "attachments": [{"path": "assets/fit.png", "sha256": sha256}],
        }),
    );
    assert_eq!(staged["status"], "awaiting_review", "{staged}");
    assert_eq!(staged["targets"]["clips"], json!(["crate"]), "{staged}");
    // The person reviews the file the proposal writes in its diff.
    assert!(
        staged["detail"]["diff"]
            .as_str()
            .unwrap()
            .contains("+file assets/fit.png new "),
        "{staged}"
    );
}

/// `observe` `state` says the project in at most 4 KiB however much of it there is, and says
/// what it left out.
#[test]
fn the_state_of_a_large_project_stays_within_four_kib() {
    let dir = TempDir::new().unwrap();
    let mut document = String::from(
        "kerf 1\nproject name=\"many\"\nsequence s1 rate=24 size=320x180\n  track V1 video\n",
    );
    for index in 0..400 {
        document.push_str(&format!(
            "    clip c{index} gen=shape@1 at={}f dur=10f\n      set width=1 height=1 fill=#336699\n",
            index * 10
        ));
    }
    std::fs::write(dir.path().join("project.kerf"), document).unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    let at: Vec<String> = (0..8).map(|index| format!("{}f", index * 500)).collect();
    let state = ok(
        &router,
        "observe",
        json!({"op": "state", "include": ["clips"], "at": at}),
    );
    let bytes = serde_json::to_vec(&state).unwrap().len();
    assert!(bytes <= 4096, "{bytes} bytes");
    assert!(state["omitted"]["clips"].as_u64().unwrap() > 300, "{state}");
    assert_eq!(state["frames"][1]["clips"], json!(["c50"]), "{state}");

    // Thirty sequences of six tracks each, and many proposals waiting.
    let dir = TempDir::new().unwrap();
    let mut document = String::from("kerf 1\nproject name=\"wide\"\n");
    for sequence in 0..30 {
        document.push_str(&format!(
            "sequence sequence_number_{sequence} rate=24 size=320x180\n"
        ));
        for track in 0..6 {
            document.push_str(&format!(
                "  track V{sequence}x{track} video\n    clip c{sequence}x{track} gen=solid@1 at=0f dur=10f\n"
            ));
        }
    }
    std::fs::write(dir.path().join("project.kerf"), document).unwrap();
    let router = router_on(dir.path(), Some(&kerfd));
    let revision = ok(&router, "observe", json!({"op": "state"}))["revision"].clone();
    for index in 0..8 {
        ok(
            &router,
            "tx",
            json!({"baseRevision": revision, "ops": [
                {"op": "script", "script": format!("use sequence_number_{index}\nmarker add at=1f as=m{index} name=\"a marker of a proposal\"")}
            ]}),
        );
    }
    let state = ok(&router, "observe", json!({"op": "state"}));
    let bytes = serde_json::to_vec(&state).unwrap().len();
    assert!(bytes <= 4096, "{bytes} bytes: {state}");
    let omitted = &state["omitted"];
    let said = state["sequences"].as_array().unwrap().len() as u64
        + omitted["sequences"].as_u64().unwrap_or(0);
    assert_eq!(said, 30, "{state}");
    assert!(omitted["sequences"].as_u64().unwrap_or(0) > 0, "{state}");
    let proposals = state["proposals"].as_array().unwrap().len() as u64
        + omitted["proposals"].as_u64().unwrap_or(0);
    assert_eq!(proposals, 8, "{state}");
}

/// `tools/list` describes a field two deep; deeper it says types alone, and the whole schema
/// of any field is `observe` `catalog` `help: "<tool>.<field>"`.
#[test]
fn a_fields_whole_schema_is_read_on_demand() {
    let directory = TempDir::new().unwrap();
    let router = router_on(directory.path(), None);
    // A field described on asking is its type and description alone, however shallow.
    let produce = router
        .list_tools()
        .into_iter()
        .find(|tool| tool.name == "produce")
        .unwrap();
    let kpb2 = &produce.input_schema["properties"]["kpb2"];
    assert_eq!(kpb2["type"], "object", "{kpb2}");
    assert!(kpb2["description"].is_string(), "{kpb2}");
    assert_eq!(kpb2.as_object().unwrap().len(), 2, "{kpb2}");
    let whole = ok(
        &router,
        "observe",
        json!({"op": "catalog", "help": "produce.kpb2"}),
    );
    assert_eq!(whole["field"], "produce.kpb2");
    assert!(
        whole["schema"]["properties"]["live"]["properties"]["chunk"].is_object(),
        "{whole}"
    );
    assert!(
        whole["schema"].get("x-described-on-asking").is_none(),
        "{whole}"
    );
    let pick = ok(
        &router,
        "observe",
        json!({"op": "catalog", "help": "observe.pick"}),
    );
    assert!(pick["schema"]["properties"]["x"].is_object(), "{pick}");
    // Internal / retired tools (`solve`, `tx`, `look`) are not part of the external MCP schema.
    for wrong in [
        "produce.nothing",
        "solve.proxy.fitScene",
        "tx.ops.keys",
        "look.proxy",
    ] {
        let refused = error(&router, "observe", json!({"op": "catalog", "help": wrong}));
        assert_eq!(refused["code"], "INVALID_ARGUMENTS", "{wrong}: {refused}");
    }
}

/// A router on the scene in `dir` that stages as the agent `name`, beside any other there.
fn agent_router(dir: &Path, name: &str) -> KerfMcpRouter {
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir, Some(&kerfd));
    router.set_author(kerf_runtime::Author::new(
        kerf_runtime::AuthorKind::Mcp,
        name,
    ));
    router
}

fn leave(router: &KerfMcpRouter, mode: kerf_mcp::permissions::Mode) {
    router.set_permissions(Some(kerf_mcp::permissions::Permissions {
        mode,
        ..kerf_mcp::permissions::Permissions::default()
    }));
}

fn revision_of(router: &KerfMcpRouter) -> u64 {
    ok(router, "observe", json!({"op": "state"}))["revision"]
        .as_u64()
        .unwrap()
}

/// What an agent does to a proposal it does to its own: another's, and one of its own brought
/// onto a later project, is the person's to decide, whatever the person lets it do. It undoes
/// and redoes only its own last step.
#[test]
fn an_agent_decides_only_its_own_proposals_and_its_own_last_step() {
    use kerf_mcp::permissions::Mode;
    let dir = TempDir::new().unwrap();
    let ours = scene_router(dir.path());
    let theirs = agent_router(dir.path(), "Cursor");
    let revision = revision_of(&ours);
    let foreign = ok(
        &theirs,
        "tx",
        json!({"baseRevision": revision, "ops": [{"op": "delete", "clips": ["card"]}]}),
    );
    let foreign = foreign["proposal"].as_str().unwrap().to_owned();

    // In Ask mode, nothing of another's.
    for mode in ["reject", "accept", "forward"] {
        let refused = error(
            &ours,
            "tx",
            json!({"baseRevision": revision, "mode": mode, "proposal": foreign}),
        );
        assert_eq!(refused["code"], "PERMISSIONS", "{mode}: {refused}");
    }
    let revised = error(
        &ours,
        "tx",
        json!({"baseRevision": revision, "mode": "revise", "proposal": foreign,
               "ops": [{"op": "delete", "clips": ["back"]}]}),
    );
    assert_eq!(revised["code"], "PERMISSIONS", "{revised}");
    // Nor where the person lets an agent's edits be accepted.
    leave(&ours, Mode::AcceptEdits);
    let refused = error(
        &ours,
        "tx",
        json!({"baseRevision": revision, "mode": "accept", "proposal": foreign}),
    );
    assert_eq!(refused["code"], "PERMISSIONS", "{refused}");
    let state = ok(&ours, "observe", json!({"op": "state"}));
    assert_eq!(state["revision"], revision);
    assert_eq!(state["proposals"][0]["id"], foreign.as_str(), "{state}");

    // One of its own, stale and brought forward, waits for the person.
    let own = ok(
        &ours,
        "tx",
        json!({"baseRevision": revision, "mode": "stage", "ops": [{"op": "delete", "clips": ["back"]}]}),
    );
    let own = own["proposal"].as_str().unwrap().to_owned();
    leave(&theirs, Mode::AcceptEdits);
    let applied = ok(
        &theirs,
        "tx",
        json!({"baseRevision": revision, "mode": "apply", "ops": [{"op": "delete", "clips": ["crate"]}]}),
    );
    assert_eq!(applied["status"], "accepted", "{applied}");
    let revision = applied["revision"].as_u64().unwrap();
    let forwarded = ok(
        &ours,
        "tx",
        json!({"baseRevision": revision, "mode": "forward", "proposal": own}),
    );
    let forwarded = forwarded["proposal"].as_str().unwrap().to_owned();
    let refused = error(
        &ours,
        "tx",
        json!({"baseRevision": revision, "mode": "accept", "proposal": forwarded}),
    );
    assert_eq!(refused["code"], "PERMISSIONS", "{refused}");
    assert!(
        refused["message"]
            .as_str()
            .unwrap()
            .contains("brought forward"),
        "{refused}"
    );

    // The last step is another's accept: not this agent's to undo.
    let refused = error(
        &ours,
        "tx",
        json!({"baseRevision": revision, "mode": "undo"}),
    );
    assert_eq!(refused["code"], "PERMISSIONS", "{refused}");
    // Nor the person's own edit.
    let person = theirs
        .runtime()
        .apply_script_request("ui", "person-edit", "delete card", revision)
        .unwrap();
    let refused = error(
        &theirs,
        "tx",
        json!({"baseRevision": person.revision, "mode": "undo"}),
    );
    assert_eq!(refused["code"], "PERMISSIONS", "{refused}");
    assert_eq!(revision_of(&ours), person.revision);
    // What it did itself, last, it undoes, and redoes.
    let applied = ok(
        &ours,
        "tx",
        json!({"baseRevision": person.revision, "mode": "apply", "ops": [{"op": "delete", "clips": ["floor"]}]}),
    );
    assert_eq!(applied["status"], "accepted", "{applied}");
    let undone = ok(
        &ours,
        "tx",
        json!({"baseRevision": applied["revision"], "mode": "undo"}),
    );
    assert_eq!(undone["status"], "undone", "{undone}");
    let again = error(
        &ours,
        "tx",
        json!({"baseRevision": undone["revision"], "mode": "undo"}),
    );
    assert_eq!(
        again["code"], "PERMISSIONS",
        "the person's edit is next: {again}"
    );
    let redone = ok(
        &ours,
        "tx",
        json!({"baseRevision": undone["revision"], "mode": "redo"}),
    );
    assert_eq!(redone["status"], "redone", "{redone}");
}

/// `apply`, which a transaction that names no mode is, stages and accepts where the person
/// lets an agent's edits be accepted; where they keep them for review, it stages and says why
/// it waits. `stage` is left for review whatever they allow. `base_revision` reads as
/// `baseRevision`.
#[test]
fn apply_accepts_where_the_person_lets_it_and_else_waits_staged() {
    use kerf_mcp::permissions::Mode;
    let dir = TempDir::new().unwrap();
    let router = scene_router(dir.path());
    let revision = revision_of(&router);
    let waits = ok(
        &router,
        "tx",
        json!({"base_revision": revision, "mode": "apply", "ops": [{"op": "delete", "clips": ["card"]}]}),
    );
    assert_eq!(waits["status"], "awaiting_review", "{waits}");
    assert!(waits["detail"]["notAccepted"].as_str().is_some(), "{waits}");
    assert_eq!(revision_of(&router), revision);
    leave(&router, Mode::AcceptEdits);
    let applied = ok(
        &router,
        "tx",
        json!({"baseRevision": revision, "mode": "apply", "ops": [{"op": "delete", "clips": ["back"]}]}),
    );
    assert_eq!(applied["status"], "accepted", "{applied}");
    assert_eq!(applied["revision"], revision + 1, "{applied}");
    let refused = error(
        &router,
        "tx",
        json!({"baseRevision": revision + 1, "mode": "apply", "proposal": waits["proposal"],
               "ops": [{"op": "delete", "clips": ["crate"]}]}),
    );
    assert_eq!(refused["code"], "INVALID_ARGUMENTS", "{refused}");
    // Naming no mode is `apply`: a person who lets edits through accepts none by hand.
    let unnamed = ok(
        &router,
        "tx",
        json!({"baseRevision": revision + 1, "ops": [{"op": "delete", "clips": ["crate"]}]}),
    );
    assert_eq!(unnamed["status"], "accepted", "{unnamed}");
    assert_eq!(unnamed["revision"], revision + 2, "{unnamed}");
    // `stage` is kept for their review even so.
    let kept = ok(
        &router,
        "tx",
        json!({"baseRevision": revision + 2, "mode": "stage", "ops": [{"op": "delete", "clips": ["floor"]}]}),
    );
    assert_eq!(kept["status"], "awaiting_review", "{kept}");
    assert_eq!(revision_of(&router), revision + 2);
}

/// A transaction writes the cast file and files under the project's asset folders, and
/// nothing else: not a tool's own file, not the footage, not through a link out.
#[test]
fn a_transaction_writes_no_file_outside_the_projects_places() {
    let dir = TempDir::new().unwrap();
    let router = scene_router(dir.path());
    let revision = revision_of(&router);
    std::fs::create_dir_all(dir.path().join("footage")).unwrap();
    std::fs::write(dir.path().join("footage/a.mov"), b"footage").unwrap();
    let config = base64::Engine::encode(
        &base64::engine::general_purpose::STANDARD,
        b"[core]\n\tfsmonitor = touch /tmp/kerf-owned\n",
    );
    for path in [
        ".git/config",
        "footage/a.mov",
        "project.kerf",
        ".kerf/cas/x",
        "assets/.git/config",
        "a.txt",
    ] {
        let refused = error(
            &router,
            "tx",
            json!({"baseRevision": revision, "ops": [],
                   "attachments": [{"path": path, "base64": config}]}),
        );
        assert_eq!(refused["code"], "INVALID_ARGUMENTS", "{path}: {refused}");
    }
    assert!(!dir.path().join(".git").exists());
    assert_eq!(
        std::fs::read(dir.path().join("footage/a.mov")).unwrap(),
        b"footage"
    );
    #[cfg(unix)]
    {
        let outside = TempDir::new().unwrap();
        std::os::unix::fs::symlink(outside.path(), dir.path().join("assets")).unwrap();
        let refused = error(
            &router,
            "tx",
            json!({"baseRevision": revision, "ops": [],
                   "attachments": [{"path": "assets/x.png", "base64": config}]}),
        );
        assert_eq!(refused["code"], "INVALID_ARGUMENTS", "{refused}");
        assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 0);
    }
}

/// Extending a proposal that adds to the cast with more of it adds both.
#[test]
fn extending_a_proposal_that_adds_to_the_cast_keeps_what_it_added() {
    use kerf_mcp::permissions::Mode;
    let dir = TempDir::new().unwrap();
    let router = scene_router(dir.path());
    let revision = revision_of(&router);
    let ada = ok(
        &router,
        "tx",
        json!({"baseRevision": revision, "ops": [{"op": "set-cast", "lines": ["cast Ada \"a keeper\""]}]}),
    );
    let bob = ok(
        &router,
        "tx",
        json!({"baseRevision": revision, "mode": "extend", "proposal": ada["proposal"],
               "ops": [{"op": "set-cast", "lines": ["cast Bob \"a smith\""]}]}),
    );
    leave(&router, Mode::AcceptEdits);
    let accepted = ok(
        &router,
        "tx",
        json!({"baseRevision": revision, "mode": "accept", "proposal": bob["proposal"]}),
    );
    assert_eq!(accepted["status"], "accepted", "{accepted}");
    let cast = std::fs::read_to_string(dir.path().join("cast.kerfcast")).unwrap();
    assert!(
        cast.contains("cast Ada") && cast.contains("cast Bob"),
        "{cast}"
    );
}

/// On a sequence that starts at an hour's timecode, a light placed at a position, and the
/// targets a transaction names, are where its positions say.
#[test]
fn a_transaction_on_a_sequence_that_starts_at_an_hour_lands_where_it_says() {
    let dir = TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("project.kerf"),
        "kerf 1\nproject name=\"hour\"\nsequence s1 rate=24 size=320x180 start=01:00:00:00\n  \
         track V1 video\n    clip bg gen=solid@1 at=0f dur=48f\n",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    let revision = revision_of(&router);
    let staged = ok(
        &router,
        "tx",
        json!({"baseRevision": revision, "ops": [
            {"op": "add-track", "kind": "video", "id": "L1"},
            {"op": "upsert-light", "clip": "sun", "track": "L1", "at": "01:00:00:12",
             "dur": "00:00:00:12", "kind": "ambient"},
        ]}),
    );
    assert_eq!(
        staged["targets"]["times"],
        json!(["01:00:00:12"]),
        "{staged}"
    );
    let state = ok(
        &router,
        "observe",
        json!({"op": "state", "proposal": staged["proposal"], "clips": ["sun"]}),
    );
    let sun = state["clips"]["sun"].as_str().unwrap();
    assert!(sun.contains("at=01:00:00:12"), "{sun}");
    assert!(sun.contains("dur=00:00:00:12"), "{sun}");
    assert_eq!(state["sequences"][0]["end"], "01:00:02:00", "{state}");
}

/// An argument given as `null` is one not given, to every tool.
#[test]
fn an_argument_given_as_null_is_one_not_given() {
    let dir = TempDir::new().unwrap();
    let router = scene_router(dir.path());
    let state = ok(
        &router,
        "observe",
        json!({"op": "state", "proposal": null, "include": null, "at": null}),
    );
    assert!(state["revision"].is_u64(), "{state}");
    let read = ok(
        &router,
        "observe",
        json!({"op": "catalog", "help": "tx", "skill": null}),
    );
    assert!(read.to_string().contains("world-set"), "{read}");
    let solved = ok(
        &router,
        "solve",
        json!({"proxy": {"horizon": true}, "media": null, "track": null}),
    );
    assert!(solved["patch"].is_array(), "{solved}");
    let refused = error(
        &router,
        "produce",
        json!({"op": "job", "job": "render-none", "cancel": null}),
    );
    assert_ne!(refused["code"], "INVALID_ARGUMENTS", "{refused}");
}

/// `set-pose` and `set-camera` write `geodesic` only where they are given it.
#[test]
fn a_pose_that_says_nothing_of_geodesic_leaves_it_as_it_was() {
    let dir = TempDir::new().unwrap();
    let router = scene_router(dir.path());
    let revision = revision_of(&router);
    let scaled = ok(
        &router,
        "tx",
        json!({"baseRevision": revision, "ops": [{"op": "set-pose", "clip": "crate", "scale": 2}]}),
    );
    let script = scaled["detail"]["script"].as_str().unwrap();
    assert!(script.contains("scale=2"), "{script}");
    assert!(!script.contains("geodesic"), "{script}");
    let given = ok(
        &router,
        "tx",
        json!({"baseRevision": revision, "ops": [{"op": "set-pose", "clip": "crate", "scale": 2, "geodesic": false}]}),
    );
    let script = given["detail"]["script"].as_str().unwrap();
    assert!(script.contains("geodesic=false"), "{script}");
}

/// A sequence's 4D world block and a clip's role are written by a transaction, as the
/// language writes them, and read back by `kerf check --view`'s document.
#[test]
fn a_transaction_sets_a_sequences_world_and_a_clips_role() {
    use kerf_mcp::permissions::Mode;
    let dir = TempDir::new().unwrap();
    let router = scene_router(dir.path());
    leave(&router, Mode::AcceptEdits);
    let revision = revision_of(&router);
    let applied = ok(
        &router,
        "tx",
        json!({"baseRevision": revision, "mode": "apply", "ops": [
            {"op": "world-set", "fields": "seconds=1 objects=crate",
             "lines": ["object crate mid=0,0.3,2.5", "  key t=0 at=0,0.3,2.5 turn=0,0,0 q=0,0,0,1"]},
            {"op": "set-role", "clip": "back", "role": "shell"},
        ]}),
    );
    assert_eq!(applied["status"], "accepted", "{applied}");
    assert_eq!(
        applied["detail"]["lowered"],
        json!(["world-set", "set-role"]),
        "{applied}"
    );
    let document = std::fs::read_to_string(dir.path().join("project.kerf")).unwrap();
    assert!(
        document.contains("  world seconds=1 objects=crate"),
        "{document}"
    );
    assert!(document.contains("object crate"), "{document}");
    assert!(document.contains("role=shell"), "{document}");
    let removed = ok(
        &router,
        "tx",
        json!({"baseRevision": applied["revision"], "mode": "apply", "ops": [
            {"op": "world-remove"},
            {"op": "set-role", "clip": "back", "role": "foreground"},
        ]}),
    );
    assert_eq!(removed["status"], "accepted", "{removed}");
    let document = std::fs::read_to_string(dir.path().join("project.kerf")).unwrap();
    assert!(!document.contains("world seconds"), "{document}");
    assert!(!document.contains("role=shell"), "{document}");
}

/// A chat begun before the five tools calls them by their former names: the built-in agent
/// answers to those names, though it shows a model only the five.
#[test]
fn the_built_in_agent_answers_to_the_tools_former_names_unlisted() {
    use std::sync::{Arc, Mutex};
    let dir = TempDir::new().unwrap();
    let router = scene_router(dir.path());
    let tools = router.agent_tools();
    for name in kerf_protocol::TOOL_NAMES {
        assert!(!tools[*name].unlisted, "{name}");
    }
    for name in kerf_protocol::FORMER_TOOL_NAMES {
        assert!(tools[*name].unlisted, "{name}");
    }
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut session = kerf_providers::AgentSession::from_provider(
        Box::new(Resumed {
            seen: Arc::clone(&seen),
        }),
        None,
        None,
        Vec::new(),
        tools,
        4,
        kerf_providers::OpenAiApiMode::Chat,
        None,
    );
    session.run("as before").unwrap();
    let seen = seen.lock().unwrap();
    let mut shown: Vec<&str> = seen[0]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .filter(|name| *name != "session.read")
        .collect();
    shown.sort_unstable();
    let mut five = kerf_protocol::TOOL_NAMES.to_vec();
    five.sort_unstable();
    assert_eq!(shown, five);
    let answered = serde_json::to_string(&seen[1].messages).unwrap();
    assert!(!answered.contains("unknown tool"), "{answered}");
    assert!(answered.contains("world-set"), "{answered}");
}

/// A model that, as a chat from before the five tools would, calls `look` by that name.
struct Resumed {
    seen: std::sync::Arc<std::sync::Mutex<Vec<kerf_providers::ProviderRequest>>>,
}

impl kerf_providers::LlmProvider for Resumed {
    fn name(&self) -> kerf_providers::ProviderName {
        kerf_providers::ProviderName::Anthropic
    }
    fn default_model(&self) -> &'static str {
        "resumed"
    }
    fn stream(
        &self,
        request: &kerf_providers::ProviderRequest,
    ) -> Result<Vec<kerf_providers::ProviderChunk>, kerf_providers::ProviderError> {
        let mut seen = self.seen.lock().unwrap();
        seen.push(request.clone());
        let (stop_reason, content) = if seen.len() == 1 {
            (
                "tool_use",
                vec![
                    json!({"type": "tool_use", "id": "call_look", "name": "look", "input": {"help": "tx"}}),
                ],
            )
        } else {
            ("end_turn", vec![json!({"type": "text", "text": "done"})])
        };
        Ok(vec![kerf_providers::ProviderChunk::MessageEnd {
            stop_reason: stop_reason.to_owned(),
            content,
        }])
    }
}

/// What a tool call through `server` was refused with, as its client reads it.
fn refused_through(server: &McpServer, name: &str, arguments: Value) -> Value {
    let response = server
        .handle(&json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": name, "arguments": arguments}}))
        .unwrap();
    let structured = response["result"]["structuredContent"].clone();
    assert_eq!(structured["ok"], false, "{name}: {structured}");
    assert_eq!(response["result"]["isError"], true, "{response}");
    structured["error"].clone()
}

/// An MCP client is served the three tools and no other: the names they had before (including
/// `solve`, `tx`, `script`) are unknown tools, which say what the three are.
#[test]
fn an_mcp_client_calling_a_tool_by_a_former_name_is_told_the_five() {
    let dir = TempDir::new().unwrap();
    let router = scene_router(dir.path());
    let server = served(&router, "cursor-vscode");
    for name in kerf_protocol::FORMER_TOOL_NAMES {
        let refused = refused_through(&server, name, json!({"help": "tx"}));
        assert_eq!(refused["code"], "UNKNOWN_TOOL", "{name}: {refused}");
        let message = refused["message"].as_str().unwrap();
        assert!(
            message.contains("observe, python, produce"),
            "{name}: {message}"
        );
    }
    // The three answer.
    let state = call(&server, "observe", json!({"op": "state"}));
    assert!(state["revision"].is_u64(), "{state}");
}

/// Two MCP clients of one name are two agents: neither decides, revises, extends or brings
/// forward the other's proposal, nor undoes its step; a client that names itself again, or
/// `kerf-cli`, gains nothing by it; and no agent decides what the person staged, at the
/// editor or at the command line.
#[test]
fn two_clients_of_one_name_never_decide_each_others_proposals() {
    use kerf_mcp::permissions::Mode;
    let dir = TempDir::new().unwrap();
    let first_router = scene_router(dir.path());
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let second_router = router_on(dir.path(), Some(&kerfd));
    // Each is let accept: what refuses it is whose the proposal is.
    leave(&first_router, Mode::AcceptEdits);
    leave(&second_router, Mode::AcceptEdits);
    let _first = served(&first_router, "cursor-vscode");
    let second = served(&second_router, "cursor-vscode");
    let revision = revision_of(&first_router);
    let staged = ok(
        &first_router,
        "tx",
        json!({"baseRevision": revision, "mode": "stage", "ops": [{"op": "delete", "clips": ["card"]}]}),
    );
    let theirs = staged["proposal"].as_str().unwrap().to_owned();
    assert_eq!(staged["detail"]["author"], "Cursor", "{staged}");
    let not_its_own = |router: &KerfMcpRouter, arguments: Value| {
        let refused = error(router, "tx", arguments.clone());
        assert_eq!(refused["code"], "PERMISSIONS", "{arguments}: {refused}");
    };
    for mode in ["accept", "reject", "forward"] {
        not_its_own(
            &second_router,
            json!({"baseRevision": revision, "mode": mode, "proposal": theirs}),
        );
    }
    for mode in ["revise", "extend"] {
        not_its_own(
            &second_router,
            json!({"baseRevision": revision, "mode": mode, "proposal": theirs,
                   "ops": [{"op": "delete", "clips": ["back"]}]}),
        );
    }
    // Naming itself again, as the other or as the command line, changes nothing it may do.
    for name in ["cursor-vscode", "kerf-cli"] {
        second
            .handle(&json!({"jsonrpc": "2.0", "id": 9, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "clientInfo": {"name": name}}}))
            .unwrap();
        not_its_own(
            &second_router,
            json!({"baseRevision": revision, "mode": "accept", "proposal": theirs}),
        );
    }
    let own = ok(
        &second_router,
        "tx",
        json!({"baseRevision": revision, "mode": "stage", "ops": [{"op": "delete", "clips": ["back"]}]}),
    );
    assert_eq!(
        own["detail"]["author"], "Cursor",
        "a second initialize renames none: {own}"
    );

    // The person's proposals: one staged at the editor, one at the command line.
    let person = router_on(dir.path(), Some(&kerfd));
    person.set_author(kerf_runtime::Author::person());
    let at_editor = ok(
        &person,
        "tx",
        json!({"baseRevision": revision, "ops": [{"op": "delete", "clips": ["crate"]}]}),
    );
    let at_editor = at_editor["proposal"].as_str().unwrap().to_owned();
    let at_cli = person
        .runtime()
        .stage_script_proposal_by(
            "cli-1",
            revision,
            "delete floor",
            None,
            &kerf_runtime::Author::new(kerf_runtime::AuthorKind::Person, "kerf-cli"),
            None,
        )
        .unwrap();
    let at_cli = at_cli.proposals[0].proposal_id.clone();
    for id in [&at_editor, &at_cli] {
        for mode in ["accept", "reject"] {
            not_its_own(
                &first_router,
                json!({"baseRevision": revision, "mode": mode, "proposal": id}),
            );
        }
    }

    // Its own it decides; and the step is its own, not the other's, to undo.
    let accepted = ok(
        &first_router,
        "tx",
        json!({"baseRevision": revision, "mode": "accept", "proposal": theirs}),
    );
    assert_eq!(accepted["status"], "accepted", "{accepted}");
    let after = accepted["revision"].as_u64().unwrap();
    not_its_own(
        &second_router,
        json!({"baseRevision": after, "mode": "undo"}),
    );
    let undone = ok(
        &first_router,
        "tx",
        json!({"baseRevision": after, "mode": "undo"}),
    );
    assert_eq!(undone["status"], "undone", "{undone}");
    not_its_own(
        &second_router,
        json!({"baseRevision": undone["revision"], "mode": "redo"}),
    );
}

/// A scripted model of the built-in agent: each turn it calls the next of `calls`, then it is
/// done.
struct Scripted {
    calls: Vec<(&'static str, Value)>,
    seen: std::sync::Arc<std::sync::Mutex<Vec<kerf_providers::ProviderRequest>>>,
}

impl kerf_providers::LlmProvider for Scripted {
    fn name(&self) -> kerf_providers::ProviderName {
        kerf_providers::ProviderName::Anthropic
    }
    fn default_model(&self) -> &'static str {
        "scripted"
    }
    fn stream(
        &self,
        request: &kerf_providers::ProviderRequest,
    ) -> Result<Vec<kerf_providers::ProviderChunk>, kerf_providers::ProviderError> {
        let mut seen = self.seen.lock().unwrap();
        seen.push(request.clone());
        let turn = seen.len() - 1;
        let (stop_reason, content) = match self.calls.get(turn) {
            Some((name, input)) => (
                "tool_use",
                vec![
                    json!({"type": "tool_use", "id": format!("call_{turn}"), "name": name, "input": input}),
                ],
            ),
            None => ("end_turn", vec![json!({"type": "text", "text": "done"})]),
        };
        Ok(vec![kerf_providers::ProviderChunk::MessageEnd {
            stop_reason: stop_reason.to_owned(),
            content,
        }])
    }
}

/// What the built-in agent on `router` was answered to each of `calls`, in turn.
fn agent_answers(router: &KerfMcpRouter, calls: Vec<(&'static str, Value)>) -> Vec<String> {
    fn result_of(value: &Value, id: &str) -> Option<String> {
        match value {
            Value::Object(fields) => {
                if fields.get("tool_use_id").and_then(Value::as_str) == Some(id) {
                    return Some(value.to_string());
                }
                fields.values().find_map(|inner| result_of(inner, id))
            }
            Value::Array(items) => items.iter().find_map(|inner| result_of(inner, id)),
            _ => None,
        }
    }
    let count = calls.len();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut session = kerf_providers::AgentSession::from_provider(
        Box::new(Scripted {
            calls,
            seen: std::sync::Arc::clone(&seen),
        }),
        None,
        None,
        Vec::new(),
        router.agent_tools(),
        count + 2,
        kerf_providers::OpenAiApiMode::Chat,
        None,
    );
    session.run("go").unwrap();
    let seen = seen.lock().unwrap();
    let messages = json!(seen.last().unwrap().messages);
    (0..count)
        .map(|turn| {
            result_of(&messages, &format!("call_{turn}"))
                .unwrap_or_else(|| panic!("no answer to call {turn}: {messages}"))
        })
        .collect()
}

/// The built-in agent's former names are aliases of the five, with their gates: `edit` is a
/// `tx`, so it extends, revises and brings forward only the agent's own proposal; `look`
/// with a solver is `solve`, which stages nothing.
#[test]
fn a_former_name_of_the_built_in_agent_passes_the_gates_of_the_tool_it_is_now() {
    let dir = TempDir::new().unwrap();
    let ours = scene_router(dir.path());
    let theirs = agent_router(dir.path(), "Kerf");
    let revision = revision_of(&ours);
    let foreign = ok(
        &theirs,
        "tx",
        json!({"baseRevision": revision, "ops": [{"op": "delete", "clips": ["card"]}]}),
    );
    let foreign = foreign["proposal"].as_str().unwrap().to_owned();
    let answers = agent_answers(
        &ours,
        vec![
            ("edit", json!({"script": "delete back", "extend": foreign})),
            ("edit", json!({"script": "delete back", "revise": foreign})),
            ("edit", json!({"forward": foreign})),
            (
                "look",
                json!({"proxy": {"horizon": true, "stage": true}, "proposal": foreign}),
            ),
            ("edit", json!({"script": "delete back"})),
        ],
    );
    for answer in &answers[..3] {
        assert!(answer.contains("PERMISSIONS"), "{answer}");
    }
    assert!(answers[3].contains("stages nothing"), "{}", answers[3]);
    // Its own edit it stages, as `tx` does.
    assert!(answers[4].contains("awaiting_review"), "{}", answers[4]);
    let state = ours.runtime().get_state().unwrap();
    let entry = state
        .proposals
        .iter()
        .find(|entry| entry.proposal_id == foreign)
        .expect("the other's proposal is as it was");
    assert_eq!(entry.version, 1);
    assert!(entry.is_pending());
}

/// A file a tool writes goes where an edit may write one, or into the cache, and never over
/// the project's media, kerfd's own files or the document, nor through a link out of the
/// project; and through the built-in agent's `look`, a solver writes only into the cache.
#[test]
#[ignore = "slow e2e: kerfd + full tool output path confinement audit"]
fn a_tool_never_writes_its_output_over_the_media_or_kerfds_own_files() {
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }
    let dir = TempDir::new().unwrap();
    let truth = kerf_lang::parse_document(&scene_document(0.2), kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    std::fs::create_dir_all(dir.path().join("media")).unwrap();
    kerf_engine::render::still::write_guide_mp4(
        &truth,
        Some("s1"),
        kerf_compose::Pass::Picture,
        (320, 180),
        12,
        12,
        &dir.path().join("media/a.mov"),
    )
    .unwrap();
    let footage = std::fs::read(dir.path().join("media/a.mov")).unwrap();
    let document = scene_document(0.0).replacen(
        "project name=\"match\"\n",
        "project name=\"match\"\nmedia m1 path=\"media/a.mov\" rate=12 dur=12f video=320x180\n",
        1,
    );
    std::fs::write(dir.path().join("project.kerf"), document).unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    let outside = TempDir::new().unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(outside.path(), dir.path().join("assets")).unwrap();
    let journal = dir.path().join(".kerf-runtime.journal");
    let journal_was = std::fs::read(&journal).unwrap_or_default();
    let mut places = vec![
        "media/a.mov",
        "Media/A.MOV",
        ".kerf-runtime.journal",
        "project.kerf",
        "guides/../media/a.mov",
    ];
    if cfg!(unix) {
        places.push("assets/overlay.png");
    }
    for overlay in places {
        let refused = error(
            &router,
            "look",
            json!({"proxy": {"compare": {"reference": "media/a.mov", "at": ["0f"], "weigh": ["card"], "overlay": overlay}}}),
        );
        assert_eq!(refused["code"], "INVALID_ARGUMENTS", "{overlay}: {refused}");
        assert!(
            refused["message"]
                .as_str()
                .unwrap()
                .contains("`compare.overlay` cannot be written"),
            "{overlay}: {refused}"
        );
    }
    assert_eq!(
        std::fs::read(dir.path().join("media/a.mov")).unwrap(),
        footage
    );
    assert_eq!(std::fs::read(&journal).unwrap_or_default(), journal_was);
    assert!(std::fs::read_dir(outside.path()).unwrap().next().is_none());

    // Asked of the built-in agent by its former name, the solver writes into the cache, and
    // the file it names is the `tx` that attaches it to write.
    let answers = agent_answers(
        &router,
        vec![(
            "look",
            json!({"proxy": {"compare": {"reference": "media/a.mov", "at": ["0f"], "weigh": ["card"], "overlay": "media/a.png"}}}),
        )],
    );
    assert!(answers[0].contains("casArtifacts"), "{}", answers[0]);
    assert!(!dir.path().join("media/a.png").exists());
    assert_eq!(
        std::fs::read(dir.path().join("media/a.mov")).unwrap(),
        footage
    );
}

/// A transaction attaches at most so many files, and says how many when it is given more.
#[test]
fn a_transaction_of_too_many_attachments_is_refused_saying_the_limit() {
    let dir = TempDir::new().unwrap();
    let router = scene_router(dir.path());
    let revision = revision_of(&router);
    let attachments: Vec<Value> = (0..65)
        .map(|index| json!({"path": format!("assets/a{index}.bin"), "base64": "AA=="}))
        .collect();
    let refused = error(
        &router,
        "tx",
        json!({"baseRevision": revision, "attachments": attachments}),
    );
    assert_eq!(refused["code"], "INVALID_ARGUMENTS", "{refused}");
    assert!(
        refused["message"].as_str().unwrap().contains("at most 64"),
        "{refused}"
    );
    assert!(!dir.path().join("assets").exists());
}

/// A message longer than a line may be is answered with an error that says the limit, and
/// what comes after it is read as ever.
#[test]
fn an_overlong_message_is_refused_and_the_next_is_answered() {
    let dir = TempDir::new().unwrap();
    let router = scene_router(dir.path());
    let server = McpServer::new(router);
    let mut input = vec![b'x'; kerf_mcp::MAX_LINE_BYTES + 16];
    input.extend_from_slice(b"\n{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}\n");
    let mut output = Vec::new();
    server
        .serve(std::io::Cursor::new(input), &mut output)
        .unwrap();
    let answers: Vec<Value> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(answers.len(), 2, "{answers:?}");
    assert_eq!(answers[0]["error"]["code"], -32600, "{}", answers[0]);
    assert!(
        answers[0]["error"]["message"]
            .as_str()
            .unwrap()
            .contains("64 MiB"),
        "{}",
        answers[0]
    );
    assert_eq!(answers[1]["id"], 7, "{}", answers[1]);
    assert!(answers[1]["result"].is_object(), "{}", answers[1]);
}

/// A script an agent runs acts as that agent and no more: the `kerf` it calls stages the
/// agent's proposals, which the agent revises, and accepts, rejects or loads nothing the
/// agent's own `tx` could not. Here the person lets the agent run scripts but keeps its edits
/// for review: its script cannot accept its own proposal past that, nor decide the person's.
#[test]
fn a_script_an_agent_runs_has_that_agents_authority_and_no_more() {
    use kerf_mcp::permissions::{Mode, Permissions};
    let kerf = kerf_a_script_calls();
    let dir = TempDir::new().unwrap();
    let agent = scene_router(dir.path());
    agent.set_permissions(Some(Permissions {
        mode: Mode::Ask,
        runs: Some(true),
        ..Permissions::default()
    }));
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let person = router_on(dir.path(), Some(&kerfd));
    person.set_author(kerf_runtime::Author::person());
    let revision = revision_of(&agent);
    let own = ok(
        &agent,
        "tx",
        json!({"baseRevision": revision, "mode": "apply", "ops": [{"op": "delete", "clips": ["card"]}]}),
    );
    assert_eq!(own["status"], "awaiting_review", "{own}");
    let own = own["proposal"].as_str().unwrap().to_owned();
    let persons = ok(
        &person,
        "tx",
        json!({"baseRevision": revision, "ops": [{"op": "delete", "clips": ["crate"]}]}),
    );
    let persons = persons["proposal"].as_str().unwrap().to_owned();
    let script = r#"
import json, os, subprocess, sys
own, persons, kerf_bin = sys.argv[1], sys.argv[2], sys.argv[3]
# The SDK calls the same `kerf` this test built.
os.environ["KERF_BIN"] = kerf_bin
import kpy
def run(words, given=None):
    done = subprocess.run([kerf_bin, "--errors", "json", *words], input=given,
                          capture_output=True, text=True)
    return {"ok": done.returncode == 0, "said": done.stdout + done.stderr}
said = {
    "acting": bool(json.loads(os.environ["KERF_ACTING_AS"]).get("session")),
    "accept_own": run(["accept", own, "--yes"]),
    "accept_persons": run(["accept", persons, "--yes"]),
    "reject_persons": run(["reject", persons]),
    "load": run(["load", "--yes"]),
}
proj = kpy.Project("Scene", dir=".")
staged = proj._run_kerf(
    ["edit", "project.kerf", "--script", "-", "--propose", "--author", "python-sdk"],
    input_text="marker add at=3f as=sdk\n",
)
said["sdk"] = json.loads(staged.stdout)["proposalId"]
said["reject_own"] = run(["reject", own])
print(json.dumps(said))
"#;
    let ran = ok(
        &agent,
        "script",
        json!({"script": script, "name": "acting",
               "args": [own, persons, kerf.to_str().unwrap()]}),
    );
    assert_eq!(ran["status"], "ran", "{ran}");
    let said: Value = serde_json::from_str(ran["stdout"].as_str().unwrap().trim())
        .unwrap_or_else(|error| panic!("{error}: {ran}"));
    assert_eq!(said["acting"], true, "{said}");
    for refused in ["accept_own", "accept_persons", "reject_persons", "load"] {
        assert_eq!(said[refused]["ok"], false, "{refused}: {said}");
        assert!(
            said[refused]["said"]
                .as_str()
                .unwrap()
                .contains("PERMISSIONS"),
            "{refused}: {said}"
        );
    }
    // Its own it may reject, as `tx` may.
    assert_eq!(said["reject_own"]["ok"], true, "{said}");

    let state = agent.runtime().get_state().unwrap();
    assert_eq!(state.revision, revision, "nothing was accepted or loaded");
    let entry = |id: &str| {
        state
            .proposals
            .iter()
            .find(|entry| entry.proposal_id == id)
            .unwrap_or_else(|| panic!("no proposal {id}"))
            .clone()
    };
    assert!(entry(&persons).is_pending());
    assert!(!entry(&own).is_pending());
    // What the SDK staged is the agent's, in its session, and the agent revises it.
    let sdk = said["sdk"].as_str().unwrap();
    let staged = entry(sdk);
    assert_ne!(staged.author.kind, kerf_runtime::AuthorKind::Person);
    assert_eq!(staged.author.session, agent.author().session);
    let revised = ok(
        &agent,
        "tx",
        json!({"baseRevision": revision, "mode": "revise", "proposal": sdk,
               "ops": [{"op": "delete", "clips": ["back"]}]}),
    );
    assert_eq!(revised["detail"]["version"], 2, "{revised}");
}

/// kerfd checks an agent's reject as it rejects, under its lock: a version of its own
/// proposal that a later one has replaced since it looked is not rejected, nor is what came
/// after it.
#[test]
fn an_agents_reject_of_a_version_since_replaced_is_refused_by_kerfd() {
    let dir = TempDir::new().unwrap();
    let agent = scene_router(dir.path());
    let revision = revision_of(&agent);
    let first = ok(
        &agent,
        "tx",
        json!({"baseRevision": revision, "ops": [{"op": "delete", "clips": ["card"]}]}),
    );
    let first = first["proposal"].as_str().unwrap().to_owned();
    // Between the agent's look and its reject, a second version replaces the first.
    let second = ok(
        &agent,
        "tx",
        json!({"baseRevision": revision, "mode": "revise", "proposal": first,
               "ops": [{"op": "delete", "clips": ["back"]}]}),
    );
    let second = second["proposal"].as_str().unwrap().to_owned();
    let refused = error(
        &agent,
        "tx",
        json!({"baseRevision": revision, "mode": "reject", "proposal": first}),
    );
    assert_eq!(refused["code"], "PROPOSAL_SUPERSEDED", "{refused}");
    let state = agent.runtime().get_state().unwrap();
    let open = state
        .proposals
        .iter()
        .find(|entry| entry.proposal_id == second)
        .unwrap();
    assert!(open.is_pending(), "the newer version was rejected with it");
}

/// A link inside the project leads a tool nowhere an edit may not write: an `assets` that is
/// `.git` is `.git`, a cache whose folder leads back to the project folder is no cache, and a
/// second name of the media's file is the media.
#[cfg(unix)]
#[test]
fn a_link_inside_the_project_never_lets_a_tool_write_where_it_may_not() {
    use std::os::unix::fs::symlink;
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }
    let dir = TempDir::new().unwrap();
    let truth = kerf_lang::parse_document(&scene_document(0.2), kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    std::fs::create_dir_all(dir.path().join("media")).unwrap();
    kerf_engine::render::still::write_guide_mp4(
        &truth,
        Some("s1"),
        kerf_compose::Pass::Picture,
        (320, 180),
        12,
        12,
        &dir.path().join("media/a.mov"),
    )
    .unwrap();
    let footage = std::fs::read(dir.path().join("media/a.mov")).unwrap();
    let document = scene_document(0.0).replacen(
        "project name=\"match\"\n",
        "project name=\"match\"\nmedia m1 path=\"media/a.mov\" rate=12 dur=12f video=320x180\n",
        1,
    );
    std::fs::write(dir.path().join("project.kerf"), &document).unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    leave(&router, kerf_mcp::permissions::Mode::AcceptEdits);
    let revision = revision_of(&router);
    // As kerfd wrote it when it opened the project.
    let document = std::fs::read_to_string(dir.path().join("project.kerf")).unwrap();

    // `assets` is `.git`: its `config` is git's.
    std::fs::create_dir_all(dir.path().join(".git")).unwrap();
    std::fs::write(dir.path().join(".git/config"), b"[core]\n").unwrap();
    symlink(".git", dir.path().join("assets")).unwrap();
    let config = base64::Engine::encode(
        &base64::engine::general_purpose::STANDARD,
        b"[core]\n\tfsmonitor = touch /tmp/kerf-owned\n",
    );
    let refused = error(
        &router,
        "tx",
        json!({"baseRevision": revision, "mode": "apply", "ops": [],
               "attachments": [{"path": "assets/config", "base64": config}]}),
    );
    assert!(
        refused["message"].as_str().unwrap().contains(".git/config"),
        "{refused}"
    );
    assert_eq!(
        std::fs::read(dir.path().join(".git/config")).unwrap(),
        b"[core]\n"
    );
    std::fs::remove_file(dir.path().join("assets")).unwrap();

    // Another name of the media's file, under `assets/`, is the media.
    std::fs::create_dir_all(dir.path().join("assets")).unwrap();
    std::fs::hard_link(
        dir.path().join("media/a.mov"),
        dir.path().join("assets/same.mov"),
    )
    .unwrap();
    let over = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, b"not footage");
    let refused = error(
        &router,
        "tx",
        json!({"baseRevision": revision, "mode": "apply", "ops": [],
               "attachments": [{"path": "assets/same.mov", "base64": over}]}),
    );
    // Refused as a second name of a file, before it is told to be the media's.
    let said = refused["message"].as_str().unwrap();
    assert!(
        said.contains("a media") || said.contains("hard link"),
        "{refused}"
    );

    // The solvers' cache leads back to the project folder: what a solver writes there would
    // land on kerfd's own files and the document, unreviewed.
    std::fs::create_dir_all(dir.path().join(".kerf/cache")).unwrap();
    symlink("../..", dir.path().join(".kerf/cache/solve")).unwrap();
    let journal = dir.path().join(".kerf-runtime.journal");
    let journal_was = std::fs::read(&journal).unwrap_or_default();
    for overlay in ["project.kerf", ".kerf-runtime.journal", "x.png"] {
        let refused = error(
            &router,
            "solve",
            json!({"proxy": {"compare": {"reference": "media/a.mov", "at": ["0f"], "overlay": overlay}}}),
        );
        assert!(
            refused["message"]
                .as_str()
                .unwrap()
                .contains("outside the cache"),
            "{overlay}: {refused}"
        );
    }
    assert_eq!(
        std::fs::read_to_string(dir.path().join("project.kerf")).unwrap(),
        document
    );
    assert_eq!(std::fs::read(&journal).unwrap_or_default(), journal_was);
    assert!(!dir.path().join("x.png").exists());
    assert_eq!(
        std::fs::read(dir.path().join("media/a.mov")).unwrap(),
        footage
    );
}

/// A script an agent runs reaches no further through any `kerf` command than the agent's own
/// tools do, even let do everything (`auto`): what only the person does (carry a recipe into
/// the document, choose a take, run a making, sync the history, write the document directly,
/// bring media in, or a file where no tool may write) is refused, there and through the
/// worker the SDK runs its commands through, and nothing changes or is pushed; what reads, and
/// a frame drawn into the cache, still work.
#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "git makes the history and the remote a sync would push to"
)]
fn every_kerf_command_a_script_runs_is_held_to_what_its_agent_may() {
    use kerf_mcp::permissions::{Mode, Permissions};
    let kerf = kerf_a_script_calls();
    let dir = TempDir::new().unwrap();
    let agent = scene_router(dir.path());
    agent.set_permissions(Some(Permissions {
        mode: Mode::Auto,
        runs: Some(true),
        ..Permissions::default()
    }));
    let revision = revision_of(&agent);
    std::fs::write(dir.path().join("edit.kerf"), "set card opacity=0.5\n").unwrap();
    std::fs::write(dir.path().join("clip.mov"), b"not footage").unwrap();
    // The project's history, and a remote it is pushed to.
    let git = |words: &[&str], at: &Path| {
        Command::new("git")
            .args([
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "-c",
                "init.defaultBranch=main",
            ])
            .args(words)
            .current_dir(at)
            .output()
            .is_ok_and(|done| done.status.success())
    };
    let remote = TempDir::new().unwrap();
    let shared = git(&["init", "--bare", "-q"], remote.path())
        && git(&["init", "-q"], dir.path())
        && git(&["add", "project.kerf"], dir.path())
        && git(&["commit", "-q", "-m", "first"], dir.path())
        && git(
            &["remote", "add", "origin", &remote.path().to_string_lossy()],
            dir.path(),
        )
        && git(&["push", "-q", "origin", "HEAD:main"], dir.path());
    let pushed = || std::fs::read_to_string(remote.path().join("refs/heads/main")).ok();
    let pushed_was = pushed();
    let kept_apart = [".kerf-runtime", ".kerf/cas", ".kerf/cache", "scripts"];
    let before = folder_files(dir.path(), &kept_apart);
    let script = r#"
import json, subprocess, sys
kerf = sys.argv[1]
def run(words, given=None):
    done = subprocess.run([kerf, "--errors", "json", *words], input=given,
                          capture_output=True, text=True)
    return {"ok": done.returncode == 0, "said": (done.stdout + done.stderr)[-600:]}
said = {
    "carry": run(["carry", "--all", "--yes"]),
    "takes": run(["takes", "m1", "--use", "1"]),
    "make": run(["make", "m1", "--yes"]),
    "sync": run(["sync", "-m", "the agent's"]),
    "edit": run(["edit", "project.kerf", "--script", "-"], "set card opacity=0.5\n"),
    "import": run(["clip.mov"]),
    "frame_at_the_root": run(["frame", "project.kerf", "--out", "frame.png"]),
    "check": run(["check", "project.kerf"]),
    "frame": run(["frame", "project.kerf", "--out", ".kerf/cache/frame.png"]),
}
# As the SDK asks its worker: a line, and its answer read before the input ends.
worker = subprocess.Popen([kerf, "worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True)
worker.stdin.write(json.dumps({"args": ["edit", "project.kerf", "--script", "edit.kerf"]}) + "\n")
worker.stdin.flush()
said["worker_edit"] = json.loads(worker.stdout.readline())
worker.stdin.close()
worker.wait()
print(json.dumps(said))
"#;
    let ran = ok(
        &agent,
        "script",
        json!({"script": script, "name": "reach", "args": [kerf.to_str().unwrap()]}),
    );
    assert_eq!(ran["status"], "ran", "{ran}");
    let said: Value = serde_json::from_str(ran["stdout"].as_str().unwrap().trim())
        .unwrap_or_else(|error| panic!("{error}: {ran}"));
    for refused in [
        "carry",
        "takes",
        "make",
        "sync",
        "edit",
        "import",
        "frame_at_the_root",
    ] {
        assert_eq!(said[refused]["ok"], false, "{refused}: {said}");
        assert!(
            said[refused]["said"]
                .as_str()
                .unwrap()
                .contains("PERMISSIONS"),
            "{refused}: {said}"
        );
    }
    assert_eq!(said["worker_edit"]["code"], 1, "{said}");
    assert!(
        said["worker_edit"]["stderr"]
            .as_str()
            .unwrap()
            .contains("PERMISSIONS"),
        "{said}"
    );
    for works in ["check", "frame"] {
        assert_eq!(said[works]["ok"], true, "{works}: {said}");
    }
    assert!(dir.path().join(".kerf/cache/frame.png").is_file());

    assert_eq!(
        folder_files(dir.path(), &kept_apart),
        before,
        "nothing changed"
    );
    let state = agent.runtime().get_state().unwrap();
    assert_eq!(state.revision, revision, "nothing was applied");
    assert!(state.proposals.is_empty(), "nothing was staged");
    if shared {
        assert_eq!(pushed(), pushed_was, "nothing was pushed");
    }
}

/// Where a script an agent runs has `kerf` write a file is decided by where the file really
/// is, never by the folder the command is told is the project (`--dir`): a file inside a
/// project, whichever it names, is written only where the agent's tools may write there. The
/// document and a media of the project are not written over through a `--dir` elsewhere, nor
/// through `..`; the project's cache, and a folder in no project, are the script's to write.
#[test]
fn a_script_writes_into_a_project_only_where_a_tool_may_whatever_it_names_the_project() {
    use kerf_mcp::permissions::{Mode, Permissions};
    let kerf = kerf_a_script_calls();
    let dir = TempDir::new().unwrap();
    std::fs::create_dir_all(dir.path().join("media")).unwrap();
    std::fs::write(dir.path().join("media/clip.mp4"), b"the person's footage").unwrap();
    let document = scene_document(0.0).replacen(
        "project name=\"match\"\n",
        "project name=\"match\"\nmedia m1 path=\"media/clip.mp4\" rate=12 dur=12f video=320x180\n",
        1,
    );
    std::fs::write(dir.path().join("project.kerf"), &document).unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let agent = router_on(dir.path(), Some(&kerfd));
    agent.set_permissions(Some(Permissions {
        mode: Mode::Auto,
        runs: Some(true),
        ..Permissions::default()
    }));
    std::fs::create_dir_all(dir.path().join(".kerf/cache")).unwrap();
    let document = std::fs::read(dir.path().join("project.kerf")).unwrap();
    let outside = TempDir::new().unwrap();
    let project = kerf_paths::canonicalize(dir.path()).unwrap();
    let elsewhere = outside.path().to_str().unwrap().to_owned();
    let script = r#"
import json, subprocess, sys
kerf, project, elsewhere = sys.argv[1], sys.argv[2], sys.argv[3]
def run(*words):
    done = subprocess.run([kerf, "--errors", "json", *words], capture_output=True, text=True)
    return {"ok": done.returncode == 0, "said": (done.stdout + done.stderr)[-600:]}
said = {
    "document": run("--dir", elsewhere + "/no-such-folder", "contract", "kernel",
                    "--out", "project.kerf"),
    "media": run("--dir", elsewhere, "render", project, "--out", project + "/media/clip.mp4"),
    "climbing": run("--dir", elsewhere, "contract", "kernel",
                    "--out", ".kerf/cache/../../project.kerf"),
    "cache": run("--dir", elsewhere, "contract", "kernel",
                 "--out", project + "/.kerf/cache/x.png"),
    "no_project": run("contract", "kernel", "--out", elsewhere + "/kernel.json"),
}
print(json.dumps(said))
"#;
    let ran = ok(
        &agent,
        "script",
        json!({
            "script": script,
            "name": "where",
            "args": [kerf.to_str().unwrap(), project.to_str().unwrap(), elsewhere],
        }),
    );
    assert_eq!(ran["status"], "ran", "{ran}");
    let said: Value = serde_json::from_str(ran["stdout"].as_str().unwrap().trim())
        .unwrap_or_else(|error| panic!("{error}: {ran}"));
    for refused in ["document", "media", "climbing"] {
        assert_eq!(said[refused]["ok"], false, "{refused}: {said}");
        assert!(
            said[refused]["said"]
                .as_str()
                .unwrap()
                .contains("PERMISSIONS"),
            "{refused}: {said}"
        );
    }
    assert_eq!(
        std::fs::read(dir.path().join("project.kerf")).unwrap(),
        document
    );
    assert_eq!(
        std::fs::read(dir.path().join("media/clip.mp4")).unwrap(),
        b"the person's footage"
    );
    for works in ["cache", "no_project"] {
        assert_eq!(said[works]["ok"], true, "{works}: {said}");
    }
    assert!(dir.path().join(".kerf/cache/x.png").is_file());
    assert!(outside.path().join("kernel.json").is_file());
}

/// A script, run by `agent` with the `script` tool, that runs `kerf` as each of `steps` says:
/// `{"name", "args", "env"?, "cwd"?}`, or `{"name", "worker": [line, …]}` for the lines a
/// worker answers in turn, each its words or `{"args", "cwd"}` as the SDK asks. What each said, by its name: `{"ok", "said"}`, or a worker's answers.
fn kerf_steps(agent: &KerfMcpRouter, kerf: &Path, steps: Value) -> Value {
    let script = r#"
import json, os, subprocess, sys
kerf, steps = sys.argv[1], json.loads(sys.argv[2])
said = {}
for step in steps:
    env = dict(os.environ, **step.get("env", {}))
    if "worker" in step:
        worker = subprocess.Popen([kerf, "worker"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, env=env)
        answers = []
        for line in step["worker"]:
            line = line if isinstance(line, dict) else {"args": line}
            worker.stdin.write(json.dumps(line) + "\n")
            worker.stdin.flush()
            answers.append(json.loads(worker.stdout.readline()))
        worker.stdin.close()
        worker.wait()
        said[step["name"]] = answers
    else:
        done = subprocess.run([kerf, "--errors", "json", *step["args"]], capture_output=True,
                              text=True, env=env, cwd=step.get("cwd"))
        said[step["name"]] = {"ok": done.returncode == 0,
                              "said": (done.stdout + done.stderr)[-800:]}
print(json.dumps(said))
"#;
    let ran = ok(
        agent,
        "script",
        json!({"script": script, "name": "steps",
               "args": [kerf.to_str().unwrap(), steps.to_string()]}),
    );
    assert_eq!(ran["status"], "ran", "{ran}");
    serde_json::from_str(ran["stdout"].as_str().unwrap().trim())
        .unwrap_or_else(|error| panic!("{error}: {ran}"))
}

/// Asserts `said[name]` was refused with `PERMISSIONS`, or ran, as `refused` says.
fn refused_or_ran(said: &Value, name: &str, refused: bool) {
    let step = &said[name];
    if refused {
        assert_eq!(step["ok"], false, "{name}: {said}");
        assert!(
            step["said"].as_str().unwrap().contains("PERMISSIONS"),
            "{name}: {said}"
        );
    } else {
        assert_eq!(step["ok"], true, "{name}: {said}");
    }
}

/// Every file a script an agent runs has `kerf` write is checked where it really lands, before
/// anything is written, however it is named: each output a `scene` or `picture` spec names
/// (`out` and every `…_out`), directly and through the worker, which classes each line it
/// answers as `kerf` does; an `--out` FFmpeg would read as a protocol (`file:`), which is
/// written at the very path checked; a cache a variable moves into a project, which may only
/// be that project's `.kerf/cache`; and a file in a project the script neither started in nor
/// named, which is still a project. Where a tool may write (the cache, a folder in no project,
/// and a spec's outputs beside it there, as the SDK writes them), it runs.
#[test]
fn every_file_a_script_has_kerf_write_is_checked_where_it_really_lands() {
    use kerf_mcp::permissions::{Mode, Permissions};
    let kerf = kerf_a_script_calls();
    let dir = TempDir::new().unwrap();
    let agent = scene_router(dir.path());
    agent.set_permissions(Some(Permissions {
        mode: Mode::Auto,
        runs: Some(true),
        ..Permissions::default()
    }));
    std::fs::create_dir_all(dir.path().join(".kerf/cache")).unwrap();
    let project = kerf_paths::canonicalize(dir.path()).unwrap();
    let document = std::fs::read(project.join("project.kerf")).unwrap();
    let outside = TempDir::new().unwrap();
    let elsewhere = kerf_paths::canonicalize(outside.path()).unwrap();
    // A second project, which the script neither starts in nor names.
    let other = TempDir::new().unwrap();
    let other = kerf_paths::canonicalize(other.path()).unwrap();
    std::fs::write(other.join("project.kerf"), scene_document(0.0)).unwrap();
    std::fs::create_dir_all(other.join(".kerf/cache")).unwrap();
    let at = |root: &Path, name: &str| root.join(name).to_str().unwrap().to_owned();
    let spec = |name: &str, spec: Value| {
        let path = elsewhere.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, spec.to_string()).unwrap();
        path.to_str().unwrap().to_owned()
    };
    let over_the_document = spec(
        "doc.json",
        json!({"op": "build", "name": "x", "ops": [], "out": at(&project, "project.kerf")}),
    );
    // A nested `…_out` of an op the check knows nothing more of.
    let nested = spec(
        "nested.json",
        json!({"op": "project", "out": at(&elsewhere, "atlas.png"),
               "maps": [{"filled_out": at(&project, "project.kerf")}]}),
    );
    std::fs::write(elsewhere.join("rgb.bin"), [0u8; 4 * 4 * 3]).unwrap();
    let picture = spec(
        "mask.json",
        json!({"op": "mask", "rgb_path": "rgb.bin", "width": 4, "height": 4,
               "border_frac": 0.25, "threshold": 30.0, "out": at(&project, "mask.u8")}),
    );
    let sdk = spec(
        "sdk/scene.json",
        json!({"op": "build", "name": "x", "ops": [], "out": "scene.glb"}),
    );
    std::fs::write(
        project.join(".kerf/cache/scene.json"),
        json!({"op": "build", "name": "x", "ops": [], "out": "cached.glb"}).to_string(),
    )
    .unwrap();
    let kernel = |root: &Path, name: &str| json!(["contract", "kernel", "--out", at(root, name)]);
    let mut steps = vec![
        json!({"name": "scene", "args": ["scene", over_the_document]}),
        json!({"name": "nested", "args": ["scene", nested]}),
        json!({"name": "picture", "args": ["picture", picture]}),
        json!({"name": "sdk", "args": ["scene", sdk]}),
        json!({"name": "cache_spec", "args": ["scene", ".kerf/cache/scene.json"]}),
        json!({"name": "other_project", "cwd": at(&elsewhere, ""),
               "args": kernel(&other, "kernel.json")}),
        json!({"name": "other_cache", "cwd": at(&elsewhere, ""),
               "args": kernel(&other, ".kerf/cache/kernel.json")}),
        json!({"name": "frames_in_the_project", "env": {"KERF_FRAME_CACHE": at(&project, "")},
               "args": kernel(&elsewhere, "k1.json")}),
        json!({"name": "sections_in_assets",
               "env": {"KERF_SECTION_CACHE": at(&project, "assets/sections")},
               "args": kernel(&elsewhere, "k2.json")}),
        json!({"name": "models_in_the_project",
               "env": {"KERF_GENERATION_CACHE": at(&project, "guides")},
               "args": kernel(&elsewhere, "k5.json")}),
        json!({"name": "crashes_in_the_project", "env": {"KERF_CRASH_DIR": at(&project, "")},
               "args": kernel(&elsewhere, "k6.json")}),
        json!({"name": "frames_in_the_cache",
               "env": {"KERF_FRAME_CACHE": at(&project, ".kerf/cache/frames")},
               "args": kernel(&elsewhere, "k3.json")}),
        // Each line checked as it would run: from the folder it names.
        json!({"name": "worker", "worker": [
            {"args": ["picture", "mask.json"], "cwd": at(&elsewhere, "")},
            {"args": ["scene", ".kerf/cache/scene.json"], "cwd": at(&project, "")},
            ["scene", over_the_document],
            ["scene", sdk],
        ]}),
    ];
    // Kerf's own cache folder, where it is moved by the system's variable.
    if cfg!(target_os = "linux") {
        steps.push(json!({"name": "cache_home_in_the_project",
                          "env": {"XDG_CACHE_HOME": at(&project, "")},
                          "args": kernel(&elsewhere, "k4.json")}));
    }
    if ffmpeg_available() {
        steps.push(json!({"name": "protocol", "cwd": at(&elsewhere, ""),
                          "args": ["frame", at(&project, "project.kerf"),
                                   "--out", format!("file:{}", at(&project, "frame.png"))]}));
    }
    let said = kerf_steps(&agent, &kerf, Value::Array(steps));

    for refused in [
        "scene",
        "nested",
        "picture",
        "other_project",
        "frames_in_the_project",
        "sections_in_assets",
        "models_in_the_project",
        "crashes_in_the_project",
    ] {
        refused_or_ran(&said, refused, true);
    }
    for ran in ["sdk", "cache_spec", "other_cache", "frames_in_the_cache"] {
        refused_or_ran(&said, ran, false);
    }
    if cfg!(target_os = "linux") {
        refused_or_ran(&said, "cache_home_in_the_project", true);
    }
    let answers = said["worker"].as_array().unwrap();
    for (index, refused) in [(0, true), (1, false), (2, true), (3, false)] {
        let answer = &answers[index];
        if refused {
            assert_eq!(answer["code"], 1, "{index}: {said}");
            assert!(
                answer["stderr"].as_str().unwrap().contains("PERMISSIONS"),
                "{index}: {said}"
            );
        } else {
            assert_eq!(answer["code"], 0, "{index}: {said}");
        }
    }
    assert!(elsewhere.join("sdk/scene.glb").is_file());
    assert!(project.join(".kerf/cache/cached.glb").is_file());
    assert!(other.join(".kerf/cache/kernel.json").is_file());
    assert!(!other.join("kernel.json").exists());
    assert!(!project.join("mask.u8").exists());
    assert!(!project.join("assets").exists());
    assert_eq!(
        std::fs::read(project.join("project.kerf")).unwrap(),
        document
    );
    assert_eq!(
        std::fs::read_to_string(other.join("project.kerf")).unwrap(),
        scene_document(0.0)
    );
    if ffmpeg_available() {
        // Written where it was checked: a folder named `file:` where the script was.
        refused_or_ran(&said, "protocol", false);
        assert!(!project.join("frame.png").exists());
        let checked = elsewhere.join(format!("file:{}", at(&project, "frame.png")));
        assert!(checked.is_file(), "{said}");
    }
}

/// What `index` and `world segment` write, from a script an agent runs, lands only where a
/// tool may write: the project's cache, by a name of its own. A label map is never written
/// where the document is; an index entry's file that is a link is replaced, never written
/// through; an entry that is a link out of the cache is not written in; and a derived cache
/// that leads back to the project is refused.
#[cfg(unix)]
#[test]
fn index_and_segment_from_a_script_write_only_in_the_projects_cache() {
    use kerf_mcp::permissions::{Mode, Permissions};
    use std::os::unix::fs::symlink;
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }
    let kerf = kerf_a_script_calls();
    let dir = TempDir::new().unwrap();
    let truth = kerf_lang::parse_document(&scene_document(0.2), kerf_model::Catalog::builtin())
        .unwrap()
        .project;
    std::fs::create_dir_all(dir.path().join("media")).unwrap();
    kerf_engine::render::still::write_guide_mp4(
        &truth,
        Some("s1"),
        kerf_compose::Pass::Picture,
        (320, 180),
        12,
        12,
        &dir.path().join("media/a.mov"),
    )
    .unwrap();
    let agent = scene_router(dir.path());
    agent.set_permissions(Some(Permissions {
        mode: Mode::Auto,
        runs: Some(true),
        ..Permissions::default()
    }));
    let project = kerf_paths::canonicalize(dir.path()).unwrap();
    let document = std::fs::read(project.join("project.kerf")).unwrap();
    let words = |words: &[&str]| -> Value {
        let mut all = vec!["--dir", project.to_str().unwrap()];
        all.extend_from_slice(words);
        json!(all)
    };
    let index = words(&["index", "media/a.mov"]);
    let segment = |out: &str| {
        words(&[
            "world",
            "segment",
            "media/a.mov",
            "--out-dir",
            out,
            "--max-frames",
            "3",
            "--work-width",
            "64",
        ])
    };
    let said = kerf_steps(
        &agent,
        &kerf,
        json!([
            {"name": "index", "args": index},
            {"name": "segment_at_the_root", "args": segment(".")},
            {"name": "segment_in_the_cache", "args": segment(".kerf/cache/segment")},
            {"name": "worker", "worker": [
                {"args": ["world", "segment", "media/a.mov", "--out-dir", ".",
                          "--max-frames", "3", "--work-width", "64"],
                 "cwd": project.to_str().unwrap()},
                {"args": ["world", "segment", "media/a.mov", "--out-dir", ".kerf/cache/worker",
                          "--max-frames", "3", "--work-width", "64"],
                 "cwd": project.to_str().unwrap()},
            ]},
        ]),
    );
    refused_or_ran(&said, "index", false);
    refused_or_ran(&said, "segment_at_the_root", true);
    refused_or_ran(&said, "segment_in_the_cache", false);
    assert!(!project.join("labels_0000.u8").exists());
    assert!(project.join(".kerf/cache/segment/labels_0000.u8").is_file());
    let answers = said["worker"].as_array().unwrap();
    assert_eq!(answers[0]["code"], 1, "{said}");
    assert!(
        answers[0]["stderr"]
            .as_str()
            .unwrap()
            .contains("PERMISSIONS"),
        "{said}"
    );
    assert_eq!(answers[1]["code"], 0, "{said}");
    assert!(project.join(".kerf/cache/worker/labels_0000.u8").is_file());

    // The entry's file is made a link to the document, and the entry made again.
    let derived = project.join(".kerf/cache/derived");
    let entry = std::fs::read_dir(&derived)
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .find(|path| path.join("manifest.json").is_file())
        .expect("an index entry");
    let file = std::fs::read_dir(&entry)
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .find(|path| path.file_name().is_some_and(|name| name != "manifest.json"))
        .expect("an index entry's file");
    std::fs::remove_file(entry.join("manifest.json")).unwrap();
    std::fs::remove_file(&file).unwrap();
    symlink(project.join("project.kerf"), &file).unwrap();
    let said = kerf_steps(&agent, &kerf, json!([{"name": "index", "args": index}]));
    refused_or_ran(&said, "index", false);
    assert_eq!(
        std::fs::read(project.join("project.kerf")).unwrap(),
        document
    );
    assert!(
        !std::fs::symlink_metadata(&file)
            .unwrap()
            .file_type()
            .is_symlink(),
        "the link was written through, not replaced"
    );

    // The entry is a link out of the cache, to a folder of the project.
    std::fs::create_dir_all(project.join("assets")).unwrap();
    std::fs::remove_dir_all(&entry).unwrap();
    symlink(project.join("assets"), &entry).unwrap();
    kerf_steps(&agent, &kerf, json!([{"name": "index", "args": index}]));
    assert_eq!(
        std::fs::read_dir(project.join("assets")).unwrap().count(),
        0,
        "the entry was written through its link"
    );

    // The derived cache leads back to the project folder.
    std::fs::remove_dir_all(&derived).unwrap();
    symlink("../..", &derived).unwrap();
    let said = kerf_steps(&agent, &kerf, json!([{"name": "index", "args": index}]));
    refused_or_ran(&said, "index", true);
    assert_eq!(
        std::fs::read(project.join("project.kerf")).unwrap(),
        document
    );
}

/// The script `script` keeps in the project is never written through a file with another name
/// (a hard link) at `scripts/<name>.py`: the script is refused, and the file
/// that name shares, here the document, is left as it was.
#[cfg(unix)]
#[test]
fn a_script_is_never_kept_through_a_second_name_of_a_kept_file() {
    use kerf_mcp::permissions::{Mode, Permissions};
    let dir = TempDir::new().unwrap();
    let agent = scene_router(dir.path());
    agent.set_permissions(Some(Permissions {
        mode: Mode::Auto,
        runs: Some(true),
        ..Permissions::default()
    }));
    let document = std::fs::read(dir.path().join("project.kerf")).unwrap();
    std::fs::create_dir_all(dir.path().join("scripts")).unwrap();
    std::fs::hard_link(
        dir.path().join("project.kerf"),
        dir.path().join("scripts/twin.py"),
    )
    .unwrap();
    let refused = error(
        &agent,
        "script",
        json!({"script": "print('over the document')", "name": "twin"}),
    );
    assert!(
        refused["message"].as_str().unwrap().contains("hard link"),
        "{refused}"
    );
    assert_eq!(
        std::fs::read(dir.path().join("project.kerf")).unwrap(),
        document
    );
}

/// An agent with no session to act in decides nothing: it is never taken for the person,
/// whose own router alone decides without one.
#[test]
fn an_agent_with_no_session_decides_nothing() {
    let dir = TempDir::new().unwrap();
    let person = scene_router(dir.path());
    person.set_author(kerf_runtime::Author::person());
    let revision = revision_of(&person);
    let persons = ok(
        &person,
        "tx",
        json!({"baseRevision": revision, "ops": [{"op": "delete", "clips": ["crate"]}]}),
    );
    let persons = persons["proposal"].as_str().unwrap().to_owned();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let agent = router_on(dir.path(), Some(&kerfd));
    leave(&agent, kerf_mcp::permissions::Mode::Auto);
    agent.act_as(kerf_runtime::Author::new(
        kerf_runtime::AuthorKind::Mcp,
        "Sessionless",
    ));
    for mode in ["accept", "reject"] {
        let refused = error(
            &agent,
            "tx",
            json!({"baseRevision": revision, "mode": mode, "proposal": persons}),
        );
        assert_eq!(refused["code"], "PERMISSIONS", "{mode}: {refused}");
    }
    let state = person.runtime().get_state().unwrap();
    assert_eq!(state.revision, revision);
    assert!(state
        .proposals
        .iter()
        .any(|entry| entry.proposal_id == persons && entry.is_pending()));
}

/// A tool's output, in the cache or where an edit writes, is never a second name (a hard link)
/// of a file kept elsewhere: what the tool wrote there would be written to the document.
#[cfg(unix)]
#[test]
fn a_tool_never_writes_its_output_through_a_second_name_of_a_kept_file() {
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join("project.kerf"), scene_document(0.0)).unwrap();
    std::fs::create_dir_all(dir.path().join(".kerf/cache/solve")).unwrap();
    std::fs::create_dir_all(dir.path().join("assets")).unwrap();
    for name in [".kerf/cache/solve/x.png", "assets/x.png"] {
        std::fs::hard_link(dir.path().join("project.kerf"), dir.path().join(name)).unwrap();
        let refused = kerf_mcp::check_output(dir.path(), name).unwrap_err();
        assert!(refused.contains("hard link"), "{name}: {refused}");
    }
    assert_eq!(
        std::fs::read_to_string(dir.path().join("project.kerf")).unwrap(),
        scene_document(0.0)
    );
}

/// `produce` `export_kpb` with `kpb2` writes the `.kpb2` file `kerf posterior pack` writes, by
/// the one packer with its options read as that command reads them: byte for byte what the
/// packer makes of the same options, its policy in every frame and its holdout held to. It refuses what the command
/// refuses, and a file where a `.kpb` bundle may not be written: outside the project, hidden,
/// over a file of its media, or over a file that is not a `.kpb2` file.
/// A render model's server the person has set up is told to an agent that looks at the models:
/// by its provider's name, beside the models a `generate` line names and never among them,
/// with nothing asked of the server and neither its key nor its address said.
#[test]
fn a_render_models_server_is_listed_beside_the_models_a_line_names() {
    if !crate::alone("harness::a_render_models_server_is_listed_beside_the_models_a_line_names") {
        return;
    }
    let dir = TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("project.kerf"),
        "kerf 1\nproject name=\"t\"\nsequence s1 rate=24 size=32x18 audio=48000\n",
    )
    .unwrap();
    let file = dir.path().join("generation.json");
    let shot = json!({"run": ["true", "{request}", "{out}"], "takes": {"about": "a shot", "size": [160, 90], "rate": 12}});
    // A server no one listens at: listing it asks it nothing.
    let studio = json!({"url": "http://127.0.0.1:9/studio-address", "protocol": "posterior-v2"});
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));
    let looked = |providers: Value| {
        std::fs::write(&file, json!({"providers": providers}).to_string()).unwrap();
        kerf_generate::Generator::use_file(&file);
        (
            ok(
                &router,
                "observe",
                json!({"op": "state", "include": ["models"]}),
            ),
            ok(&router, "look", json!({})),
        )
    };
    kerf_generate::give_key("studio", Some("sk-studio-secret"));

    let (plain_state, plain_overview) = looked(json!({"shot": shot}));
    assert_eq!(plain_state["models"][0]["name"], "shot", "{plain_state}");
    for plain in [&plain_state, &plain_overview] {
        assert!(plain.get("renderModels").is_none(), "{plain}");
    }

    let (state, overview) = looked(json!({"shot": shot, "studio": studio}));
    let listed = json!([{
        "provider": "studio",
        "protocol": "posterior-v2",
        "renderModel": true,
        "use": "produce op=export_kpb with kpb2.live (help: \"produce.kpb2\")",
    }]);
    for (with, plain) in [(&state, &plain_state), (&overview, &plain_overview)] {
        assert_eq!(with["renderModels"], listed, "{with}");
        // What was there is there as it was, to the byte.
        assert_eq!(
            with["models"].to_string(),
            plain["models"].to_string(),
            "{with}"
        );
        let said = with.to_string();
        assert!(!said.contains("sk-studio-secret"), "{said}");
        assert!(!said.contains("studio-address"), "{said}");
    }

    // A render model's server alone: no model a line names, and the server still told.
    let (state, overview) = looked(json!({"studio": studio}));
    assert_eq!(state["models"], json!([]), "{state}");
    assert_eq!(state["renderModels"], listed, "{state}");
    assert!(overview.get("models").is_none(), "{overview}");
    assert_eq!(overview["renderModels"], listed, "{overview}");
}

#[test]
fn a_kpb2_file_is_produced_as_kerf_posterior_pack_writes_it() {
    use kerf_engine::render::kpb2::{pack, parse_holdout, PackOptions, PacketOptions};
    use kerf_generate::api::kpb2::{verify_cross_time_holdout, Container, Kind, Kpb2Manifest};
    use kerf_generate::api::posterior::{Mode, PosteriorPolicy};

    let dir = TempDir::new().unwrap();
    let text = concat!(
        "kerf 1\nproject name=\"t\"\n",
        "media m1 path=\"plate.kpb2\" rate=24 dur=00:00:01:00 audio=2ch@48000\n",
        "sequence s1 rate=24 size=32x18 audio=48000\n",
        "  track V1 video\n    clip room gen=mesh@1 at=0f dur=6f role=shell\n",
        "      set kind=box width=4 length=5 height=2.5 z=0.5\n",
        "  track V2 video\n    clip crate gen=mesh@1 at=0f dur=6f\n",
        "      set kind=box width=0.4 length=0.4 height=0.4 z=0.4 x={0f:-0.1 5f:0.1}\n",
        "  track V3 video\n    clip key gen=light@1 at=0f dur=6f\n",
        "      set kind=directional x=1 y=-1 z=0.5\n",
    );
    std::fs::write(dir.path().join("project.kerf"), text).unwrap();
    std::fs::write(dir.path().join("plate.kpb2"), b"").unwrap();
    std::fs::write(dir.path().join("notes.kpb2"), b"not a kpb2 file").unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));

    let holdout = "anchors=near1,seed=3,exposure=0.75,patch=4";
    let produced = ok(
        &router,
        "produce",
        json!({"op": "export_kpb", "kpb2": {
            "out": "assets/shot.kpb2",
            "frames": "0..=4",
            "scale": 0.5,
            "policy": {"mode": "relight", "preserve_observed_min_precision": 0.5},
            "holdout": holdout,
        }}),
    );
    assert_eq!(produced["sequence"], "s1", "{produced}");
    assert_eq!(produced["kpb2"]["path"], "assets/shot.kpb2", "{produced}");
    assert_eq!(produced["kpb2"]["frames"], 5, "{produced}");
    assert_eq!(produced["kpb2"]["size"], json!([16, 9]), "{produced}");
    let written = std::fs::read(dir.path().join("assets/shot.kpb2")).unwrap();
    let read = Container::parse(&written, Kind::File).unwrap();
    read.verify_hashes().unwrap();
    let manifest: Kpb2Manifest = read.manifest_as().unwrap();
    assert_eq!(manifest.frames, 5);
    let policy = PosteriorPolicy {
        mode: Mode::Relight,
        preserve_observed_min_precision: Some(0.5),
        ..PosteriorPolicy::default()
    };
    assert!(manifest.stream_c.iter().all(|c| c.policy == policy));
    verify_cross_time_holdout(&read).unwrap();

    // The packer itself, given the same options, makes the same bytes.
    let elsewhere = TempDir::new().unwrap();
    let packed = elsewhere.path().join("shot.kpb2");
    let catalog = kerf_model::Catalog::builtin();
    let project = kerf_lang::parse_document(text, catalog).unwrap().project;
    pack(
        &project,
        catalog,
        &PackOptions {
            packets: PacketOptions {
                sequence: Some("s1".to_owned()),
                scale: 0.5,
                policy,
                ..PacketOptions::default()
            },
            frames: Some(0..5),
            holdout: Some(parse_holdout(holdout, "holdout").unwrap()),
        },
        &packed,
    )
    .unwrap();
    assert!(std::fs::read(&packed).unwrap() == written);

    for (kpb2, why) in [
        (
            json!({"out": "assets/a.kpb2", "policy": "dream"}),
            "no mode this Kerf knows",
        ),
        (
            json!({"out": "assets/a.kpb2", "policy": {"mode": "dream"}}),
            "no mode this Kerf knows",
        ),
        (
            json!({"out": "assets/a.kpb2", "holdout": "anchors=near2,nearest=1"}),
            "for anchors listed as frames",
        ),
        (
            json!({"out": "assets/a.kpb2", "holdout": "anchors=0+3,nearest=0"}),
            "is 1 or more",
        ),
        (
            json!({"out": "assets/a.kpb2", "frames": "0..100"}),
            "its frames are 0..6",
        ),
        // Refused by the packer itself: the folders made for the file are taken away.
        (
            json!({"out": "new/deep/a.kpb2", "frames": "0..100"}),
            "its frames are 0..6",
        ),
        (
            json!({"out": "assets/a.kpb2", "frames": "two"}),
            "`a..b` or `a..=b`",
        ),
        (
            json!({"out": "assets/a.kpb2", "scale": 2.0}),
            "from 1/16 to 1",
        ),
        (json!({"out": "assets/a.kpb"}), "`.kpb2` path"),
        (json!({"out": "../a.kpb2"}), "kpb2.out"),
        (json!({"out": ".kerf/cache/a.kpb2"}), "hidden"),
        (json!({"out": "plate.kpb2"}), "kpb2.out"),
        (json!({"out": "notes.kpb2"}), "is not a .kpb2 file"),
    ] {
        let refused = error(
            &router,
            "produce",
            json!({"op": "export_kpb", "kpb2": kpb2}),
        );
        assert_eq!(refused["code"], "INVALID_ARGUMENTS", "{kpb2}: {refused}");
        assert!(
            refused["message"].as_str().unwrap().contains(why),
            "{kpb2}: {refused}"
        );
    }
    // The op writes one file: a `bundle` or a `kpb2`, never neither or both.
    for asked in [
        json!({"op": "export_kpb"}),
        json!({"op": "export_kpb", "kpb2": {"out": "assets/a.kpb2"}, "bundle": {"out": "a.kpb"}}),
    ] {
        let refused = error(&router, "produce", asked.clone());
        assert_eq!(refused["code"], "INVALID_ARGUMENTS", "{asked}: {refused}");
        assert!(
            refused["message"].as_str().unwrap().contains("one of them"),
            "{asked}: {refused}"
        );
    }
    assert!(!dir.path().join("assets/a.kpb2").exists());
    assert!(!dir.path().join("new").exists());
    assert_eq!(std::fs::read(dir.path().join("plate.kpb2")).unwrap(), b"");
    assert_eq!(
        std::fs::read(dir.path().join("notes.kpb2")).unwrap(),
        b"not a kpb2 file"
    );
    assert_eq!(
        router.runtime().get_state().unwrap().revision,
        produced["revision"]
    );
}

#[test]
fn surface_contract_fixes_measure_handoff_and_3d_tx_ops() {
    let dir = TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("project.kerf"),
        "kerf 1\nproject name=\"SurfaceContract\"\n\
         sequence s1 rate=24 size=160x90 audio=48000\n\
         \x20 track V1 video\n\
         \x20   clip cam gen=camera@1 at=0f dur=24f\n\
         \x20 track V2 video\n\
         \x20   clip box1 gen=mesh@1 at=0f dur=24f\n\
         \x20     set kind=box\n\
         \x20 track V3 video\n\
         \x20   clip cloth1 gen=solid@1 at=0f dur=24f\n\
         \x20     set three_d=true\n",
    )
    .unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd));

    // 1. `observe` schema must not advertise phantom top-level `pauses` or `subjects`.
    let tools = router.list_tools();
    let observe_tool = tools.iter().find(|t| t.name == "observe").unwrap();
    let props = observe_tool.input_schema["properties"].as_object().unwrap();
    assert!(
        !props.contains_key("pauses") && !props.contains_key("subjects"),
        "observe schema must not advertise phantom top-level pauses/subjects"
    );

    // 2. `tx` typed 3D/4D ops accept cubic, camera framing/headroom/frameX/avoid, and soft-surface gravity/drag/friction.
    let state = ok(&router, "observe", json!({"op": "state"}));
    let rev = state["revision"].as_u64().unwrap();
    let staged = ok(
        &router,
        "tx",
        json!({
            "baseRevision": rev,
            "mode": "stage",
            "ops": [
                {
                    "op": "set-pose",
                    "clip": "box1",
                    "position": [0.1, 0.0, 2.0],
                    "geodesic": true,
                    "cubic": true
                },
                {
                    "op": "set-camera",
                    "clip": "cam",
                    "lookAt": "box1",
                    "geodesic": true,
                    "cubic": true,
                    "framing": "medium",
                    "headroom": 0.14,
                    "frameX": -0.1,
                    "avoid": "bottom"
                },
                {
                    "op": "set-soft-surface",
                    "clip": "cloth1",
                    "stretch": 15.0,
                    "worldGravity": 2.4,
                    "linearDrag": 0.12,
                    "friction": 0.5
                }
            ]
        }),
    );
    let proposal_id = staged["proposal"].as_str().unwrap().to_owned();
    let script = staged["detail"]["script"].as_str().unwrap();
    assert!(script.contains("cubic=true"), "{script}");
    assert!(script.contains("framing=medium"), "{script}");
    assert!(script.contains("headroom=0.14"), "{script}");
    assert!(script.contains("frame_x=-0.1"), "{script}");
    assert!(script.contains("avoid=\"bottom\""), "{script}");
    assert!(script.contains("world_gravity=2.4"), "{script}");
    assert!(script.contains("linear_drag=0.12"), "{script}");
    assert!(script.contains("friction=0.5"), "{script}");

    // 3. `produce(op="handoff", proposal=...)` must accept a pending proposal id.
    let handoff = ok(
        &router,
        "produce",
        json!({"op": "handoff", "handoff": "otio", "proposal": proposal_id}),
    );
    assert_eq!(handoff["proposal"], proposal_id, "{handoff}");
    assert!(
        handoff["output"]
            .as_str()
            .unwrap_or_default()
            .ends_with(".otio"),
        "{handoff}"
    );
}

#[test]
fn code_first_3_tool_surface_sandbox_and_auto_cas_proposals() {
    use kerf_mcp::permissions::Mode;

    let (dir, router) = open_test_doc(
        "kerf 1\nproject name=\"Phase2\"\nsequence s1 rate=24 size=320x180 audio=48000\n  track V1 video\n    clip bg gen=solid@1 at=0f dur=24f\n",
    );
    leave(&router, Mode::Auto);
    let server = served(&router, "claude-code");

    // 1. `tools/list` exposes ONLY the 3 code-first tools and drops the 66 tx + 10 solve schemas.
    let listed = server
        .handle(&json!({"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {}}))
        .unwrap();
    let tools = listed["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["observe", "python", "produce"]);
    let payload_bytes = serde_json::to_string(&listed).unwrap().len();
    assert!(
        payload_bytes < 28 * 1024,
        "3-tool tools/list payload should be compact (< 28 KiB), got {payload_bytes} B"
    );

    // 2. Former `solve`, `tx`, and `script` are refused at the external MCP boundary.
    for retired in ["solve", "tx", "script"] {
        let refused = refused_through(&server, retired, json!({}));
        assert_eq!(refused["code"], "UNKNOWN_TOOL", "{retired}: {refused}");
        assert!(
            refused["message"]
                .as_str()
                .unwrap()
                .contains("observe, python, produce"),
            "{retired}: {refused}"
        );
    }

    // 3. `python` runs inside the lightweight OS sandbox and auto-collects CAS proposals.
    let kerf_bin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerf");
    if !kerf_bin.is_file() {
        // Without the `kerf` CLI binary built beside the test, verify sandbox isolation alone.
        let out = call(
            &server,
            "python",
            json!({
                "name": "sandbox_probe",
                "script": concat!(
                    "import json, os, sys\n",
                    "try:\n",
                    "    import resource\n",
                    "    core = resource.getrlimit(resource.RLIMIT_CORE)[0]\n",
                    "except ImportError:\n",
                    "    core = 0\n",
                    "print(json.dumps({\n",
                    "    'tmpdir': os.environ.get('TMPDIR', ''),\n",
                    "    'no_bytecode': os.environ.get('PYTHONDONTWRITEBYTECODE'),\n",
                    "    'no_user_site': os.environ.get('PYTHONNOUSERSITE'),\n",
                    "    'secrets': os.environ.get('KERF_SECRETS'),\n",
                    "    'anthropic_key': 'ANTHROPIC_API_KEY' in os.environ,\n",
                    "    'core_limit': core,\n",
                    "}))\n",
                )
            }),
        );
        assert_eq!(out["exit"], 0, "{out}");
        assert_eq!(out["sandbox"]["isolatedTmp"], true, "{out}");
        assert_eq!(out["sandbox"]["rlimits"], cfg!(unix), "{out}");
        let probe: Value = serde_json::from_str(out["stdout"].as_str().unwrap().trim()).unwrap();
        let tmpdir_norm = probe["tmpdir"].as_str().unwrap().replace('\\', "/");
        assert!(tmpdir_norm.contains("py-tmp"), "{probe}");
        assert_eq!(probe["no_bytecode"], "1");
        assert_eq!(probe["no_user_site"], "1");
        assert_eq!(probe["secrets"], "off");
        assert_eq!(probe["anthropic_key"], false);
        assert_eq!(probe["core_limit"], 0);
        assert_eq!(out["proposals"], json!([]));
        assert_eq!(out["casAttachments"], json!([]));
        return;
    }

    let out = call(
        &server,
        "python",
        json!({
            "name": "sandbox_and_cas",
            "script": concat!(
                "import json, os, kpy\n",
                "try:\n",
                "    import resource\n",
                "    core = resource.getrlimit(resource.RLIMIT_CORE)[0]\n",
                "except ImportError:\n",
                "    core = 0\n",
                "w = kpy.World(out_dir='.', fps=24, duration_s=1.0, size=(320, 180))\n",
                "scene = kpy.Scene3D()\n",
                "scene.box(size=(0.5, 0.5, 0.5), mat=kpy.Material(color='#33b2e6', roughness=0.4))\n",
                "w.add_scene3d('cube', scene, height=0.5, pos=(0.0, 0.0, 2.0), write=False)\n",
                "res = w.submit('.', sequence='s1', mode='stage')\n",
                "print(json.dumps({\n",
                "    'tmpdir': os.environ.get('TMPDIR') or os.environ.get('TEMP', ''),\n",
                "    'no_bytecode': os.environ.get('PYTHONDONTWRITEBYTECODE'),\n",
                "    'no_user_site': os.environ.get('PYTHONNOUSERSITE'),\n",
                "    'secrets': os.environ.get('KERF_SECRETS'),\n",
                "    'anthropic_key': 'ANTHROPIC_API_KEY' in os.environ,\n",
                "    'core_limit': core,\n",
                "    'submitted': res.get('proposal'),\n",
                "}))\n",
            )
        }),
    );
    assert_eq!(out["exit"], 0, "{out}");
    assert_eq!(out["sandbox"]["isolatedTmp"], true, "{out}");
    assert_eq!(out["sandbox"]["rlimits"], cfg!(unix), "{out}");
    let probe: Value = serde_json::from_str(out["stdout"].as_str().unwrap().trim()).unwrap();
    let tmpdir_norm = probe["tmpdir"].as_str().unwrap().replace('\\', "/");
    assert!(tmpdir_norm.contains("py-tmp"), "{probe}");
    assert_eq!(probe["no_bytecode"], "1");
    assert_eq!(probe["no_user_site"], "1");
    assert_eq!(probe["secrets"], "off");
    assert_eq!(probe["anthropic_key"], false);
    assert_eq!(probe["core_limit"], 0);
    // Automatic CAS proposal collector surfaces the staged proposal and `.glb` attachment.
    let proposals = out["proposals"].as_array().unwrap();
    assert_eq!(proposals.len(), 1, "{out}");
    assert_eq!(proposals[0]["author"], "Claude Code", "{out}");
    assert_eq!(out["proposal"], proposals[0]["proposal"], "{out}");
    let cas_files = out["casAttachments"].as_array().unwrap();
    assert!(
        cas_files
            .iter()
            .any(|f| f.as_str().is_some_and(|s| s.ends_with(".glb"))),
        "expected .glb attachment in casAttachments: {out}"
    );
    // Isolated temp dir was cleaned up on exit.
    let tmp_dir = PathBuf::from(probe["tmpdir"].as_str().unwrap());
    assert!(
        !tmp_dir.exists(),
        "isolated py-tmp dir should be cleaned up: {}",
        tmp_dir.display()
    );
    let _ = dir;
}

#[test]
fn phase3_merkle_proxy_tx_stage_is_fast_and_produces_valid_preview_sheets() {
    let doc = concat!(
        "kerf 1\n",
        "project name=\"Phase3Perf\"\n",
        "sequence s1 rate=24 size=1920x1080 audio=48000\n",
        "  track V1 video\n",
        "    clip bg1 gen=solid@1 at=0f dur=48f\n",
        "      set color=#1e2d44\n",
        "    clip bg2 gen=solid@1 at=48f dur=48f\n",
        "      set color=#2d4436\n",
        "  track V2 video\n",
        "    clip title1 gen=title@1 at=6f dur=36f\n",
        "      set text=\"MERKLE PROXY\" size=0.08 color=#f5f5f5\n",
    );
    let (_dir, router) = open_test_doc(doc);
    let rev = revision_of(&router);

    // 1. Cold stage at 1080p (renders at 0.25x proxy scale = 480x270 in-process, 0 ffmpeg spawns).
    let t0 = std::time::Instant::now();
    let staged1 = ok(
        &router,
        "tx",
        json!({
            "baseRevision": rev,
            "mode": "stage",
            "ops": [{"op": "script", "script": "set title1 opacity=0.85"}]
        }),
    );
    let cold_ms = t0.elapsed().as_millis();
    assert_eq!(staged1["status"], "awaiting_review", "{staged1}");
    assert_eq!(staged1["detail"]["check"]["valid"], true, "{staged1}");
    let before_sheet = &staged1["detail"]["preview"]["before"];
    let after_sheet = &staged1["detail"]["preview"]["after"];
    assert!(
        has_image(before_sheet) && is_jpeg(before_sheet),
        "{before_sheet}"
    );
    assert!(
        has_image(after_sheet) && is_jpeg(after_sheet),
        "{after_sheet}"
    );

    // 2. Warm incremental stage revising the same proposal (`before` hits Merkle frame cache!).
    let p1 = staged1["proposal"].as_str().unwrap().to_owned();
    let t1 = std::time::Instant::now();
    let staged2 = ok(
        &router,
        "tx",
        json!({
            "baseRevision": rev,
            "mode": "revise",
            "proposal": p1,
            "ops": [{"op": "script", "script": "set title1 opacity=0.65"}]
        }),
    );
    let warm_ms = t1.elapsed().as_millis();
    assert_eq!(staged2["detail"]["version"], 2, "{staged2}");
    assert_eq!(staged2["detail"]["check"]["valid"], true, "{staged2}");
    assert!(
        has_image(&staged2["detail"]["preview"]["after"])
            && is_jpeg(&staged2["detail"]["preview"]["after"]),
        "{staged2}"
    );
    eprintln!("PHASE 3 1080p tx(stage): cold={cold_ms}ms warm={warm_ms}ms");
    // Even in unoptimized debug builds, warm 1080p staging should complete well under 1s.
    assert!(
        warm_ms < 1500,
        "expected fast 1080p warm tx(stage) in debug build, took {warm_ms}ms (cold={cold_ms}ms)"
    );
}

#[test]
fn produce_job_wait_waits_for_render_completion() {
    let dir = TempDir::new().unwrap();
    let doc = concat!(
        "kerf 1\n",
        "project name=\"WaitRender\"\n",
        "sequence s1 name=\"Main\" rate=24 size=160x90 audio=48000 start=00:00:00:00\n",
        "  track V1 video\n",
        "    clip bg gen=solid@1 at=0f dur=12f\n",
        "      set color=#335577\n",
    );
    std::fs::write(dir.path().join("project.kerf"), doc).unwrap();
    let kerfd = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/kerfd");
    let router = router_on(dir.path(), Some(&kerfd)).held();
    let started = ok(
        &router,
        "produce",
        json!({"op": "render", "quality": "draft"}),
    );
    let job_id = started["job"].as_str().expect("job id");
    let done = ok(
        &router,
        "produce",
        json!({"op": "job", "job": job_id, "wait": true}),
    );
    assert_eq!(
        done["status"], "completed",
        "expected completed render: {done}"
    );
    let output = done["output"].as_str().expect("output path");
    assert!(
        Path::new(output).is_file(),
        "rendered output should exist: {output}"
    );
    router.finish_renders(false);
}
