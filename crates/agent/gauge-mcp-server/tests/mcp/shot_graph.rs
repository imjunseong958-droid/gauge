//! What a person does in the editor's graph of a shot, done by an agent with
//! `look` and `edit`, against a real gauged: the graph read, a word of a step
//! set, an input wired in and let go, a step added and one taken out, and a
//! take gone back to.
//!
//! Runs isolated via [`crate::alone`] because it overrides the process-wide
//! generation file ([`Generator::use_file`]).

use gauge_generate::Generator;
use gauge_mcp::GaugeMcpRouter;
use serde_json::{json, Value};
use std::path::PathBuf;

/// The steps of the shot, as the graph's `text` lists them.
const STEPS: &str = "render court {depth.mp4} pass=depth size=832x480 rate=16
generate model=still prompt=\"an orange basketball, studio light\" seed=3 out={ball.png}
generate model=video prompt=\"a basketball bounces on a court\" guide={depth.mp4} ref={ball.png} signal=bounce moves=ball seconds=4 seed=7 strength=0.8
";

const PROJECT: &str = "gauge 1
project name=\"Court\"
media shot path=\"shots/bounce.mp4\" rate=16 dur=4s video=832x480
  render court {depth.mp4} pass=depth size=832x480 rate=16
  generate model=still prompt=\"an orange basketball, studio light\" seed=3 out={ball.png}
  generate model=video prompt=\"a basketball bounces on a court\" guide={depth.mp4} ref={ball.png} signal=bounce moves=ball seconds=4 seed=7 strength=0.8
media card path=\"shots/card.mp4\" rate=24 dur=4f video=96x54
  render tiny {out} size=96x54
sequence tiny rate=24 size=96x54
  world
    output
      overlay slate kind=solid start=0 dur=117600000 rect=0,0,1,1 style=\"{\\\"color\\\":\\\"#406080\\\"}\"
sequence main rate=24 size=1920x1080 audio=48000
  world seconds=4
    physics gravity=0,0,0 substeps=1
      media_source play kind=backdrop_plate media=shot start=0 source_in=0 dur=2822400000
sequence court name=\"The court\" rate=24 size=1920x1080 audio=48000
  world frame=legacy_y_down seconds=4
    physics gravity=0,0,0 substeps=1
      visual_mesh floor pos=0,0.35,2 scale=1.6,0.02,1.6 color=0.541,0.353,0.169 graph=\"{\\\"nodes\\\":[{\\\"id\\\":\\\"b\\\",\\\"op\\\":\\\"seed_box\\\",\\\"size\\\":[1,1,1],\\\"divs\\\":[1,1,1]}],\\\"output\\\":\\\"b\\\"}\"
      visual_mesh ball pos=0,0,2 scale=0.12,0.12,0.12 color=0.878,0.478,0.125 graph=\"{\\\"nodes\\\":[{\\\"id\\\":\\\"s\\\",\\\"op\\\":\\\"seed_sphere\\\",\\\"radius\\\":0.5,\\\"subdivisions\\\":2}],\\\"output\\\":\\\"s\\\"}\"
      annotate bounce domain=ball port=signal t=352800000 dur=117600000 value=\"{\\\"kind\\\":\\\"scalar\\\",\\\"data\\\":1.0}\"
      annotate hit domain=ball port=signal t=1293600000 dur=117600000 value=\"{\\\"kind\\\":\\\"scalar\\\",\\\"data\\\":1.0}\"
      sensor cam kind=camera pos=0,0,0 fov=40
    output
      cut c1 observer=cam out=0 dur=2822400000 world=0
";

fn ok(router: &GaugeMcpRouter, name: &str, arguments: Value) -> Value {
    let response = router.call(name, arguments);
    assert_eq!(response["ok"], true, "{name}: {response}");
    response["result"].clone()
}

fn refused(router: &GaugeMcpRouter, name: &str, arguments: Value) -> String {
    let response = router.call(name, arguments);
    assert_eq!(response["ok"], false, "{name}: {response}");
    response["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

/// The node of `graph` that `finds`.
fn node(graph: &Value, finds: impl Fn(&Value) -> bool) -> &Value {
    graph["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|node| finds(node))
        .unwrap_or_else(|| panic!("no such node in {graph}"))
}

/// Whether `graph` has `from` read by `to` under `port`.
fn wired(graph: &Value, from: &str, to: &str, port: &str) -> bool {
    graph["edges"]
        .as_array()
        .unwrap()
        .iter()
        .any(|edge| edge["from"] == from && edge["to"] == to && edge["port"] == port)
}

/// The steps under media `id` in the document `of` gives, a line each.
fn steps_in(document: &str, id: &str) -> Vec<String> {
    document
        .lines()
        .skip_while(|line| !line.starts_with(&format!("media {id} ")))
        .skip(1)
        .take_while(|line| line.starts_with("  "))
        .map(|line| line.trim().to_owned())
        .collect()
}

/// The document as proposal `proposal` would have it.
fn proposed(router: &GaugeMcpRouter, proposal: &Value) -> String {
    ok(router, "look", json!({"proposal": proposal}))["document"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[test]
fn an_agent_reads_a_shots_graph_and_sets_what_a_person_sets_there() {
    if !crate::alone("shot_graph::an_agent_reads_a_shots_graph_and_sets_what_a_person_sets_there") {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let dir = folder.path();
    std::fs::create_dir(dir.join("shots")).unwrap();
    std::fs::write(dir.join("project.gauge"), PROJECT).unwrap();
    // The person's own models.
    let models = dir.join("generation.json");
    std::fs::write(
        &models,
        r#"{"providers": {"still": {"run": ["a-still-program", "{request}"]},
            "video": {"run": ["a-video-program", "{request}"]}}}"#,
    )
    .unwrap();
    Generator::use_file(&models);
    let gauged = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/gauged");
    let router = GaugeMcpRouter::new(dir, Some(&gauged)).unwrap();
    router.set_permissions(Some(gauge_mcp::permissions::Permissions::default()));

    // The graph, as the editor shows it: the steps and what they read, each node by its
    // step's number.
    let graph = ok(&router, "look", json!({"graph": "shot"}));
    assert_eq!(graph["text"], STEPS);
    assert!(
        graph.get("recipe").is_none() && graph.get("document").is_none(),
        "{graph}"
    );
    assert_eq!(
        (graph["media"].as_str(), graph["name"].as_str()),
        (Some("shot"), Some("shot"))
    );
    let video = node(&graph, |node| node["model"] == "video");
    let (line, made) = (
        video["line"].as_u64().unwrap(),
        video["id"].as_str().unwrap().to_owned(),
    );
    assert_eq!(line, 3);
    assert_eq!(
        node(&graph, |node| node["id"] == "made:depth.mp4")["line"],
        1
    );
    assert!(wired(&graph, "signal:bounce", &made, "signal"), "{graph}");
    assert!(wired(&graph, "moves:ball", &made, "moves"), "{graph}");
    assert!(
        wired(&graph, "sequence:court", "made:depth.mp4", "sequence"),
        "{graph}"
    );
    assert!(
        graph["change"]
            .as_str()
            .unwrap()
            .contains("step shot set <n>"),
        "{graph}"
    );
    assert!(
        graph["takes"]["made"].as_array().is_some_and(Vec::is_empty),
        "{graph}"
    );

    // Its takes held to its guide, as the graph's takes card holds them: the clip the step
    // says goes somewhere, in the sequence that has it. None is made yet.
    let held = ok(&router, "look", json!({"takes": "shot"}));
    assert_eq!(
        (held["sequence"].as_str(), held["clips"][0].as_str()),
        (Some("court"), Some("ball"))
    );
    assert_eq!(held["takes"], json!([]));
    assert_eq!(held["best"], Value::Null);

    // One word of one step, by a line of the script: every other word and step as it was,
    // and no file written.
    let files = || std::fs::read_dir(dir.join("shots")).unwrap().count();
    let before = files();
    let seeded = ok(
        &router,
        "edit",
        json!({"script": format!("step shot set {line} seed=8")}),
    );
    assert_eq!(seeded["status"], "awaiting_review", "{seeded}");
    assert!(seeded.get("recipes").is_none(), "{seeded}");
    assert_eq!(
        steps_in(&proposed(&router, &seeded["proposal"]), "shot")[2],
        STEPS.lines().nth(2).unwrap().replace("seed=7", "seed=8")
    );
    assert_eq!(files(), before);

    // On top of it: one input let go, another wired in.
    let wired_again = ok(
        &router,
        "edit",
        json!({
            "extend": seeded["proposal"],
            "script": format!("step shot set {line} signal=\"\"\nstep shot set {line} signal=hit"),
        }),
    );
    assert_eq!(
        steps_in(&proposed(&router, &wired_again["proposal"]), "shot")[2],
        STEPS.lines().nth(2).unwrap().replace(
            "signal=bounce moves=ball seconds=4 seed=7",
            "signal=hit moves=ball seconds=4 seed=8"
        )
    );

    // What the proposal would make of the graph.
    let shown = ok(
        &router,
        "look",
        json!({"graph": "shot", "proposal": wired_again["proposal"]}),
    );
    assert!(!wired(&shown, "signal:bounce", &made, "signal"), "{shown}");
    assert!(wired(&shown, "signal:hit", &made, "signal"), "{shown}");
    // The project itself is as it was until the person says yes.
    let project = ok(&router, "look", json!({"graph": "shot"}));
    assert!(wired(&project, "signal:bounce", &made, "signal"));

    let revision = router.runtime().get_state().unwrap().revision;
    router
        .runtime()
        .accept_proposal(
            wired_again["proposal"].as_str().unwrap(),
            "ui",
            "accept-wired",
            revision,
        )
        .unwrap();

    // Another word of the step, on the project as accepted.
    let back = ok(
        &router,
        "edit",
        json!({"script": format!("step shot set {line} strength=0.9")}),
    );

    // A step added and one taken out, as a person does in the graph. Later lines count steps
    // as the earlier ones left them.
    let stepped = ok(
        &router,
        "edit",
        json!({"revise": back["proposal"], "script": format!(
            "step shot add 2 render court {{ids.mp4}} pass=ids size=832x480 rate=16\nstep shot set {} guide_ids={{ids.mp4}}",
            line + 1
        )}),
    );
    let now = steps_in(&proposed(&router, &stepped["proposal"]), "shot");
    assert_eq!(
        now[1], "render court {ids.mp4} pass=ids size=832x480 rate=16",
        "{now:?}"
    );
    assert!(now[3].contains("guide_ids={ids.mp4}"), "{now:?}");
    let shown = ok(
        &router,
        "look",
        json!({"graph": "shot", "proposal": stepped["proposal"]}),
    );
    assert!(wired(&shown, "made:ids.mp4", &made, "guide_ids"), "{shown}");
    assert_eq!(
        node(&shown, |node| node["model"] == "video")["line"],
        line + 1
    );
    let said = refused(
        &router,
        "edit",
        json!({"extend": stepped["proposal"], "script": "step shot remove 1"}),
    );
    assert!(said.contains("{depth.mp4}"), "{said}");
    let back = ok(
        &router,
        "edit",
        json!({"revise": stepped["proposal"], "script": format!("step shot set {line} strength=0.7")}),
    );

    // What a step cannot take is refused, with why, and nothing is kept of it.
    let before = files();
    let said = refused(
        &router,
        "edit",
        json!({"revise": back["proposal"], "script": format!("step shot set {line} seed=soon")}),
    );
    assert!(said.contains("`seed=soon` is not a whole number"), "{said}");
    // A model is handed what the steps render, never a graph of its own to run.
    let said = refused(
        &router,
        "edit",
        json!({"revise": back["proposal"], "script": format!("step shot set {line} workflow=shots/own.json")}),
    );
    assert!(said.contains("`workflow=` is no longer read"), "{said}");
    // A shot that says where nothing goes has nothing to hold its takes to.
    let alone = ok(
        &router,
        "edit",
        json!({"revise": back["proposal"], "script": "media add m7 path=\"shots/still.png\" rate=24 dur=1f video=512x512\nstep m7 add generate model=still prompt=\"a ball\""}),
    );
    let said = refused(
        &router,
        "look",
        json!({"takes": "m7", "proposal": alone["proposal"]}),
    );
    assert!(said.contains("moves=<clip>"), "{said}");
    let said = refused(&router, "look", json!({"graph": "nothing"}));
    assert!(said.contains("no media `nothing`"), "{said}");
    assert_eq!(files(), before);

    // A take keeps the steps it was made from, and an agent goes back to them: lines of the
    // edit that write them under the media again.
    let (_, document) = router.runtime().get_document(false).unwrap();
    let project = gauge_runtime::parse_document(&document).unwrap();
    let none = gauge_generate::Generator::default();
    let planned = gauge_engine::recipe::plan(&project, dir, "card", &none).unwrap();
    gauge_engine::recipe::make(
        &project,
        dir,
        &planned,
        &none,
        &gauge_engine::CancellationToken::new(),
        |_| {},
    )
    .unwrap();
    let larger = ok(
        &router,
        "edit",
        json!({"revise": alone["proposal"], "script": "step card set 1 size=160x90"}),
    );
    let revision = router.runtime().get_state().unwrap().revision;
    router
        .runtime()
        .accept_proposal(
            larger["proposal"].as_str().unwrap(),
            "ui",
            "accept-larger",
            revision,
        )
        .unwrap();
    let listed = ok(&router, "look", json!({"graph": "card"}));
    assert!(listed.get("recipe").is_none(), "{listed}");
    assert_eq!(listed["text"], "render tiny {out} size=160x90\n");
    assert_eq!(listed["takes"]["made"][0]["kept"], true, "{listed}");
    let back = ok(
        &router,
        "edit",
        json!({"restoreTake": {"media": "card", "take": 1}}),
    );
    assert!(back.get("recipes").is_none(), "{back}");
    assert!(
        back["script"]
            .as_str()
            .unwrap()
            .contains("step card set 1 render tiny {out} size=96x54"),
        "{back}"
    );
    assert_eq!(
        steps_in(&proposed(&router, &back["proposal"]), "card"),
        ["render tiny {out} size=96x54"]
    );
    let said = refused(
        &router,
        "edit",
        json!({"revise": back["proposal"], "restoreTake": {"media": "card", "take": 5}}),
    );
    assert!(said.contains("take 5 keeps nothing of"), "{said}");
}
