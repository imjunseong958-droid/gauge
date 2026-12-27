//! A preset that carries how its media are made: saved from one project with
//! `edit`, applied in another with other footage bound to its slot, and made
//! there with `make`, against a real gauged and with programs that stand in for
//! the models.
//!
//! Both kinds a making has travel here: a thing as a moved layer, whose matte
//! and plate are made of the footage the slot is bound to, and a shot from a
//! guide, whose scene comes with the preset.
//!
//! Runs isolated via [`crate::alone`] because it overrides the process-wide
//! generation file ([`Generator::use_file`]).

use gauge_generate::Generator;
use gauge_mcp::permissions::{Mode, Permissions};
use gauge_mcp::GaugeMcpRouter;
use gauge_model::{Catalog, Project, Time};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

/// The pattern's project: `s2` is the walk as layers, the man moved over the
/// plate with him taken out; `s1` plays the shot of the depth of `s3`.
const SOURCE: &str = "gauge 1
project name=\"A walk in layers\"
media walk path=\"footage/walk.mp4\" rate=16 dur=16f video=160x90
media man path=\"shots/man.mp4\" rate=16 dur=16f video=160x90
  generate model=matte prompt=\"man\" guide=footage/walk.mp4
media gone path=\"shots/gone.mp4\" rate=16 dur=16f video=160x90
  generate model=matte prompt=\"man\" guide=footage/walk.mp4 out={man.mp4}
  generate model=plate prompt=\"an empty dirt path\" guide=footage/walk.mp4 guide_mask={man.mp4} seed=7 reach=72
media depth path=\"shots/depth.mp4\" rate=12 dur=6f video=160x90
  render s3 {guide.mp4} pass=depth size=160x90 rate=12
  generate model=shot prompt=\"a red car on a wet street\" guide={guide.mp4} seed=7
sequence s1 rate=12 size=160x90
  world seconds=0.5
    physics gravity=0,0,0 substeps=1
      media_source shot kind=backdrop_plate media=depth start=0 source_in=0 dur=352800000
sequence s2 rate=16 size=160x90
  world seconds=1
    physics gravity=0,0,0 substeps=1
      media_source plate kind=backdrop_plate media=gone start=0 source_in=0 dur=705600000
      media_source mover kind=video_screen media=walk pos=0.25,0,2 size=2.4,1.35 start=0 source_in=0 dur=705600000
      media_source moves kind=video_screen media=man pos=0.25,0,2 size=2.4,1.35 start=0 source_in=0 dur=705600000 enabled=false
    output
      optical_op grade kind=kernel.fx op=\"grade.basic\" start=0 dur=705600000 params=\"{\\\"p0\\\":0.2}\"
sequence s3 rate=24 size=320x180
  world frame=legacy_y_down seconds=0.5
    physics gravity=0,0,0 substeps=1
      visual_mesh road pos=0,0.75,4 q=0.743145,-0.669131,0,0 scale=16,16,0.02 color=0.251,0.267,0.282 graph=\"{\\\"nodes\\\":[{\\\"id\\\":\\\"b\\\",\\\"op\\\":\\\"seed_box\\\",\\\"size\\\":[1,1,1],\\\"divs\\\":[1,1,1]}],\\\"output\\\":\\\"b\\\"}\"
      light fill kind=ambient color=1,1,1 intensity=0.8 shadow=false
";

/// The project it is applied in: other footage, two seconds of it.
const ELSEWHERE: &str = "gauge 1
project name=\"Elsewhere\"
media other path=\"footage/other.mp4\" rate=16 dur=32f video=160x90
sequence main rate=16 size=160x90
  world seconds=0.5
    physics gravity=0,0,0 substeps=1
      media_source old kind=backdrop_plate media=other start=0 source_in=0 dur=352800000
sequence car rate=12 size=160x90
  world seconds=0.5
";

/// A model's program that answers with its guide: the file the request names as `guide`
/// is copied to where the request says the take goes.
const ANSWERS_ITS_GUIDE: &str = r#"["sh", "-c", "cp \"$(sed -n 's/.*\"guide\": \"\\(.*\\)\".*/\\1/p' \"$1\")\" \"$(sed -n 's/.*\"out\": \"\\(.*\\)\".*/\\1/p' \"$1\")\"", "model", "{request}"]"#;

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

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn footage(path: &Path, source: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let made = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi"])
        .args(["-i", source])
        .args([
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(path)
        .status()
        .expect("ffmpeg");
    assert!(made.success());
}

fn project(router: &GaugeMcpRouter) -> Project {
    let document = router.runtime().get_state().unwrap().document;
    gauge_lang::parse_document(&document, Catalog::builtin())
        .unwrap_or_else(|e| panic!("{e:?}\n{document}"))
        .project
}

/// The media a Layer-P media_source plays, and from where in it.
fn plays(project: &Project, id: &str) -> (String, Time) {
    let ms = project
        .sequences
        .iter()
        .filter_map(|s| s.world.as_ref()?.physics.as_deref())
        .flat_map(|p| &p.media_sources)
        .find(|m| m.id == id)
        .unwrap_or_else(|| panic!("no media_source {id}"));
    (
        ms.media_path.clone(),
        Time::from_flicks(ms.source_in_flicks),
    )
}

/// What the last model of a media's first take was asked. A take one model made has its
/// request in its working folder, and one that several made has each in a folder of its
/// step's number: the last of those.
fn request(dir: &Path, media: &str) -> Value {
    let work = dir.join(format!("shots/{media}.takes/001.work"));
    let mut steps: Vec<_> = std::fs::read_dir(&work)
        .unwrap_or_else(|e| panic!("{}: {e}", work.display()))
        .filter_map(|entry| Some(entry.ok()?.path().join("request.json")))
        .filter(|file| file.is_file())
        .collect();
    steps.sort();
    let file = steps.pop().unwrap_or_else(|| work.join("request.json"));
    serde_json::from_slice(
        &std::fs::read(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display())),
    )
    .unwrap()
}

fn router(dir: &Path) -> GaugeMcpRouter {
    let gauged = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/debug/gauged");
    let router = GaugeMcpRouter::new(dir, Some(&gauged)).unwrap();
    router.set_permissions(Some(Permissions {
        mode: Mode::Auto,
        makes: 8,
        ..Permissions::default()
    }));
    router
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn a_preset_carries_how_its_media_are_made_and_they_are_made_where_it_is_applied() {
    if !crate::alone(
        "preset_steps::a_preset_carries_how_its_media_are_made_and_they_are_made_where_it_is_applied",
    ) {
        return;
    }
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }
    let folders = tempfile::tempdir().unwrap();
    let (source, elsewhere) = (
        folders.path().join("source"),
        folders.path().join("elsewhere"),
    );
    footage(
        &source.join("footage/walk.mp4"),
        "testsrc=size=160x90:rate=16:duration=1",
    );
    footage(
        &elsewhere.join("footage/other.mp4"),
        "testsrc2=size=160x90:rate=16:duration=2",
    );
    std::fs::write(source.join("project.gauge"), SOURCE).unwrap();
    std::fs::write(elsewhere.join("project.gauge"), ELSEWHERE).unwrap();
    let models = folders.path().join("generation.json");
    std::fs::write(
        &models,
        format!(
            r#"{{"providers": {{"matte": {{"run": {ANSWERS_ITS_GUIDE}, "takes": {{"about": "a matte of the thing the prompt names", "reads": ["guide"]}}}},
                "plate": {{"run": {ANSWERS_ITS_GUIDE}, "takes": {{"about": "the guide with what guide_mask is white on taken out", "reads": ["guide", "guide_mask"]}}}},
                "shot": {{"run": {ANSWERS_ITS_GUIDE}, "takes": {{"about": "a shot that follows a depth guide", "size": [160, 90], "rate": 12, "seconds": 5, "reads": ["guide"]}}}}}}}}"#
        ),
    )
    .unwrap();
    Generator::use_file(&models);

    // ---- Saved where the pattern was made: each a preset of its own.
    let author = router(&source);
    let saved = ok(
        &author,
        "edit",
        json!({"savePreset": "layers.gpreset", "sequence": "s2", "name": "Moved"}),
    );
    assert_eq!(
        (saved["slots"].as_u64(), saved["made"].as_u64()),
        (Some(1), Some(2)),
        "{saved}"
    );
    let saved = ok(
        &author,
        "edit",
        json!({"savePreset": "car.gpreset", "sequence": "s1", "name": "Car"}),
    );
    assert_eq!(
        (saved["slots"].as_u64(), saved["made"].as_u64()),
        (Some(0), Some(1)),
        "{saved}"
    );
    let layers = source.join("layers.gpreset").to_string_lossy().into_owned();
    let car = source.join("car.gpreset").to_string_lossy().into_owned();
    let text = std::fs::read_to_string(&layers).unwrap();
    assert!(
        text.contains("guide=slot:slot1") && !text.contains("footage/walk.mp4"),
        "{text}"
    );

    // ---- Looked at where it is applied: one slot, which the makings read, and the media
    // the preset makes apart from it, with their steps.
    let applier = router(&elsewhere);
    let looked = ok(&applier, "look", json!({"preset": layers}));
    let slots = looked["slots"].as_array().unwrap();
    assert_eq!(slots.len(), 1, "{looked}");
    assert_eq!(slots[0]["readBy"], json!(["man", "gone"]));
    assert_eq!(slots[0]["fits"][0]["media"], "other");
    let made = looked["made"].as_array().unwrap();
    assert_eq!(made.len(), 2, "{looked}");
    assert_eq!(made[0]["id"], "man");
    assert_eq!(made[0]["of"], "slot1");
    assert_eq!(
        made[0]["steps"],
        json!(["generate model=matte prompt=\"man\" guide=slot:slot1"])
    );
    // A made media takes no binding.
    let wrong = refused(
        &applier,
        "edit",
        json!({"preset": layers, "bindings": {"slot1": {"media": "other"}, "man": {"media": "other"}}}),
    );
    assert!(wrong.contains("takes no binding"), "{wrong}");

    // ---- A thing as a moved layer: applied with the other footage from its fifth frame.
    let applied = ok(
        &applier,
        "edit",
        json!({"preset": layers, "bindings": {"slot1": {"media": "other", "from": "4f"}}}),
    );
    assert_eq!(applied["status"], "accepted", "{applied}");
    let ids = applied["ids"].clone();
    assert_eq!(ids["slot1"], "other");
    let (man, gone) = (
        ids["man"].as_str().unwrap().to_owned(),
        ids["gone"].as_str().unwrap().to_owned(),
    );
    let now = project(&applier);
    let matte = now.media(&man).unwrap();
    assert_eq!(matte.path, format!("shots/{man}.mp4"));
    // Of the other footage, frame for frame.
    assert_eq!(matte.duration, Time::from_seconds(2.0).unwrap());
    assert_eq!(
        gauge_lang::print_step(&now.media(&gone).unwrap().steps[1]),
        "generate model=plate prompt=\"an empty dirt path\" guide=footage/other.mp4 guide_mask={man.mp4} seed=7 reach=72"
    );
    // The layers as in the pattern, each of them from the binding's start.
    let from = Time::from_seconds(0.25).unwrap();
    for (clip, media) in [
        ("mover", "other"),
        ("moves", man.as_str()),
        ("plate", gone.as_str()),
    ] {
        assert_eq!(plays(&now, clip), (media.to_owned(), from), "{clip}");
    }
    let main = now.sequence("main").unwrap();
    let world = main.world.as_ref().unwrap();
    assert!(!world.physics.as_ref().unwrap().media_sources[2].enabled);
    assert_eq!(
        world.output.as_ref().unwrap().optical_ops[0].kind,
        "kernel.fx"
    );

    // Made there: each model is handed the other footage.
    for media in [&man, &gone] {
        let take = ok(&applier, "make", json!({"media": media, "wait": true}));
        assert_eq!(take["status"], "made", "{take}");
        assert_eq!(take["path"], format!("shots/{media}.takes/001.mp4"));
        let asked = request(&elsewhere, media);
        assert!(
            asked["guide"]
                .as_str()
                .unwrap()
                .ends_with("/footage/other.mp4"),
            "{asked}"
        );
    }
    assert!(request(&elsewhere, &gone)["guides"]["mask"]
        .as_str()
        .unwrap()
        .ends_with(&format!("/shots/{gone}.takes/001.work/man.mp4")));

    // ---- A blocked scene: the scene comes with the shot, by an id of this project.
    let applied = ok(&applier, "edit", json!({"preset": car, "sequence": "car"}));
    assert_eq!(applied["status"], "accepted", "{applied}");
    let ids = applied["ids"].clone();
    let (depth, scene) = (
        ids["depth"].as_str().unwrap().to_owned(),
        ids["s3"].as_str().unwrap().to_owned(),
    );
    assert_ne!(scene, "s3");
    let now = project(&applier);
    assert!(now.sequence(&scene).unwrap().world.is_some());
    assert_eq!(
        gauge_lang::print_step(&now.media(&depth).unwrap().steps[0]),
        format!("render {scene} {{guide.mp4}} pass=depth size=160x90 rate=12")
    );
    // Asked for something else before it is made, by the ids the preset was given.
    let set = ok(
        &applier,
        "edit",
        json!({"script": format!("step {depth} set 2 prompt=\"a blue car on a dry road\" seed=9")}),
    );
    assert_eq!(set["status"], "accepted", "{set}");
    let take = ok(&applier, "make", json!({"media": depth, "wait": true}));
    assert_eq!(take["status"], "made", "{take}");
    let asked = request(&elsewhere, &depth);
    assert_eq!(
        (asked["prompt"].as_str(), asked["seed"].as_u64()),
        (Some("a blue car on a dry road"), Some(9)),
        "{asked}"
    );
    assert!(elsewhere
        .join(format!("shots/{depth}.takes/001.work/guide.mp4"))
        .is_file());
}
