use gauge_lang::{apply_script, parse_document, preset, print_document, PrintOptions};
use gauge_model::{Catalog, Id, Project, Rate, Time};
use std::collections::BTreeMap;

const SOURCE: &str = r#"gauge 1
project name="Source"

media m1 path="footage/a.mov" rate=24 tc=01:00:00:00 dur=00:00:20:00 video=1920x1080 audio=2ch@48000 reel="A001"
media m2 path="footage/b.mov" rate=24 tc=02:00:00:00 dur=00:00:20:00 video=1920x1080 reel="B001"
media m3 path="footage/music.wav" rate=24 dur=00:01:00:00 audio=2ch@48000

sequence s1 name="Pattern" rate=24 size=1920x1080 audio=48000 start=01:00:00:00
  world frame=metric_y_up seconds=6
    physics
      media_source bg1 kind=backdrop_plate media=m1 start=0 source_in=705600000 dur=2116800000
      media_source bg2 kind=backdrop_plate media=m2 start=2116800000 source_in=0 dur=2116800000
      media_source bed kind=audio_bed media=m3 start=0 source_in=0 dur=4233600000 gain=-6
    output
      cut c1 observer=cam_main out=0 dur=4233600000 world=0
      optical_op g1 kind=kernel.fx op=map code="vec4(color.rgb, color.a)" start=0 dur=4233600000
      overlay title1 kind=title stage=post_grade start=0 dur=1411200000 text="Original Title"
      overlay cap1 kind=subtitle stage=post_grade start=1411200000 dur=1411200000 text="Original Sub"
"#;

fn parse(text: &str) -> Project {
    parse_document(text, Catalog::builtin()).unwrap().project
}

fn destination() -> Project {
    parse(
        r#"gauge 1
project name="Dest"

media d1 path="new/one.mov" rate=24 tc=10:00:00:00 dur=00:00:30:00 video=1920x1080 audio=2ch@48000
media d2 path="new/two.mov" rate=24 tc=11:00:00:00 dur=00:00:30:00 video=1920x1080
media d3 path="new/song.wav" rate=24 dur=00:01:00:00 audio=2ch@48000
media silent path="new/silent.mov" rate=24 dur=00:00:30:00 video=1920x1080
media short path="new/short.mov" rate=24 dur=00:00:01:00 video=1920x1080 audio=2ch@48000

sequence target name="Target" rate=24 size=1280x720 audio=48000
  world frame=metric_y_up seconds=2
"#,
    )
}

fn bindings() -> BTreeMap<String, preset::Binding> {
    BTreeMap::from([
        (
            "slot1".into(),
            preset::Binding {
                media: Id::new("d1").unwrap(),
                from: Rate::FPS_24.time_of(24),
                beats: Vec::new(),
            },
        ),
        (
            "slot2".into(),
            preset::Binding {
                media: Id::new("d2").unwrap(),
                from: Time::ZERO,
                beats: Vec::new(),
            },
        ),
        (
            "slot3".into(),
            preset::Binding {
                media: Id::new("d3").unwrap(),
                from: Rate::FPS_24.time_of(12),
                beats: Vec::new(),
            },
        ),
    ])
}

fn exported() -> String {
    preset::export(
        &parse(SOURCE),
        Catalog::builtin(),
        &Id::new("s1").unwrap(),
        "Two-Shot Pattern",
    )
    .unwrap()
}

#[test]
fn preset_exports_slots_strips_sync_and_instantiates_with_bindings_and_text_overrides() {
    let text = exported();
    assert!(!text.contains("footage/"), "{text}");
    assert!(text.contains("path=\"slot:slot1\""), "{text}");
    assert!(text.contains("path=\"slot:slot2\""), "{text}");
    assert!(text.contains("path=\"slot:slot3\""), "{text}");

    let parsed = preset::parse(&text, Catalog::builtin()).unwrap();
    assert_eq!(parsed.version, 1);
    assert_eq!(preset::slots(&parsed.pattern).count(), 3);
    let slots = preset::text_slots(&parsed.pattern);
    assert_eq!(
        slots.get("title1").map(String::as_str),
        Some("Original Title")
    );
    assert_eq!(slots.get("cap1").map(String::as_str), Some("Original Sub"));

    let dest = destination();
    let texts = BTreeMap::from([("title1".into(), "Launch Title".into())]);
    let script = preset::instantiate(
        &dest,
        Catalog::builtin(),
        &text,
        &Id::new("target").unwrap(),
        &bindings(),
        &texts,
    )
    .unwrap();
    let applied = apply_script(&dest, Catalog::builtin(), &script).unwrap();
    let seq = applied.project.sequence("target").unwrap();
    assert_eq!(seq.name, "Two-Shot Pattern");
    let world = seq.world.as_ref().unwrap();
    let phys = world.physics.as_deref().unwrap();
    let bg1 = phys.media_sources.iter().find(|m| m.id == "bg1").unwrap();
    assert_eq!(bg1.media_path, "d1");
    assert_eq!(bg1.source_in_flicks, Rate::FPS_24.time_of(24).flicks());
    let bg2 = phys.media_sources.iter().find(|m| m.id == "bg2").unwrap();
    assert_eq!(bg2.media_path, "d2");
    let out = world.output.as_deref().unwrap();
    let title = out.overlays.iter().find(|o| o.id == "title1").unwrap();
    assert_eq!(title.text.as_deref(), Some("Launch Title"));
}

#[test]
fn refuses_missing_unknown_short_wrong_stream_and_negative_bindings() {
    let text = exported();
    let dest = destination();
    let target = Id::new("target").unwrap();

    // Missing slot binding.
    let mut missing = bindings();
    missing.remove("slot2");
    assert!(preset::instantiate(
        &dest,
        Catalog::builtin(),
        &text,
        &target,
        &missing,
        &BTreeMap::new()
    )
    .is_err());

    // Unknown slot binding.
    let mut extra = bindings();
    extra.insert(
        "slot99".into(),
        preset::Binding {
            media: Id::new("d1").unwrap(),
            from: Time::ZERO,
            beats: Vec::new(),
        },
    );
    assert!(preset::instantiate(
        &dest,
        Catalog::builtin(),
        &text,
        &target,
        &extra,
        &BTreeMap::new()
    )
    .is_err());

    // Wrong stream (video-only media bound to audio slot).
    let mut wrong_stream = bindings();
    wrong_stream.get_mut("slot3").unwrap().media = Id::new("silent").unwrap();
    assert!(preset::instantiate(
        &dest,
        Catalog::builtin(),
        &text,
        &target,
        &wrong_stream,
        &BTreeMap::new()
    )
    .is_err());

    // Too short media for slot.
    let mut too_short = bindings();
    too_short.get_mut("slot1").unwrap().media = Id::new("short").unwrap();
    too_short.get_mut("slot1").unwrap().from = Time::ZERO;
    assert!(preset::instantiate(
        &dest,
        Catalog::builtin(),
        &text,
        &target,
        &too_short,
        &BTreeMap::new()
    )
    .is_err());

    // Negative offset.
    let mut negative = bindings();
    negative.get_mut("slot1").unwrap().from = -Rate::FPS_24.time_of(1);
    assert!(preset::instantiate(
        &dest,
        Catalog::builtin(),
        &text,
        &target,
        &negative,
        &BTreeMap::new()
    )
    .is_err());

    // Unknown text override key.
    let bad_texts = BTreeMap::from([("nope".into(), "Hi".into())]);
    assert!(preset::instantiate(
        &dest,
        Catalog::builtin(),
        &text,
        &target,
        &bindings(),
        &bad_texts
    )
    .is_err());
}

#[test]
fn latest_start_is_the_last_whole_frame_that_fills_the_slot() {
    let parsed = preset::parse(&exported(), Catalog::builtin()).unwrap();
    let dest = destination();
    let slot = parsed.pattern.media("slot1").unwrap();
    let media = dest.media("d1").unwrap();
    let latest = preset::latest_start(slot, media).unwrap();
    assert_eq!(latest + slot.duration, media.duration);
    assert!(preset::latest_start(slot, dest.media("short").unwrap()).is_none());
}

#[test]
fn preset_v2_params_kernels_assets_and_validation() {
    use base64::Engine as _;
    use sha2::{Digest, Sha256};

    let catalog = Catalog::builtin();
    let payload = b"glTF\x02\x00\x00\x00fake-glb-bytes".to_vec();
    let b64 = base64::engine::general_purpose::STANDARD.encode(&payload);
    let sha: String = Sha256::digest(&payload)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();

    let v2_doc = format!(
        r#"gauge preset 2
param headline: text default="Launch Day"
param accent: color default=#ff3366
param opacity: number default=0.75 min=0 max=1
param stage: enum default=post_grade options={{pre_grade,post_grade}}
kernel warm_lift kind=fx op=map code="fn shade(p: vec4<f32>) -> vec4<f32> {{ return p; }}"
asset hero_mesh path="assets/hero.glb" sha256="{sha}" encoding=base64
  "{b64}"

project name="Parameterized Pack"
sequence s1 name="Hero Template" rate=24 size=1920x1080
  world frame=metric_y_up seconds=2
    physics
      visual_mesh mesh1 asset="asset:hero_mesh"
    output
      optical_op grade1 kind=kernel.fx stdlib="preset:warm_lift" opacity=$opacity start=0 dur=1411200000
      overlay title1 kind=title stage=$stage start=0 dur=1411200000 text="${{headline}} $$100 $accent"
"#
    );

    let parsed = preset::parse(&v2_doc, catalog).expect("valid v2 preset parses");
    assert_eq!(parsed.version, 2);
    assert_eq!(parsed.params.len(), 4);
    assert_eq!(parsed.kernels.len(), 1);
    assert_eq!(parsed.assets.len(), 1);
    assert_eq!(parsed.assets[0].bytes, payload);

    let target_doc =
        "gauge 1\nproject name=\"Dest\"\nsequence main name=\"Main\" rate=24 size=1920x1080\n";
    let target = parse_document(target_doc, catalog).unwrap().project;
    let mut params = BTreeMap::new();
    params.insert("headline".into(), "Summer Drop".into());
    params.insert("accent".into(), "#112233".into());
    params.insert("opacity".into(), "0.5".into());
    params.insert("stage".into(), "pre_grade".into());

    let inst = preset::instantiate_v2(
        &target,
        catalog,
        &v2_doc,
        &Id::new("main").unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &params,
    )
    .expect("v2 instantiate succeeds");

    assert_eq!(inst.assets.len(), 1);
    assert_eq!(inst.assets[0].path, "assets/hero.glb");
    assert_eq!(inst.assets[0].sha256, sha);
    assert_eq!(inst.assets[0].bytes, payload);

    let applied = apply_script(&target, catalog, &inst.script).expect("script applies");
    let printed = print_document(&applied.project, catalog, PrintOptions::default());
    assert!(
        printed.contains("Summer Drop $100 #112233"),
        "text + $$ + color substituted:\n{printed}"
    );
    assert!(
        printed.contains("stage=pre_grade"),
        "enum substituted:\n{printed}"
    );
    assert!(
        printed.contains("opacity=0.5"),
        "number substituted:\n{printed}"
    );
    assert!(printed.contains("fn shade("), "kernel inlined:\n{printed}");
    assert!(
        printed.contains("asset=\"assets/hero.glb\""),
        "asset rewritten:\n{printed}"
    );

    // Invalid overrides, sha mismatch, path traversal must fail.
    for (k, v) in [
        ("opacity", "9.5"),
        ("stage", "invalid"),
        ("accent", "not-a-color"),
        ("nonexistent", "x"),
    ] {
        let mut bad = BTreeMap::new();
        bad.insert(k.into(), v.into());
        assert!(
            preset::instantiate_v2(
                &target,
                catalog,
                &v2_doc,
                &Id::new("main").unwrap(),
                &BTreeMap::new(),
                &BTreeMap::new(),
                &bad
            )
            .is_err(),
            "{k}={v}"
        );
    }

    let bad_sha = v2_doc.replace(&sha, &"0".repeat(64));
    assert!(preset::parse(&bad_sha, catalog)
        .unwrap_err()
        .contains("sha256 mismatch"));

    let bad_path = v2_doc.replace("assets/hero.glb", "assets/../evil.glb");
    assert!(preset::parse(&bad_path, catalog).is_err());
}

#[test]
fn preset_v2_export_bundles_files_and_roundtrips() {
    let catalog = Catalog::builtin();
    let dir = std::env::temp_dir().join(format!("gauge_preset_v2_export_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    let glb_bytes = b"glTF\x02\x00\x00\x00exported-box-glb";
    std::fs::write(dir.join("assets/box.glb"), glb_bytes).unwrap();

    let src_doc = r#"gauge 1
project name="Author"
sequence s1 name="3D Card" rate=24 size=1920x1080
  world frame=metric_y_up seconds=2
    physics
      visual_mesh mesh1 asset="assets/box.glb"
"#;
    let project = parse_document(src_doc, catalog).unwrap().project;
    let exported = preset::export_v2(
        &project,
        catalog,
        &Id::new("s1").unwrap(),
        "3D Card",
        &preset::ExportV2Options {
            params: &[],
            kernels: &[],
            project_dir: Some(&dir),
        },
    )
    .expect("export_v2 bundles assets");

    assert!(exported.starts_with("gauge preset 2\n"), "{exported}");
    assert!(
        exported.contains("asset asset1 path=\"assets/box.glb\""),
        "{exported}"
    );
    assert!(exported.contains("asset:asset1"), "{exported}");

    let reparsed = preset::parse(&exported, catalog).expect("exported v2 parses cleanly");
    assert_eq!(reparsed.version, 2);
    assert_eq!(reparsed.assets.len(), 1);
    assert_eq!(reparsed.assets[0].bytes, glb_bytes);

    let dest_doc =
        "gauge 1\nproject name=\"Dest\"\nsequence main name=\"Main\" rate=24 size=1920x1080\n";
    let dest = parse_document(dest_doc, catalog).unwrap().project;
    let inst = preset::instantiate_v2(
        &dest,
        catalog,
        &exported,
        &Id::new("main").unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .expect("exported v2 instantiates");
    assert_eq!(inst.assets.len(), 1);
    assert_eq!(inst.assets[0].path, "assets/box.glb");
    assert_eq!(inst.assets[0].bytes, glb_bytes);

    let _ = std::fs::remove_dir_all(&dir);
}
