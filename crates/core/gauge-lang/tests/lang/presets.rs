use gauge_lang::{apply_script, parse_document, preset, print_document, PrintOptions};
use gauge_model::{Catalog, Content, Id, Project, Time};
use std::collections::BTreeMap;

const EDIT: &str = r#"gauge 1
project name="Original"
media m1 path="/private/original-footage.mov" rate=30 tc=01:00:00:00 dur=120s video=1920x1080 audio=2ch@48000 reel="PRIVATE_REEL"
sequence s1 name="Edit" rate=30 size=1080x1920 start=01:00:00:00
  track V1 video name="Picture"
    clip c1 media=m1 src=01:00:10:00 at=01:00:00:00 dur=2s link=L1 name="Opening"
      set scale={0f:1 30f:1.2:ease}
      fx kernel.fx@1 p0=0.8 enabled=false
    clip c2 media=m1 src=01:00:30:00 at=01:00:02:00 dur=2s speed=2 link=L2 name="Detail"
    transition t1 from=c1 to=c2 fx=kernel.transition@1 dur=12f
  track A1 audio muted=true role=music sync=off
    clip a1 media=m1 src=01:00:10:00 at=01:00:00:00 dur=2s link=L1
      set gain=-3
    clip a2 media=m1 src=01:00:30:00 at=01:00:02:00 dur=2s speed=2 link=L2
    transition t2 from=a1 to=a2 fx=crossfade@1 dur=12f
  track V2 video locked=true role=titles
    clip title1 gen=title@1 at=01:00:00:00 dur=4s
      set text="Original title"
  track S1 subtitle
    clip cap1 caption="Original caption" at=01:00:01:00 dur=1s
  marker mk1 at=01:00:02:00 name="Beat"
"#;

fn parse(text: &str) -> Project {
    parse_document(text, Catalog::builtin()).unwrap().project
}

fn destination() -> Project {
    parse(
        r#"gauge 1
project name="New project" retired=p1,p2
media replacement path="new.mp4" rate=24 tc=10:00:00:00 dur=10s video=640x360 audio=2ch@48000
sequence target rate=25 size=1920x1080
  track Old video
    clip old media=replacement at=0f dur=1s
  marker oldmarker at=0f
sequence unrelated rate=30 size=320x180
  track Keep video
    clip keep gen=solid@1 at=0f dur=1s
      set color=#ff0000
"#,
    )
}

fn bindings() -> BTreeMap<String, preset::Binding> {
    ["slot1", "slot2"]
        .into_iter()
        .map(|slot| {
            (
                slot.into(),
                preset::Binding {
                    media: Id::new("replacement").unwrap(),
                    from: Time::ZERO,
                    beats: Vec::new(),
                },
            )
        })
        .collect()
}

fn exported() -> String {
    preset::export(
        &parse(EDIT),
        Catalog::builtin(),
        &Id::new("s1").unwrap(),
        "Product pattern",
    )
    .unwrap()
}

#[test]
fn a_preset_leaves_behind_what_its_footage_was_recorded_beside() {
    // The footage is lined up with a recorder the sequence does not play.
    let edit = EDIT.replace(
        "reel=\"PRIVATE_REEL\"\n",
        "reel=\"PRIVATE_REEL\" sync=rec@1.5s\nmedia rec path=\"/private/recorder.wav\" rate=30 dur=120s audio=2ch@48000\n",
    );
    assert_ne!(edit, EDIT);
    let document = preset::export(
        &parse(&edit),
        Catalog::builtin(),
        &Id::new("s1").unwrap(),
        "Pattern",
    )
    .unwrap();
    // A slot is whatever footage a project gives it, and the pattern has no recorder.
    assert!(
        !document.contains("sync=rec") && !document.contains("recorder"),
        "{document}"
    );
    preset::parse(&document, Catalog::builtin()).unwrap();
}

#[test]
fn a_pattern_keeps_what_follows_what() {
    // The title follows the second shot, and starts with the first.
    let edit = EDIT.replace(
        "clip title1 gen=title@1 at=01:00:00:00",
        "clip title1 gen=title@1 at=c2.start-60f",
    );
    assert_ne!(edit, EDIT);
    let document = preset::export(
        &parse(&edit),
        Catalog::builtin(),
        &Id::new("s1").unwrap(),
        "Pattern",
    )
    .unwrap();
    let destination = destination();
    let script = preset::instantiate(
        &destination,
        Catalog::builtin(),
        &document,
        &Id::new("target").unwrap(),
        &bindings(),
        &BTreeMap::new(),
    )
    .unwrap();
    let applied = apply_script(&destination, Catalog::builtin(), &script)
        .unwrap()
        .project;
    let tracks = &applied.sequence("target").unwrap().tracks;
    let (shot, title) = (&tracks[0].clips[1], &tracks[2].clips[0]);
    assert_eq!(title.follows.as_ref(), Some(&shot.id));
    assert_eq!(title.start, Time::ZERO);
}

#[test]
fn exports_independent_cuts_but_keeps_linked_audio_in_the_same_slot() {
    let document = exported();
    assert!(!document.contains("original-footage"));
    assert!(!document.contains("PRIVATE_REEL"));
    let pattern = preset::parse(&document, Catalog::builtin())
        .unwrap()
        .pattern;
    assert_eq!(pattern.media.len(), 2);
    assert_eq!(pattern.name, "Product pattern");
    assert!((pattern.media[0].duration.seconds() - 2.2).abs() < 1e-9);
    assert!((pattern.media[1].duration.seconds() - 4.4).abs() < 1e-9);
    for media in &pattern.media {
        assert!(media.video.is_some() && media.audio.is_some());
        assert_eq!(media.start, Time::ZERO);
    }
    assert_eq!(
        pattern.clip("c1").unwrap().content,
        pattern.clip("a1").unwrap().content
    );
    assert_eq!(
        pattern.clip("c2").unwrap().content,
        pattern.clip("a2").unwrap().content
    );
    assert_eq!(
        pattern
            .clip("c2")
            .unwrap()
            .source_range()
            .unwrap()
            .0
            .seconds(),
        0.4
    );
    assert_eq!(exported(), document);
}

#[test]
fn applies_pattern_with_new_media_exact_times_effects_links_and_text() {
    let original = parse(EDIT);
    let destination = destination();
    let mut bindings = bindings();
    bindings.get_mut("slot2").unwrap().from = Time::from_seconds(1.0).unwrap();
    let texts = BTreeMap::from([
        ("title1".into(), "New title".into()),
        ("cap1".into(), "New caption".into()),
    ]);
    let script = preset::instantiate(
        &destination,
        Catalog::builtin(),
        &exported(),
        &Id::new("target").unwrap(),
        &bindings,
        &texts,
    )
    .unwrap();
    assert_eq!(
        script,
        preset::instantiate(
            &destination,
            Catalog::builtin(),
            &exported(),
            &Id::new("target").unwrap(),
            &bindings,
            &texts
        )
        .unwrap()
    );
    let applied = apply_script(&destination, Catalog::builtin(), &script)
        .unwrap()
        .project;
    let sequence = applied.sequence("target").unwrap();
    let source = &original.sequences[0];
    assert_eq!(sequence.rate, source.rate);
    assert_eq!(
        (
            sequence.width,
            sequence.height,
            sequence.start,
            sequence.duration()
        ),
        (source.width, source.height, source.start, source.duration())
    );
    for (track, source_track) in sequence.tracks.iter().zip(&source.tracks) {
        assert_eq!(
            (
                track.kind,
                track.enabled,
                track.locked,
                track.muted,
                &track.role,
                track.sync_locked
            ),
            (
                source_track.kind,
                source_track.enabled,
                source_track.locked,
                source_track.muted,
                &source_track.role,
                source_track.sync_locked
            )
        );
        for (clip, source_clip) in track.clips.iter().zip(&source_track.clips) {
            assert_eq!(
                (clip.start, clip.duration, clip.speed()),
                (source_clip.start, source_clip.duration, source_clip.speed())
            );
            assert_eq!(clip.props, source_clip.props);
            assert_eq!(clip.effects, source_clip.effects);
            assert!(clip.id != "p1" && clip.id != "p2");
        }
        assert_eq!(track.transitions.len(), source_track.transitions.len());
    }
    assert_eq!(
        sequence.tracks[0].clips[0].link,
        sequence.tracks[1].clips[0].link
    );
    assert_eq!(
        sequence.tracks[0].clips[1]
            .source_range()
            .unwrap()
            .0
            .seconds(),
        1.4
    );
    assert!(
        matches!(&sequence.tracks[3].clips[0].content, Content::Caption { text } if text == "New caption")
    );
    assert_eq!(
        applied.sequence("unrelated"),
        destination.sequence("unrelated")
    );
    assert_eq!(applied.media, destination.media);
    assert!(applied.retired.contains(&Id::new("old").unwrap()));
    let printed = print_document(&applied, Catalog::builtin(), PrintOptions::default());
    assert_eq!(parse(&printed), applied);
    assert!(printed.contains("New title"));
}

#[test]
fn refuses_missing_unknown_short_wrong_stream_and_negative_bindings() {
    let mut project = destination();
    let target = Id::new("target").unwrap();
    let document = exported();
    let attempt = |project: &Project, bindings: &BTreeMap<String, preset::Binding>| {
        preset::instantiate(
            project,
            Catalog::builtin(),
            &document,
            &target,
            bindings,
            &BTreeMap::new(),
        )
        .unwrap_err()
    };
    assert!(attempt(&project, &BTreeMap::new()).contains("missing binding"));
    let mut input = bindings();
    input.insert("unknown".into(), input["slot1"].clone());
    assert!(attempt(&project, &input).contains("unknown slot"));
    project.media[0].duration = Time::from_seconds(4.3).unwrap();
    assert!(attempt(&project, &bindings()).contains("including transition handles"));
    project.media[0].duration = Time::from_seconds(10.0).unwrap();
    project.media[0].audio = None;
    assert!(attempt(&project, &bindings()).contains("needs audio, which `replacement` lacks"));
    project = destination();
    input = bindings();
    input.get_mut("slot1").unwrap().from = Time::from_seconds(-1.0).unwrap();
    assert!(attempt(&project, &input).contains("needs"));
    project.sequences[0].tracks[0].locked = true;
    assert!(attempt(&project, &bindings()).contains("unlock"));
}

#[test]
fn validates_portability_and_text_override_keys() {
    assert!(preset::parse(
        &exported().replace("slot:slot1", "/private/missing.mov"),
        Catalog::builtin()
    )
    .is_err());
    assert!(preset::parse(
        &exported().replacen("gauge 1", "gauge 999", 1),
        Catalog::builtin()
    )
    .is_err());
    let texts = BTreeMap::from([("unknown".into(), "text".into())]);
    assert!(preset::instantiate(
        &destination(),
        Catalog::builtin(),
        &exported(),
        &Id::new("target").unwrap(),
        &bindings(),
        &texts
    )
    .unwrap_err()
    .contains("unknown text slot"));
}

#[test]
fn preserves_nested_sequences_and_reverse_transition_handles() {
    let original = parse(
        r#"gauge 1
project name="Nested"
media m path="private.mov" rate=30 dur=30s video=320x180
sequence main rate=30 size=640x360
  track V1 video
    clip nest seq=child at=0f dur=4s
sequence child rate=30 size=320x180
  track V1 video
    clip first media=m src=10s at=0f dur=2s speed=-1
    clip second media=m src=20s at=2s dur=2s speed=-1
    transition fade from=first to=second fx=kernel.transition@1 dur=12f
sequence unused rate=30 size=320x180
"#,
    );
    let document = preset::export(
        &original,
        Catalog::builtin(),
        &Id::new("main").unwrap(),
        "Nested",
    )
    .unwrap();
    let template = preset::parse(&document, Catalog::builtin())
        .unwrap()
        .pattern;
    assert_eq!(template.sequences.len(), 2);
    assert_eq!(template.media[0].duration.seconds(), 2.2);
    assert_eq!(template.media[1].duration.seconds(), 2.2);
    let destination = destination();
    let script = preset::instantiate(
        &destination,
        Catalog::builtin(),
        &document,
        &Id::new("target").unwrap(),
        &bindings(),
        &BTreeMap::new(),
    )
    .unwrap();
    let applied = apply_script(&destination, Catalog::builtin(), &script)
        .unwrap()
        .project;
    let nested = &applied.sequence("target").unwrap().tracks[0].clips[0];
    let Content::Sequence { sequence, .. } = &nested.content else {
        panic!("nested content");
    };
    assert_eq!(
        applied.sequence(sequence.as_str()).unwrap().tracks[0]
            .transitions
            .len(),
        1
    );
}

#[test]
fn exports_transitions_between_retimed_clips_at_every_rate() {
    // Handles that round to the nearest flick can fall one flick short of
    // what the validator requires, e.g. at 29.97 with 37% speed.
    for rate in ["23.976", "25", "29.97", "30", "59.94"] {
        for speed in ["0.37", "-0.37", "0.3333", "7/13"] {
            for frames in 1..=24 {
                for align in ["center", "start", "end"] {
                    let original = parse(&format!(
                        r#"gauge 1
project name="Retimed"
media m path="private.mov" rate={rate} dur=600s video=320x180
sequence s rate={rate} size=320x180
  track V1 video
    clip a media=m src=3000f at=0f dur=90f speed={speed}
    clip b media=m src=9000f at=90f dur=90f speed={speed}
    transition t from=a to=b fx=kernel.transition@1 dur={frames}f align={align}
"#
                    ));
                    preset::export(&original, Catalog::builtin(), &Id::new("s").unwrap(), "P")
                        .unwrap_or_else(|e| {
                            panic!("{rate}fps speed {speed}, {frames}f {align}: {e}")
                        });
                }
            }
        }
    }
}

#[test]
fn latest_start_is_the_last_whole_frame_that_fills_the_slot() {
    let pattern = preset::parse(&exported(), Catalog::builtin())
        .unwrap()
        .pattern;
    let slot = pattern.media("slot1").unwrap();
    let mut media = destination().media[0].clone();
    // 10s at 24 fps less 2.2s of slot leaves 7.8s: frame 187.2, so frame 187.
    assert_eq!(
        preset::latest_start(slot, &media),
        Some(media.rate.time_of(187))
    );
    media.duration = slot.duration;
    assert_eq!(preset::latest_start(slot, &media), Some(Time::ZERO));
    media.duration = Time::from_seconds(2.0).unwrap();
    assert_eq!(preset::latest_start(slot, &media), None);
    media.duration = Time::from_seconds(10.0).unwrap();
    media.audio = None;
    assert_eq!(preset::latest_start(slot, &media), None);
}

const BEATS: &str = r#"gauge 1
project name="Beats"
media m1 path="/private/song.mov" rate=30 dur=60s video=1920x1080 audio=2ch@48000
sequence s1 name="Beats" rate=30 size=1080x1920
  track V1 video
    clip c1 media=m1 src=0f at=0f dur=4s
      fx kernel.fx@1 op=bloom mix=0.5
  track A1 audio
    clip music media=m1 src=0f at=0f dur=4s
  marker mk1 at=30f
  marker mk2 at=90f
"#;

fn beats_preset() -> String {
    let catalog = Catalog::builtin();
    let original = parse_document(BEATS, catalog).unwrap().project;
    preset::export(&original, catalog, &Id::new("s1").unwrap(), "Beats").unwrap()
}

#[test]
fn markers_land_on_the_new_music_s_beats() {
    let document = beats_preset();
    let read = preset::parse(&document, Catalog::builtin()).unwrap();
    let slot = |audio: bool| {
        read.pattern
            .media
            .iter()
            .find(|m| m.audio.is_some() == audio && m.video.is_some() != audio)
            .unwrap()
            .id
            .to_string()
    };
    let destination = parse_document(
        r#"gauge 1
project name="New"
media pic path="pic.mov" rate=30 dur=10s video=1920x1080
media song path="song.wav" rate=30 dur=60s audio=2ch@48000
sequence target rate=30 size=1080x1920
"#,
        Catalog::builtin(),
    )
    .unwrap()
    .project;
    let second = |s: f64| Time::from_seconds(s).unwrap();
    let bindings = BTreeMap::from([
        (
            slot(false),
            preset::Binding {
                media: Id::new("pic").unwrap(),
                from: Time::ZERO,
                beats: Vec::new(),
            },
        ),
        (
            slot(true),
            preset::Binding {
                media: Id::new("song").unwrap(),
                from: second(1.0),
                // Media time; the clip plays it from 1s, so 0.9s is not heard.
                beats: [0.9, 2.2, 3.1, 4.4].map(second).to_vec(),
            },
        ),
    ]);
    let script = preset::instantiate(
        &destination,
        &read.catalog,
        &document,
        &Id::new("target").unwrap(),
        &bindings,
        &BTreeMap::new(),
    )
    .unwrap();
    let applied = apply_script(&destination, &read.catalog, &script)
        .unwrap()
        .project;
    let sequence = applied.sequence("target").unwrap();
    let rate = sequence.rate;
    let mut markers: Vec<_> = sequence.markers.iter().collect();
    markers.sort_by_key(|m| m.at);
    // 30f lands on 2.2s (1.2s in the sequence, 36f); 90f on 4.4s (102f),
    // nearer than 3.1s (63f).
    assert_eq!(
        markers
            .iter()
            .map(|m| rate.frames_round(m.at))
            .collect::<Vec<_>>(),
        [36, 102]
    );
}

/// A fixture's document with the line ends the tests write theirs with, whatever the
/// checkout gave it: on Windows a file comes with `\r\n`.
fn fixture(text: &str) -> String {
    text.replace("\r\n", "\n")
}

/// `fixtures/shots/walk`, its layers playing frames 8 to 48 of the footage.
fn walk() -> Project {
    let f16 = |n: i64| gauge_model::Rate::new(16, 1).unwrap().time_of(n).flicks();
    parse(
        &fixture(include_str!(
            "../../../../../fixtures/shots/walk/project.gauge"
        ))
        .replace(
            "source_in=0 dur=3572100000",
            &format!("source_in={} dur={}", f16(8), f16(40)),
        ),
    )
}

/// `fixtures/shots/car`, its program playing the shot of the depth of `s2`,
/// whose model is handed where the car's body goes.
fn car() -> Project {
    let f16 = |n: i64| gauge_model::Rate::new(16, 1).unwrap().time_of(n).flicks();
    parse(
        &fixture(include_str!("../../../../../fixtures/shots/car/project.gauge"))
            .replace(
                "sequence s1 rate=24 size=1664x960\n  world seconds=4\n",
                &format!(
                    "sequence s1 rate=16 size=832x480\n  world seconds=4.0625\n    physics gravity=0,0,0 substeps=1\n      media_source shot kind=backdrop_plate media=depth start=0 source_in=0 dur={}\n",
                    f16(65)
                ),
            )
            .replace("seconds=4 seed=7\nmedia ids", "seconds=4 seed=7 moves=body\nmedia ids"),
    )
}

fn export_of(project: &Project, sequence: &str) -> Result<String, String> {
    preset::export(
        project,
        Catalog::builtin(),
        &Id::new(sequence).unwrap(),
        "Pattern",
    )
}

/// A project with other footage, of another rate and size, than the walk's.
fn elsewhere() -> Project {
    parse(
        r#"gauge 1
project name="Elsewhere"
media run path="footage/run.mp4" rate=24 dur=100f video=640x360
sequence main rate=24 size=640x360
  world seconds=1
    physics gravity=0,0,0 substeps=1
      media_source old kind=backdrop_plate media=run start=0 source_in=0 dur=705600000
"#,
    )
}

fn media_of<'a>(project: &'a Project, id: &str) -> (&'a str, Time) {
    if let Some(ms) = project
        .sequences
        .iter()
        .filter_map(|s| s.world.as_ref()?.physics.as_deref())
        .flat_map(|p| &p.media_sources)
        .find(|m| m.id == id)
    {
        return (
            ms.media_path.as_str(),
            Time::from_flicks(ms.source_in_flicks),
        );
    }
    let clip = project
        .sequences
        .iter()
        .flat_map(|s| &s.tracks)
        .flat_map(|t| &t.clips)
        .find(|c| c.id == id)
        .unwrap_or_else(|| panic!("no clip or media_source {id}"));
    match &clip.content {
        Content::Media {
            media, source_in, ..
        } => (media.as_str(), *source_in),
        _ => panic!("{clip:?} plays no media"),
    }
}

#[test]
fn a_moved_layer_travels_with_the_matte_and_plate_it_is_made_of() {
    let document = export_of(&walk(), "s2").unwrap();
    // The footage is one slot for every cut of it, and the matte and the plate are made
    // of it: their steps read the slot, and they are as long as it is.
    assert!(!document.contains("footage/walk.mp4"), "{document}");
    assert_eq!(document.matches("path=\"slot:").count(), 1, "{document}");
    for line in [
        "media slot1 path=\"slot:slot1\" rate=16 dur=00:00:02:08 video=832x480\n",
        "media man path=\"made:man.mp4\" rate=16 dur=00:00:02:08 video=832x480\n  generate model=matte prompt=\"man\" guide=slot:slot1\n",
        "media gone path=\"made:gone.mp4\" rate=16 dur=00:00:02:08 video=832x480\n  generate model=matte prompt=\"man\" guide=slot:slot1 out={man.mp4}\n  generate model=plate prompt=\"an empty dirt path below a dry grassy hillside, bushes and trees, daylight\" guide=slot:slot1 guide_mask={man.mp4} seed=7 reach=72\n",
        "media_source moves kind=video_screen media=\"man\"",
        "media_source plate kind=backdrop_plate media=\"gone\"",
    ] {
        assert!(document.contains(line), "{line}\n{document}");
    }
    // `moved` draws `s2`, but nothing of `s2` plays it.
    assert!(
        !document.contains("moved") && !document.contains("sequence s1"),
        "{document}"
    );
    let read = preset::parse(&document, Catalog::builtin()).unwrap();
    let slots: Vec<_> = preset::slots(&read.pattern)
        .map(|m| m.id.as_str())
        .collect();
    let made: Vec<_> = preset::made(&read.pattern).map(|m| m.id.as_str()).collect();
    assert_eq!((slots, made), (vec!["slot1"], vec!["man", "gone"]));
    let man = read.pattern.media("man").unwrap();
    assert_eq!(preset::footage_of(man).unwrap().as_str(), "slot1");

    // Applied where other footage fills the slot, from its fifth frame.
    let project = elsewhere();
    let bound = BTreeMap::from([(
        "slot1".to_owned(),
        preset::Binding {
            media: Id::new("run").unwrap(),
            from: Time::from_seconds(4.0 / 24.0).unwrap(),
            beats: Vec::new(),
        },
    )]);
    let (script, ids) = preset::instantiate_with_ids(
        &project,
        Catalog::builtin(),
        &document,
        &Id::new("main").unwrap(),
        &bound,
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(ids["slot1"], "run");
    let (man, gone) = (&ids["man"], &ids["gone"]);
    // Each is a new media of the project, of the footage bound, frame for frame: its
    // rate, its length and its size.
    let added =
        format!("media add {man} path=\"shots/{man}.mp4\" rate=24 dur=00:00:04:04 video=640x360\n");
    assert!(script.contains(&added), "{script}");
    let step = format!("step {gone} add generate model=plate prompt=\"an empty dirt path below a dry grassy hillside, bushes and trees, daylight\" guide=footage/run.mp4 guide_mask={{man.mp4}} seed=7 reach=72");
    assert!(script.contains(&step), "{script}");
    assert!(script.find(&added) < script.find(&step), "{script}");
    let applied = apply_script(&project, Catalog::builtin(), &script)
        .unwrap()
        .project;
    let made = applied.media(man).unwrap();
    assert_eq!(made.path, format!("shots/{man}.mp4"));
    assert_eq!(
        gauge_lang::print_step(&made.steps[0]),
        "generate model=matte prompt=\"man\" guide=footage/run.mp4"
    );
    // The layers are as in the pattern, each frame of the matte over its own frame of
    // the footage: every media_source plays from where the binding starts.
    let from = Time::from_seconds(4.0 / 24.0).unwrap();
    assert_eq!(media_of(&applied, "mover"), ("run", from));
    assert_eq!(media_of(&applied, "moves"), (man.as_str(), from));
    assert_eq!(media_of(&applied, "plate"), (gone.as_str(), from));
    let target = applied.sequence("main").unwrap();
    let phys = target.world.as_ref().unwrap().physics.as_deref().unwrap();
    assert_eq!(phys.media_sources.len(), 3);
    assert!(!phys.media_sources[2].enabled);

    // A made media takes no binding.
    let mut wrong = bound.clone();
    wrong.insert("man".into(), bound["slot1"].clone());
    let refused = preset::instantiate(
        &project,
        Catalog::builtin(),
        &document,
        &Id::new("main").unwrap(),
        &wrong,
        &BTreeMap::new(),
    )
    .unwrap_err();
    assert!(refused.contains("takes no binding"), "{refused}");
}

#[test]
fn a_blocked_scene_travels_with_the_shot_its_guide_is_drawn_from() {
    let document = export_of(&car(), "s1").unwrap();
    // `s2` is drawn by a step, not nested: it travels all the same. `s3` does not.
    assert!(document.contains("\nsequence s2 "), "{document}");
    assert!(!document.contains("sequence s3"), "{document}");
    assert!(document.contains(
        "media depth path=\"made:depth.mp4\" rate=16 dur=00:00:04:01 video=832x480\n  render s2 {guide.mp4} pass=depth size=832x480 rate=16\n"
    ), "{document}");
    let read = preset::parse(&document, Catalog::builtin()).unwrap();
    assert_eq!(preset::slots(&read.pattern).count(), 0);
    assert!(preset::footage_of(read.pattern.media("depth").unwrap()).is_none());

    let project = destination();
    let (script, ids) = preset::instantiate_with_ids(
        &project,
        Catalog::builtin(),
        &document,
        &Id::new("target").unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .unwrap();
    let (depth, scene) = (&ids["depth"], &ids["s2"]);
    assert_ne!(scene, "s2");
    let applied = apply_script(&project, Catalog::builtin(), &script)
        .unwrap()
        .project;
    // The shot keeps the pattern's line, and its steps draw the scene that came with it
    // and hand the model where its body goes.
    let made = applied.media(depth).unwrap();
    assert_eq!(
        (made.rate.to_string().as_str(), made.duration),
        ("16", Time::from_seconds(65.0 / 16.0).unwrap())
    );
    assert_eq!(made.path, format!("shots/{depth}.mp4"));
    assert_eq!(
        made.steps.iter().map(gauge_lang::print_step).collect::<Vec<_>>(),
        [
            format!("render {scene} {{guide.mp4}} pass=depth size=832x480 rate=16"),
            "generate model=shot prompt=\"a red sports car drives along a wet city street at dusk, cinematic, photorealistic\" guide={guide.mp4} moves=body seconds=4 seed=7".to_owned(),
        ]
    );
    assert!(applied.sequence(scene).unwrap().world.is_some());
    assert!(applied.sequence("s2").is_none());
    assert_eq!(media_of(&applied, "shot").0, depth.as_str());
    // The steps are written once the scene is there.
    assert!(
        script.find(&format!("sequence add {scene}"))
            < script.find(&format!("step {depth} add render")),
        "{script}"
    );
}

#[test]
fn what_a_preset_cannot_make_is_refused() {
    // A recipe file does not travel.
    let recipe = parse(
        &fixture(include_str!("../../../../../fixtures/shots/car/project.gauge"))
            .replace(
                "sequence s1 rate=24 size=1664x960\n  world seconds=4\n",
                "sequence s1 rate=24 size=1664x960\n  world seconds=1\n    physics gravity=0,0,0 substeps=1\n      media_source shot kind=backdrop_plate media=open start=0 source_in=0 dur=705600000\n",
            )
            .replace(
                "media color ",
                "media open path=\"shots/open.mp4\" rate=24 dur=2s video=832x480 recipe=\"shots/open.gaugerecipe\"\nmedia color ",
            ),
    );
    let refused = export_of(&recipe, "s1").unwrap_err();
    assert!(
        refused.contains("recipe file `shots/open.gaugerecipe`")
            && refused.contains("carry them into the document first (`gauge carry open`"),
        "{refused}"
    );

    let walk = export_of(&walk(), "s2").unwrap();
    let car = export_of(&car(), "s1").unwrap();
    let wrong = |document: String, says: &str| {
        let error = preset::parse(&document, Catalog::builtin()).unwrap_err();
        assert!(error.contains(says), "{says}: {error}\n{document}");
    };
    wrong(
        walk.replace("media man ", "media spare path=\"made:spare.mp4\" rate=16 dur=1s video=832x480\n  generate model=matte prompt=\"tree\"\nmedia man "),
        "unused made media `spare`",
    );
    wrong(
        walk.replacen("guide=slot:slot1", "guide=slot:slot9", 1),
        "slot `slot:slot9`",
    );
    wrong(
        walk.replace("made:man.mp4", "made:woman.mp4"),
        "has the path `made:man`",
    );
    wrong(
        walk.replace("media slot1 path=\"slot:slot1\" rate=16 dur=00:00:02:08 video=832x480\n", "media slot1 path=\"slot:slot1\" rate=16 dur=00:00:02:08 video=832x480\n  generate model=matte prompt=\"man\"\n"),
        "slot `slot1` has steps under it",
    );
    wrong(car.replace("render s2", "render s9"), "sequence `s9`");
    wrong(car.replace("moves=body", "moves=wheel"), "clip `wheel`");
    wrong(
        format!("{car}sequence spare rate=16 size=832x480\n  track V1 video\n"),
        "outside its pattern",
    );
    // Steps are held to their order.
    assert!(preset::parse(
        &car.replace("guide={guide.mp4}", "guide={nothing.mp4}"),
        Catalog::builtin()
    )
    .is_err());
    // A slot a step reads and no clip plays is used.
    let plate_only = walk
        .replace("    clip mover media=slot1 src=00:00:00:00 at=00:00:00:00 dur=00:00:02:08\n      set x=0.25 scale=1.5\n      fx kernel.fx@1 stdlib=\"matte.luma\"\n", "");
    preset::parse(&plate_only, Catalog::builtin()).unwrap();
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
param strength: number default=0.75 min=0 max=2
param align: enum default=center options={{left,center,right}}
kernel warm_lift kind=fx op=map code="fn shade(p: vec4<f32>) -> vec4<f32> {{ return p; }}"
asset hero_mesh path="assets/hero.glb" sha256="{sha}" encoding=base64
  "{b64}"

project name="Parameterized Pack"
sequence s1 name="Hero Template" rate=24 size=1920x1080
  track v1 video
    clip bg gen=solid@1 at=00:00:00:00 dur=00:00:02:00
      set color=$accent
      fx kernel.fx@1 stdlib="preset:warm_lift" p0=$strength
  track v2 video
    clip title1 gen=title@1 at=00:00:00:00 dur=00:00:02:00
      set text="${{headline}} $$100" align=$align
  track v3 video
    clip mesh1 gen=mesh@1 at=00:00:00:00 dur=00:00:02:00
      set file="asset:hero_mesh"
"#
    );

    let parsed = preset::parse(&v2_doc, catalog).expect("valid v2 preset parses");
    assert_eq!(parsed.version, 2);
    assert_eq!(parsed.params.len(), 4);
    assert_eq!(parsed.kernels.len(), 1);
    assert_eq!(parsed.assets.len(), 1);
    assert_eq!(parsed.assets[0].bytes, payload);

    // Instantiate into a blank destination project with custom parameter overrides.
    let target_doc = "gauge 1\nproject name=\"Dest\"\nsequence main name=\"Main\" rate=24 size=1920x1080\n  track v1 video\n";
    let target = parse_document(target_doc, catalog).unwrap().project;
    let mut params = BTreeMap::new();
    params.insert("headline".into(), "Summer Drop".into());
    params.insert("accent".into(), "#112233".into());
    params.insert("strength".into(), "1.5".into());
    params.insert("align".into(), "left".into());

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
        printed.contains("color=#112233"),
        "accent substituted:\n{printed}"
    );
    assert!(
        printed.contains("Summer Drop $100"),
        "text + $$ escape:\n{printed}"
    );
    assert!(
        printed.contains("align=left"),
        "enum substituted:\n{printed}"
    );
    assert!(printed.contains("p0=1.5"), "number substituted:\n{printed}");
    assert!(printed.contains("fn shade("), "kernel inlined:\n{printed}");
    assert!(
        printed.contains("file=assets/hero.glb") || printed.contains("file=\"assets/hero.glb\""),
        "asset rewritten:\n{printed}"
    );

    // Out-of-range number, invalid enum, bad color, unknown param, sha mismatch, path traversal must fail.
    let mut bad_num = BTreeMap::new();
    bad_num.insert("strength".into(), "9.5".into());
    assert!(preset::instantiate_v2(
        &target,
        catalog,
        &v2_doc,
        &Id::new("main").unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &bad_num
    )
    .is_err());

    let mut bad_enum = BTreeMap::new();
    bad_enum.insert("align".into(), "justified".into());
    assert!(preset::instantiate_v2(
        &target,
        catalog,
        &v2_doc,
        &Id::new("main").unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &bad_enum
    )
    .is_err());

    let mut bad_color = BTreeMap::new();
    bad_color.insert("accent".into(), "not-a-color".into());
    assert!(preset::instantiate_v2(
        &target,
        catalog,
        &v2_doc,
        &Id::new("main").unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &bad_color
    )
    .is_err());

    let mut bad_param = BTreeMap::new();
    bad_param.insert("nonexistent".into(), "x".into());
    assert!(preset::instantiate_v2(
        &target,
        catalog,
        &v2_doc,
        &Id::new("main").unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &bad_param
    )
    .is_err());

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
  track v1 video
    clip mesh1 gen=mesh@1 at=00:00:00:00 dur=00:00:02:00
      set file="assets/box.glb"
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

    let dest_doc = "gauge 1\nproject name=\"Dest\"\nsequence main name=\"Main\" rate=24 size=1920x1080\n  track v1 video\n";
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
