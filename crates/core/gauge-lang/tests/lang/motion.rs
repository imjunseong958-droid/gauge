//! Shapes, particles, and titles that come in, as a document says them.

use gauge_lang::{parse_document, print_document, PrintOptions};
use gauge_model::Catalog;

const DOCUMENT: &str = r##"gauge 1
project name="t"
sequence s1 rate=24 size=1280x720 audio=48000
  track V1 video
    clip c1 gen=shape@1 at=0f dur=48f
      set closed=false fill=#ffffff00 kind=path points="-0.5,0 0.1,0.2 0.5,0" smooth=true stroke=#ff0000 stroke_width=0.01 trim_end={0f:0 24f:1}
    clip c2 gen=particles@1 at=48f dur=48f
      set color_end=#ff000000 gravity=0.5 life=2 rate=200 seed=7 spread=30
    clip c3 gen=title@1 at=96f dur=48f
      set from_scale=2 from_y=0.1 reveal={0f:0 24f:1} reveal_by=word text="Two words"
"##;

#[test]
fn they_round_trip() {
    let once =
        parse_document(DOCUMENT, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    let printed = print_document(&once.project, Catalog::builtin(), PrintOptions::default());
    let twice =
        parse_document(&printed, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    assert_eq!(once.project, twice.project);
    for word in [
        "kind=path",
        "trim_end={",
        "gen=particles@1",
        "reveal_by=word",
        "seed=7",
    ] {
        assert!(printed.contains(word), "{word} in {printed}");
    }
}

const OUTLINES: &str = r##"gauge 1
project name="t"
sequence s1 rate=24 size=1280x720 audio=48000
  track V1 video
    clip c1 gen=shape@1 at=0f dur=48f
      set kind=rect offset={0f:0 24f:0.02} stroke_width=0.02 taper_end=0.25 taper_start={0f:0 24f:0.5}
      fx shape.outline@1 height=0.1 kind=ellipse mode=subtract rotation={0f:0 24f:90} width=0.1 x={0f:-0.1 24f:0.1} y=0.05
      fx shape.outline@1 kind=path points="0,0 0.2,0 0.1,0.2" smooth=true
"##;

fn refused(document: &str, word: &str) {
    let errors = match parse_document(document, Catalog::builtin()) {
        Ok(_) => panic!("took {document}"),
        Err(errors) => errors,
    };
    assert!(format!("{errors:?}").contains(word), "{word}: {errors:?}");
}

const AXES: &str = r##"gauge 1
project name="t"
sequence s1 rate=24 size=1280x720 audio=48000
  track V1 video
    clip c1 gen=title@1 at=0f dur=48f
      set font="Some Variable" ital=1 opsz=14 slnt=-10 text="Words" wdth=75 wght={0f:100 24f:900}
"##;

#[test]
fn a_titles_axes_round_trip_and_a_bad_one_is_refused() {
    let once =
        parse_document(AXES, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    let printed = print_document(&once.project, Catalog::builtin(), PrintOptions::default());
    let twice =
        parse_document(&printed, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    assert_eq!(once.project, twice.project);
    for word in ["wght={", "wdth=75", "slnt=-10", "opsz=14", "ital=1"] {
        assert!(printed.contains(word), "{word} in {printed}");
    }
    refused(&AXES.replace("wdth=75", "wdth=5000"), "wdth");
    refused(&AXES.replace("slnt=-10", "slnt=-100"), "slnt");
    refused(&AXES.replace("ital=1", "ital=2"), "ital");
    refused(&AXES.replace("wght={0f:100 24f:900}", "wght=-1"), "wght");
    // A shape has no font to set.
    refused(&OUTLINES.replace("kind=rect", "kind=rect wght=700"), "wght");
}

#[test]
fn a_titles_features_round_trip_and_what_names_none_is_refused() {
    let features = AXES.replace("ital=1", r#"features="tnum -liga salt=2""#);
    let once =
        parse_document(&features, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    let printed = print_document(&once.project, Catalog::builtin(), PrintOptions::default());
    let twice =
        parse_document(&printed, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    assert_eq!(once.project, twice.project);
    assert!(
        printed.contains(r#"features="tnum -liga salt=2""#),
        "{printed}"
    );
    // One feature needs no quotes, and commas part them as spaces do.
    for one in [
        "features=tnum",
        "features=tnum,zero",
        "features=-kern",
        r#"features="""#,
    ] {
        parse_document(&AXES.replace("ital=1", one), Catalog::builtin())
            .unwrap_or_else(|errors| panic!("{one}: {errors:?}"));
    }
    refused(
        &AXES.replace("ital=1", "features=tabular"),
        "four letters or digits",
    );
    refused(
        &AXES.replace("ital=1", r#"features="tnum salt=two""#),
        "whole number",
    );
    refused(
        &AXES.replace("ital=1", "features={0f:tnum 24f:zero}"),
        "features",
    );
    // A shape has no font to set.
    refused(
        &OUTLINES.replace("kind=rect", "kind=rect features=tnum"),
        "features",
    );
}

#[test]
fn outlines_round_trip_with_what_animates() {
    let once =
        parse_document(OUTLINES, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    let printed = print_document(&once.project, Catalog::builtin(), PrintOptions::default());
    let twice =
        parse_document(&printed, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    assert_eq!(once.project, twice.project);
    for word in [
        "fx shape.outline@1",
        "mode=subtract",
        "offset={",
        "taper_start={",
        "taper_end=0.25",
        "x={",
        "rotation={",
        "points=\"0,0 0.2,0 0.1,0.2\"",
    ] {
        assert!(printed.contains(word), "{word} in {printed}");
    }
}

#[test]
fn a_bad_outline_or_stroke_is_refused_when_the_document_reads() {
    refused(&OUTLINES.replace("mode=subtract", "mode=blend"), "mode");
    refused(&OUTLINES.replace("kind=ellipse", "kind=blob"), "kind");
    refused(
        &OUTLINES.replace("offset={0f:0 24f:0.02}", "offset=99"),
        "offset",
    );
    refused(
        &OUTLINES.replace("taper_end=0.25", "taper_end=2"),
        "taper_end",
    );
    refused(
        &OUTLINES.replace("taper_end=0.25", "taper_end=-0.5"),
        "taper_end",
    );
    refused(&OUTLINES.replace("y=0.05", "y=101"), "`y`");
    refused(&OUTLINES.replace("0,0 0.2,0 0.1,0.2", "0,0 x,1"), "points");
    // Two points hold no area.
    refused(&OUTLINES.replace("0,0 0.2,0 0.1,0.2", "0,0 0.2,0"), "three");
    // Only a shape has outlines to combine.
    for generator in ["solid", "title"] {
        refused(
            &format!(
                "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=1280x720 audio=48000\n  track V1 video\n    clip c1 gen={generator}@1 at=0f dur=48f\n      fx shape.outline@1 kind=ellipse\n"
            ),
            "gen=shape",
        );
    }
}

#[test]
fn a_kind_that_is_not_one_is_refused_with_a_reason() {
    let wrong = DOCUMENT.replace("kind=path", "kind=blob");
    let errors = match parse_document(&wrong, Catalog::builtin()) {
        Ok(_) => panic!("took `kind=blob`"),
        Err(errors) => errors,
    };
    assert!(format!("{errors:?}").contains("kind"), "{errors:?}");
}

const SOFT: &str = r##"gauge 1
project name="t"
sequence s1 rate=24 size=1280x720 audio=48000
  track V1 video
    clip c1 gen=solid@1 at=0f dur=48f
      mask k1 points="0.1,0.1,4 0.9,0.1,12.5 0.9,0.9,0 0.1,0.9,3" feather=2
      mask k2 points={0f:0,0,1;0.5,0,2;0.5,0.5,3 24f:0.1,0,4;0.6,0,5;0.6,0.5,6:ease}
      mask k3 points="0.1,0.1 0.9,0.1,12 0.9,0.9"
      mask k4 points="0.1,0.1 0.9,0.1 0.9,0.9"
"##;

#[test]
fn a_masks_soft_corners_round_trip_and_a_bad_one_is_refused() {
    let once =
        parse_document(SOFT, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    let printed = print_document(&once.project, Catalog::builtin(), PrintOptions::default());
    let twice =
        parse_document(&printed, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    assert_eq!(once.project, twice.project);
    for word in [
        "points=\"0.1,0.1,4 0.9,0.1,12.5 0.9,0.9,0 0.1,0.9,3\"",
        "0f:0,0,1;0.5,0,2;0.5,0.5,3",
        // What one corner says, all of them say.
        "points=\"0.1,0.1,0 0.9,0.1,12 0.9,0.9,0\"",
        // And nothing changes for an outline that says none.
        "points=\"0.1,0.1 0.9,0.1 0.9,0.9\"",
    ] {
        assert!(printed.contains(word), "{word} in {printed}");
    }
    let k1 = "0.1,0.1,4 0.9,0.1,12.5 0.9,0.9,0 0.1,0.9,3";
    refused(&SOFT.replace(k1, "0.1,0.1,-4 0.9,0.1 0.9,0.9"), "soft");
    refused(&SOFT.replace(k1, "0.1,0.1,20000 0.9,0.1 0.9,0.9"), "soft");
    refused(&SOFT.replace(k1, "0.1,0.1,1,2 0.9,0.1 0.9,0.9"), "x,y,soft");
    refused(
        &SOFT.replace(k1, "0.1,0.1,x 0.9,0.1 0.9,0.9"),
        "not a number",
    );
    // An open outline has no edge.
    refused(&SOFT.replace("feather=2", "closed=false"), "open outline");
    // A key's softness is held to the same.
    refused(&SOFT.replace("0.5,0.5,3", "0.5,0.5,-3"), "soft");
}

const DEPTH: &str = r##"gauge 1
project name="t"
sequence s1 rate=24 size=1280x720 audio=48000
  track V1 video
    clip c1 gen=solid@1 at=0f dur=48f
      set depth={0f:0 24f:0.25} three_d=true z=0.5
  track V2 video
    clip l1 gen=light@1 at=0f dur=48f
      set kind=directional shadow={0f:0 24f:0.8} size={0f:0 24f:5} x=0.2 z=1
    clip l2 gen=light@1 at=48f dur=48f
      set shadow=1 size=0.1
  track V3 video
    clip k1 gen=camera@1 at=0f dur=48f
      set aperture=0.05 focus={0f:0 24f:0.5}
    clip k2 gen=camera@1 at=48f dur=48f
      set aperture={0f:0 24f:0.1} focus=2
"##;

#[test]
fn a_lights_size_round_trips_and_a_bad_one_is_refused() {
    let once =
        parse_document(DEPTH, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    let printed = print_document(&once.project, Catalog::builtin(), PrintOptions::default());
    let twice =
        parse_document(&printed, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    assert_eq!(once.project, twice.project);
    for word in ["size={0f:0 24f:5}", "size=0.1"] {
        assert!(printed.contains(word), "{word} in {printed}");
    }
    for bad in ["size=-1", "size=91", "size={0f:0 24f:91}", "size=wide"] {
        refused(&DEPTH.replace("size=0.1", bad), "size");
    }
    // Only a light is that wide.
    refused(
        &DEPTH.replace("set aperture=0.05", "set size=1 aperture=0.05"),
        "size",
    );
}

const SOUND: &str = r##"gauge 1
project name="t"
media a path="tone.wav" rate=24 dur=48f audio=2ch@48000
sequence s1 rate=24 size=1280x720 audio=48000
  track V1 video
    clip c1 gen=sound@1 at=0f dur=48f
      set bars=64 kind=waveform track=A1 window=0.02
  track A1 audio
    clip a1 media=a src=0f at=0f dur=48f
"##;

#[test]
fn a_sound_clip_round_trips_and_one_that_names_no_sound_track_is_refused() {
    let once =
        parse_document(SOUND, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    let printed = print_document(&once.project, Catalog::builtin(), PrintOptions::default());
    let twice =
        parse_document(&printed, Catalog::builtin()).unwrap_or_else(|errors| panic!("{errors:?}"));
    assert_eq!(once.project, twice.project);
    assert!(printed.contains("track=A1"), "{printed}");
    // A picture track, or one there is not, is no sound to draw.
    for other in ["V1", "A2"] {
        refused(
            &SOUND.replace("track=A1", &format!("track={other}")),
            "not a sound track",
        );
    }
}

#[test]
fn beat_and_onset_snapping_aligns_video_cuts_to_audio_track_rhythm() {
    use gauge_lang::{apply_script_with, Breaks, Facts, Speech};
    use gauge_model::{Media, Rate};

    struct BeatFacts;
    impl Facts for BeatFacts {
        fn speech(&self, _: &Media) -> Speech {
            Speech::default()
        }

        fn breaks(&self, media: &Media) -> Option<Breaks> {
            if media.id.as_str() == "mu" {
                Some(Breaks {
                    pauses: Vec::new(),
                    gaps: Vec::new(),
                    cuts: Vec::new(),
                    beats: vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                    onsets: vec![0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5],
                })
            } else {
                Some(Breaks::default())
            }
        }
    }

    let doc = r#"gauge 1
project name="t"
media vid path="v.mp4" rate=24 dur=96f video=1280x720
media mu path="beat.wav" rate=24 dur=96f audio=2ch@48000
sequence s1 rate=24 size=1280x720 audio=48000
  track V1 video
    clip v1 media=vid src=0f at=0f dur=96f
      set scale=(0.5 + pulse(t, 120, 10) * 0.25)
  track A1 audio
    clip a1 media=mu src=0f at=0f dur=96f
      set gain=(-3 + pulse(t, 120, 8) * (-4)) pan={0f:-0.5 48f:0.5:ease}
"#;
    let parsed = parse_document(doc, Catalog::builtin()).expect("parses spaced kinetic expr");
    // Ask to split silent video clip `v1` at 27f (1.125s) with snap=beat -> must snap cross-track
    // to A1's beat at 1.0s (24f), and blade V1 at 44f (1.833s) with snap=onset -> 2.0s (48f).
    let applied = apply_script_with(
        &parsed.project,
        Catalog::builtin(),
        &BeatFacts,
        "split v1 at=27f snap=beat within=0.5s as=v1b\nblade at=44f tracks=V1 snap=onset within=0.5s\n",
    )
    .expect("cross-track beat/onset snap succeeds");
    let v1 = &applied.project.sequences[0].tracks[0].clips;
    assert_eq!(v1.len(), 3);
    assert_eq!(Rate::FPS_24.frames_exact(v1[0].duration), Some(24));
    assert_eq!(Rate::FPS_24.frames_exact(v1[1].start), Some(24));
    assert_eq!(Rate::FPS_24.frames_exact(v1[2].start), Some(48));
    assert!(
        applied.snapped.iter().any(|s| s.contains("beat")),
        "expected beat snap report, got {:?}",
        applied.snapped
    );
}

#[test]
fn lens_upsert_trims_correctly_on_nonzero_sequence_start() {
    use gauge_lang::{apply_script, expand_script_for};
    use gauge_model::Rate;

    let doc = r#"gauge 1
project name="tc_start"
sequence s1 rate=24 start=01:00:00:00 size=1920x1080 audio=48000
  track V1 video
"#;
    let base = parse_document(doc, Catalog::builtin())
        .expect("parses")
        .project;
    let first = apply_script(
        &base,
        Catalog::builtin(),
        "pills on=V1,V2 prefix=tc\n  24f..48f \"Hello\"\nend\n",
    )
    .expect("first upsert succeeds");

    // Re-run with a longer duration (48f -> ends at 72f) on the same non-zero start timecode sequence:
    // the emitted `trim ... out to=` must use 0-based sequence frames (72f), not subtract `seq.start` twice.
    let second_script = "pills on=V1,V2 prefix=tc\n  24f..72f \"Hello\"\nend\n";
    let expanded = expand_script_for(Some(&first.project), second_script).expect("expands");
    assert!(
        expanded.contains("to=72f") && !expanded.contains("to=-"),
        "expected positive 72f trim target on non-zero seq.start, got:\n{expanded}"
    );
    let updated = apply_script(&first.project, Catalog::builtin(), second_script)
        .expect("second Lens upsert applies cleanly");
    let clip = updated.project.sequences[0]
        .tracks
        .iter()
        .flat_map(|t| &t.clips)
        .find(|c| c.id.as_str() == "tc_0_txt")
        .expect("upserted clip exists");
    assert_eq!(Rate::FPS_24.frames_exact(clip.duration), Some(48));
}

/// Two meshes as a document prints them: one's handles keyframed, the other's held still.
const CAGE: &str = r##"gauge 1
project name="t"

sequence s1 name="" rate=24 size=1280x720 audio=48000 start=00:00:00:00
  track V1 video
    clip c1 gen=mesh@1 at=00:00:00:00 dur=00:00:02:00
      set handles={0f:0:0,0,0 12f:0:0.1,0,0,0,0,10;top:0,0.2,0:ease}
    clip c2 gen=mesh@1 at=00:00:02:00 dur=00:00:02:00
      set handles="0:0.1,0,0  top:0,0.2,0 not-a-handle"
"##;

/// The `handles` of a `gen=mesh` clip, which the document sets.
fn handles_of<'a>(project: &'a gauge_model::Project, clip: &str) -> &'a gauge_model::Param {
    match &project.clip(clip).expect("the clip").content {
        gauge_model::Content::Generator { params, .. } => &params["handles"],
        _ => panic!("{clip} is not a generator"),
    }
}

#[test]
fn keyed_cage_handles_round_trip_in_a_document_and_a_script() {
    use gauge_lang::{apply_script, print_ops};
    use gauge_model::{Interp, Keyframe, Param, Rate, Value};

    let catalog = Catalog::builtin();
    let once = parse_document(CAGE, catalog).unwrap_or_else(|errors| panic!("{errors:?}"));
    // Each key is its time, its handles as they are written, and how it leaves for the next.
    let key = |at: i64, handles: &str, interp| Keyframe {
        at: Rate::FPS_24.time_of(at),
        value: Value::Text(handles.to_owned()),
        interp,
    };
    let keyed = Param::Animated(vec![
        key(0, "0:0,0,0", Interp::Linear),
        key(12, "0:0.1,0,0,0,0,10;top:0,0.2,0", Interp::Ease),
    ]);
    assert_eq!(handles_of(&once.project, "c1"), &keyed);
    // The document prints as it was written, the handles held still to the byte.
    let printed = print_document(&once.project, catalog, PrintOptions::default());
    assert_eq!(printed, CAGE);

    // A script sets them whole, and what it did prints as a script that does it again.
    let still = CAGE.replace(
        "handles={0f:0:0,0,0 12f:0:0.1,0,0,0,0,10;top:0,0.2,0:ease}",
        "kind=box",
    );
    let before = parse_document(&still, catalog)
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let set = "set c1 handles={0f:0:0,0,0 12f:0:0.1,0,0,0,0,10;top:0,0.2,0:ease}\n";
    let applied = apply_script(&before, catalog, set).unwrap_or_else(|why| panic!("{why:?}"));
    assert_eq!(handles_of(&applied.project, "c1"), &keyed);
    let replayed = print_ops(&before, catalog, &applied.ops);
    assert_eq!(replayed, set);
    let again = apply_script(&before, catalog, &replayed).unwrap_or_else(|why| panic!("{why:?}"));
    assert_eq!(again.project, applied.project);

    // A key that does not read is refused where it is written, with what it should have been.
    let keys = "{0f:0:0,0,0 12f:0:0.1,0,0,0,0,10;top:0,0.2,0:ease}";
    for (wrong, why) in [
        ("{0f:0:0,0}", "should read id:dx,dy,dz"),
        ("{0f:0:0,0,0:bounce}", "should read id:dx,dy,dz"),
        ("{0f:top:ease}", "should read id:dx,dy,dz"),
        ("{0f:0:0,0,0;0:1,0,0}", "twice"),
        ("{0f}", "time:handles"),
        ("{0f:}", "needs a handle"),
        ("{soon:0:0,0,0}", "not a time"),
        ("{12f:0:0,0,0 0f:0:0,0,0}", "increasing"),
        ("{}", "empty keyframe list"),
    ] {
        refused(&CAGE.replace(keys, wrong), why);
        let script = format!("set c1 handles={wrong}\n");
        let errors = apply_script(&before, catalog, &script).expect_err(wrong);
        assert!(format!("{errors:?}").contains(why), "{wrong}: {errors:?}");
    }
    // No other text takes keys.
    refused(
        &CAGE.replace(&format!("handles={keys}"), "animation={0f:walk 12f:run}"),
        "`animation` cannot be animated",
    );
}

mod keyed_handles {
    use super::*;
    use gauge_lang::{apply_script, print_ops};
    use gauge_model::{Interp, Keyframe, Param, Rate, Value};
    use proptest::prelude::*;

    /// A joint's index or a name, some of them names an interpolation or a curve would have.
    fn target() -> impl Strategy<Value = String> {
        prop_oneof![
            (0u32..30).prop_map(|index| index.to_string()),
            "[A-Za-z_][A-Za-z0-9_.,#()@%*-]{0,10}",
            prop::sample::select(vec!["ease", "hold", "linear", "0.5,0,0.5,1", "12f"])
                .prop_map(str::to_owned),
        ]
    }

    /// A number as a person or a program writes one.
    fn number() -> impl Strategy<Value = String> {
        prop_oneof![
            (-2000i32..2000).prop_map(|hundredths| (f64::from(hundredths) / 100.0).to_string()),
            (-1e6..1e6f64).prop_map(|number| number.to_string()),
            prop::sample::select(vec![".5", "-0", "+2", "10.", "1e-3", "0.10"])
                .prop_map(str::to_owned),
        ]
    }

    /// One handle, a move or a move and a turn.
    fn handle() -> impl Strategy<Value = (String, String)> {
        let numbers = prop_oneof![
            prop::collection::vec(number(), 3),
            prop::collection::vec(number(), 6),
        ];
        (target(), numbers).prop_map(|(target, numbers)| (target, numbers.join(",")))
    }

    /// Every way a key leaves for the next, as a document writes it, and whether a linear one
    /// says so.
    fn interp() -> impl Strategy<Value = (Interp, bool)> {
        let ten_thousandths = |low: i32, high: i32| {
            (low..=high).prop_map(|units| (f64::from(units) / 10_000.0).to_string())
        };
        let curve = (
            ten_thousandths(0, 10_000),
            ten_thousandths(-20_000, 30_000),
            ten_thousandths(0, 10_000),
            ten_thousandths(-20_000, 30_000),
        )
            .prop_map(|(x1, y1, x2, y2)| {
                Interp::parse(&format!("{x1},{y1},{x2},{y2}")).expect("a curve")
            });
        (
            prop_oneof![prop::sample::select(Interp::ALL.to_vec()), curve],
            any::<bool>(),
        )
    }

    /// Keyframed handles as a document writes them, and the keys they are.
    fn keyed() -> impl Strategy<Value = (String, Param)> {
        let key = (1i64..30, prop::collection::vec(handle(), 1..5), interp());
        prop::collection::vec(key, 1..6).prop_map(|keys| {
            let (mut words, mut frames, mut at) = (Vec::new(), Vec::new(), -1);
            for (gap, mut handles, (interp, says_linear)) in keys {
                at += gap;
                let mut seen = std::collections::HashSet::new();
                handles.retain(|(target, _)| seen.insert(target.clone()));
                let handles: Vec<String> = handles
                    .into_iter()
                    .map(|(target, numbers)| format!("{target}:{numbers}"))
                    .collect();
                let handles = handles.join(";");
                let mut word = format!("{at}f:{handles}");
                if interp != Interp::Linear || says_linear {
                    word = format!("{word}:{}", interp.name());
                }
                words.push(word);
                frames.push(Keyframe {
                    at: Rate::FPS_24.time_of(at),
                    value: Value::Text(handles),
                    interp,
                });
            }
            (format!("{{{}}}", words.join(" ")), Param::Animated(frames))
        })
    }

    proptest! {
        /// Whatever keyed handles a document or a script writes read as the keys they say,
        /// print, and read back the same; and what is printed prints as itself.
        #[test]
        fn any_read_as_written_and_print_as_they_read((written, keys) in keyed()) {
            let catalog = Catalog::builtin();
            let document = CAGE.replace(
                "{0f:0:0,0,0 12f:0:0.1,0,0,0,0,10;top:0,0.2,0:ease}",
                &written,
            );
            let once = parse_document(&document, catalog)
                .unwrap_or_else(|errors| panic!("{written}: {errors:?}"));
            prop_assert_eq!(handles_of(&once.project, "c1"), &keys, "{}", written);
            let printed = print_document(&once.project, catalog, PrintOptions::default());
            let twice = parse_document(&printed, catalog)
                .unwrap_or_else(|errors| panic!("{printed}: {errors:?}"));
            prop_assert_eq!(&once.project, &twice.project, "{}", printed);
            prop_assert_eq!(
                print_document(&twice.project, catalog, PrintOptions::default()),
                printed
            );

            let before = parse_document(CAGE, catalog).expect("the document").project;
            let applied = apply_script(&before, catalog, &format!("set c2 handles={written}\n"))
                .unwrap_or_else(|errors| panic!("{written}: {errors:?}"));
            prop_assert_eq!(handles_of(&applied.project, "c2"), &keys, "{}", written);
            let replayed = print_ops(&before, catalog, &applied.ops);
            let again = apply_script(&before, catalog, &replayed)
                .unwrap_or_else(|errors| panic!("{replayed}: {errors:?}"));
            prop_assert_eq!(&again.project, &applied.project, "{}", replayed);
            prop_assert_eq!(print_ops(&before, catalog, &again.ops), replayed);
        }
    }
}
