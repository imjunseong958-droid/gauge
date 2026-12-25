//! What a kept frame depends on: the same picture under the same number, whichever document or
//! compositor asks, and another number whenever the picture could differ.

use gauge_compose::{ComposeOptions, Compositor};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};
use std::path::Path;
use std::process::Command;

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn footage(dir: &Path) -> String {
    let path = dir.join("footage.mp4");
    let ffmpeg = std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned());
    let output = Command::new(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi"])
        .args(["-i", "testsrc2=s=160x90:r=24:d=2"])
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(&path)
        .output()
        .expect("ffmpeg runs");
    assert!(output.status.success());
    path.display().to_string()
}

struct Media {
    /// Holds the file while the media is in use.
    _dir: tempfile::TempDir,
    path: String,
}

impl Media {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("a folder");
        let path = footage(dir.path());
        Self { _dir: dir, path }
    }

    fn compositor(&self, body: &str, keep: bool) -> Compositor {
        let document = format!(
            "gauge 1\nproject name=\"t\"\nmedia m path=\"{}\" rate=24 dur=48f video=160x90\nsequence s1 rate=24 size=160x90 audio=48000\n{body}",
            self.path
        );
        let project = parse_document(&document, Catalog::builtin())
            .unwrap_or_else(|errors| panic!("{errors:?}"))
            .project;
        Compositor::new(
            &project,
            Catalog::builtin(),
            &ComposeOptions {
                keep_frames: keep,
                ..ComposeOptions::default()
            },
        )
        .expect("composes")
    }

    fn key(&self, body: &str, frame: i64) -> Option<u64> {
        self.compositor(body, false)
            .frame_key(Rate::FPS_24.time_of(frame), 1.0)
    }
}

const TWO: &str = "  track V1 video\n    clip c1 media=m src=0f at=0f dur=12f\n    clip c2 media=m src=12f at=12f dur=12f\n";

#[test]
fn an_edit_leaves_the_frames_it_does_not_touch() {
    let media = Media::new();
    let edited = format!("{TWO}      fx kernel.fx@1 stdlib=\"grade.basic\" p0=0.4\n");
    // Frame 3 shows `c1`, which did not change; frame 15 shows `c2`, which did.
    assert_eq!(media.key(TWO, 3), media.key(&edited, 3));
    assert_ne!(media.key(TWO, 15), media.key(&edited, 15));
    assert!(media.key(TWO, 3).is_some());
}

#[test]
fn what_changes_the_picture_changes_the_number() {
    let media = Media::new();
    let clip = "  track V1 video\n    clip c1 media=m src=0f at=0f dur=24f\n";
    let base = media.key(clip, 6);
    for changed in [
        format!("{clip}      set opacity=0.5\n"),
        format!("{clip}      set scale=0.5\n"),
        format!("{clip}      set blend=screen\n"),
        format!("{clip}      mask k1 rect=0.1,0.1,0.9,0.9\n"),
        format!("{clip}      fx kernel.fx@1 op=blur p0=4\n"),
        "  track V1 video\n    clip c1 media=m src=2f at=0f dur=24f\n".to_owned(),
        "  track V1 video\n    clip c9 media=m src=0f at=0f dur=24f\n".to_owned(),
    ] {
        assert_ne!(base, media.key(&changed, 6), "{changed}");
    }
    // Animation counts at the time it reaches.
    let animated = format!("{clip}      set opacity={{0f:0 24f:1}}\n");
    assert_ne!(media.key(&animated, 6), media.key(&animated, 7));
    // The layer above counts, and a layer no longer showing does not.
    let over = format!(
        "{clip}  track V2 video\n    clip t1 gen=solid@1 at=0f dur=12f\n      set color=#ff0000\n"
    );
    assert_ne!(base, media.key(&over, 6));
    assert_eq!(media.key(clip, 20), media.key(&over, 20));
    // Another size is another picture.
    let compositor = media.compositor(clip, false);
    let at = Rate::FPS_24.time_of(6);
    assert_ne!(compositor.frame_key(at, 1.0), compositor.frame_key(at, 0.5));
}

/// A `gen=sound` clip draws its track as it is mixed, so what changes that mix changes the
/// number of its frames, and what changes another track does not.
#[test]
fn a_drawn_sound_is_kept_by_the_track_it_draws() {
    let dir = tempfile::tempdir().expect("a folder");
    let tone = crate::expressions::tone(dir.path());
    let key = |a1: &str, a2: &str| {
        let text = format!(
            "gauge 1\nproject name=\"t\"\n\
             media a path=\"{}\" rate=24 dur=24f audio=2ch@48000\n\
             sequence s1 rate=24 size=64x64 audio=48000\n\
             \x20 track V1 video\n\
             \x20   clip v1 gen=sound@1 at=0f dur=24f\n\
             \x20     set track=A1\n\
             \x20 track A1 audio\n\
             \x20   clip a1 media=a src=0f at=0f dur=24f\n{a1}\
             \x20 track A2 audio\n\
             \x20   clip a2 media=a src=0f at=0f dur=24f\n{a2}",
            tone.display()
        );
        let project = parse_document(&text, Catalog::builtin())
            .unwrap_or_else(|errors| panic!("{errors:?}"))
            .project;
        Compositor::new(&project, Catalog::builtin(), &ComposeOptions::default())
            .expect("composes")
            .frame_key(Rate::FPS_24.time_of(12), 1.0)
    };
    let base = key("", "");
    assert!(base.is_some());
    let quieter = "      set gain=-12\n";
    assert_ne!(base, key(quieter, ""), "the track drawn is quieter");
    assert_eq!(base, key("", quieter), "another track is quieter");
}

#[test]
fn what_the_document_does_not_hold_is_never_kept() {
    let media = Media::new();
    let env_light = "  track V1 video\n    clip c1 media=m src=0f at=0f dur=24f\n      set three_d=true\n  track V2 video enabled=false\n    clip c2 media=m src=0f at=0f dur=24f\n  track V3 video\n    clip l1 gen=light@1 at=0f dur=24f\n      set kind=environment image=V2\n";
    assert_eq!(media.key(env_light, 6), None);
    let compositor = media.compositor(env_light, true);
    let at = Rate::FPS_24.time_of(6);
    let frame = compositor.frame(at, 1.0);
    assert!(!frame.rgba.is_empty());
    assert!(!compositor.is_kept(at, 1.0));
}

#[test]
fn a_kept_frame_comes_back_to_a_new_compositor() {
    let media = Media::new();
    let clip = "  track V1 video\n    clip c1 media=m src=0f at=0f dur=24f\n      set scale=0.77\n";
    let at = Rate::FPS_24.time_of(9);
    let first = media.compositor(clip, true);
    assert!(!first.is_kept(at, 1.0));
    let drawn = first.frame(at, 1.0);
    // The compositor an edit would make, with its own decoders.
    let again = media.compositor(clip, true);
    assert!(again.is_kept(at, 1.0));
    assert_eq!(again.frame(at, 1.0), drawn);
    // Without asking to keep frames, nothing is kept.
    let passing = media.compositor(
        "  track V1 video\n    clip c1 media=m src=0f at=0f dur=24f\n      set scale=0.33\n",
        false,
    );
    passing.frame(at, 1.0);
    assert!(!passing.is_kept(at, 1.0));
}

/// A program compiled once draws, from that one plan, for every compositor made of it, what a
/// compositor of its document draws, under the same numbers: whatever another compositor of the
/// plan drew first, and in a pass of it. A plan is of one sequence: a compositor of it for
/// another is refused.
#[test]
fn compositors_of_one_plan_draw_what_the_document_draws() {
    let media = Media::new();
    let dir = tempfile::tempdir().expect("a folder");
    let tone = crate::expressions::tone(dir.path());
    let text = format!(
        "gauge 1\nproject name=\"t\"\n\
         media m path=\"{}\" rate=24 dur=48f video=160x90\n\
         media a path=\"{}\" rate=24 dur=24f audio=2ch@48000\n\
         sequence s1 rate=24 size=160x90 audio=48000\n\
         \x20 track V1 video\n\
         \x20   clip c1 media=m src=0f at=0f dur=12f\n\
         \x20   clip n1 seq=inner src=0f at=12f dur=12f\n\
         \x20     set scale=0.7 opacity={{0f:1 12f:0.4}}\n\
         \x20 track V2 video\n\
         \x20   clip v1 gen=sound@1 at=0f dur=24f\n\
         \x20     set track=A1 opacity=0.5\n\
         \x20 track A1 audio\n\
         \x20   clip a1 media=a src=0f at=0f dur=24f\n\
         sequence inner rate=24 size=160x90 audio=48000\n\
         \x20 track V1 video\n\
         \x20   clip i1 media=m src=6f at=0f dur=24f\n\
         \x20     set x=0.2\n",
        media.path,
        tone.display()
    );
    let project = parse_document(&text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let catalog = Catalog::builtin();
    let plan = gauge_compose::CompiledWorldsheet::compile(&project, catalog, None).expect("plans");
    let depth = ComposeOptions {
        pass: gauge_compose::Pass::Depth,
        ..ComposeOptions::default()
    };
    for options in [ComposeOptions::default(), depth] {
        let alone = Compositor::new(&project, catalog, &options).expect("composes");
        let first = Compositor::from_worldsheet(&plan, &options).expect("composes");
        let times: Vec<_> = (0..24)
            .step_by(5)
            .map(|n| Rate::FPS_24.time_of(n))
            .collect();
        for &at in &times {
            first.frame(at, 1.0);
        }
        let second = Compositor::from_worldsheet(&plan, &options).expect("composes");
        let passes =
            Compositor::passes_of(&plan, std::slice::from_ref(&options)).expect("composes");
        for at in times {
            let drawn = alone.frame(at, 1.0);
            let key = alone.frame_key(at, 1.0);
            assert!(options.pass != gauge_compose::Pass::Picture || key.is_some());
            for of_plan in [&first, &second, &passes[0]] {
                assert_eq!(of_plan.frame_key(at, 1.0), key, "{at:?}");
                assert_eq!(of_plan.frame(at, 1.0), drawn, "{at:?}");
            }
        }
    }
    let other = ComposeOptions {
        sequence: Some("inner".to_owned()),
        ..ComposeOptions::default()
    };
    assert!(Compositor::from_worldsheet(&plan, &other).is_err());
    // The document the plan was made from is kept as it was.
    assert_eq!(**plan.project(), project);
}

/// The sound a plan holds for a render to mix is the mixer's plan of its document, or the
/// mixer's refusal of it, word for word: for each sequence, whatever of it the mixer leaves out,
/// nested once or twice, heard through an angle or not.
#[test]
fn a_plan_mixes_what_the_mixer_plans_of_its_document() {
    let head = "gauge 1\nproject name=\"t\"\n\
                media a path=\"/media/a.wav\" rate=24 dur=96f audio=2ch@48000\n\
                media b path=\"/media/b.wav\" rate=24 dur=96f audio=2ch@48000\n";
    let picture_fx = "fx audio.eq3 low=6";
    let bodies = [
        // Mixed whole, through buses, a crossfade, and a sequence nested twice.
        "sequence s1 rate=24 size=160x90 audio=48000\n\
         \x20 bus mix1 gain=-3\n\
         \x20 track A1 audio bus=mix1\n\
         \x20   clip a1 media=a src=0f at=0f dur=24f\n\
         \x20   clip a2 media=b src=12f at=24f dur=24f\n\
         \x20   transition t1 from=a1 to=a2 fx=crossfade dur=6f\n\
         \x20 track A2 audio\n\
         \x20   clip n1 seq=inner src=0f at=0f dur=12f\n\
         \x20   clip n2 seq=inner src=6f at=12f dur=12f speed=2\n\
         sequence inner rate=24 size=160x90 audio=48000\n\
         \x20 track A1 audio\n\
         \x20   clip i1 media=a src=0f at=0f dur=48f\n\
         \x20     set gain=-6\n"
            .to_owned(),
        // An effect the mixer does not know (below), on the top sequence and inside one nested
        // twice: the mixer refuses the first it meets.
        format!(
            "sequence s1 rate=24 size=160x90 audio=48000\n\
             \x20 track A1 audio\n\
             \x20   clip n1 seq=inner src=0f at=0f dur=12f\n\
             \x20   clip n2 seq=inner src=0f at=12f dur=12f\n\
             \x20 track A2 audio\n\
             \x20   clip a1 media=a src=0f at=0f dur=24f\n\
             \x20     {picture_fx}\n\
             sequence inner rate=24 size=160x90 audio=48000\n\
             \x20 track A1 audio\n\
             \x20   clip i1 media=b src=0f at=0f dur=24f\n\
             \x20     {picture_fx}\n\
             \x20 track A2 audio\n\
             \x20   clip i2 media=a src=0f at=0f dur=24f\n"
        ),
        // Angles: one heard on a muted track, another on a track with an effect.
        format!(
            "sequence s1 rate=24 size=160x90 audio=48000\n\
             \x20 track A1 audio\n\
             \x20   clip m1 seq=cams src=0f at=0f dur=12f angle=A2\n\
             \x20   clip m2 seq=cams src=0f at=12f dur=12f angle=A3\n\
             sequence cams rate=24 size=160x90 audio=48000\n\
             \x20 track A2 audio muted=true\n\
             \x20   clip c2 media=a src=0f at=0f dur=24f\n\
             \x20 track A3 audio\n\
             \x20   clip c3 media=b src=0f at=0f dur=24f\n\
             \x20     {picture_fx}\n"
        ),
    ];
    let catalog = Catalog::builtin();
    let mut refused = 0;
    for body in bodies {
        let project = parse_document(&format!("{head}{body}"), catalog)
            .unwrap_or_else(|errors| panic!("{errors:?}"))
            .project;
        // The same, with an effect the mixer does not know where each `audio.eq3` is.
        let mut unknown = project.clone();
        for clip in unknown
            .sequences
            .iter_mut()
            .flat_map(|sequence| &mut sequence.tracks)
            .flat_map(|track| &mut track.clips)
        {
            for effect in &mut clip.effects {
                effect.fx = gauge_model::Id::new("audio.unheard").expect("an id");
            }
        }
        for (project, sequence) in [&project, &unknown].into_iter().flat_map(|project| {
            project
                .sequences
                .iter()
                .map(move |sequence| (project, sequence))
        }) {
            let id = Some(sequence.id.as_str());
            let plan =
                gauge_compose::CompiledWorldsheet::compile(project, catalog, id).expect("plans");
            let mixer = gauge_audio::Program::new(project, catalog, id);
            refused += usize::from(mixer.is_err());
            assert_eq!(
                format!("{:?}", plan.sound()),
                format!("{mixer:?}"),
                "{}",
                sequence.id
            );
        }
    }
    // Some of them the mixer refuses, so that its refusals are compared too.
    assert!(refused >= 3, "{refused}");
}
