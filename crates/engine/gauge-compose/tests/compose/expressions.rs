//! Parameters written as expressions of the clip's time: `rotation=(t*90)`.

use gauge_compose::{Accel, ComposeOptions, Compositor, Frame};
use gauge_lang::{apply_script, parse_document, print_document, PrintOptions};
use gauge_model::{Catalog, Project, Rate};

/// A 320x180 sequence with a white bar over black, `set` on the bar.
fn project(set: &str) -> Project {
    let document = format!(
        "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n  track V1 video\n    clip g1 gen=solid@1 at=0f dur=48f\n      set color=#000000\n  track V2 video\n    clip g2 gen=solid@1 at=0f dur=48f\n      set color=#ffffff scale=0.4 crop_t=0.4 crop_b=0.4 {set}\n"
    );
    parse_document(&document, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

fn frame(project: &Project, at: i64) -> Frame {
    Compositor::new(
        project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
    .frame(Rate::FPS_24.time_of(at), 1.0)
}

#[test]
fn an_expression_draws_what_its_number_would_at_each_frame() {
    // Two seconds of `t*90` and `t*0.5` are what keyframes from 0 to 180 and from 0 to 1 are.
    let moving = project("rotation=(t*90) x=(t*0.5)");
    let keyed = project("rotation={0f:0 48f:180} x={0f:0 48f:1}");
    for at in [0, 7, 12, 30] {
        assert_eq!(
            frame(&moving, at).rgba,
            frame(&keyed, at).rgba,
            "frame {at}"
        );
    }
    assert_ne!(frame(&moving, 12).rgba, frame(&moving, 13).rgba);
}

#[test]
fn a_clip_cut_in_two_goes_on_as_it_was() {
    let whole = project("rotation=(t*90) opacity=(0.5+0.5*sin(t*pi))");
    let cut = apply_script(&whole, Catalog::builtin(), "split g2 at=20f as=g3")
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    for at in [0, 19, 20, 21, 40] {
        assert_eq!(frame(&whole, at).rgba, frame(&cut, at).rgba, "frame {at}");
    }
    // The second half says where its time starts, and reads back the same.
    let printed = print_document(&cut, Catalog::builtin(), PrintOptions::default());
    assert!(
        printed.contains("rotation=((t+0.8333333333333334)*90)"),
        "{printed}"
    );
    let read = parse_document(&printed, Catalog::builtin())
        .unwrap()
        .project;
    assert_eq!(frame(&read, 30).rgba, frame(&whole, 30).rgba);
}

#[test]
fn an_expression_stays_inside_what_its_parameter_allows() {
    // Opacity goes from 0 to 1, whatever the expression says.
    let over = project("opacity=(t*100)");
    let full = project("opacity=1");
    assert_eq!(frame(&over, 24).rgba, frame(&full, 24).rgba);
}

/// One second of a loud 440 Hz tone, as a 16-bit stereo WAV file at 48 kHz in `dir`.
pub(crate) fn tone(dir: &std::path::Path) -> std::path::PathBuf {
    let wav_path = dir.join("tone.wav");
    let rate = 48_000u32;
    let frames_n = rate as usize;
    let data_bytes = (frames_n * 4) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..frames_n {
        let s = (2.0 * std::f64::consts::PI * 440.0 * (i as f64) / f64::from(rate)).sin();
        let pcm = (s * 28_000.0) as i16;
        wav.extend_from_slice(&pcm.to_le_bytes());
        wav.extend_from_slice(&pcm.to_le_bytes());
    }
    std::fs::write(&wav_path, wav).expect("write wav");
    wav_path
}

/// A white solid as opaque as `audio(A1)` over black, with the tone on A1: `track` is what
/// follows `track A1 audio`, and `sound` what is set on its clip.
fn reacting(wav_path: &std::path::Path, track: &str, sound: &str) -> Project {
    let doc = format!(
        "gauge 1\nproject name=\"mute_rx\"\n\
         media a path=\"{}\" rate=24 dur=24f audio=2ch@48000\n\
         sequence s1 rate=24 size=64x64 audio=48000\n\
         \x20 track V1 video\n\
         \x20   clip bg gen=solid@1 at=0f dur=24f\n\
         \x20     set color=#000000\n\
         \x20 track V2 video\n\
         \x20   clip fg gen=solid@1 at=0f dur=24f\n\
         \x20     set color=#ffffff opacity=(audio(A1))\n\
         \x20 track A1 audio{track}\n\
         \x20   clip ac media=a src=0f at=0f dur=24f\n{sound}",
        wav_path.display()
    );
    parse_document(&doc, Catalog::builtin())
        .unwrap_or_else(|e| panic!("{e:?}"))
        .project
}

#[test]
fn muted_audio_track_silences_audio_reactive_expression() {
    let dir = tempfile::tempdir().expect("tempdir");
    let wav_path = tone(dir.path());
    let build = |muted: bool| reacting(&wav_path, if muted { " muted=true" } else { "" }, "");

    let active_px = frame(&build(false), 12).rgba[0];
    let muted_px = frame(&build(true), 12).rgba[0];
    assert!(
        active_px > 100,
        "unmuted audio track must drive audio(A1) opacity, got luma={active_px}"
    );
    assert_eq!(
        muted_px, 0,
        "muted audio track must produce zero audio(A1) amplitude, got luma={muted_px}"
    );
}

#[test]
fn an_audio_reactive_expression_hears_the_track_as_it_is_mixed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let wav_path = tone(dir.path());
    let loud = frame(&reacting(&wav_path, "", ""), 12).rgba[0];
    // The clip's own gain is heard: turned all the way down it moves nothing.
    let down = frame(&reacting(&wav_path, "", "      set gain=-90\n"), 12).rgba[0];
    assert!(loud > 100, "{loud}");
    assert_eq!(
        down, 0,
        "a clip turned down is silent to what reacts to its track"
    );
}

#[test]
fn a_clip_whose_sound_cannot_be_mixed_leaves_other_tracks_heard() {
    let dir = tempfile::tempdir().expect("tempdir");
    let wav_path = tone(dir.path());
    // Another track holds sequences nested deeper than sound is mixed through.
    let mut elsewhere = "  track A2 audio\n    clip bad seq=n1 src=0f at=0f dur=24f\n".to_owned();
    for level in 1..=20 {
        let source = if level == 20 {
            "media=a".to_owned()
        } else {
            format!("seq=n{}", level + 1)
        };
        elsewhere.push_str(&format!(
            "sequence n{level} rate=24 size=64x64 audio=48000\n  track B1 audio\n    clip n{level}c {source} src=0f at=0f dur=24f\n"
        ));
    }
    let heard = frame(&reacting(&wav_path, "", &elsewhere), 12).rgba[0];
    assert!(
        heard > 100,
        "audio(A1) is heard past a fault on A2, got luma={heard}"
    );
}
