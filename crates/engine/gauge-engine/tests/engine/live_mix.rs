//! Playback's live mix against a render's sound: the same mixer over the same media, read by
//! two decoders, libav's in playback and FFmpeg's in a render.

use gauge_engine::CancellationToken;
use gauge_model::{Catalog, Project, Time};
use std::path::{Path, PathBuf};
use std::process::Command;

/// The mix is stereo.
const CHANNELS: usize = 2;

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn ffmpeg() -> Option<PathBuf> {
    let binary = std::env::var_os("GAUGE_FFMPEG").map_or_else(|| "ffmpeg".into(), PathBuf::from);
    let output = Command::new(&binary).arg("-version").output().ok()?;
    output.status.success().then_some(binary)
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn run(ffmpeg: &Path, args: &[&str]) {
    let output = Command::new(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(args)
        .output()
        .expect("run ffmpeg");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The sound a render of `range` mixes, before it is encoded, with its scratch files in
/// `directory`.
fn rendered(project: &Project, range: Option<(Time, Time)>, directory: &Path) -> Vec<f32> {
    let (mixed, _) = gauge_engine::render::mix_sound(
        project,
        Catalog::builtin(),
        None,
        range,
        &gauge_engine::render::CacheFolder::At(directory.join("sections")),
        &CancellationToken::new(),
    )
    .expect("the render mixes its sound");
    std::fs::read(mixed.path())
        .expect("rendered sound")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

/// The sound playback mixes from `at` seconds on.
fn live(project: &Project, at: f64, samples: usize) -> Vec<f32> {
    gauge_playback::live_mix(project, at, samples / CHANNELS).expect("the live mix")
}

fn rms(samples: impl Iterator<Item = f32>) -> f64 {
    let (sum, count) = samples.fold((0.0, 0), |(sum, count), sample| {
        (sum + f64::from(sample).powi(2), count + 1)
    });
    (sum / f64::from(count.max(1))).sqrt()
}

/// How far `live` is from `rendered`, against how loud the render is.
fn difference(rendered: &[f32], live: &[f32]) -> f64 {
    let error = rms(rendered.iter().zip(live).map(|(a, b)| a - b));
    error / rms(rendered.iter().copied())
}

/// `args` encoded into `name` in `directory`.
fn encode(ffmpeg: &Path, directory: &Path, name: &str, args: &str) -> String {
    let path = directory
        .join(name)
        .to_str()
        .expect("UTF-8 path")
        .to_owned();
    run(
        ffmpeg,
        &[args.split(' ').collect(), vec![path.as_str()]].concat(),
    );
    path
}

fn parse(text: &str) -> Project {
    gauge_lang::parse_document(text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

#[test]
fn the_live_mix_sounds_like_a_render() {
    let Some(ffmpeg) = ffmpeg() else {
        eprintln!("skipping the live mix check: ffmpeg is unavailable");
        return;
    };
    let directory = tempfile::tempdir().expect("temporary directory");
    // Dialog, a tone in AAC beside a picture, and music, pink noise at 44.1 kHz.
    let dialog = encode(
        &ffmpeg,
        directory.path(),
        "dialog.mp4",
        "-f lavfi -i testsrc2=size=64x36:rate=30 -f lavfi -i sine=frequency=440:sample_rate=48000 \
         -t 4 -c:v libx264 -pix_fmt yuv420p -c:a aac -ac 2",
    );
    let music = encode(
        &ffmpeg,
        directory.path(),
        "music.wav",
        "-f lavfi -i anoisesrc=color=pink:sample_rate=44100:seed=7:amplitude=0.3 \
         -t 4 -ac 2 -c:a pcm_s16le",
    );
    // Dialog crossfades on A1 under music on A2; A3 plays a clip backward and a nested
    // sequence of both.
    let project = parse(&format!(
        "gauge 1\nproject name=\"Mix\"\n\
         media d path=\"{dialog}\" rate=30 dur=4s video=64x36 audio=2ch@48000\n\
         media m path=\"{music}\" rate=30 dur=4s audio=2ch@44100\n\
         sequence s1 rate=30 size=64x36 audio=48000\n\
         \x20 track A1 audio\n\
         \x20   clip a1 media=d src=0.5s at=0s dur=1s\n\
         \x20   clip a2 media=d src=2s at=1s dur=1s\n\
         \x20     set gain={{0f:-12 15f:0:ease}}\n\
         \x20   transition x1 from=a1 to=a2 fx=crossfade@1 dur=10f\n\
         \x20 track A2 audio\n\
         \x20   clip m1 media=m src=0s at=0.5s dur=2s\n\
         \x20     set gain=-6 pan=-0.3\n\
         \x20     fx audio.eq3 low=4 high=-3\n\
         \x20 track A3 audio\n\
         \x20   clip r1 media=d src=1s at=1.5s dur=1s speed=-1\n\
         \x20   clip n1 seq=inner src=0s at=2.5s dur=1s\n\
         \x20     set gain=-3\n\
         sequence inner rate=30 size=64x36 audio=48000\n\
         \x20 track A1 audio\n\
         \x20   clip i1 media=m src=1s at=0s dur=1s\n\
         \x20 track A2 audio\n\
         \x20   clip i2 media=d src=0s at=0.5s dur=1s\n"
    ));
    let whole = rendered(&project, None, directory.path());
    assert_eq!(whole.len(), 168_000 * CHANNELS);
    let from_start = difference(&whole, &live(&project, 0.0, whole.len()));
    // From inside the crossfade, against a render of the rest.
    let at = Time::from_seconds(1.1).unwrap();
    let rest = rendered(
        &project,
        Some((at, Time::from_seconds(3.5).unwrap())),
        directory.path(),
    );
    let from_seek = difference(&rest, &live(&project, 1.1, rest.len()));
    eprintln!(
        "live mix against a render: {from_start:e} from the start, {from_seek:e} from a seek"
    );
    // Both are the one mixer over the same samples, the same here to the bit; what is allowed
    // is for the libav playback links and the FFmpeg a render runs to differ.
    assert!(from_start < 1e-6, "{from_start}");
    assert!(from_seek < 1e-6, "{from_seek}");

    // A sound that starts 40 ms after the picture in Matroska: a render places it by the file's
    // times as it probes them, playback by the first frame its decoder gives. Clips from its
    // start and from past a render's first block.
    let late = encode(
        &ffmpeg,
        directory.path(),
        "late.mkv",
        "-f lavfi -i testsrc2=size=64x36:rate=25:d=14 -itsoffset 0.04 -f lavfi \
         -i sine=frequency=330:sample_rate=48000:d=14 -c:v mpeg4 -c:a aac -ac 2",
    );
    let project = parse(&format!(
        "gauge 1\nproject name=\"Late\"\n\
         media l path=\"{late}\" rate=25 dur=14s video=64x36 audio=2ch@48000\n\
         sequence s1 rate=25 size=64x36 audio=48000\n\
         \x20 track A1 audio\n\
         \x20   clip l1 media=l src=0s at=0s dur=2s\n\
         \x20   clip l2 media=l src=11s at=2s dur=2s\n"
    ));
    let whole = rendered(&project, None, directory.path());
    let late = difference(&whole, &live(&project, 0.0, whole.len()));
    eprintln!("a late sound, live against a render: {late:e}");
    assert!(late < 1e-6, "{late}");

    // Two sounds: stereo from 40 ms on first, and second 5.1 from the start and the default,
    // which libav's best stream and FFmpeg unasked would both choose. Both hear the first.
    let two = encode(
        &ffmpeg,
        directory.path(),
        "two.mkv",
        "-f lavfi -i testsrc2=size=64x36:rate=25:d=4 -itsoffset 0.04 -f lavfi \
         -i sine=frequency=330:sample_rate=48000:d=4 -f lavfi \
         -i sine=frequency=700:sample_rate=48000:d=4 -map 0 -map 1 -map 2 -c:v mpeg4 \
         -c:a aac -ac:a:0 2 -ac:a:1 6 -disposition:a:0 0 -disposition:a:1 default",
    );
    let project = parse(&format!(
        "gauge 1\nproject name=\"Two\"\n\
         media t path=\"{two}\" rate=25 dur=4s video=64x36 audio=2ch@48000\n\
         sequence s1 rate=25 size=64x36 audio=48000\n\
         \x20 track A1 audio\n\
         \x20   clip t1 media=t src=0s at=0s dur=3s\n"
    ));
    let whole = rendered(&project, None, directory.path());
    let two = difference(&whole, &live(&project, 0.0, whole.len()));
    eprintln!("two sounds, live against a render: {two:e}");
    assert!(two < 1e-6, "{two}");
}
