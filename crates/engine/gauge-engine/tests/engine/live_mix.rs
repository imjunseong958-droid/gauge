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
    // Multiple audio beds across 48 kHz AAC and 44.1 kHz WAV, retimed and gained, under Layer-E EQ.
    let project = parse(&format!(
        "gauge 1\nproject name=\"Mix\"\n\
         media d path=\"{dialog}\" rate=30 dur=4s video=64x36 audio=2ch@48000\n\
         media m path=\"{music}\" rate=30 dur=4s audio=2ch@44100\n\
         sequence s1 rate=30 size=64x36 audio=48000\n\
         \x20 world seconds=3.5\n\
         \x20   physics gravity=0,0,0 substeps=1\n\
         \x20     media_source a1 kind=audio_bed media=d start=0 source_in=352800000 dur=705600000\n\
         \x20     media_source a2 kind=audio_bed media=d start=705600000 source_in=1411200000 dur=705600000 gain=-6\n\
         \x20     media_source m1 kind=audio_bed media=m start=352800000 source_in=0 dur=1411200000 gain=-6\n\
         \x20     media_source r1 kind=audio_bed media=d start=1058400000 source_in=705600000 dur=705600000 rate=0.5 gain=-3\n\
         \x20     media_source n1 kind=audio_bed media=m start=1764000000 source_in=705600000 dur=705600000 gain=-3\n\
         \x20   output\n\
         \x20     audio_op eq kind=audio.eq3 params=\"{{\\\"low\\\":4,\\\"high\\\":-3}}\"\n"
    ));
    let whole = rendered(&project, None, directory.path());
    assert_eq!(whole.len(), 168_000 * CHANNELS);
    let from_start = difference(&whole, &live(&project, 0.0, whole.len()));
    // From mid-sequence, against a render of the rest.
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
    // times as it probes them, playback by the first frame its decoder gives. Spans from its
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
         \x20 world seconds=4\n\
         \x20   physics gravity=0,0,0 substeps=1\n\
         \x20     media_source l1 kind=audio_bed media=l start=0 source_in=0 dur=1411200000\n\
         \x20     media_source l2 kind=audio_bed media=l start=1411200000 source_in=7761600000 dur=1411200000\n"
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
         \x20 world seconds=3\n\
         \x20   physics gravity=0,0,0 substeps=1\n\
         \x20     media_source t1 kind=audio_bed media=t start=0 source_in=0 dur=2116800000\n"
    ));
    let whole = rendered(&project, None, directory.path());
    let two = difference(&whole, &live(&project, 0.0, whole.len()));
    eprintln!("two sounds, live against a render: {two:e}");
    assert!(two < 1e-6, "{two}");
}
