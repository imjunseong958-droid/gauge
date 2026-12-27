//! The sound a render reads of a media file, against FFmpeg's decode of the whole file: the
//! same samples, whatever holds them and wherever the render starts reading.

use gauge_audio::RATE;
use gauge_media::process::ffmpeg::resolve_ffmpeg_bin;
use gauge_model::Catalog;
use std::process::Command;

/// What `program` writes to its output, when it runs and succeeds.
#[expect(
    clippy::disallowed_methods,
    reason = "the test makes and reads its media with FFmpeg, and waits on it"
)]
fn run(program: &str, args: &[&str]) -> Option<Vec<u8>> {
    let output = Command::new(program).args(args).output().ok()?;
    output.status.success().then_some(output.stdout)
}

/// `path`'s first sound decoded whole by FFmpeg, as stereo floats at the mix's rate, after as
/// much silence as it starts after the file does: when each sample is heard.
fn decoded_whole(path: &str) -> Vec<f32> {
    let ffprobe = gauge_media::process::ffmpeg::resolve_ffprobe_bin();
    let said = run(
        ffprobe,
        &[
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=start_time:format=start_time",
            "-of",
            "csv=p=0",
            path,
        ],
    )
    .expect("FFprobe reads it");
    let starts: Vec<f64> = String::from_utf8_lossy(&said)
        .split_whitespace()
        .filter_map(|line| line.trim_end_matches(',').parse().ok())
        .collect();
    // The stream's first (MPEG-TS says it again for its program), the file's last.
    let late = match (starts.first(), starts.last()) {
        (Some(stream), Some(file)) if starts.len() > 1 => stream - file,
        _ => 0.0,
    };
    let lead = (late * f64::from(RATE)).round() as usize;
    let raw = run(
        resolve_ffmpeg_bin(),
        &[
            "-v",
            "error",
            "-i",
            path,
            "-map",
            "0:a:0",
            "-af",
            "aformat=sample_fmts=flt:sample_rates=48000:channel_layouts=stereo",
            "-f",
            "f32le",
            "-",
        ],
    )
    .expect("FFmpeg decodes it");
    let mut samples = vec![0.0; lead * 2];
    samples.extend(
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes)),
    );
    samples
}

/// A render reads a file's sound ten seconds at a time, and each piece is the samples a decode
/// of the whole file has there, whatever holds the sound: MP4, whose times are its samples;
/// Matroska and WebM, whose times are milliseconds; MPEG-TS; a sound that starts after the
/// picture; a rate that is no multiple of 25 Hz; and a file with two sounds, of which the render
/// hears the first, stereo from 40 ms on, though the second, 5.1 from the start, is the default.
/// Two clips read across the joins at 10 and 20 seconds, one of them from inside the other's
/// reach.
#[test]
#[ignore = "slow e2e: full audio decode render comparison"]
fn a_render_hears_each_file_as_it_decodes_whole() {
    let ffmpeg = resolve_ffmpeg_bin();
    if run(ffmpeg, &["-version"]).is_none() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }
    let dir = tempfile::tempdir().expect("a folder");
    let tone = |rate: u32| {
        format!(
            "aevalsrc=0.3*sin(2*PI*(300+10*t)*t)+0.05*sin(2*PI*5000*t)\
             |0.3*sin(2*PI*(500+7*t)*t):s={rate}:d=25"
        )
    };
    let picture = "testsrc=s=64x36:r=25:d=25";
    let cases = [
        ("aac.mp4", 48_000, "aac"),
        ("aac.mkv", 48_000, "aac"),
        ("opus.webm", 48_000, "libopus"),
        ("late.mkv", 48_000, "aac"),
        ("late.ts", 48_000, "aac"),
        ("odd.wav", 47_952, "pcm_s16le"),
        ("two.mkv", 48_000, "aac"),
    ];
    for (name, rate, codec) in cases {
        let path = dir.path().join(name).to_string_lossy().into_owned();
        let tone = tone(rate);
        let other = format!("sine=frequency=710:sample_rate={rate}:d=25");
        let mut args = vec!["-v", "error", "-y"];
        // The sound 40 ms after the picture.
        if name.starts_with("late") {
            args.extend(["-f", "lavfi", "-i", picture, "-itsoffset", "0.04"]);
        }
        if name.starts_with("two") {
            args.extend(["-f", "lavfi", "-i", picture, "-itsoffset", "0.04"]);
        }
        args.extend(["-f", "lavfi", "-i", &tone]);
        if name.starts_with("late") {
            args.extend(["-c:v", "mpeg2video"]);
        }
        if name.starts_with("two") {
            args.extend(["-f", "lavfi", "-i", &other]);
            args.extend(["-map", "0", "-map", "1", "-map", "2", "-c:v", "mpeg2video"]);
            // The second is the default and has more channels: what FFmpeg, unasked, and
            // libav's best stream would both choose.
            args.extend(["-ac:a:0", "2", "-ac:a:1", "6"]);
            args.extend(["-disposition:a:0", "0", "-disposition:a:1", "default"]);
        }
        args.extend(["-c:a", codec, &path]);
        if run(ffmpeg, &args).is_none() {
            eprintln!("skipping {name}: this FFmpeg cannot make it");
            continue;
        }
        let flicks = |s: i64| s * 705_600_000;
        let text = format!(
            "gauge 1\nproject name=\"decoded\"\n\
             media m path=\"{path}\" rate=25 dur=25s audio=2ch@{rate}\n\
             sequence s1 rate=25 size=64x36 audio=48000\n\
             \x20 world seconds=22\n\
             \x20   physics\n\
             \x20     media_source a1 kind=audio_bed media=\"m\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 source_in={} dur={}\n\
             \x20     media_source a2 kind=audio_bed media=\"m\" pos=0,0,0 q=1,0,0,0 size=1,1 start={} source_in={} dur={}\n",
            flicks(1),
            flicks(22),
            flicks(2),
            flicks(12),
            flicks(3),
        );
        let project = gauge_lang::parse_document(&text, Catalog::builtin())
            .unwrap_or_else(|errors| panic!("{errors:?}"))
            .project;
        let (mixed, _) = gauge_render::mix_sound(
            &project,
            Catalog::builtin(),
            None,
            None,
            &gauge_render::CacheFolder::At(dir.path().join("sections")),
            &gauge_media::process::sidecar::CancellationToken::new(),
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mixed: Vec<f32> = std::fs::read(mixed.path())
            .expect("the mix")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        let whole = decoded_whole(&path);
        let at = |seconds: usize| seconds * RATE as usize * 2;
        let mut heard = whole[at(1)..at(23)].to_vec();
        for (into, sample) in heard[at(2)..at(5)].iter_mut().zip(&whole[at(12)..]) {
            *into += sample;
        }
        assert_eq!(mixed.len(), heard.len(), "{name}");
        let (worst, at) = mixed
            .iter()
            .zip(&heard)
            .map(|(a, b)| (a - b).abs())
            .enumerate()
            .fold(
                (0.0f32, 0),
                |most, (at, off)| {
                    if off > most.0 {
                        (off, at)
                    } else {
                        most
                    }
                },
            );
        eprintln!("{name}: at most {worst:e} from its whole decode");
        // A sample early or late is 0.2 or more here, a resampler a fraction of a sample apart
        // 1e-3. What is allowed is AAC decoded from a second before a join, not from the start,
        // which comes out of its decoder 2e-5 apart at most: -84 dB.
        assert!(
            worst <= 1e-4,
            "{name}: {worst} from its whole decode {:.4} s into the mix",
            (at / 2) as f64 / f64::from(RATE)
        );
    }
}
