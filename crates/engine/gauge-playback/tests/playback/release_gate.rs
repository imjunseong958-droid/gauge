//! Release-gate coverage for the native playback surface.
//!
//! The fixtures are encoded by the installed FFmpeg at test time. This keeps
//! the gate useful on a clean checkout without committing large media files,
//! while still exercising real 4K, VFR, audio, and long-GOP bitstreams.

use gauge_playback::{ClockSource, PlaybackConfig, PlaybackEvent, PlaybackSession};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};
use tempfile::TempDir;

fn ffmpeg_binary() -> PathBuf {
    std::env::var_os("GAUGE_FFMPEG")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(if cfg!(windows) {
                "ffmpeg.exe"
            } else {
                "ffmpeg"
            })
        })
}

fn ffprobe_binary() -> PathBuf {
    std::env::var_os("GAUGE_FFPROBE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(if cfg!(windows) {
                "ffprobe.exe"
            } else {
                "ffprobe"
            })
        })
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn available(binary: &Path, version_arg: &str) -> bool {
    Command::new(binary)
        .arg(version_arg)
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false)
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn run(binary: &Path, args: &[&str]) -> Output {
    let output = Command::new(binary)
        .args(args)
        .output()
        .unwrap_or_else(|error| panic!("failed to run {}: {error}", binary.display()));
    assert!(
        output.status.success(),
        "{} failed:\n{}",
        binary.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn media_project(
    path: &Path,
    duration: f64,
    width: u32,
    height: u32,
    fps: f64,
) -> gauge_model::Project {
    let dur_flicks = (duration * 705_600_000.0).round() as i64;
    let text = format!(
        "gauge 1\nproject name=\"Native playback release gate\"\n\
         media source-a path=\"{}\" rate={fps} dur={duration}s video={width}x{height} audio=2ch@48000\n\
         sequence s1 rate={fps} size={width}x{height} audio=48000\n\
         \x20 world frame=metric_y_up seconds={duration}\n\
         \x20   physics\n\
         \x20     sensor cam0 kind=camera pos=0,0,0 q=1,0,0,0\n\
         \x20     media_source v1 kind=backdrop_plate media=source-a start=0 dur={dur_flicks}\n\
         \x20     media_source a1 kind=audio_bed media=source-a start=0 dur={dur_flicks}\n\
         \x20   output\n\
         \x20     cut c1 observer=cam0 out=0 dur={dur_flicks} world=0\n",
        path.display()
    );
    gauge_lang::parse_document(&text, gauge_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

fn wait_for_frame(session: &PlaybackSession, timeout: Duration) -> gauge_playback::PlaybackFrame {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(event) = session.next_event_timeout(Duration::from_millis(100)) {
            if let PlaybackEvent::Frame(frame) = event {
                return frame;
            }
            if let PlaybackEvent::Error(error) = event {
                panic!("playback error: {error}");
            }
        }
    }
    panic!("playback did not deliver a frame before the timeout");
}

fn skip_without_ffmpeg() -> bool {
    let ffmpeg = ffmpeg_binary();
    let ffprobe = ffprobe_binary();
    if !available(&ffmpeg, "-version") || !available(&ffprobe, "-version") {
        eprintln!("skipping native playback release gate: ffmpeg/ffprobe unavailable");
        true
    } else {
        false
    }
}

#[test]
fn release_gate_decodes_real_4k_media() {
    if skip_without_ffmpeg() {
        return;
    }
    let directory = TempDir::new().expect("temporary fixture directory");
    let source = directory.path().join("4k.mp4");
    let ffmpeg = ffmpeg_binary();
    run(
        &ffmpeg,
        &[
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=3840x2160:rate=24",
            "-t",
            "0.25",
            "-frames:v",
            "3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-y",
            source.to_str().expect("UTF-8 path"),
        ],
    );
    let project = media_project(&source, 0.25, 3840, 2160, 24.0);
    let session = PlaybackSession::open(
        project.clone(),
        PlaybackConfig::default()
            .with_audio_enabled(false)
            .with_frame_size(3840, 2160)
            .with_decode_queue_capacity(1),
    )
    .expect("open 4K playback");
    let frame = wait_for_frame(&session, Duration::from_secs(10));
    assert_eq!((frame.width, frame.height), (3840, 2160));
    assert!(frame.has_valid_pixels());
    assert_eq!(frame.pixels.len(), 3840 * 2160 * 4);
}

#[test]
fn release_gate_accepts_vfr_and_long_gop_seek() {
    if skip_without_ffmpeg() {
        return;
    }
    let directory = TempDir::new().expect("temporary fixture directory");
    let vfr = directory.path().join("vfr.mp4");
    let long_gop = directory.path().join("long-gop.mp4");
    let ffmpeg = ffmpeg_binary();
    let ffprobe = ffprobe_binary();

    // A timestamp gap is retained with VFR output, so frame timestamps are
    // not silently converted to a constant-rate stream by the fixture.
    run(
        &ffmpeg,
        &[
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=30",
            "-vf",
            "setpts=if(lt(N\\,15)\\,PTS\\,PTS+0.2/TB)",
            "-t",
            "1.2",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-y",
            vfr.to_str().expect("UTF-8 path"),
        ],
    );
    let timestamps = run(
        &ffprobe,
        &[
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            vfr.to_str().expect("UTF-8 path"),
        ],
    );
    let times: Vec<f64> = String::from_utf8_lossy(&timestamps.stdout)
        .lines()
        .filter_map(|line| line.trim().parse().ok())
        .collect();
    let deltas: Vec<f64> = times.windows(2).map(|pair| pair[1] - pair[0]).collect();
    assert!(
        times.len() > 20,
        "VFR fixture has too few frames: {times:?}"
    );
    assert!(
        deltas
            .iter()
            .any(|delta| (*delta - 1.0 / 30.0).abs() > 0.05),
        "VFR timestamps unexpectedly became constant-rate: {deltas:?}"
    );

    run(
        &ffmpeg,
        &[
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=30",
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-g",
            "60",
            "-keyint_min",
            "60",
            "-sc_threshold",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-y",
            long_gop.to_str().expect("UTF-8 path"),
        ],
    );
    let project = media_project(&long_gop, 2.0, 320, 180, 30.0);
    let session = PlaybackSession::open(
        project.clone(),
        PlaybackConfig::default()
            .with_audio_enabled(false)
            .with_frame_size(320, 180)
            .with_decode_queue_capacity(1),
    )
    .expect("open long-GOP playback");
    session.seek(1.25).expect("seek into long GOP");
    let frame = wait_for_frame(&session, Duration::from_secs(10));
    assert!(
        frame.timeline_time >= 1.2,
        "seek landed before target: {frame:?}"
    );
    assert!(
        frame.source_time >= 1.2,
        "source seek landed before target: {frame:?}"
    );
    assert!(frame.pixels.iter().any(|pixel| *pixel != 0));
}

#[test]
fn release_gate_keeps_audio_clock_and_video_frames_on_one_timeline() {
    if skip_without_ffmpeg() {
        return;
    }
    let directory = TempDir::new().expect("temporary fixture directory");
    let source = directory.path().join("audio-sync.mp4");
    let ffmpeg = ffmpeg_binary();
    run(
        &ffmpeg,
        &[
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "1.2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-shortest",
            "-pix_fmt",
            "yuv420p",
            "-y",
            source.to_str().expect("UTF-8 path"),
        ],
    );
    let project = media_project(&source, 1.2, 320, 180, 30.0);
    let session = PlaybackSession::open(
        project.clone(),
        PlaybackConfig::default()
            .with_frame_size(320, 180)
            .with_decode_queue_capacity(2),
    )
    .expect("open audio playback");
    session.play().expect("play audio/video");
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut clocks = Vec::new();
    let mut frames = Vec::new();
    while Instant::now() < deadline
        && clocks
            .last()
            .is_none_or(|clock: &gauge_playback::PlaybackClock| clock.position < 0.35)
    {
        if let Some(event) = session.next_event_timeout(Duration::from_millis(100)) {
            match event {
                PlaybackEvent::Clock(clock) => clocks.push(clock),
                PlaybackEvent::Frame(frame) => frames.push(frame.timeline_time),
                PlaybackEvent::Error(error) => panic!("audio/video playback error: {error}"),
                _ => {}
            }
        }
    }
    assert!(clocks.len() >= 2, "clock did not advance: {clocks:?}");
    assert!(frames
        .iter()
        .all(|time| *time <= clocks.last().unwrap().position + 0.1));
    assert!(matches!(
        clocks.last().unwrap().source,
        ClockSource::AudioDevice | ClockSource::MonotonicFallback
    ));
}
