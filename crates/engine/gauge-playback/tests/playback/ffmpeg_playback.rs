use gauge_playback::{PlaybackConfig, PlaybackEvent, PlaybackSession, PlaybackState};
use std::process::Command;
use std::time::{Duration, Instant};
use tempfile::tempdir;

fn ffmpeg_binary() -> String {
    std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| {
        if cfg!(windows) {
            "ffmpeg.exe".into()
        } else {
            "ffmpeg".into()
        }
    })
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn ffmpeg_available(binary: &str) -> bool {
    Command::new(binary)
        .arg("-version")
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false)
}

/// One backdrop plate of `frames` frames at 10 fps.
fn project(source: &std::path::Path, name: &str, frames: u32) -> gauge_model::Project {
    let dur_fl = i64::from(frames) * 70_560_000;
    let secs = f64::from(frames) / 10.0;
    let text = format!(
        "gauge 1\nproject name=\"{name}\"\n\
         media source-a path=\"{}\" rate=10 dur={frames}f video=64x36\n\
         sequence s1 rate=10 size=64x36 audio=48000\n\
         \x20 world seconds={secs}\n\
         \x20   physics\n\
         \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
         \x20     media_source clip-a kind=backdrop_plate media=\"source-a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur={dur_fl}\n\
         \x20   output\n\
         \x20     cut cut_0 observer=cam out=0 dur={dur_fl} world=0\n",
        source.display()
    );
    gauge_lang::parse_document(&text, gauge_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn real_ffmpeg_surface_delivers_rgba_frames_off_the_calling_thread() {
    let binary = ffmpeg_binary();
    if !ffmpeg_available(&binary) {
        eprintln!("skipping playback integration test: ffmpeg is unavailable");
        return;
    }
    let directory = tempdir().expect("temporary directory");
    let source = directory.path().join("source.mp4");
    let status = Command::new(&binary)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=64x36:r=10",
            "-t",
            "0.4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            source.to_str().expect("utf8 source path"),
        ])
        .status()
        .expect("run ffmpeg fixture");
    assert!(status.success(), "fixture ffmpeg process failed");

    let project = project(&source, "Playback integration", 4);
    let session = PlaybackSession::open(
        project,
        PlaybackConfig::default()
            .with_audio_enabled(false)
            .with_frame_size(64, 36),
    )
    .expect("open playback session");
    session.play().expect("play");

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut frame = None;
    while Instant::now() < deadline {
        if let Some(PlaybackEvent::Frame(value)) =
            session.next_event_timeout(Duration::from_millis(100))
        {
            frame = Some(value);
            break;
        }
    }
    let frame = frame.expect("a decoded frame");
    assert_eq!((frame.width, frame.height), (64, 36));
    assert_eq!(frame.pixels.len(), 64 * 36 * 4);
    assert!(frame.has_valid_pixels());
    assert!(frame.pixels[0] > 240);
    assert!(frame.pixels[1] < 10);
    assert!(frame.pixels[2] < 10);
    assert_eq!(frame.pixels[3], 255);
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn small_forward_seek_still_delivers_a_later_frame() {
    let binary = ffmpeg_binary();
    if !ffmpeg_available(&binary) {
        eprintln!("skipping playback integration test: ffmpeg is unavailable");
        return;
    }
    let directory = tempdir().expect("temporary directory");
    let source = directory.path().join("source.mp4");
    let status = Command::new(&binary)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x36:rate=10",
            "-t",
            "1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            source.to_str().expect("utf8 source path"),
        ])
        .status()
        .expect("run ffmpeg fixture");
    assert!(status.success(), "fixture ffmpeg process failed");

    let project = project(&source, "Small seek", 10);
    let session = PlaybackSession::open(
        project,
        PlaybackConfig::default()
            .with_audio_enabled(false)
            .with_frame_size(64, 36)
            .with_decode_queue_capacity(1),
    )
    .expect("open playback session");

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut first = None;
    while Instant::now() < deadline {
        if let Some(PlaybackEvent::Frame(value)) =
            session.next_event_timeout(Duration::from_millis(100))
        {
            first = Some(value);
            break;
        }
    }
    let first = first.expect("opening frame");
    session.seek(first.timeline_time + 0.2).expect("small seek");
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut second = None;
    while Instant::now() < deadline {
        if let Some(PlaybackEvent::Frame(value)) =
            session.next_event_timeout(Duration::from_millis(100))
        {
            second = Some(value);
            break;
        }
    }
    let second = second.expect("seek frame");
    assert!(
        second.timeline_time + 1e-3 >= first.timeline_time + 0.15,
        "small seek stayed at {} after {}",
        second.timeline_time,
        first.timeline_time
    );
    assert!(second.has_valid_pixels());
}

/// Leaving a skim sends the playhead's seek, and the editor sends it again
/// when the pointer settles: however they land, its frame must come back.
#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn seeking_back_after_a_skim_shows_the_playheads_frame() {
    let binary = ffmpeg_binary();
    if !ffmpeg_available(&binary) {
        eprintln!("skipping playback integration test: ffmpeg is unavailable");
        return;
    }
    let directory = tempdir().expect("temporary directory");
    let source = directory.path().join("source.mp4");
    let status = Command::new(&binary)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x36:rate=10",
            "-t",
            "30",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            source.to_str().expect("utf8 source path"),
        ])
        .status()
        .expect("run ffmpeg fixture");
    assert!(status.success(), "fixture ffmpeg process failed");

    let session = PlaybackSession::open(
        project(&source, "Skim back", 300),
        PlaybackConfig::default()
            .with_audio_enabled(false)
            .with_frame_size(64, 36),
    )
    .expect("open playback session");
    let frame_near = |target: f64, what: &str| {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if let Some(PlaybackEvent::Frame(frame)) =
                session.next_event_timeout(Duration::from_millis(100))
                && (frame.timeline_time - target).abs() < 0.15
            {
                return;
            }
        }
        panic!("no frame near {target} after {what}");
    };

    session.seek(2.0).expect("seek to the playhead");
    frame_near(2.0, "the first seek");
    // The pointer gone before its skim drew anything.
    session.scrub(18.0).expect("skim");
    session.seek(2.0).expect("seek back");
    frame_near(2.0, "leaving the skim at once");
    // The pointer settled, then gone: the seek back, and the same seek again.
    for apart in [0, 2, 4, 8, 16, 32] {
        session.scrub(25.0).expect("skim");
        std::thread::sleep(Duration::from_millis(50));
        session.seek(25.0).expect("settle the skim");
        frame_near(25.0, "settling the skim");
        session.seek(2.0).expect("seek back");
        std::thread::sleep(Duration::from_millis(apart));
        session.seek(2.0).expect("the same seek again");
        frame_near(2.0, &format!("two seeks back {apart} ms apart"));
        while session
            .next_event_timeout(Duration::from_millis(100))
            .is_some()
        {}
    }
}

/// The end of a sequence has no frame of its own: the playhead stays there and
/// the picture is the last frame, not whatever was showing before.
#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn seeking_to_the_end_shows_the_last_frame() {
    let binary = ffmpeg_binary();
    if !ffmpeg_available(&binary) {
        eprintln!("skipping playback integration test: ffmpeg is unavailable");
        return;
    }
    let directory = tempdir().expect("temporary directory");
    let source = directory.path().join("source.mp4");
    let status = Command::new(&binary)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x36:rate=10",
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            source.to_str().expect("utf8 source path"),
        ])
        .status()
        .expect("run ffmpeg fixture");
    assert!(status.success(), "fixture ffmpeg process failed");

    let session = PlaybackSession::open(
        project(&source, "The end", 20),
        PlaybackConfig::default()
            .with_audio_enabled(false)
            .with_frame_size(64, 36),
    )
    .expect("open playback session");
    // The frame near `target`, and the last clock position before it.
    let frame_near = |target: f64, what: &str| {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut clock = None;
        while Instant::now() < deadline {
            match session.next_event_timeout(Duration::from_millis(100)) {
                Some(PlaybackEvent::Frame(frame))
                    if (frame.timeline_time - target).abs() < 0.05 =>
                {
                    return clock;
                }
                Some(PlaybackEvent::Clock(now)) => clock = Some(now.position),
                _ => {}
            }
        }
        panic!("no frame near {target} after {what}");
    };

    session.seek(1.0).expect("seek inside");
    frame_near(1.0, "the seek inside");
    session.seek(2.0).expect("seek to the end");
    let clock = frame_near(1.9, "the seek to the end");
    assert_eq!(clock, Some(2.0), "the playhead stays at the end");
    session.seek(0.5).expect("seek back");
    frame_near(0.5, "the seek back from the end");
    // A skim to the end settles on the same frame.
    session.scrub(2.0).expect("skim to the end");
    session.seek(2.0).expect("settle the skim");
    frame_near(1.9, "the skim to the end");
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn raster_effects_play_live_inside_the_letterbox() {
    let binary = ffmpeg_binary();
    if !ffmpeg_available(&binary) {
        eprintln!("skipping playback integration test: ffmpeg is unavailable");
        return;
    }
    let directory = tempdir().expect("temporary directory");
    let source = directory.path().join("source.mp4");
    let status = Command::new(&binary)
        .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
        .arg("color=c=red:s=64x36:r=10")
        .args(["-t", "0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(&source)
        .status()
        .expect("run ffmpeg fixture");
    assert!(status.success(), "fixture ffmpeg process failed");
    // A wide picture in a square sequence, lightened to white via Layer-E optical_op kernel.fx.
    let text = format!(
        "gauge 1\nproject name=\"Live effects\"\n\
         media source-a path=\"{}\" rate=10 dur=4f video=64x36\n\
         sequence s1 rate=10 size=64x64 audio=48000\n\
         \x20 world seconds=0.4\n\
         \x20   physics\n\
         \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
         \x20     media_source clip-a kind=backdrop_plate media=\"source-a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=282240000\n\
         \x20   output\n\
         \x20     cut cut_0 observer=cam out=0 dur=282240000 world=0 rect=0,0.21875,1,0.5625\n\
         \x20     optical_op fx1 kind=kernel.fx code=\"let m = step(0.05, luma(color.xyz)); vec4(mix(color.xyz, vec3(1.0), m), color.w)\"\n",
        source.display()
    );
    let project = gauge_lang::parse_document(&text, gauge_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    assert_eq!(
        gauge_playback::preview_plan(&project).mode,
        gauge_playback::PreviewMode::Composited
    );
    let session = crate::Composited::open(
        project,
        PlaybackConfig::default()
            .with_audio_enabled(false)
            .with_frame_size(64, 64)
            .with_composited(true),
    )
    .expect("open playback session");
    session.play().expect("play");
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut frame = None;
    while Instant::now() < deadline {
        if let Some(PlaybackEvent::Frame(value)) =
            session.next_event_timeout(Duration::from_millis(100))
        {
            frame = Some(value);
            break;
        }
    }
    let frame = frame.expect("a decoded frame");
    assert_eq!((frame.width, frame.height), (64, 64));
    let at = |x: usize, y: usize| {
        let i = (y * 64 + x) * 4;
        [
            frame.pixels[i],
            frame.pixels[i + 1],
            frame.pixels[i + 2],
            frame.pixels[i + 3],
        ]
    };
    // Red at full lightness is white; the bars stay black, untouched by
    // the effect.
    let center = at(32, 32);
    assert!(
        center[0] > 240 && center[1] > 240 && center[2] > 240,
        "{center:?}"
    );
    assert_eq!(at(32, 2), [0, 0, 0, 255]);
}

/// A source whose frames grow brighter, 64x36 at 10 fps: frame `n` is
/// gray `16 + 10n`.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn counting_source(binary: &str, directory: &std::path::Path) -> std::path::PathBuf {
    let source = directory.join("counting.mp4");
    let status = Command::new(binary)
        .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
        .arg("color=c=black:s=64x36:r=10:d=2,format=gray,geq=lum='16+N*10'")
        .args(["-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", "-y"])
        .arg(&source)
        .status()
        .expect("run ffmpeg fixture");
    assert!(status.success(), "fixture ffmpeg process failed");
    source
}

fn next_frame(
    session: &PlaybackSession,
    wanted: impl Fn(f64) -> bool,
) -> gauge_playback::PlaybackFrame {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if let Some(PlaybackEvent::Frame(frame)) =
            session.next_event_timeout(Duration::from_millis(100))
            && wanted(frame.timeline_time)
        {
            return frame;
        }
    }
    panic!("no frame arrived");
}

fn gray(frame: &gauge_playback::PlaybackFrame, x: usize, y: usize) -> u8 {
    let at = (y * frame.width as usize + x) * 4;
    frame.pixels[at + 1]
}

#[test]
fn composited_programs_play_and_seek_frame_exactly() {
    let binary = ffmpeg_binary();
    if !ffmpeg_available(&binary) {
        eprintln!("skipping playback integration test: ffmpeg is unavailable");
        return;
    }
    let directory = tempdir().expect("temporary directory");
    let source = counting_source(&binary, directory.path());
    let text = format!(
        "gauge 1\nproject name=\"Composited\"\n\
         media source-a path=\"{}\" rate=10 dur=20f video=64x36\n\
         sequence s1 rate=10 size=64x36 audio=48000\n\
         \x20 world seconds=2\n\
         \x20   physics\n\
         \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
         \x20     media_source clip-a kind=backdrop_plate media=\"source-a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=1411200000\n\
         \x20   output\n\
         \x20     cut cut_0 observer=cam out=0 dur=1411200000 world=0 rect=0.25,0.25,0.5,0.5\n",
        source.display()
    );
    let project = gauge_lang::parse_document(&text, gauge_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    assert_eq!(
        gauge_playback::preview_plan(&project).mode,
        gauge_playback::PreviewMode::Composited
    );
    let session = crate::Composited::open(
        project,
        PlaybackConfig::default()
            .with_audio_enabled(false)
            .with_frame_size(64, 36)
            .with_composited(true),
    )
    .expect("open playback session");
    let expected = |time: f64| 16.0 + (time * 10.0).round() * 10.0;

    // A seek shows the frame there, half the size of the canvas.
    session.seek(1.2).expect("seek");
    let frame = next_frame(&session, |time| (time - 1.2).abs() < 1e-6);
    assert_eq!((frame.width, frame.height), (64, 36));
    let center = f64::from(gray(&frame, 32, 18));
    assert!((center - expected(1.2)).abs() < 4.0, "{center}");
    assert_eq!(gray(&frame, 2, 2), 0);

    // Playing shows later frames in order, each the frame of its time.
    session.seek(0.0).expect("seek");
    session.play().expect("play");
    let mut times = Vec::new();
    while times.len() < 4 {
        let frame = next_frame(&session, |_| true);
        let center = f64::from(gray(&frame, 32, 18));
        assert!(
            (center - expected(frame.timeline_time)).abs() < 4.0,
            "{} at {}",
            center,
            frame.timeline_time
        );
        times.push(frame.timeline_time);
    }
    assert!(times.windows(2).all(|pair| pair[0] < pair[1]), "{times:?}");

    // Played on, it ends where the program does, and says so.
    let deadline = Instant::now() + Duration::from_secs(20);
    let ended = std::iter::from_fn(|| {
        (Instant::now() < deadline).then(|| session.next_event_timeout(Duration::from_millis(100)))
    })
    .any(|event| matches!(event, Some(PlaybackEvent::Ended)));
    assert!(ended, "the program never ended");
}

/// Played from the picture showing, a paused seek's or the last one played before a pause,
/// composited playback goes on from a later frame: it does not deliver that picture's frame
/// again.
#[test]
fn composited_play_goes_on_from_the_frame_showing() {
    let binary = ffmpeg_binary();
    if !ffmpeg_available(&binary) {
        eprintln!("skipping playback integration test: ffmpeg is unavailable");
        return;
    }
    let directory = tempdir().expect("temporary directory");
    let source = counting_source(&binary, directory.path());
    let text = format!(
        "gauge 1\nproject name=\"Composited\"\n\
         media source-a path=\"{}\" rate=10 dur=20f video=64x36\n\
         sequence s1 rate=10 size=64x36 audio=48000\n\
         \x20 world seconds=2\n\
         \x20   physics\n\
         \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
         \x20     media_source clip-a kind=backdrop_plate media=\"source-a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=1411200000\n\
         \x20   output\n\
         \x20     cut cut_0 observer=cam out=0 dur=1411200000 world=0 rect=0.25,0.25,0.5,0.5\n",
        source.display()
    );
    let project = gauge_lang::parse_document(&text, gauge_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let session = crate::Composited::open(
        project,
        PlaybackConfig::default()
            .with_audio_enabled(false)
            .with_frame_size(64, 36)
            .with_composited(true),
    )
    .expect("open playback session");

    // The paused seek's frame has arrived before playing starts. From the start, the pause
    // below has most of the program to land in before it ends.
    session.seek(0.0).expect("seek");
    let showing = next_frame(&session, |time| time.abs() < 1e-6).timeline_time;
    session.play().expect("play");
    let played = next_frame(&session, |_| true).timeline_time;
    assert!(
        played > showing,
        "played {played} after the seek showed {showing}"
    );

    // Paused: the last frame to arrive before it says so is the one showing.
    session.pause().expect("pause");
    let mut showing = played;
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        assert!(Instant::now() < deadline, "playback never paused");
        match session.next_event_timeout(Duration::from_millis(100)) {
            Some(PlaybackEvent::Frame(frame)) => showing = frame.timeline_time,
            Some(PlaybackEvent::StateChanged(PlaybackState::Paused)) => break,
            _ => {}
        }
    }
    session.play().expect("play again");
    let played = next_frame(&session, |_| true).timeline_time;
    assert!(
        played > showing,
        "played {played} after the pause showed {showing}"
    );
}

/// Footage of `frames` frames at `rate` a second whose grey says which frame it is:
/// frame `n` is `16 + 8 n` light.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn numbered_source(
    binary: &str,
    directory: &std::path::Path,
    rate: u32,
    frames: u32,
) -> std::path::PathBuf {
    let source = directory.join(format!("numbered-{rate}.mp4"));
    let status = Command::new(binary)
        .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
        .arg(format!(
            "color=c=black:s=64x36:r={rate},format=gray,geq=lum='16+N*8',trim=end_frame={frames}"
        ))
        .args(["-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", "-y"])
        .arg(&source)
        .status()
        .expect("run ffmpeg fixture");
    assert!(status.success(), "fixture ffmpeg process failed");
    source
}

/// The frame of [`numbered_source`] a picture is.
fn numbered(frame: &gauge_playback::PlaybackFrame) -> i64 {
    ((f64::from(gray(frame, 32, 18)) - 16.0) / 8.0).round() as i64
}

/// Playback shows, at each of its frames, the frame of the media the document says: the one whose
/// display has started, as a render draws it, not the next one — including across differing frame
/// rates and rate scaling.
#[test]
fn native_playback_shows_the_frame_of_the_media_a_render_shows() {
    let binary = ffmpeg_binary();
    if !ffmpeg_available(&binary) {
        eprintln!("skipping playback integration test: ffmpeg is unavailable");
        return;
    }
    let directory = tempdir().expect("temporary directory");
    let film = numbered_source(&binary, directory.path(), 24, 28);
    let video = numbered_source(&binary, directory.path(), 30, 28);
    let make = |source: &std::path::Path, rate: u32, src_in: i64, dur: i64, speed: f64| {
        let secs = dur as f64 / 705_600_000.0;
        format!(
            "gauge 1\nproject name=\"Frames\"\n\
             media m path=\"{}\" rate={rate} dur=28f video=64x36\n\
             sequence s1 rate=30 size=64x36 audio=48000\n\
             \x20 world seconds={secs}\n\
             \x20   physics\n\
             \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
             \x20     media_source c1 kind=backdrop_plate media=\"m\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 source_in={src_in} dur={dur} rate={speed}\n\
             \x20   output\n\
             \x20     cut cut_0 observer=cam out=0 dur={dur} world=0\n",
            source.display()
        )
    };
    type Shows = fn(i64) -> i64;
    let f30 = 705_600_000 / 30;
    let cases: [(&str, String, Shows); 2] = [
        (
            "24 frames a second in a sequence of 30",
            make(&film, 24, 0, 30 * f30, 1.0),
            |frame| frame * 24 / 30,
        ),
        (
            "one and a half times the speed",
            make(&video, 30, 2 * f30, 16 * f30, 1.5),
            |frame| 2 + frame * 3 / 2,
        ),
    ];
    for (what, text, shows) in cases {
        let project = gauge_lang::parse_document(&text, gauge_model::Catalog::builtin())
            .unwrap_or_else(|errors| panic!("{errors:?}"))
            .project;
        assert_eq!(
            gauge_playback::preview_plan(&project).mode,
            gauge_playback::PreviewMode::Composited,
            "{what}"
        );
        let session = PlaybackSession::open(
            project,
            PlaybackConfig::default()
                .with_audio_enabled(false)
                .with_frame_size(64, 36),
        )
        .expect("open playback session");
        // Paused on a frame, far from the last one and just after it.
        for frame in [1, 7, 11, 13, 3] {
            let at = frame as f64 / 30.0;
            session.seek(at).expect("seek");
            let shown = next_frame(&session, |time| (time - at).abs() < 1e-6);
            assert_eq!(
                numbered(&shown),
                shows(frame),
                "{what}, paused on frame {frame}"
            );
        }
        // And playing through.
        session.seek(0.0).expect("seek");
        session.play().expect("play");
        let mut played = 0;
        while played < 12 {
            let shown = next_frame(&session, |_| true);
            let frame = (shown.timeline_time * 30.0).round() as i64;
            assert_eq!(
                numbered(&shown),
                shows(frame),
                "{what}, playing frame {frame}"
            );
            played += 1;
        }
    }
}

/// A paused seek shows the frame of the program at the playhead when it keeps the decoder it
/// has as well as when it opens one: asked again for the frame it has just shown, which that
/// decoder has read past; a little way on from part way through a frame; and onto a frame
/// decoded ahead while playing from part way through one.
#[test]
fn a_paused_seek_shows_the_frame_at_the_playhead() {
    let binary = ffmpeg_binary();
    if !ffmpeg_available(&binary) {
        eprintln!("skipping playback integration test: ffmpeg is unavailable");
        return;
    }
    let directory = tempdir().expect("temporary directory");
    let source = numbered_source(&binary, directory.path(), 10, 28);
    // The backdrop plate starts on the sequence's frame 3, after a gap, with the media's first frame.
    let f10 = 70_560_000_i64;
    let text = format!(
        "gauge 1\nproject name=\"Seeks\"\n\
         media m path=\"{}\" rate=10 dur=28f video=64x36\n\
         sequence s1 rate=10 size=64x36 audio=48000\n\
         \x20 world seconds=3.1\n\
         \x20   physics\n\
         \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
         \x20     media_source c1 kind=backdrop_plate media=\"m\" pos=0,0,0 q=1,0,0,0 size=1,1 start={} dur={}\n\
         \x20   output\n\
         \x20     cut cut_0 observer=cam out=0 dur={} world=0\n",
        source.display(),
        3 * f10,
        28 * f10,
        31 * f10
    );
    let project = gauge_lang::parse_document(&text, gauge_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let session = PlaybackSession::open(
        project,
        PlaybackConfig::default()
            .with_audio_enabled(false)
            .with_frame_size(64, 36)
            .with_decode_queue_capacity(24),
    )
    .expect("open playback session");
    // Seek `part` of the way through the program's `frame`: the picture shown is of that
    // frame, the media's frame 3 before it.
    let seek = |frame: i64, part: f64, what: &str| {
        session.seek((frame as f64 + part) / 10.0).expect("seek");
        let shown = next_frame(&session, |_| true);
        let at = (shown.timeline_time * 10.0 + 1e-6).floor() as i64;
        assert_eq!((at, numbered(&shown)), (frame, frame - 3), "{what}");
    };

    seek(3, 0.0, "the clip's first frame");
    seek(3, 0.0, "the clip's first frame again");
    seek(10, 0.0, "a frame a little way on");
    seek(10, 0.0, "that frame again");
    seek(5, 0.6, "part way through a frame before");
    seek(8, 0.0, "a frame a little way on from part way through one");

    seek(5, 0.6, "part way through a frame before, to play from");
    session.play().expect("play");
    next_frame(&session, |_| true);
    session.pause().expect("pause");
    // Where the pause left the playhead: the clock it says after it says it paused.
    let deadline = Instant::now() + Duration::from_secs(10);
    let (mut paused, mut position) = (false, None);
    while position.is_none() && Instant::now() < deadline {
        match session.next_event_timeout(Duration::from_millis(100)) {
            Some(PlaybackEvent::StateChanged(PlaybackState::Paused)) => paused = true,
            Some(PlaybackEvent::Clock(clock)) if paused => position = Some(clock.position),
            _ => {}
        }
    }
    let paused = position.expect("playback paused");
    // Three frames on from the playhead, past what playing has shown, so the frame before it
    // is still queued.
    let ahead = (paused * 10.0 + 1e-6).floor() as i64 + 3;
    seek(ahead, 0.0, "a frame decoded ahead while playing");
}

/// Where no source shows, playback shows the program's empty canvas, black, as a render
/// draws it: paused, skimming and playing through a gap, and not the first frame of the cut
/// after it.
#[test]
fn a_gap_shows_the_empty_canvas() {
    let binary = ffmpeg_binary();
    if !ffmpeg_available(&binary) {
        eprintln!("skipping playback integration test: ffmpeg is unavailable");
        return;
    }
    let directory = tempdir().expect("temporary directory");
    let source = numbered_source(&binary, directory.path(), 10, 28);
    // Gaps on frames 0 to 2 and 12 to 14, and a cut on frame 8.
    let f10 = 70_560_000_i64;
    let text = format!(
        "gauge 1\nproject name=\"Gaps\"\n\
         media m path=\"{}\" rate=10 dur=28f video=64x36\n\
         sequence s1 rate=10 size=64x36 audio=48000\n\
         \x20 world seconds=2.0\n\
         \x20   physics\n\
         \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
         \x20     media_source c1 kind=backdrop_plate media=\"m\" pos=0,0,0 q=1,0,0,0 size=1,1 start={} source_in=0 dur={}\n\
         \x20     media_source c2 kind=backdrop_plate media=\"m\" pos=0,0,0 q=1,0,0,0 size=1,1 start={} source_in={} dur={}\n\
         \x20     media_source c3 kind=backdrop_plate media=\"m\" pos=0,0,0 q=1,0,0,0 size=1,1 start={} source_in={} dur={}\n\
         \x20   output\n\
         \x20     cut cut_1 observer=cam out={} dur={} world={}\n\
         \x20     cut cut_2 observer=cam out={} dur={} world={}\n\
         \x20     cut cut_3 observer=cam out={} dur={} world={}\n",
        source.display(),
        3 * f10,
        5 * f10,
        8 * f10,
        20 * f10,
        4 * f10,
        15 * f10,
        10 * f10,
        5 * f10,
        3 * f10,
        5 * f10,
        3 * f10,
        8 * f10,
        4 * f10,
        8 * f10,
        15 * f10,
        5 * f10,
        15 * f10,
    );
    let project = gauge_lang::parse_document(&text, gauge_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    assert_eq!(
        gauge_playback::preview_plan(&project).mode,
        gauge_playback::PreviewMode::Composited
    );
    let session = PlaybackSession::open(
        project,
        PlaybackConfig::default()
            .with_audio_enabled(false)
            .with_frame_size(64, 36),
    )
    .expect("open playback session");
    let frame_of =
        |shown: &gauge_playback::PlaybackFrame| (shown.timeline_time * 10.0 + 1e-6).floor() as i64;
    let blank = |shown: &gauge_playback::PlaybackFrame| {
        (shown.width, shown.height) == (64, 36)
            && shown
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| *pixel == [0, 0, 0, 255])
    };
    // The media's frame the program shows on `frame`, or none in a gap.
    let media = |frame: i64| match frame {
        3..8 => Some(frame - 3),
        8..12 => Some(frame + 12),
        15..20 => Some(frame - 5),
        _ => None,
    };
    let shows = |shown: &gauge_playback::PlaybackFrame| (!blank(shown)).then(|| numbered(shown));

    // Paused on each frame of the gap before the first clip, then on its first frame.
    for frame in 0..4 {
        session.seek(frame as f64 / 10.0).expect("seek");
        let shown = next_frame(&session, |_| true);
        assert_eq!(
            (frame_of(&shown), shows(&shown)),
            (frame, media(frame)),
            "paused on frame {frame}"
        );
    }
    // Skimmed, and paused, in the gap between the clips.
    session.scrub(1.3).expect("skim");
    let shown = next_frame(&session, |_| true);
    assert_eq!((frame_of(&shown), shows(&shown)), (13, None), "skimmed");
    session.seek(1.4).expect("seek");
    let shown = next_frame(&session, |_| true);
    assert_eq!((frame_of(&shown), shows(&shown)), (14, None), "paused");

    // Played from the first clip on, over the cut and through the gap into the last clip.
    session.seek(0.6).expect("seek");
    next_frame(&session, |_| true);
    session.play().expect("play");
    let mut played = Vec::new();
    while played.last().is_none_or(|frame| *frame < 16) {
        let shown = next_frame(&session, |_| true);
        let frame = frame_of(&shown);
        assert_eq!(shows(&shown), media(frame), "playing frame {frame}");
        played.push(frame);
    }
    for frame in [8, 12] {
        assert!(played.contains(&frame), "{frame} was not shown: {played:?}");
    }
}

/// The pointer skimming without rest, each position asked for before the picture of the
/// last could be decoded: pictures still come while it moves, and follow it.
#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn a_skim_that_never_rests_still_shows_pictures_along_the_way() {
    let binary = ffmpeg_binary();
    if !ffmpeg_available(&binary) {
        eprintln!("skipping playback integration test: ffmpeg is unavailable");
        return;
    }
    let directory = tempdir().expect("temporary directory");
    let source = directory.path().join("source.mp4");
    // Full HD with a keyframe a second: a picture takes longer to decode than the pointer
    // takes to move on.
    let status = Command::new(&binary)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1920x1080:rate=10",
            "-t",
            "30",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-g",
            "10",
            "-pix_fmt",
            "yuv420p",
            source.to_str().expect("utf8 source path"),
        ])
        .status()
        .expect("run ffmpeg fixture");
    assert!(status.success(), "fixture ffmpeg process failed");
    let dur_fl = 300_i64 * 70_560_000;
    let text = format!(
        "gauge 1\nproject name=\"Skim on\"\n\
         media source-a path=\"{}\" rate=10 dur=300f video=1920x1080\n\
         sequence s1 rate=10 size=1920x1080 audio=48000\n\
         \x20 world seconds=30\n\
         \x20   physics\n\
         \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
         \x20     media_source clip-a kind=backdrop_plate media=\"source-a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur={dur_fl}\n\
         \x20   output\n\
         \x20     cut cut_0 observer=cam out=0 dur={dur_fl} world=0\n",
        source.display()
    );
    let project = gauge_lang::parse_document(&text, gauge_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let session = PlaybackSession::open(
        project,
        PlaybackConfig::default()
            .with_audio_enabled(false)
            .with_frame_size(1920, 1080),
    )
    .expect("open playback session");
    session.seek(1.0).expect("seek to the playhead");
    let deadline = Instant::now() + Duration::from_secs(10);
    while !matches!(
        session.next_event_timeout(Duration::from_millis(100)),
        Some(PlaybackEvent::Frame(_))
    ) {
        assert!(Instant::now() < deadline, "no frame after the first seek");
    }

    // Two seconds across the program, a position every other millisecond.
    let mut shown = Vec::new();
    for step in 0..1000 {
        session.scrub(1.0 + f64::from(step) * 0.025).expect("skim");
        std::thread::sleep(Duration::from_millis(2));
        while let Some(event) = session.try_next_event() {
            if let PlaybackEvent::Frame(frame) = event {
                shown.push(frame.timeline_time);
            }
        }
    }
    shown.dedup();
    assert!(
        shown.len() >= 5,
        "the picture stood still under a moving pointer: {shown:?}"
    );
    // A rough picture is as near the pointer as a moment's decoding from the keyframe
    // before it comes, so one may fall a little short of the last: never by as much as the
    // second between two keyframes, and over the skim the pictures go where the pointer went.
    assert!(
        shown.windows(2).all(|pair| pair[1] > pair[0] - 1.0),
        "a picture from well behind the pointer: {shown:?}"
    );
    assert!(
        shown[shown.len() - 1] - shown[0] > 10.0,
        "the pictures did not follow the pointer: {shown:?}"
    );
    assert!(
        shown.iter().all(|time| (1.0..=26.0).contains(time)),
        "a picture from where the pointer never was: {shown:?}"
    );
}

/// Playback mixes Layer-P audio_bed + Layer-E audio_op cleanly with zero preview warnings.
#[test]
fn a_moving_eq_on_a_sound_plays_exactly() {
    let text = "gauge 1\nproject name=\"Moving EQ\"\n\
         media m path=\"/nowhere/tone.wav\" rate=24 dur=1s audio=2ch@48000\n\
         sequence s1 rate=24 size=64x36 audio=48000\n\
         \x20 world seconds=1\n\
         \x20   physics\n\
         \x20     media_source a1 kind=audio_bed media=\"m\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=705600000\n\
         \x20   output\n\
         \x20     audio_op eq kind=audio.eq params=\"{\\\"lowcut_hz\\\":120}\"\n";
    let project = gauge_lang::parse_document(text, gauge_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let plan = gauge_playback::preview_plan(&project);
    assert_eq!(
        plan.mode,
        gauge_playback::PreviewMode::Composited,
        "{:#?}",
        plan.reasons
    );
    assert!(plan.reasons.is_empty(), "{:#?}", plan.reasons);
}
