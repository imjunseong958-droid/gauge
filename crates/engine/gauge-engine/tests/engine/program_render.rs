//! Renders `gauge-model` projects through FFmpeg and inspects the output.

use gauge_engine::process::ffmpeg::resolve_ffmpeg_bin;
use gauge_engine::render::{render_program, RenderOptions};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Project, Rate};
use std::path::Path;
use std::process::Command;

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn run(command: &mut Command) -> Vec<u8> {
    let output = command.output().expect("runs");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

/// Four seconds of a solid color with a tone.
fn source(dir: &Path, name: &str, color: &str, tone: u32) -> String {
    let path = dir.join(name);
    run(Command::new(resolve_ffmpeg_bin())
        .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
        .arg(format!("color=c={color}:s=160x90:r=24:d=4"))
        .args(["-f", "lavfi", "-i"])
        .arg(format!("sine=f={tone}:sample_rate=48000:d=4"))
        .args([
            "-ac",
            "2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            "-y",
        ])
        .arg(&path));
    path.to_string_lossy().into_owned()
}

fn project(dir: &Path, body: &str) -> Project {
    let red = source(dir, "red.mp4", "red", 440);
    let blue = source(dir, "blue.mp4", "blue", 660);
    let text = format!(
        "gauge 1\nproject name=\"render\"\n\
         media red path=\"{red}\" rate=24 dur=96f video=160x90 audio=2ch@48000\n\
         media blue path=\"{blue}\" rate=24 dur=96f video=160x90 audio=2ch@48000\n\
         {body}"
    );
    parse_document(&text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

fn render(project: &Project, sequence: Option<&str>, range: Option<(i64, i64)>, output: &Path) {
    let range = range.map(|(from, to)| (Rate::FPS_24.time_of(from), Rate::FPS_24.time_of(to)));
    render_program::<fn(f64)>(
        project,
        sequence,
        range,
        &RenderOptions {
            output: output.to_string_lossy().into_owned(),
            force_software: true,
            ..RenderOptions::default()
        },
        None,
    )
    .expect("renders");
}

/// Video frames and audio duration of a file.
fn probe(path: &Path) -> (u64, f64) {
    let frames = run(Command::new("ffprobe")
        .args(["-v", "error", "-count_frames", "-select_streams", "v:0"])
        .args(["-show_entries", "stream=nb_read_frames", "-of", "csv=p=0"])
        .arg(path));
    let audio = run(Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "a:0"])
        .args(["-show_entries", "stream=duration", "-of", "csv=p=0"])
        .arg(path));
    (
        String::from_utf8_lossy(&frames)
            .trim()
            .parse()
            .expect("frame count"),
        String::from_utf8_lossy(&audio)
            .trim()
            .parse()
            .expect("audio duration"),
    )
}

/// How loud the sound of `[from, to)` seconds is: its RMS.
fn loudness(path: &Path, from: f64, to: f64) -> f64 {
    let raw = run(Command::new(resolve_ffmpeg_bin())
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-ss", &from.to_string(), "-t", &(to - from).to_string()])
        .args(["-map", "0:a", "-c:a", "pcm_f32le", "-f", "f32le", "-"]));
    let samples: Vec<f64> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f64::from(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])))
        .collect();
    (samples.iter().map(|sample| sample * sample).sum::<f64>() / samples.len().max(1) as f64).sqrt()
}

/// The RGB color at the center of frame `index`.
fn pixel(path: &Path, index: u32) -> [u8; 3] {
    let raw = run(Command::new(resolve_ffmpeg_bin())
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .arg("-vf")
        .arg(format!("select=eq(n\\,{index}),scale=160:90"))
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]));
    let at = (45 * 160 + 80) * 3;
    [raw[at], raw[at + 1], raw[at + 2]]
}

fn is(color: [u8; 3], expected: [u8; 3]) -> bool {
    color
        .iter()
        .zip(expected)
        .all(|(value, want)| value.abs_diff(want) < 40)
}

#[test]
fn cuts_transitions_and_ranges_render_frame_exact() {
    let dir = tempfile::tempdir().unwrap();
    // 24 fps: 12f = 352_800_000, 48f = 1_411_200_000, 72f = 2_116_800_000, 84f = 2_469_600_000, 96f = 2_822_400_000.
    // Disjoint world-time spans let the centered 12-frame dissolve at out=48f blend red and blue.
    let project = project(
        dir.path(),
        "sequence s1 rate=24 size=160x90 audio=48000\n\
         \x20 world seconds=4\n\
         \x20   physics gravity=0,0,0 substeps=1\n\
         \x20     sensor cam kind=camera pos=0,0,2\n\
         \x20     media_source red_v kind=backdrop_plate media=red start=0 source_in=352800000 dur=2116800000\n\
         \x20     media_source blue_v kind=backdrop_plate media=blue start=2116800000 source_in=352800000 dur=2116800000\n\
         \x20     media_source a1 kind=audio_bed media=red start=0 source_in=352800000 dur=1411200000\n\
         \x20     media_source a2 kind=audio_bed media=blue start=1411200000 source_in=352800000 dur=1411200000\n\
         \x20   output\n\
         \x20     cut c1 observer=cam out=0 dur=1411200000 world=0\n\
         \x20     cut c2 observer=cam out=1411200000 dur=1411200000 world=2469600000 transition=transition.dissolve trans_dur=352800000\n",
    );
    let output = dir.path().join("full.mp4");
    render(&project, None, None, &output);
    let (frames, audio) = probe(&output);
    assert_eq!(frames, 96);
    assert!((audio - 4.0).abs() < 0.05, "audio lasts {audio}");
    assert!(
        is(pixel(&output, 12), [255, 0, 0]),
        "{:?}",
        pixel(&output, 12)
    );
    assert!(
        is(pixel(&output, 80), [0, 0, 255]),
        "{:?}",
        pixel(&output, 80)
    );
    let middle = pixel(&output, 48);
    assert!(
        middle[0] > 60 && middle[2] > 60,
        "the dissolve mixes both cuts at the seam: {middle:?}"
    );
    // One tone plays before the cut and the other after it, not both at once.
    let (before, after) = (loudness(&output, 0.5, 1.5), loudness(&output, 2.5, 3.5));
    assert!(before > 0.05 && before < 0.1, "before the cut: {before}");
    assert!(after > 0.05 && after < 0.1, "after the cut: {after}");

    let ranged = dir.path().join("range.mp4");
    render(&project, None, Some((42, 66)), &ranged);
    let (frames, audio) = probe(&ranged);
    assert_eq!(frames, 24);
    assert!((audio - 1.0).abs() < 0.05, "audio lasts {audio}");
    let middle = pixel(&ranged, 6);
    assert!(middle[0] > 60 && middle[2] > 60, "{middle:?}");

    // A range from after the cut hears the incoming bed whole.
    let after = dir.path().join("after.mp4");
    render(&project, None, Some((60, 96)), &after);
    let (frames, audio) = probe(&after);
    assert_eq!(frames, 36);
    assert!((audio - 1.5).abs() < 0.05, "audio lasts {audio}");
    let heard = loudness(&after, 0.0, 1.5);
    assert!(heard > 0.05 && heard < 0.1, "after the cut: {heard}");
}

/// The streams of a file, each as `type,codec,sample rate,channels`.
fn streams(path: &Path) -> Vec<String> {
    let listed = run(Command::new("ffprobe")
        .args(["-v", "error", "-show_entries"])
        .args(["stream=codec_type,codec_name,sample_rate,channels"])
        .args(["-of", "csv=p=0"])
        .arg(path));
    String::from_utf8_lossy(&listed)
        .lines()
        .map(|line| line.trim().to_owned())
        .filter(|line| !line.is_empty())
        .collect()
}

#[test]
fn the_sound_alone_is_what_a_draft_of_the_range_carries() {
    let dir = tempfile::tempdir().unwrap();
    // A tone from one second to three, under a picture that runs all four.
    let project = project(
        dir.path(),
        "sequence s1 rate=24 size=160x90 audio=48000\n\
         \x20 world seconds=4\n\
         \x20   physics gravity=0,0,0 substeps=1\n\
         \x20     media_source c1 kind=backdrop_plate media=red start=0 source_in=0 dur=2822400000\n\
         \x20     media_source a1 kind=audio_bed media=blue start=705600000 source_in=352800000 dur=1411200000\n",
    );
    let range = (Rate::FPS_24.time_of(12), Rate::FPS_24.time_of(84));
    let draft = dir.path().join("draft.mp4");
    render_program::<fn(f64)>(
        &project,
        None,
        Some(range),
        &RenderOptions {
            output: draft.to_string_lossy().into_owned(),
            draft: true,
            force_software: true,
            ..RenderOptions::default()
        },
        None,
    )
    .expect("renders");
    let sound = dir.path().join("sound.wav");
    gauge_engine::render::render_sound(
        &project,
        None,
        Some(range),
        16_000,
        &sound,
        &gauge_engine::CancellationToken::new(),
    )
    .expect("mixes");

    // One stream, the sound, as a transcriber reads it: no picture.
    assert_eq!(streams(&sound), ["pcm_s16le,audio,16000,1"]);
    let bytes = std::fs::metadata(&sound).unwrap().len();
    assert!(
        (96_000..96_200).contains(&bytes),
        "three seconds of 16-bit mono at 16 kHz, and a header: {bytes}"
    );
    // The tone starts and stops where the draft's does, as loud.
    for (from, to) in [(0.0, 0.45), (0.55, 2.45), (2.55, 3.0)] {
        let (mixed, drafted) = (loudness(&sound, from, to), loudness(&draft, from, to));
        assert!(
            (mixed - drafted).abs() < 0.005,
            "{from}..{to}: {mixed} alone, {drafted} in the draft"
        );
        assert_eq!(
            mixed > 0.05,
            from > 0.5 && to < 2.5,
            "{from}..{to}: {mixed}"
        );
    }
}

#[test]
fn overlays_plates_and_burn_in_subtitles_render() {
    let dir = tempfile::tempdir().unwrap();
    let project = project(
        dir.path(),
        "sequence main rate=24 size=160x90 audio=48000\n\
         \x20 world seconds=3\n\
         \x20   physics gravity=0,0,0 substeps=1\n\
         \x20     media_source p_blue kind=backdrop_plate media=blue start=705600000 source_in=0 dur=705600000\n\
         \x20     media_source p_red kind=backdrop_plate media=red start=1411200000 source_in=0 dur=705600000\n\
         \x20   output\n\
         \x20     overlay bg kind=solid stage=pre_grade start=0 dur=705600000 rect=0,0,1,1 style=\"{\\\"color\\\":\\\"#00ff00\\\"}\"\n\
         \x20     overlay t1 kind=title start=0 dur=705600000 rect=0.2,0.2,0.6,0.6 text=\"Cut\" style=\"{\\\"color\\\":\\\"#ffffff\\\",\\\"size\\\":\\\"0.5\\\"}\"\n\
         \x20     overlay cap kind=subtitle stage=burn_in start=1411200000 dur=705600000 rect=0,0.8,1,0.15 text=\"Hello\"\n",
    );
    let output = dir.path().join("generated.mp4");
    render(&project, Some("main"), None, &output);
    let (frames, _) = probe(&output);
    assert_eq!(frames, 72);
    // A title's background is transparent, so the solid shows at its corner.
    let corner = {
        let raw = run(Command::new(resolve_ffmpeg_bin())
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(&output)
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]));
        [raw[0], raw[1], raw[2]]
    };
    assert!(is(corner, [0, 255, 0]), "{corner:?}");
    assert!(
        is(pixel(&output, 30), [0, 0, 255]),
        "{:?}",
        pixel(&output, 30)
    );
    assert!(
        is(pixel(&output, 60), [255, 0, 0]),
        "{:?}",
        pixel(&output, 60)
    );
}

#[test]
fn a_shifted_cut_rect_shows_its_region_between_full_frames() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("halves.mp4");
    run(Command::new(resolve_ffmpeg_bin())
        .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
        .arg("color=c=red:s=160x90:r=24:d=3,drawbox=x=80:y=0:w=80:h=90:color=blue:t=fill")
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-y"])
        .arg(&path));
    // During frames 24..48, cut c2 zooms to the right (blue) half via a closer offset camera on
    // a 3D video_screen or a Layer-E optical crop kernel sampling the right half [0.5, 1.0].
    let text = format!(
        "gauge 1\nproject name=\"crop\"\n\
         media m path=\"{}\" rate=24 dur=72f video=160x90\n\
         sequence s1 rate=24 size=160x90 audio=48000\n\
         \x20 world seconds=3\n\
         \x20   physics gravity=0,0,0 substeps=1\n\
         \x20     media_source plate kind=backdrop_plate media=m start=0 source_in=0 dur=2116800000\n\
         \x20   output\n\
         \x20     optical_op crop kind=kernel.fx start=705600000 dur=705600000 code=\"sample(color, vec2(0.5 + uv.x * 0.5, uv.y))\"\n",
        path.display()
    );
    let project = parse_document(&text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let output = dir.path().join("cropped.mp4");
    render(&project, None, None, &output);
    // Left of center: red in the full frame, blue in the right-half crop.
    let left_of_center = |index: u32| {
        let raw = run(Command::new(resolve_ffmpeg_bin())
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(&output)
            .arg("-vf")
            .arg(format!("select=eq(n\\,{index})"))
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]));
        let at = (45 * 160 + 60) * 3;
        [raw[at], raw[at + 1], raw[at + 2]]
    };
    for (frame, expected) in [(12, [255, 0, 0]), (36, [0, 0, 255]), (60, [255, 0, 0])] {
        let color = left_of_center(frame);
        assert!(is(color, expected), "frame {frame}: {color:?}");
    }
}

#[test]
fn raster_effects_follow_their_keyframes() {
    use gauge_model::{Interp, Keyframe, Param, Value};
    let dir = tempfile::tempdir().unwrap();
    let mut project = project(
        dir.path(),
        "sequence s1 rate=24 size=160x90 audio=48000\n\
         \x20 world seconds=2\n\
         \x20   physics gravity=0,0,0 substeps=1\n\
         \x20     media_source plate kind=backdrop_plate media=red start=0 source_in=0 dur=1411200000\n\
         \x20   output\n\
         \x20     optical_op fade kind=kernel.fx start=0 dur=1411200000 code=\"vec4(vec3(p0), color.w)\"\n",
    );
    let op = &mut project.sequences[0]
        .world
        .as_mut()
        .unwrap()
        .output
        .as_mut()
        .unwrap()
        .optical_ops[0];
    op.typed_params.insert(
        "p0".to_owned(),
        Param::Animated(vec![
            Keyframe {
                at: Rate::FPS_24.time_of(0),
                value: Value::Number(1.0),
                interp: Interp::Linear,
            },
            Keyframe {
                at: Rate::FPS_24.time_of(47),
                value: Value::Number(0.0),
                interp: Interp::Linear,
            },
        ]),
    );
    let output = dir.path().join("lightened.mp4");
    let options = RenderOptions {
        output: output.to_string_lossy().into_owned(),
        force_software: true,
        project_dir: Some(dir.path().to_path_buf()),
        ..RenderOptions::default()
    };
    render_program::<fn(f64)>(&project, None, None, &options, None).expect("renders");
    // Animated p0 goes from white at frame 0 to black at frame 47.
    assert!(
        is(pixel(&output, 0), [255, 255, 255]),
        "{:?}",
        pixel(&output, 0)
    );
    assert!(
        is(pixel(&output, 47), [0, 0, 0]),
        "{:?}",
        pixel(&output, 47)
    );
}

#[test]
fn transparency_from_raster_effects_shows_the_cut_layer_below() {
    let dir = tempfile::tempdir().unwrap();
    let black = source(dir.path(), "black.mp4", "black", 330);
    let mut project = project(
        dir.path(),
        &format!(
            "media black path=\"{black}\" rate=24 dur=96f video=160x90 audio=2ch@48000\n\
             sequence s1 rate=24 size=160x90 audio=48000\n\
             \x20 world seconds=1\n\
             \x20   physics gravity=0,0,0 substeps=1\n\
             \x20     sensor cam kind=camera pos=0,0,2\n\
             \x20     media_source r_plate kind=backdrop_plate media=red start=0 source_in=0 dur=705600000\n\
             \x20     media_source b_plate kind=backdrop_plate media=black start=705600000 source_in=0 dur=705600000\n\
             \x20   output\n\
             \x20     cut base observer=cam out=0 dur=705600000 world=0 layer=0\n\
             \x20     cut top observer=cam out=0 dur=705600000 world=705600000 layer=1\n"
        ),
    );
    // Attach unmult optical op on the top cut layer so black keys to transparent.
    project.sequences[0]
        .world
        .as_mut()
        .unwrap()
        .output
        .as_mut()
        .unwrap()
        .cuts[1]
        .optical_ops
        .push(gauge_model::world::OutputKernelOp {
            id: "unmult".into(),
            kind: "kernel.fx".into(),
            code: Some("vec4(color.xyz, max(color.x, max(color.y, color.z)))".into()),
            ..gauge_model::world::OutputKernelOp::default()
        });
    let output = dir.path().join("keyed.mp4");
    let options = RenderOptions {
        output: output.to_string_lossy().into_owned(),
        force_software: true,
        project_dir: Some(dir.path().to_path_buf()),
        ..RenderOptions::default()
    };
    render_program::<fn(f64)>(&project, None, None, &options, None).expect("renders");
    // Unmult kernel keys black out on layer 1, so the red cut beneath on layer 0 shows through.
    assert!(
        is(pixel(&output, 12), [255, 0, 0]),
        "{:?}",
        pixel(&output, 12)
    );
}

/// The RGB color at pixel (`x`, 45) of frame `index`.
fn pixel_at(path: &Path, index: u32, x: usize) -> [u8; 3] {
    let raw = run(Command::new(resolve_ffmpeg_bin())
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .arg("-vf")
        .arg(format!("select=eq(n\\,{index}),scale=160:90"))
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]));
    let at = (45 * 160 + x) * 3;
    [raw[at], raw[at + 1], raw[at + 2]]
}

#[test]
fn transitions_render_from_one_cut_to_the_next() {
    let dir = tempfile::tempdir().unwrap();
    // 24 fps: 12f = 352_800_000, 24f = 705_600_000, 48f = 1_411_200_000, 72f = 2_116_800_000.
    let project = project(
        dir.path(),
        "sequence s1 rate=24 size=160x90 audio=48000\n\
         \x20 world seconds=2\n\
         \x20   physics gravity=0,0,0 substeps=1\n\
         \x20     sensor cam kind=camera pos=0,0,2\n\
         \x20     media_source red_v kind=backdrop_plate media=red start=0 source_in=0 dur=1411200000\n\
         \x20     media_source blue_v kind=backdrop_plate media=blue start=1411200000 source_in=0 dur=1411200000\n\
         \x20   output\n\
         \x20     cut c1 observer=cam out=0 dur=705600000 world=0\n\
         \x20     cut c2 observer=cam out=705600000 dur=705600000 world=1764000000 transition=transition.wipe trans_dur=352800000\n",
    );
    let output = dir.path().join("wipe.mp4");
    let options = RenderOptions {
        output: output.to_string_lossy().into_owned(),
        force_software: true,
        project_dir: Some(dir.path().to_path_buf()),
        ..RenderOptions::default()
    };
    render_program::<fn(f64)>(&project, None, None, &options, None).expect("renders");
    let red = [255, 0, 0];
    let blue = [0, 0, 255];
    assert!(
        is(pixel_at(&output, 16, 80), red),
        "{:?}",
        pixel_at(&output, 16, 80)
    );
    assert!(
        is(pixel_at(&output, 31, 80), blue),
        "{:?}",
        pixel_at(&output, 31, 80)
    );
    // Halfway, the wipe has crossed half the picture.
    let (left, right) = (pixel_at(&output, 24, 10), pixel_at(&output, 24, 150));
    assert!(
        (is(left, red) && is(right, blue)) || (is(left, blue) && is(right, red)),
        "{left:?} {right:?}"
    );
}

#[test]
fn titles_solids_and_plates_take_optical_ops() {
    let dir = tempfile::tempdir().unwrap();
    let project = project(
        dir.path(),
        "sequence s1 rate=24 size=160x90 audio=48000\n\
         \x20 world seconds=3\n\
         \x20   physics gravity=0,0,0 substeps=1\n\
         \x20     media_source r1 kind=backdrop_plate media=red start=0 source_in=0 dur=1411200000\n\
         \x20   output\n\
         \x20     optical_op inv1 kind=kernel.fx start=0 dur=705600000 code=\"vec4(vec3(color.w) - color.xyz, color.w)\"\n\
         \x20     overlay t1 kind=title start=705600000 dur=705600000 rect=0.25,0.2,0.5,0.6 text=\"Hi\" style=\"{\\\"color\\\":\\\"#ffffff\\\",\\\"size\\\":\\\"0.5\\\"}\"\n\
         \x20     overlay g1 kind=solid stage=pre_grade start=1411200000 dur=705600000 rect=0,0,1,1 style=\"{\\\"color\\\":\\\"#ff0000\\\"}\"\n\
         \x20     optical_op inv2 kind=kernel.fx start=1411200000 dur=705600000 code=\"vec4(vec3(color.w) - color.xyz, color.w)\"\n",
    );
    let output = dir.path().join("generated.mp4");
    let options = RenderOptions {
        output: output.to_string_lossy().into_owned(),
        force_software: true,
        project_dir: Some(dir.path().to_path_buf()),
        ..RenderOptions::default()
    };
    render_program::<fn(f64)>(&project, None, None, &options, None).expect("renders");
    let cyan = [0, 255, 255];
    // The red plate, inverted by Layer-E optical_op.
    assert!(
        is(pixel_at(&output, 12, 80), cyan),
        "{:?}",
        pixel_at(&output, 12, 80)
    );
    // The title overlay keeps its transparency: red plate shows around it.
    assert!(
        is(pixel_at(&output, 36, 3), [255, 0, 0]),
        "{:?}",
        pixel_at(&output, 36, 3)
    );
    // The red pre_grade solid overlay, inverted by Layer-E optical_op.
    assert!(
        is(pixel_at(&output, 60, 80), cyan),
        "{:?}",
        pixel_at(&output, 60, 80)
    );
}

#[test]
#[cfg(feature = "cli")]
#[expect(
    clippy::disallowed_methods,
    reason = "integration test invokes gauge-engine binary directly and checks its output"
)]
fn gauge_engine_encoders_auto_detects_without_stdin_and_bounds_hanging_probes() {
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    // 1. Bare `gauge-engine encoders` with closed stdin auto-detects instead of returning empty.
    let started = Instant::now();
    let auto = Command::new(env!("CARGO_BIN_EXE_gauge-engine"))
        .arg("encoders")
        .stdin(Stdio::null())
        .output()
        .expect("gauge-engine encoders runs");
    assert!(
        auto.status.success(),
        "{}",
        String::from_utf8_lossy(&auto.stderr)
    );
    assert!(started.elapsed() < Duration::from_secs(10));
    let parsed: serde_json::Value = serde_json::from_slice(&auto.stdout).expect("valid JSON");
    assert!(
        !parsed["raw"].as_str().unwrap_or_default().is_empty(),
        "expected non-empty ffmpeg -encoders listing on auto-detect"
    );

    // 2. Hanging hardware/VAAPI probes and hanging `-encoders` listings time out cleanly.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().expect("tempdir");

        // Fake ffmpeg: lists QSV/AMF quickly, hangs on hardware encode probe.
        let hanging_probe = dir.path().join("fake-ffmpeg-hang-probe");
        std::fs::write(
            &hanging_probe,
            "#!/bin/sh\ncase \"$*\" in\n  *-version*) echo 'ffmpeg version fake'; exit 0 ;;\n  *-encoders*) echo ' V....D h264_qsv QSV'; echo ' V....D h264_amf AMF'; exit 0 ;;\n  *) sleep 30 ;;\nesac\n",
        )
        .expect("write fake ffmpeg");
        std::fs::set_permissions(&hanging_probe, std::fs::Permissions::from_mode(0o755))
            .expect("chmod");

        let started = Instant::now();
        let probed = Command::new(env!("CARGO_BIN_EXE_gauge-engine"))
            .args(["encoders", "--probe", "--timeout-ms", "200"])
            .env("GAUGE_FFMPEG", &hanging_probe)
            .stdin(Stdio::null())
            .output()
            .expect("gauge-engine encoders --probe runs");
        assert!(
            probed.status.success(),
            "{}",
            String::from_utf8_lossy(&probed.stderr)
        );
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "parallel hanging probes should time out near 200ms, took {:?}",
            started.elapsed()
        );
        let payload: serde_json::Value =
            serde_json::from_slice(&probed.stdout).expect("valid JSON");
        for name in ["h264_qsv", "h264_amf"] {
            let entry = payload["encoders"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["encoder"] == name)
                .unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!(entry["available"], false, "{entry}");
            assert!(
                entry["reason"]
                    .as_str()
                    .is_some_and(|r| r.contains("timed out")),
                "expected timeout reason for {name}, got {entry}"
            );
        }

        // Fake ffmpeg: hangs during `-encoders` listing itself.
        let hanging_list = dir.path().join("fake-ffmpeg-hang-list");
        std::fs::write(
            &hanging_list,
            "#!/bin/sh\ncase \"$*\" in\n  *-version*) echo 'ffmpeg version fake'; exit 0 ;;\n  *) sleep 30 ;;\nesac\n",
        )
        .expect("write fake ffmpeg");
        std::fs::set_permissions(&hanging_list, std::fs::Permissions::from_mode(0o755))
            .expect("chmod");

        let started = Instant::now();
        let listed = Command::new(env!("CARGO_BIN_EXE_gauge-engine"))
            .args(["encoders", "--detect", "--timeout-ms", "200"])
            .env("GAUGE_FFMPEG", &hanging_list)
            .stdin(Stdio::null())
            .output()
            .expect("gauge-engine encoders --detect runs");
        assert!(
            !listed.status.success(),
            "expected timed-out listing to exit non-zero"
        );
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "hanging listing took {:?}",
            started.elapsed()
        );
        let stderr = String::from_utf8_lossy(&listed.stderr);
        assert!(stderr.contains("timed out"), "stderr={stderr}");
    }
}
