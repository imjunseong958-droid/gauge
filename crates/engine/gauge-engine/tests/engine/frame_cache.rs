//! Rendering again after a small edit: only what changed is drawn, and the file comes out the same.
//! And where a render keeps what it drew when nothing names a folder.

use gauge_engine::process::ffmpeg::resolve_ffmpeg_bin;
use gauge_engine::render::{render_program, CacheFolder, RenderOptions};
use gauge_lang::{apply_script, parse_document};
use gauge_model::{Catalog, Project};
use std::path::Path;
use std::process::Command;

/// `project` rendered to `out`, keeping its frames in `frames`.
fn render(project: &Project, out: &Path, frames: &Path) {
    render_program::<fn(f64)>(
        project,
        None,
        None,
        &RenderOptions {
            output: out.to_string_lossy().into_owned(),
            frame_cache: CacheFolder::At(frames.to_owned()),
            ..RenderOptions::default()
        },
        None,
    )
    .expect("renders");
}

/// The file's frames, as FFmpeg decodes them.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn frames(path: &Path) -> Vec<u8> {
    let output = Command::new(resolve_ffmpeg_bin())
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
        .output()
        .expect("ffmpeg runs");
    assert!(output.status.success());
    output.stdout
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn rendering_again_reads_what_was_drawn() {
    let dir = tempfile::tempdir().expect("a folder");
    let folder = dir.path().join("frames");
    let source = dir.path().join("source.mp4");
    let made = Command::new(resolve_ffmpeg_bin())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg("testsrc2=s=320x180:r=24:d=1")
        .args([
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
        ])
        .arg(&source)
        .status()
        .expect("ffmpeg runs");
    assert!(made.success());
    let project = parse_document(
        &format!(
            "gauge 1\nproject name=\"t\"\nmedia m path=\"{}\" rate=24 dur=24f video=320x180\n\
             sequence s1 rate=24 size=320x180 audio=48000\n\
             \x20 world seconds=1\n\
             \x20   physics gravity=0,0,0 substeps=1\n\
             \x20     sensor cam kind=camera pos=0,0,2\n\
             \x20     media_source m1 kind=backdrop_plate media=m start=0 source_in=0 dur=705600000\n\
             \x20   output\n\
             \x20     cut c1 observer=cam out=0 dur=352800000 world=0\n\
             \x20     cut c2 observer=cam out=352800000 dur=352800000 world=352800000\n\
             \x20     optical_op g1 kind=grade.exposure start=0 dur=352800000 params=\"{{\\\"p0\\\":0.5}}\"\n\
             \x20     optical_op u1 kind=kernel.fx op=unsharp start=0 dur=352800000 params=\"{{\\\"p0\\\":0.5,\\\"p1\\\":1.0}}\"\n\
             \x20     optical_op g2 kind=grade.exposure start=352800000 dur=352800000 params=\"{{\\\"p0\\\":0.2}}\"\n\
             \x20     optical_op u2 kind=kernel.fx op=unsharp start=352800000 dur=352800000 params=\"{{\\\"p0\\\":0.5,\\\"p1\\\":1.0}}\"\n",
            source.display()
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    let (first, second, third) = (
        dir.path().join("first.mp4"),
        dir.path().join("second.mp4"),
        dir.path().join("third.mp4"),
    );
    // Every frame is drawn and kept: 24 are fewer than the writers' queue holds, so none is dropped.
    render(&project, &first, &folder);
    let stats = gauge_compose::frame_cache_stats(&folder);
    assert_eq!(
        (stats.hits, stats.writes, stats.dropped),
        (0, 24, 0),
        "{stats:?}"
    );
    render(&project, &second, &folder);
    let after = gauge_compose::frame_cache_stats(&folder);
    assert_eq!(after.hits - stats.hits, 24, "{after:?}");
    assert_eq!(after.writes, stats.writes, "{after:?}");
    assert_eq!(frames(&first), frames(&second));
    // A small edit to the second half's Layer-E optical_op draws only its 12 frames.
    let edited = apply_script(
        &project,
        Catalog::builtin(),
        "output optical_op u2 kind=kernel.fx op=unsharp start=352800000 dur=352800000 params=\"{\\\"p0\\\":0.3,\\\"p1\\\":1.0}\"",
    )
    .expect("edits")
    .project;
    render(&edited, &third, &folder);
    let last = gauge_compose::frame_cache_stats(&folder);
    assert_eq!(last.hits - after.hits, 12, "{last:?}");
    assert_eq!(last.writes - after.writes, 12, "{last:?}");
    assert_eq!(last.damaged, 0, "{last:?}");
}

/// Every variable Gauge's cache folder is found by, set to nothing, names no folder: a render keeps no
/// frames and no stretches in the folder it was started from.
#[test]
#[cfg(feature = "cli")]
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn a_cache_variable_set_to_nothing_keeps_nothing_where_a_render_starts() {
    let dir = tempfile::tempdir().expect("a folder");
    let start = dir.path().join("start");
    std::fs::create_dir(&start).expect("a folder to start in");
    let project = dir.path().join("project.gauge");
    std::fs::write(
        &project,
        "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n\
         \x20 world seconds=1\n\
         \x20   output\n\
         \x20     overlay c1 kind=solid start=0 dur=705600000 rect=0,0,1,1 style=\"{\\\"color\\\":\\\"#406080\\\"}\"\n",
    )
    .expect("writes the project");
    let output = Command::new(env!("CARGO_BIN_EXE_gauge-engine"))
        .arg("render")
        .arg(&project)
        .arg("--draft")
        .arg("--out")
        .arg(dir.path().join("out.mp4"))
        .current_dir(&start)
        .env_remove("GAUGE_FRAME_CACHE")
        .env_remove("GAUGE_SECTION_CACHE")
        .env("LOCALAPPDATA", "")
        .env("HOME", "")
        .env("XDG_CACHE_HOME", "")
        .output()
        .expect("gauge-engine runs");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let kept: Vec<_> = std::fs::read_dir(&start)
        .expect("reads the folder")
        .flatten()
        .map(|entry| entry.path())
        .collect();
    assert!(kept.is_empty(), "{kept:?}");
}
