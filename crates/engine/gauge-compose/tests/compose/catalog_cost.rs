//! Who draws what Layer-E optical kernels and transitions offer: asked of `why_on_cpu`.
//!
//! `GAUGE_GPU=software cargo test -p gauge-compose --test compose -- catalog_cost:: --nocapture`
//! runs with Mesa's llvmpipe, as CI runs it; with no GPU at all it says so and passes.

use gauge_compose::{Accel, ComposeOptions, Compositor};
use gauge_kernel::stdlib::{self, StdlibKind};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn footage(dir: &Path) -> String {
    let path = dir.join("footage.mp4");
    let output =
        Command::new(std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned()))
            .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi"])
            .args(["-i", "testsrc2=s=320x180:r=24:d=1"])
            .args(["-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p"])
            .arg(&path)
            .output()
            .expect("ffmpeg runs");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    path.display().to_string()
}

/// Why the CPU draws the middle of `body`, after `media`; none where the GPU does.
fn why(media: &str, body: &str) -> Result<Vec<String>, String> {
    let document = format!("{media}{body}");
    let project = parse_document(&document, Catalog::builtin())
        .map_err(|errors| format!("{errors:?}"))?
        .project;
    let compositor = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Always,
            ..ComposeOptions::default()
        },
    )
    .map_err(|error| error.to_string())?;
    Ok(compositor.why_on_cpu(Rate::FPS_24.time_of(11), 1.0))
}

fn layer_pe_op(op_line: &str) -> String {
    format!(
        "  world frame=metric_y_up seconds=1\n\
         \x20   physics\n\
         \x20     media_source bg kind=backdrop_plate media=m start=0 dur=705600000\n\
         \x20   output\n\
         \x20     cut c1 observer=cam_main out=0 dur=705600000 world=0\n\
         \x20     {op_line}\n"
    )
}

fn layer_pe_transition(stdlib_id: &str) -> String {
    format!(
        "  world frame=metric_y_up seconds=1\n\
         \x20   physics\n\
         \x20     media_source bg kind=backdrop_plate media=m start=0 dur=705600000\n\
         \x20   output\n\
         \x20     cut c1 observer=cam_a out=0 dur=352800000 world=0\n\
         \x20     cut c2 observer=cam_b out=352800000 dur=352800000 world=176400000 transition={stdlib_id} trans_dur=352800000\n"
    )
}

#[test]
fn what_the_catalog_sends_to_the_cpu() {
    let dir = tempfile::tempdir().expect("a folder");
    let media = format!(
        "gauge 1\nproject name=\"t\"\nmedia m path=\"{}\" rate=24 dur=24f video=320x180\nsequence s1 rate=24 size=640x360 audio=48000\n",
        footage(dir.path())
    );
    let probe = why(
        &media,
        &layer_pe_op("optical_op g1 kind=kernel.fx op=map start=0 dur=705600000"),
    )
    .expect("a frame");
    if probe.iter().any(|line| line == "no GPU on this machine") {
        // Asked for llvmpipe, as CI is, a missing driver is a failure, not a pass.
        let software = std::env::var_os("GAUGE_GPU").is_some_and(|value| value == "software");
        assert!(
            !software,
            "GAUGE_GPU=software, but no GPU or software driver was found"
        );
        eprintln!("no GPU on this machine");
        return;
    }
    let mut on_cpu: BTreeMap<String, String> = BTreeMap::new();
    let mut unread = Vec::new();
    // Every `kernel.fx@1` operator must stay on GPU.
    for (label, line) in [
        (
            "kernel.fx:map",
            "optical_op g1 kind=kernel.fx op=map start=0 dur=705600000",
        ),
        (
            "kernel.fx:blur",
            "optical_op g1 kind=kernel.fx op=blur start=0 dur=705600000",
        ),
        (
            "kernel.fx:unsharp",
            "optical_op g1 kind=kernel.fx op=unsharp start=0 dur=705600000",
        ),
        (
            "kernel.fx:bloom",
            "optical_op g1 kind=kernel.fx op=bloom start=0 dur=705600000",
        ),
        (
            "kernel.fx:bokeh",
            "optical_op g1 kind=kernel.fx op=bokeh start=0 dur=705600000",
        ),
        (
            "kernel.fx:sdf_outline",
            "optical_op g1 kind=kernel.fx op=sdf_outline start=0 dur=705600000",
        ),
    ] {
        match why(&media, &layer_pe_op(line)) {
            Ok(why) if why.is_empty() => {}
            Ok(why) => {
                on_cpu.insert(label.to_owned(), why.join("; "));
            }
            Err(error) => unread.push(format!("{label}: {error}")),
        }
    }
    // Every stdlib transition must stay on GPU.
    for entry in stdlib::ALL
        .iter()
        .filter(|e| e.kind == StdlibKind::Transition)
    {
        match why(&media, &layer_pe_transition(entry.id)) {
            Ok(why) if why.is_empty() => {}
            Ok(why) => {
                on_cpu.insert(entry.id.to_owned(), why.join("; "));
            }
            Err(error) => unread.push(format!("{}: {error}", entry.id)),
        }
    }
    println!(
        "{} Layer-E optical ops & transitions send a frame to the CPU:",
        on_cpu.len()
    );
    for (id, why) in &on_cpu {
        println!("  {id:26} {why}");
    }
    assert!(unread.is_empty(), "{unread:#?}");
    assert!(on_cpu.is_empty(), "{on_cpu:#?}");
}
