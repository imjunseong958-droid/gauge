//! Who draws what the catalog offers: every video effect, generator, and transition in the
//! catalog, plus every `kernel.fx@1` operator and stdlib transition, asked of `why_on_cpu`.
//!
//! `GAUGE_GPU=software cargo test -p gauge-compose --test compose -- catalog_cost:: --nocapture`
//! runs with Mesa's llvmpipe, as CI runs it; with no GPU at all it says so and passes.

use gauge_compose::{Accel, ComposeOptions, Compositor};
use gauge_kernel::stdlib::{self, StdlibKind};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Domain, FxKind, Rate};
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

const CLIP: &str = "  track V1 video\n    clip c1 media=m src=0f at=0f dur=24f\n";
const CUT: &str = "  track V1 video\n    clip c1 media=m src=0f at=0f dur=12f\n    clip c2 media=m src=6f at=12f dur=12f\n";

#[test]
fn what_the_catalog_sends_to_the_cpu() {
    let dir = tempfile::tempdir().expect("a folder");
    let media = format!(
        "gauge 1\nproject name=\"t\"\nmedia m path=\"{}\" rate=24 dur=24f video=320x180\nsequence s1 rate=24 size=640x360 audio=48000\n",
        footage(dir.path())
    );
    let probe = why(
        &media,
        &format!("{CLIP}      fx kernel.fx@1 stdlib=\"grade.basic\" p0=0.3\n"),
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
    let catalog = Catalog::builtin();
    let mut on_cpu: BTreeMap<String, String> = BTreeMap::new();
    let mut unread = Vec::new();
    for def in catalog.all().filter(|def| def.domain == Domain::Video) {
        let id = format!("{}@{}", def.id, def.version);
        let body = match def.kind {
            FxKind::Effect if def.id.as_str() == "shape.outline" => format!(
                "  track V1 video\n    clip g1 gen=shape@1 at=0f dur=24f\n      set kind=ellipse width=0.6 height=0.9 fill=#ff8000\n      fx {id}\n"
            ),
            FxKind::Effect => format!("{CLIP}      fx {id}\n"),
            FxKind::Transition => format!("{CUT}    transition t1 from=c1 to=c2 fx={id} dur=12f\n"),
            FxKind::Generator => format!("  track V1 video\n    clip g1 gen={id} at=0f dur=24f\n"),
        };
        match why(&media, &body) {
            Ok(why) if why.is_empty() => {}
            Ok(why) => {
                on_cpu.insert(def.id.to_string(), why.join("; "));
            }
            Err(error) => unread.push(format!("{id}: {error}")),
        }
    }
    // Every `kernel.fx@1` operator must stay on GPU.
    for (label, line) in [
        ("kernel.fx:map", "fx kernel.fx@1 stdlib=\"grade.filmic\""),
        ("kernel.fx:blur", "fx kernel.fx@1 op=blur p0=8"),
        (
            "kernel.fx:unsharp",
            "fx kernel.fx@1 op=unsharp p0=1.2 p1=2.0",
        ),
        (
            "kernel.fx:bloom",
            "fx kernel.fx@1 op=bloom p0=0.8 p2=0.8 p3=20",
        ),
        ("kernel.fx:bokeh", "fx kernel.fx@1 op=bokeh p0=6 p1=6"),
        (
            "kernel.fx:sdf_outline",
            "fx kernel.fx@1 op=sdf_outline p0=4 c0=#ffffff",
        ),
    ] {
        match why(&media, &format!("{CLIP}      {line}\n")) {
            Ok(why) if why.is_empty() => {}
            Ok(why) => {
                on_cpu.insert(label.to_owned(), why.join("; "));
            }
            Err(error) => unread.push(format!("{label}: {error}")),
        }
    }
    // `kernel.fx@1 op=surface` on a 3D `gen=mesh@1` clip must also stay 100% on GPU.
    let surface_body = "  track V1 video\n    clip m1 gen=mesh@1 at=0f dur=24f\n      set kind=sphere color=#c08060\n      fx kernel.fx@1 op=surface stdlib=\"surface.curvature_cavity\"\n";
    match why(&media, surface_body) {
        Ok(why) if why.is_empty() => {}
        Ok(why) => {
            on_cpu.insert("kernel.fx:surface".to_owned(), why.join("; "));
        }
        Err(error) => unread.push(format!("kernel.fx:surface: {error}")),
    }
    // Every stdlib transition must stay on GPU.
    for entry in stdlib::ALL
        .iter()
        .filter(|e| e.kind == StdlibKind::Transition)
    {
        let body = format!(
            "{CUT}    transition t1 from=c1 to=c2 fx=kernel.transition@1 dur=12f stdlib=\"{}\"\n",
            entry.id
        );
        match why(&media, &body) {
            Ok(why) if why.is_empty() => {}
            Ok(why) => {
                on_cpu.insert(entry.id.to_owned(), why.join("; "));
            }
            Err(error) => unread.push(format!("{}: {error}", entry.id)),
        }
    }
    let video = catalog
        .all()
        .filter(|def| def.domain == Domain::Video)
        .count();
    println!(
        "{} of {video} video catalog entries (+ kernel ops & transitions) send a frame to the CPU:",
        on_cpu.len()
    );
    for (id, why) in &on_cpu {
        println!("  {id}: {why}");
    }
    assert!(unread.is_empty(), "{}", unread.join("\n"));
    assert!(on_cpu.is_empty(), "sent to CPU: {on_cpu:?}");
}
