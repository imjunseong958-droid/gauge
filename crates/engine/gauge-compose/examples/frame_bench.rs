//! How long the compositor takes to draw a frame, on footage it decodes.
//!
//! ```text
//! ffmpeg -f lavfi -i testsrc2=s=3840x2160:r=24:d=4 -pix_fmt yuv420p clip.mp4
//! cargo run --release -p gauge-compose --example frame_bench -- clip.mp4 [scene] [second.mp4]
//! ```
//!
//! `transition` as the scene draws each stdlib transition kernel between the two clips, and
//! `transition transition.dissolve,transition.radial_wave` just those. No number comes out of a
//! scene until its footage has decoded and its frames differ: a clip gone from a temporary folder
//! draws the same frame fast.

use gauge_compose::{Accel, ComposeOptions, Compositor};
use gauge_kernel::stdlib::{self, StdlibKind};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};
use std::time::Instant;

/// Frames drawn of each scene; the first is left out of the median.
const FRAMES: i64 = 9;

const SCENES: &[(&str, &str)] = &[
    // Decoding alone: what no drawing can go below.
    ("plain", ""),
    ("placed", "      set scale=0.9\n"),
    ("grade basic", "      fx kernel.fx@1 stdlib=\"grade.basic\" p0=0.3 p1=1.1 p2=1.15\n"),
    ("grade filmic", "      fx kernel.fx@1 stdlib=\"grade.filmic\" p0=0.4 p1=1.15 p2=1.05\n"),
    ("grade cdl", "      fx kernel.fx@1 stdlib=\"grade.cdl\" p0=1.05 p1=1.0 p2=0.95 p6=1.05 p7=1.1\n"),
    ("grade grain", "      fx kernel.fx@1 stdlib=\"grade.film_grain\" p0=0.05 p1=1.5 p2=0.6\n"),
    (
        "fused 3-stage",
        "      fx kernel.fx@1 stdlib=\"grade.basic\" p0=0.2 p1=1.1 p2=1.1\n      fx kernel.fx@1 stdlib=\"grade.teal_orange\" p0=0.55\n      fx kernel.fx@1 stdlib=\"grade.vignette\" p0=0.45 p1=0.5\n",
    ),
    (
        "fused at mix=0",
        "      fx kernel.fx@1 stdlib=\"grade.basic\" p0=0.2 mix=0\n      fx kernel.fx@1 stdlib=\"grade.teal_orange\" p0=0.55 mix=0\n      fx kernel.fx@1 stdlib=\"grade.vignette\" p0=0.45 mix=0\n",
    ),
    ("blur 40", "      fx kernel.fx@1 op=blur p0=40\n"),
    ("unsharp", "      fx kernel.fx@1 op=unsharp p0=1.0 p1=3.0\n"),
    ("bloom", "      fx kernel.fx@1 op=bloom p0=0.8 p1=0.4 p2=0.9 p3=28 p4=0.5\n"),
    ("bokeh", "      fx kernel.fx@1 op=bokeh p0=8 p1=6 p2=15\n"),
    ("sdf outline", "      fx kernel.fx@1 op=sdf_outline p0=4 c0=#ffffff\n"),
    ("chromatic", "      fx kernel.fx@1 stdlib=\"optics.chromatic\" p0=1.5 p1=1.5\n"),
    ("lens distort", "      fx kernel.fx@1 stdlib=\"optics.lens_distort\" p0=0.2 p1=0.05\n"),
];

fn time(document: &str, frames: i64) -> (f64, f64) {
    time_from(document, 0, frames)
}

/// The middle of the cut in [`transition`], its first frame, and how many frames it lasts.
const CUT: (i64, i64) = (36, 24);

/// How long a frame takes in the middle half of `stdlib_id` between two clips, each with footage
/// of its own, since one file read at two places seeks for every frame.
fn transition(head: &str, stdlib_id: &str) -> f64 {
    let document = format!(
        "{head}  track V1 video\n    clip c1 media=m1 src=0f at=0f dur=48f\n    clip c2 media=m2 src=24f at=48f dur=48f\n    transition t1 from=c1 to=c2 fx=kernel.transition@1 dur={}f stdlib=\"{stdlib_id}\"\n",
        CUT.1
    );
    let (_, median) = time_from(&document, CUT.0 + CUT.1 / 4, CUT.1 / 2);
    median
}

fn time_from(document: &str, from: i64, frames: i64) -> (f64, f64) {
    let project = parse_document(document, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    // Wait for the kernels rather than timing the CPU while they build. `GAUGE_GPU=0` measures the
    // CPU, and so does a frame the kernels cannot draw.
    let options = ComposeOptions {
        accel: Accel::Always,
        keep_frames: std::env::var_os("GAUGE_BENCH_KEEP").is_some(),
        ..ComposeOptions::default()
    };
    let compositor = Compositor::new(&project, Catalog::builtin(), &options).expect("draws");
    // With frames kept, what is timed is drawing them again.
    if std::env::var_os("GAUGE_BENCH_KEEP").is_some() {
        for index in from..from + frames {
            compositor.frame(Rate::FPS_24.time_of(index), 1.0);
        }
    }
    let mut drawn = Vec::new();
    let mut times: Vec<f64> = (from..from + frames)
        .map(|index| {
            let began = Instant::now();
            let frame = compositor.frame(Rate::FPS_24.time_of(index), 1.0);
            std::hint::black_box(frame.rgba.len());
            let spent = began.elapsed().as_secs_f64() * 1000.0;
            drawn.push(frame.rgba);
            // The first and the last are what is compared; the rest would hold gigabytes.
            if drawn.len() > 2 {
                drawn.swap_remove(1);
            }
            spent
        })
        .collect();
    assert_footage_drew(&drawn, document);
    let first = times.remove(0);
    times.sort_by(f64::total_cmp);
    (first, times[times.len() / 2])
}

/// That what was timed was footage: something to see at all, and not the same picture twice.
fn assert_footage_drew(drawn: &[Vec<u8>], document: &str) {
    assert_eq!(drawn.len(), 2, "two frames to compare");
    assert!(
        drawn[0]
            .as_chunks::<4>()
            .0
            .iter()
            .any(|pixel| pixel[..3] != [0, 0, 0]),
        "only black came of its footage:\n{document}"
    );
    assert!(
        drawn[0] != drawn[1],
        "its first and last frames are the same, so its footage did not decode:\n{document}"
    );
}

fn main() {
    let clip = std::env::args().nth(1).expect("a clip to draw");
    // Only the scenes whose names hold this.
    let only = std::env::args().nth(2).unwrap_or_default();
    // What the document says about the footage beyond its size, such as ` bits=10`.
    let fields = std::env::var("GAUGE_BENCH_MEDIA").unwrap_or_default();
    // The incoming clip of a transition: the third argument, or the same file again.
    let second = std::env::args().nth(3).unwrap_or_else(|| clip.clone());
    let media = format!(
        "media m1 path=\"{clip}\" rate=24 dur=00:00:04:00 video=3840x2160{fields}\nmedia m2 path=\"{second}\" rate=24 dur=00:00:04:00 video=3840x2160{fields}\n"
    );
    // What the sequence says of itself, such as ` color=rec2100-pq`.
    let sequence = std::env::var("GAUGE_BENCH_SEQUENCE").unwrap_or_default();
    println!(
        "{:<14} {:>9} {:>11} {:>8}",
        "scene", "size", "median ms", "fps"
    );
    for (width, height) in [(1920, 1080), (3840, 2160)] {
        let head = format!(
            "gauge 1\nproject name=\"bench\"\n{media}sequence s1 rate=24 size={width}x{height} audio=48000{sequence}\n"
        );
        // `transition transition.dissolve,transition.wipe`, or `transition` for every stdlib one.
        if let Some(wanted) = only.strip_prefix("transition") {
            let wanted = wanted.trim();
            let named: Vec<&str> = if wanted.is_empty() {
                stdlib::ALL
                    .iter()
                    .filter(|def| def.kind == StdlibKind::Transition)
                    .map(|def| def.id)
                    .collect()
            } else {
                wanted.split(',').collect()
            };
            for fx in named {
                let median = transition(&head, fx);
                println!(
                    "{fx:<26} {:>9} {median:>11.1} {:>8.1}",
                    format!("{width}x{height}"),
                    1000.0 / median
                );
            }
            continue;
        }
        let clip_line = "    clip c1 media=m1 src=0f at=0f dur=48f\n";
        for (name, body) in SCENES.iter().filter(|(name, _)| name.contains(&only)) {
            let document = format!("{head}  track V1 video\n{clip_line}{body}");
            let (_, median) = time(&document, FRAMES);
            println!(
                "{name:<14} {:>9} {median:>11.1} {:>8.1}",
                format!("{width}x{height}"),
                1000.0 / median
            );
        }
        if !"4 layers".contains(&only) {
            continue;
        }
        let layers: String = (1..=4)
            .rev()
            .map(|n| {
                format!(
                    "  track V{n} video\n    clip c{n} media=m1 src=0f at=0f dur=48f\n      set scale=0.8 opacity=0.8\n"
                )
            })
            .collect();
        let (_, median) = time(&format!("{head}{layers}"), FRAMES);
        println!(
            "{:<14} {:>9} {median:>11.1} {:>8.1}",
            "4 layers",
            format!("{width}x{height}"),
            1000.0 / median
        );
    }
}
