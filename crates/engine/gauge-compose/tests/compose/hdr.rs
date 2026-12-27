//! A Layer-P/E sequence finished in HDR: Rec.2100 PQ/HLG masters, HDR BackdropPlate highlights,
//! GPU vs CPU parity, and HDR-preserving `optical_op` kernels.

use gauge_compose::{Accel, ComposeOptions, Compositor, Frame};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};
use std::path::Path;
use std::process::Command;

const ONE_SEC: i64 = 705_600_000;

fn compositor(document: &str, accel: Accel) -> Compositor {
    let project = parse_document(document, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
}

fn white(color: &str) -> String {
    format!(
        concat!(
            "gauge 1\nproject name=\"t\"\n",
            "sequence s1 rate=24 size=64x36 audio=48000{color}\n",
            "  world seconds=1.0\n",
            "    physics gravity=0,0,0\n",
            "      sensor cam kind=camera pos=0,0,3 fov=50\n",
            "    output\n",
            "      cut c0 observer=cam out=0 dur={ONE_SEC} world=0\n",
            "      overlay w kind=solid start=0 dur={ONE_SEC} style=\"{{\\\"color\\\":\\\"#ffffff\\\"}}\"\n",
        ),
        color = color,
        ONE_SEC = ONE_SEC,
    )
}

fn code16(frame: &Frame, x: u32, y: u32) -> u16 {
    let at = ((y * frame.width + x) * 8) as usize;
    u16::from_le_bytes([frame.rgba[at], frame.rgba[at + 1]])
}

fn signal(document: &str, accel: Accel) -> f64 {
    let frame = compositor(document, accel).frame16(Rate::FPS_24.time_of(1), 1.0);
    f64::from(code16(&frame, frame.width / 2, frame.height / 2)) / 65535.0
}

#[test]
fn sdr_white_sits_at_reference_white_in_an_hdr_master() {
    for accel in [Accel::Never, Accel::Always] {
        assert_eq!(signal(&white(""), accel), 1.0);
        let pq = signal(&white(" color=rec2100-pq"), accel);
        assert!((pq - 0.58).abs() < 0.005, "{pq}");
        let hlg = signal(&white(" color=rec2100-hlg"), accel);
        assert!((hlg - 0.75).abs() < 0.01, "{hlg}");
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn pq_footage(dir: &Path, gray: u8) -> String {
    let path = dir.join(format!("pq{gray}.mov"));
    let program = std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned());
    let source = format!("color=c=0x{gray:02x}{gray:02x}{gray:02x}:s=160x90:r=24:d=1");
    let output = Command::new(program)
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
        .arg(source)
        .args([
            "-vf",
            "scale=in_range=pc:out_range=tv,format=yuv422p10le,setparams=range=tv:colorspace=bt2020nc:color_primaries=bt2020:color_trc=smpte2084",
            "-c:v",
            "prores_ks",
        ])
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

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn decoded_signal(path: &str) -> f64 {
    let program = std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned());
    let output = Command::new(program)
        .args(["-hide_banner", "-loglevel", "error", "-i", path])
        .args([
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb48le",
            "-",
        ])
        .output()
        .expect("ffmpeg runs");
    f64::from(u16::from_le_bytes([output.stdout[0], output.stdout[1]])) / 65535.0
}

fn over_footage(path: &str, color: &str, extra_op: &str) -> String {
    format!(
        concat!(
            "gauge 1\nproject name=\"t\"\n",
            "media m path=\"{path}\" rate=24 dur=24f video=160x90 bits=10 color=rec2100-pq\n",
            "sequence s1 rate=24 size=160x90 audio=48000{color}\n",
            "  world seconds=1.0\n",
            "    physics gravity=0,0,0\n",
            "      sensor cam kind=camera pos=0,0,3 fov=50\n",
            "      media_source bg kind=backdrop_plate media=m start=0 dur={ONE_SEC}\n",
            "    output\n",
            "      cut c0 observer=cam out=0 dur={ONE_SEC} world=0\n",
            "{extra_op}",
        ),
        path = path,
        color = color,
        ONE_SEC = ONE_SEC,
        extra_op = extra_op,
    )
}

#[test]
fn hdr_footage_keeps_its_highlights_in_an_hdr_sequence_and_comes_down_for_a_monitor() {
    let dir = tempfile::tempdir().expect("a folder");
    let path = pq_footage(dir.path(), 0xD0);
    let shown = decoded_signal(&path);
    assert!(shown > 0.75, "{shown}");
    for accel in [Accel::Never, Accel::Always] {
        let hdr = over_footage(&path, " color=rec2100-pq", "");
        let held = signal(&hdr, accel);
        assert!((held - shown).abs() < 0.015, "{held} against {shown}");
        let sdr = signal(&over_footage(&path, "", ""), accel);
        assert!((sdr - 1.0).abs() < 0.02, "{sdr}");
        let monitor = compositor(&hdr, accel).frame(Rate::FPS_24.time_of(1), 1.0);
        let at = ((45 * monitor.width + 80) * 4) as usize;
        assert!(monitor.rgba[at] > 240, "{}", monitor.rgba[at]);
    }
}

#[test]
fn the_gpu_and_the_cpu_finish_an_hdr_frame_alike() {
    for color in [" color=rec2100-pq", " color=rec2100-hlg"] {
        let document = format!(
            concat!(
                "gauge 1\nproject name=\"t\"\n",
                "sequence s1 rate=24 size=160x90 audio=48000{color}\n",
                "  world seconds=1.0\n",
                "    physics gravity=0,0,0\n",
                "      sensor cam kind=camera pos=0,0,3 fov=50\n",
                "    output\n",
                "      cut c0 observer=cam out=0 dur={ONE_SEC} world=0\n",
                "      overlay g1 kind=solid start=0 dur={ONE_SEC} style=\"{{\\\"color\\\":\\\"#3070c0\\\"}}\"\n",
                "      overlay g2 kind=solid start=0 dur={ONE_SEC} rect=0.25,0.25,0.5,0.5 opacity=0.6 style=\"{{\\\"color\\\":\\\"#e0a040\\\"}}\"\n",
            ),
            color = color,
            ONE_SEC = ONE_SEC,
        );
        let gpu = compositor(&document, Accel::Always);
        let cpu = compositor(&document, Accel::Never);
        let at = Rate::FPS_24.time_of(1);
        let (g, c) = (gpu.frame16(at, 1.0), cpu.frame16(at, 1.0));
        assert_eq!(g.rgba.len(), c.rgba.len());
        for (g, c) in g
            .rgba
            .as_chunks::<2>()
            .0
            .iter()
            .zip(c.rgba.as_chunks::<2>().0.iter())
        {
            let g = u16::from_le_bytes([g[0], g[1]]);
            let c = u16::from_le_bytes([c[0], c[1]]);
            assert!(g.abs_diff(c) <= 64, "{g} against {c} in{color}");
        }
        let (g, c) = (gpu.frame(at, 1.0), cpu.frame(at, 1.0));
        for (g, c) in g.rgba.iter().zip(&c.rgba) {
            assert!(g.abs_diff(*c) <= 2, "{g} against {c} in{color}");
        }
    }
}

#[test]
fn a_frame_kept_for_one_color_is_not_used_for_another() {
    let at = Rate::FPS_24.time_of(1);
    let key = |color: &str| {
        compositor(&white(color), Accel::Never)
            .frame_key(at, 1.0)
            .expect("a key")
    };
    assert_ne!(key(""), key(" color=rec2100-pq"));
    assert_ne!(key(" color=rec2100-hlg"), key(" color=rec2100-pq"));
}

#[test]
fn optical_op_keeps_hdr_highlights() {
    let dir = tempfile::tempdir().expect("a folder");
    let low = pq_footage(dir.path(), 0xC0);
    let high = pq_footage(dir.path(), 0xE0);
    for op in [
        "      optical_op g kind=grade.basic params=\"{{\\\"p0\\\":0.0,\\\"p1\\\":1.0,\\\"p2\\\":1.0}}\"\n",
        "      optical_op b kind=kernel.fx op=blur params=\"{{\\\"p0\\\":2.0}}\"\n",
    ] {
        let op = op.replace("{{", "{").replace("}}", "}");
        for accel in [Accel::Never, Accel::Always] {
            let a = signal(&over_footage(&low, " color=rec2100-pq", &op), accel);
            let b = signal(&over_footage(&high, " color=rec2100-pq", &op), accel);
            assert!(a > 0.65 && b > 0.75 && b - a > 0.07, "{op} {accel:?}: {a} {b}");
        }
    }
}
