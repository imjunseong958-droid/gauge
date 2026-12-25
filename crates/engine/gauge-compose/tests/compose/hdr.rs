//! A sequence finished in HDR: what its frames hold for a master, and what a monitor gets.

use gauge_compose::{Accel, ComposeOptions, Compositor, Frame};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};
use std::path::Path;
use std::process::Command;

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
        "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=64x36 audio=48000{color}\n  track V1 video\n    clip g1 gen=solid@1 at=0f dur=24f\n      set color=#ffffff\n"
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

/// A flat 10-bit PQ signal, as a camera or a grade would leave it.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn pq_footage(dir: &Path, gray: u8) -> String {
    let path = dir.join(format!("pq{gray}.mov"));
    let program = std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned());
    let source = format!("color=c=0x{gray:02x}{gray:02x}{gray:02x}:s=320x180:r=24:d=1");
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

/// The first channel of the file's first pixel, as FFmpeg itself decodes it.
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

fn over_footage(path: &str, color: &str) -> String {
    format!(
        "gauge 1\nproject name=\"t\"\nmedia m path=\"{path}\" rate=24 dur=24f video=320x180 bits=10 color=rec2100-pq\nsequence s1 rate=24 size=320x180 audio=48000{color}\n  track V1 video\n    clip c1 media=m src=0f at=0f dur=24f\n"
    )
}

#[test]
fn hdr_footage_keeps_its_highlights_in_an_hdr_sequence_and_comes_down_for_a_monitor() {
    let dir = tempfile::tempdir().expect("a folder");
    // About 1100 cd/m² on the PQ curve, far above SDR white.
    let path = pq_footage(dir.path(), 0xD0);
    let shown = decoded_signal(&path);
    assert!(shown > 0.75, "{shown}");
    for accel in [Accel::Never, Accel::Always] {
        let hdr = over_footage(&path, " color=rec2100-pq");
        let held = signal(&hdr, accel);
        assert!((held - shown).abs() < 0.01, "{held} against {shown}");
        let sdr = signal(&over_footage(&path, ""), accel);
        assert!((sdr - 1.0).abs() < 0.02, "{sdr}");
        // What a monitor gets: no brighter than white, however bright the master.
        let monitor = compositor(&hdr, accel).frame(Rate::FPS_24.time_of(1), 1.0);
        let at = ((90 * monitor.width + 160) * 4) as usize;
        assert!(monitor.rgba[at] > 240, "{}", monitor.rgba[at]);
    }
}

#[test]
fn the_gpu_and_the_cpu_finish_an_hdr_frame_alike() {
    for color in [" color=rec2100-pq", " color=rec2100-hlg"] {
        // Cross-fading colors, some of them mixed, with sizes and opacity on top.
        let document = format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=160x90 audio=48000{color}\n  track V1 video\n    clip g1 gen=solid@1 at=0f dur=24f\n      set color=#3070c0\n  track V2 video\n    clip g2 gen=solid@1 at=0f dur=24f\n      set color=#e0a040 opacity=0.6 scale=0.5\n"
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

/// A flat 10-bit PQ picture in the color `rgb` of BT.2020, with what its signal is as code values.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn flat_footage(dir: &Path, name: &str, rgb: &str) -> String {
    let path = dir.join(format!("{name}.mov"));
    let program = std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned());
    let output = Command::new(program)
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
        .arg(format!("color=c=0x{rgb}:s=128x72:r=24:d=1"))
        .args([
            "-vf",
            "scale=in_range=pc:out_range=tv:out_color_matrix=bt2020nc,format=yuv422p10le,setparams=range=tv:colorspace=bt2020nc:color_primaries=bt2020:color_trc=smpte2084",
            "-c:v",
            "prores_ks",
        ])
        .arg(&path)
        .output()
        .expect("ffmpeg runs");
    assert!(output.status.success());
    path.display().to_string()
}

/// The signal of each channel in the middle of a frame.
fn signals(document: &str, accel: Accel) -> [f64; 3] {
    let frame = compositor(document, accel).frame16(Rate::FPS_24.time_of(1), 1.0);
    let at = ((frame.height / 2 * frame.width + frame.width / 2) * 8) as usize;
    [0, 2, 4].map(|channel| {
        f64::from(u16::from_le_bytes([
            frame.rgba[at + channel],
            frame.rgba[at + channel + 1],
        ])) / 65535.0
    })
}

fn pq_document(path: &str, fx: &str) -> String {
    let line = if fx.is_empty() {
        String::new()
    } else {
        format!("      fx {fx}\n")
    };
    format!(
        "gauge 1\nproject name=\"t\"\nmedia m path=\"{path}\" rate=24 dur=24f video=128x72 bits=10 color=rec2100-pq\nsequence s1 rate=24 size=128x72 audio=48000 color=rec2100-pq\n  track V1 video\n    clip c1 media=m src=0f at=0f dur=24f\n{line}"
    )
}

/// Whether frames with `fx` on it would run on the GPU at all.
fn has_gpu_path(document: &str) -> bool {
    compositor(document, Accel::Always).draws_on_gpu(Rate::FPS_24.time_of(1), 1.0)
}

#[test]
fn kernel_fx_keeps_hdr_highlights_and_wide_gamut_colors() {
    let dir = tempfile::tempdir().expect("a folder");
    let low = flat_footage(dir.path(), "low", "C0C0C0");
    let high = flat_footage(dir.path(), "high", "E0E0E0");
    let wide = flat_footage(dir.path(), "wide", "00C000");

    let plain_low = signals(&pq_document(&low, ""), Accel::Never)[1];
    let plain_high = signals(&pq_document(&high, ""), Accel::Never)[1];
    // SDR white is at 0.58; both values are far above SDR white and remain distinct.
    assert!(
        plain_low > 0.68 && plain_high > 0.78,
        "{plain_low} {plain_high}"
    );

    for fx in [
        "kernel.fx@1 stdlib=\"grade.basic\" p0=0.0 p1=1.0 p2=1.0",
        "kernel.fx@1 stdlib=\"grade.exposure\" p0=0.0 p1=1.0",
        "kernel.fx@1 stdlib=\"grade.cdl\"",
        "kernel.fx@1 op=blur p0=2",
        "kernel.fx@1 op=unsharp p0=0.8 p1=2",
    ] {
        for accel in [Accel::Never, Accel::Always] {
            let a = signals(&pq_document(&low, fx), accel)[1];
            let b = signals(&pq_document(&high, fx), accel)[1];
            assert!(a > 0.65 && b > 0.75, "{fx} on {accel:?}: {a} {b}");
            assert!(b - a > 0.07, "{fx} on {accel:?}: {a} {b}");
        }
    }

    // Exposure grading lowers HDR highlights identically on CPU and GPU.
    let graded_doc = pq_document(&high, "kernel.fx@1 stdlib=\"grade.basic\" p0=-1.0");
    let cpu = signals(&graded_doc, Accel::Never)[1];
    let gpu = signals(&graded_doc, Accel::Always)[1];
    assert!(cpu < plain_high - 0.02, "{cpu} of {plain_high}");
    assert!((cpu - gpu).abs() < 0.005, "{cpu} on CPU, {gpu} on GPU");

    // Wide-gamut BT.2020 green passes through linear-light kernel.fx without BT.709 clipping.
    let plain_green = signals(&pq_document(&wide, ""), Accel::Never);
    assert!(
        plain_green[0] < 0.1 && plain_green[2] < 0.1 && plain_green[1] > 0.7,
        "{plain_green:?}"
    );
    for fx in [
        "kernel.fx@1 stdlib=\"grade.exposure\" p0=0.0 p1=1.0",
        "kernel.fx@1 stdlib=\"grade.cdl\"",
        "kernel.fx@1 op=blur p0=2",
    ] {
        for accel in [Accel::Never, Accel::Always] {
            let held = signals(&pq_document(&wide, fx), accel);
            for (ch, (h, p)) in held.iter().zip(&plain_green).enumerate() {
                assert!(
                    (h - p).abs() < 0.02,
                    "{fx} on {accel:?}: channel {ch} is {h} of {p}"
                );
            }
        }
    }
}

/// A flat HLG picture of those code values, in BT.2020.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn flat_hlg_footage(dir: &Path, name: &str, rgb: &str) -> String {
    let path = dir.join(format!("{name}.mov"));
    let program = std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned());
    let output = Command::new(program)
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
        .arg(format!("color=c=0x{rgb}:s=128x72:r=24:d=1"))
        .args([
            "-vf",
            "scale=in_range=pc:out_range=tv:out_color_matrix=bt2020nc,format=yuv422p10le,setparams=range=tv:colorspace=bt2020nc:color_primaries=bt2020:color_trc=arib-std-b67",
            "-c:v",
            "prores_ks",
        ])
        .arg(&path)
        .output()
        .expect("ffmpeg runs");
    assert!(output.status.success());
    path.display().to_string()
}

fn hlg_document(path: &str, fx: &str) -> String {
    let line = if fx.is_empty() {
        String::new()
    } else {
        format!("      fx {fx}\n")
    };
    format!(
        "gauge 1\nproject name=\"t\"\nmedia m path=\"{path}\" rate=24 dur=24f video=128x72 bits=10 color=rec2100-hlg\nsequence s1 rate=24 size=128x72 audio=48000 color=rec2100-hlg\n  track V1 video\n    clip c1 media=m src=0f at=0f dur=24f\n{line}"
    )
}

#[test]
fn the_gpu_draws_hlg_footage_through_kernel_fx_as_the_cpu_does() {
    let dir = tempfile::tempdir().expect("a folder");
    let bright = flat_hlg_footage(dir.path(), "bright", "E8E8E8");
    let at = Rate::FPS_24.time_of(1);
    for fx in [
        "kernel.fx@1 stdlib=\"grade.basic\" p0=-0.3 p1=1.1 p2=0.9",
        "kernel.fx@1 stdlib=\"grade.exposure\" p0=0.2 p1=1.1",
        "kernel.fx@1 stdlib=\"grade.cdl\" p0=1.05 p1=0.98 p2=1.02",
        "kernel.fx@1 op=blur p0=2",
        "kernel.fx@1 op=unsharp p0=1.0 p1=2",
    ] {
        let document = hlg_document(&bright, fx);
        let (gpu, cpu) = (
            compositor(&document, Accel::Always),
            compositor(&document, Accel::Never),
        );
        if !gpu.draws_on_gpu(at, 1.0) {
            assert!(
                !has_gpu_path(&hlg_document(&bright, "kernel.fx@1 op=blur p0=2")),
                "{fx}"
            );
            return;
        }
        let (on_gpu, on_cpu) = (gpu.frame16(at, 1.0), cpu.frame16(at, 1.0));
        let (x, y) = (on_gpu.width / 2, on_gpu.height / 2);
        let (a, b) = (code16(&on_gpu, x, y), code16(&on_cpu, x, y));
        assert!(a.abs_diff(b) < 300, "{fx}: {a} on the GPU, {b} on the CPU");
    }
}

/// A picture that moves, as an HLG signal in BT.2020.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn moving_hlg_footage(dir: &Path) -> String {
    let path = dir.join("moving-hlg.mov");
    let program = std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned());
    let filter = "scale=in_range=pc:out_range=tv:out_color_matrix=bt2020nc,format=yuv422p10le,setparams=range=tv:colorspace=bt2020nc:color_primaries=bt2020:color_trc=arib-std-b67";
    let output = Command::new(program)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg("testsrc2=s=128x72:r=24:d=1")
        .args(["-vf", filter, "-c:v", "prores_ks"])
        .arg(&path)
        .output()
        .expect("ffmpeg runs");
    assert!(output.status.success());
    path.display().to_string()
}

/// How far two frames of 16 bits are apart: the mean of their codes' differences, and the share of
/// them further apart than 2 of an 8-bit frame's 255.
fn codes_apart(a: &Frame, b: &Frame) -> (f64, f64) {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let codes = |frame: &Frame| -> Vec<u16> {
        let pairs = frame.rgba.as_chunks::<2>().0.iter();
        pairs.map(|code| u16::from_le_bytes(*code)).collect()
    };
    let (a, b) = (codes(a), codes(b));
    let apart = a.iter().zip(&b).map(|(a, b)| a.abs_diff(*b));
    let sum: f64 = apart.clone().map(f64::from).sum();
    let off = apart.filter(|apart| *apart > 514).count();
    (sum / a.len() as f64, off as f64 / a.len() as f64)
}

const HDR_KERNEL_EFFECTS: &[&str] = &[
    "      fx kernel.fx@1 stdlib=\"grade.basic\" p0=0.3 p1=1.2 p2=1.15\n",
    "      fx kernel.fx@1 stdlib=\"grade.cdl\" p0=1.1 p1=0.95 p2=1.05 p6=1.05 p7=1.1\n",
    "      fx kernel.fx@1 stdlib=\"grade.teal_orange\" p0=0.65\n",
    "      fx kernel.fx@1 stdlib=\"optics.lens_distort\" p0=0.2 p1=0.05\n",
    "      fx kernel.fx@1 op=blur p0=3\n",
    "      fx kernel.fx@1 op=unsharp p0=1.2 p1=2.0\n",
    "      fx kernel.fx@1 op=bloom p0=0.8 p1=0.4 p2=0.8 p3=16 p4=0.4 c0=#88ccff\n",
];

#[test]
fn the_gpu_draws_an_hdr_picture_through_an_effect_as_the_cpu_does() {
    let dir = tempfile::tempdir().expect("a folder");
    let hlg = moving_hlg_footage(dir.path());
    let at = Rate::FPS_24.time_of(11);
    if !has_gpu_path(&hlg_document(&hlg, "kernel.fx@1 op=blur p0=2")) {
        eprintln!("no GPU: nothing to compare");
        return;
    }
    let plain = compositor(&hlg_document(&hlg, ""), Accel::Never).frame16(at, 1.0);
    let over_white = plain.rgba.as_chunks::<8>().0.iter();
    let over_white = over_white.filter(|pixel| u16::from_le_bytes([pixel[2], pixel[3]]) > 52000);
    assert!(
        over_white.count() > 200,
        "the footage should go over SDR white"
    );
    let alone = compositor(&hlg_document(&hlg, ""), Accel::Always).frame16(at, 1.0);
    let (alone, alone_off) = codes_apart(&alone, &plain);
    for lines in HDR_KERNEL_EFFECTS {
        let fx = lines.lines().last().unwrap_or(lines).trim();
        let document = format!("{}{lines}", hlg_document(&hlg, ""));
        let gpu = compositor(&document, Accel::Always);
        let cpu = compositor(&document, Accel::Never);
        assert!(gpu.draws_on_gpu(at, 1.0), "{fx} goes to the CPU");
        let (on_gpu, on_cpu) = (gpu.frame16(at, 1.0), cpu.frame16(at, 1.0));
        let (mean, off) = codes_apart(&on_gpu, &on_cpu);
        assert!(
            mean < alone * 2.0 + 30.0 && off < alone_off + 0.005,
            "{fx}: mean {mean:.1} of 65535, {:.3}% off by more than 514",
            off * 100.0
        );
        let (moved, _) = codes_apart(&on_cpu, &plain);
        assert!(moved > 200.0, "{fx} does nothing to this picture: {moved}");
        assert!(gpu.draws_on_gpu(at, 1.0), "{fx} failed the device");
    }
}

/// A Posterior v2 file (`.gpb2`) at `path`, 24 frames a second: `frames` frames of `size`
/// whose tensor `tensor` holds, as `f16`s, the light `light` says of each frame and pixel.
/// With `hdr_linear_rgb` it is what a render model answers.
fn packets(
    path: &Path,
    tensor: &str,
    (width, height): (u32, u32),
    frames: u32,
    light: impl Fn(u32, u32, u32) -> [f32; 3],
) {
    use gauge_generate_api::gpb2::{encode, manifest_object, Data, Gpb2Manifest, Kind, TensorOut};
    use gauge_generate_api::posterior::{
        f16_from_f32, Camera, Clock, Continuity, Dtype, Intrinsics, Pose, StreamC,
    };
    let per_frame = Rate::FPS_24.frame_duration().flicks();
    let stream_c = (0..frames)
        .map(|frame| StreamC {
            camera: Camera {
                intrinsics: Intrinsics {
                    fx: 50.0,
                    fy: 50.0,
                    cx: f64::from(width) / 2.0,
                    cy: f64::from(height) / 2.0,
                    width,
                    height,
                },
                world_from_camera: Pose {
                    rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
                    translation_m: [0.0, 0.0, 0.0],
                },
                focus_distance_m: None,
                f_stop: None,
                shutter_s: None,
            },
            clock: Clock {
                time_flicks: i64::from(frame) * per_frame,
                dt_flicks: per_frame,
                speed_ratio: 1.0,
                shot_id: "s1".into(),
                continuity: Continuity::Continuous,
                transition_alpha: None,
            },
            lighting: Default::default(),
            entities: Vec::new(),
            audio_window: None,
            paired_refs: Vec::new(),
            policy: Default::default(),
            extra: Default::default(),
        })
        .collect();
    let manifest = Gpb2Manifest {
        frames,
        size: [width, height],
        tensors: Vec::new(),
        stream_c,
        cross_time_holdout: None,
        extra: Default::default(),
    };
    let mut bytes = Vec::new();
    for frame in 0..frames {
        for y in 0..height {
            for x in 0..width {
                for value in light(frame, x, y) {
                    bytes.extend_from_slice(&f16_from_f32(value).to_le_bytes());
                }
            }
        }
    }
    let tensors = [TensorOut {
        name: tensor,
        dtype: Dtype::F16,
        shape: [frames, height, width, 3],
        data: Data::Inline(&bytes),
    }];
    let said = manifest_object(&manifest).expect("an object");
    let file = encode(Kind::File, 0, Continuity::Continuous, said, &tensors, true);
    std::fs::write(path, file.expect("a file")).expect("written");
}

/// A sequence of `size` that is nothing but a clip of media `m`, two frames long.
fn over_media(media: &str, (width, height): (u32, u32), color: &str, set: &str) -> String {
    format!(
        "gauge 1\nproject name=\"t\"\nmedia m {media}\nsequence s1 rate=24 size={width}x{height} audio=48000{color}\n  track V1 video\n    clip c1 media=m src=0f at=0f dur=2f\n{set}"
    )
}

/// The PQ signal of `nits`, by SMPTE ST 2084.
fn pq_signal(nits: f64) -> f64 {
    let (m1, m2) = (2610.0 / 16384.0, 2523.0 / 4096.0 * 128.0);
    let (c1, c2, c3) = (
        3424.0 / 4096.0,
        2413.0 / 4096.0 * 32.0,
        2392.0 / 4096.0 * 32.0,
    );
    let light = (nits / 10000.0).powf(m1);
    ((c1 + c2 * light) / (1.0 + c3 * light)).powf(m2)
}

/// Frames a render model made (`hdr_linear_rgb` of a `.gpb2` file) are footage: frame `n` of
/// the media is slice `n`, drawn as the linear Rec.709 light it holds. The same picture shot
/// the usual way, as sRGB codes in a video file, draws the same; and light brighter than
/// white reaches the working picture as bright as the model made it, which an HDR master
/// keeps and an SDR frame shows as white.
#[test]
fn frames_a_render_model_made_are_footage_of_the_light_they_hold() {
    let dir = tempfile::tempdir().expect("a folder");
    let size @ (width, height) = (64u32, 36u32);
    // Ramps across and down, as the sRGB codes of a picture; then a frame of flat white.
    let codes = |frame: u32, x: u32, y: u32| -> [u8; 3] {
        match frame {
            0 => [
                (x * 255 / (width - 1)) as u8,
                (y * 255 / (height - 1)) as u8,
                96,
            ],
            _ => [255; 3],
        }
    };
    let raw: Vec<u8> = (0..2)
        .flat_map(|frame| (0..height).flat_map(move |y| (0..width).map(move |x| (frame, x, y))))
        .flat_map(|(frame, x, y)| codes(frame, x, y))
        .collect();
    let raw_path = dir.path().join("shot.rgb");
    std::fs::write(&raw_path, raw).expect("written");
    let shot = dir.path().join("shot.mov");
    let program = std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned());
    #[expect(
        clippy::disallowed_methods,
        reason = "a test runs FFmpeg to set itself up, and waits on it"
    )]
    let output = Command::new(program)
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo"])
        .args(["-pix_fmt", "rgb24", "-s", "64x36", "-r", "24", "-i"])
        .arg(&raw_path)
        .args(["-c:v", "png"])
        .arg(&shot)
        .output()
        .expect("ffmpeg runs");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    // The same picture as light: each code through the sRGB curve; and, for its second
    // frame, four times as bright as white.
    let linear = |code: u8| {
        let signal = f32::from(code) / 255.0;
        if signal <= 0.04045 {
            signal / 12.92
        } else {
            ((signal + 0.055) / 1.055).powf(2.4)
        }
    };
    let made = dir.path().join("made.gpb2");
    packets(
        &made,
        "hdr_linear_rgb",
        size,
        2,
        |frame, x, y| match frame {
            0 => codes(0, x, y).map(linear),
            _ => [4.0; 3],
        },
    );
    let shot = format!("path=\"{}\" rate=24 dur=2f video=64x36", shot.display());
    let made = format!(
        "path=\"{}\" rate=24 dur=2f video=64x36 bits=16 color=linear709",
        made.display()
    );
    let (first, second) = (Rate::FPS_24.time_of(0), Rate::FPS_24.time_of(1));
    for accel in [Accel::Never, Accel::Always] {
        for set in ["", "      set scale=0.5 opacity=0.75\n"] {
            let usual = compositor(&over_media(&shot, size, "", set), accel);
            let model = compositor(&over_media(&made, size, "", set), accel);
            let (usual, model) = (usual.frame(first, 1.0), model.frame(first, 1.0));
            let worst = usual.rgba.iter().zip(&model.rgba);
            let worst = worst.map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(255);
            // Where it is scaled the two are resampled each its own way: within what a
            // ramp of two codes a pixel leaves between them.
            let most = if set.is_empty() { 2 } else { 6 };
            assert!(worst <= most, "differs by {worst} with `{}`", set.trim());
        }
        let model = compositor(&over_media(&made, size, "", ""), accel);
        assert_eq!(model.problems(), Vec::<String>::new());
        let white = model.frame(second, 1.0);
        assert_eq!(
            white.rgba[..4],
            [255; 4],
            "brighter than white is white in SDR"
        );
        // In an HDR master white is 203 cd/m², and four times it is four times as bright.
        let hdr = compositor(&over_media(&made, size, " color=rec2100-pq", ""), accel);
        let master = hdr.frame16(second, 1.0);
        let held = f64::from(code16(&master, width / 2, height / 2)) / 65535.0;
        assert!((held - pq_signal(4.0 * 203.0)).abs() < 0.005, "{held}");
        assert!(held > pq_signal(203.0) + 0.1, "{held}");
    }
}

/// A `.gpb2` file with no frames a model made, or whose bytes are not those its hashes name,
/// is no footage: its clip draws nothing, and the media's problem says why.
#[test]
fn packets_with_no_answer_or_changed_bytes_draw_nothing_and_say_why() {
    let dir = tempfile::tempdir().expect("a folder");
    let size = (64u32, 36u32);
    let sent = dir.path().join("sent.gpb2");
    packets(&sent, "direct_radiance", size, 2, |_, _, _| [0.5; 3]);
    let changed = dir.path().join("changed.gpb2");
    packets(&changed, "hdr_linear_rgb", size, 2, |_, _, _| [0.5; 3]);
    let mut bytes = std::fs::read(&changed).expect("the file");
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    std::fs::write(&changed, bytes).expect("written");
    for (file, why) in [
        (
            &sent,
            "tensor `hdr_linear_rgb`: the file has none: it holds what a render model is sent, not the frames one made",
        ),
        (
            &changed,
            "tensor `hdr_linear_rgb` is not the bytes its SHA-256 names: it changed or was cut",
        ),
    ] {
        let media = format!("path=\"{}\" rate=24 dur=2f video=64x36", file.display());
        for accel in [Accel::Never, Accel::Always] {
            let drawn = compositor(&over_media(&media, size, "", ""), accel);
            let frame = drawn.frame(Rate::FPS_24.time_of(0), 1.0);
            assert!(
                frame.rgba.as_chunks::<4>().0.iter().all(|px| px[..3] == [0; 3]),
                "{} draws something",
                file.display()
            );
            let problems = drawn.problems().join("\n");
            assert!(problems.contains(why), "{problems}");
        }
    }
}
