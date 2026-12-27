//! The GPU against the CPU, the reference: the same Layer-P/E document, on footage it decodes,
//! drawn both ways. Each scene also has to be one the GPU really draws, so a fallback cannot pass
//! for a match. On a machine without a GPU there is nothing to compare.

use gauge_compose::{Accel, ComposeOptions, Compositor, Frame};
use gauge_lang::parse_document;
use gauge_model::world::{
    ObserverCut, OutputGraph, OutputKernelOp, OutputOverlay, OverlayKind, OverlayStage,
};
use gauge_model::{
    Catalog, Id, Interp, Keyframe, Mask, MaskMode, MaskShape, Param, Project, Rate, Rgba, Value,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

const SEC: i64 = 705_600_000;
const F24: i64 = SEC / 24;

fn ffmpeg() -> String {
    std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned())
}

/// Moving test footage, 320x180 at 24 fps for a second.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn footage(dir: &Path) -> String {
    let path = dir.join("footage.mp4");
    let output = Command::new(ffmpeg())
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

fn parse_project(document: &str) -> Project {
    parse_document(document, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

fn compositor_from(project: &Project, accel: Accel, captions: bool) -> Compositor {
    Compositor::new(
        project,
        Catalog::builtin(),
        &ComposeOptions {
            sequence: None,
            captions,
            accel,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
}

fn compositor(document: &str, accel: Accel, captions: bool) -> Compositor {
    compositor_from(&parse_project(document), accel, captions)
}

fn world_output_mut(project: &mut Project) -> &mut OutputGraph {
    project.sequences[0]
        .world
        .as_mut()
        .expect("world")
        .output
        .get_or_insert_with(|| Box::new(OutputGraph::default()))
}

/// The mean difference of a channel value and how many pixels are off by more than `allowed`.
fn difference(a: &Frame, b: &Frame, allowed: u8) -> (f64, f64) {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let (mut sum, mut off) = (0u64, 0u64);
    for (a, b) in a
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.rgba.as_chunks::<4>().0.iter())
    {
        let worst = (0..3).map(|k| a[k].abs_diff(b[k])).max().unwrap_or(0);
        sum += u64::from(worst);
        off += u64::from(worst > allowed);
    }
    let pixels = u64::from(a.width) * u64::from(a.height);
    (sum as f64 / pixels as f64, off as f64 / pixels as f64)
}

fn ellipse_mask(name: &str, cx: f64, cy: f64, rx: f64, ry: f64, feather: f64) -> Mask {
    let mut m = Mask::new(Id::new(name).unwrap(), MaskShape::Ellipse([cx, cy, rx, ry]));
    if feather > 0.0 {
        m.params
            .insert("feather".into(), Param::Static(Value::Number(feather)));
    }
    m
}

fn rect_mask(name: &str, l: f64, t: f64, r: f64, b: f64, feather: f64) -> Mask {
    let mut m = Mask::new(Id::new(name).unwrap(), MaskShape::Rect([l, t, r, b]));
    if feather > 0.0 {
        m.params
            .insert("feather".into(), Param::Static(Value::Number(feather)));
    }
    m
}

fn color_val(hex: &str) -> Param {
    Param::Static(Value::Color(Rgba::parse(hex).expect("hex color")))
}

fn num_val(v: f64) -> Param {
    Param::Static(Value::Number(v))
}

fn text_val(s: &str) -> Param {
    Param::Static(Value::Text(s.to_owned()))
}

fn bool_val(b: bool) -> Param {
    Param::Static(Value::Bool(b))
}

fn anim_num(keys: &[(i64, f64)]) -> Param {
    Param::Animated(
        keys.iter()
            .map(|&(f, v)| Keyframe {
                at: Rate::FPS_24.time_of(f),
                value: Value::Number(v),
                interp: Interp::Linear,
            })
            .collect(),
    )
}

fn fx_stdlib(
    id: &str,
    stdlib: &str,
    nums: &[(&str, f64)],
    colors: &[(&str, &str)],
) -> OutputKernelOp {
    let mut op = OutputKernelOp {
        id: id.to_owned(),
        kind: stdlib.to_owned(),
        ..Default::default()
    };
    for &(k, v) in nums {
        op.params.insert(k.to_owned(), v);
    }
    for &(k, hex) in colors {
        op.typed_params.insert(k.to_owned(), color_val(hex));
    }
    op
}

fn fx_op(id: &str, op_name: &str, nums: &[(&str, f64)], colors: &[(&str, &str)]) -> OutputKernelOp {
    let mut op = OutputKernelOp {
        id: id.to_owned(),
        kind: "kernel.fx@1".to_owned(),
        op: Some(op_name.to_owned()),
        ..Default::default()
    };
    for &(k, v) in nums {
        op.params.insert(k.to_owned(), v);
    }
    for &(k, hex) in colors {
        op.typed_params.insert(k.to_owned(), color_val(hex));
    }
    op
}

fn fx_code(id: &str, code: &str) -> OutputKernelOp {
    OutputKernelOp {
        id: id.to_owned(),
        kind: "kernel.fx@1".to_owned(),
        code: Some(code.to_owned()),
        ..Default::default()
    }
}

fn base_footage_project(path: &str, size: &str, color_clause: &str) -> Project {
    parse_project(&format!(
        "gauge 1\nproject name=\"t\"\n\
         media m path=\"{path}\" rate=24 dur=24f video=320x180\n\
         sequence s1 rate=24 size={size} audio=48000{color_clause}\n\
         \x20 world seconds=1\n\
         \x20   physics\n\
         \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
         \x20     media_source plate kind=backdrop_plate media=\"m\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur={SEC}\n\
         \x20   output\n\
         \x20     cut c1 observer=cam out=0 dur={SEC} world=0\n"
    ))
}

fn empty_world_project(size: &str, seconds: f64, color_clause: &str) -> Project {
    parse_project(&format!(
        "gauge 1\nproject name=\"t\"\n\
         sequence s1 rate=24 size={size} audio=48000{color_clause}\n\
         \x20 world seconds={seconds}\n\
         \x20   physics\n\
         \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
         \x20   output\n"
    ))
}

fn solid_overlay(id: &str, color: &str, stage: OverlayStage, z: i32, dur: i64) -> OutputOverlay {
    let mut style = BTreeMap::new();
    style.insert("color".into(), color.into());
    OutputOverlay {
        id: id.into(),
        kind: OverlayKind::Solid,
        stage,
        z_order: z,
        start_flicks: 0,
        duration_flicks: dur,
        style,
        ..Default::default()
    }
}

fn title_overlay(id: &str, text: &str, size: &str, color: &str, z: i32) -> OutputOverlay {
    let mut style = BTreeMap::new();
    style.insert("size".into(), size.into());
    style.insert("color".into(), color.into());
    OutputOverlay {
        id: id.into(),
        kind: OverlayKind::Title,
        stage: OverlayStage::PostGrade,
        z_order: z,
        start_flicks: 0,
        duration_flicks: SEC,
        text: Some(text.into()),
        style,
        ..Default::default()
    }
}

fn build_scenes(path: &str) -> Vec<(&'static str, Project)> {
    let with_cut = |mutate: fn(&mut ObserverCut)| {
        let mut p = base_footage_project(path, "640x360", "");
        mutate(&mut world_output_mut(&mut p).cuts[0]);
        p
    };
    let with_ops = |ops: Vec<OutputKernelOp>| {
        let mut p = base_footage_project(path, "640x360", "");
        world_output_mut(&mut p).optical_ops.extend(ops);
        p
    };
    let with_over = |blend: &str| {
        let mut p = base_footage_project(path, "640x360", "");
        world_output_mut(&mut p).cuts.push(ObserverCut {
            id: "c2".into(),
            observer_id: "cam".into(),
            layer: 1,
            out_start_flicks: 0,
            duration_flicks: 20 * F24,
            world_start_flicks: 4 * F24,
            blend: Some(blend.into()),
            opacity: 0.8,
            ..Default::default()
        });
        p
    };

    let mut scenes: Vec<(&'static str, Project)> = vec![
        (
            "scaled",
            with_cut(|c| c.rect_norm = [0.1, 0.1, 0.8, 0.8]),
        ),
        (
            "moved",
            with_cut(|c| c.rect_norm = [0.25, 0.1, 0.7, 0.7]),
        ),
        ("faint", with_cut(|c| c.opacity = 0.6)),
        (
            "masked",
            with_cut(|c| c.masks.push(ellipse_mask("k1", 0.5, 0.5, 0.3, 0.4, 12.0))),
        ),
        (
            "two masks",
            with_cut(|c| {
                c.masks.push(rect_mask("k1", 0.1, 0.1, 0.9, 0.9, 0.0));
                let mut m2 = ellipse_mask("k2", 0.5, 0.5, 0.2, 0.2, 0.0);
                m2.mode = MaskMode::Subtract;
                c.masks.push(m2);
            }),
        ),
        (
            "3d visual mesh and lit shadow",
            parse_project(&format!(
                "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=640x360 audio=48000\n\
                 \x20 world seconds=1\n\
                 \x20   physics gravity=0,0,0 substeps=1\n\
                 \x20     sensor cam kind=camera pos=0,0,2.5 q=1,0,0,0 fov=45\n\
                 \x20     light key kind=directional pos=-1,1.5,2 color=1,0.95,0.85 intensity=1.4 shadow=true\n\
                 \x20     visual_mesh wall pos=0,0,-0.8 color=0.5,0.55,0.6 graph=\"{{\\\"nodes\\\":[{{\\\"id\\\":\\\"b\\\",\\\"op\\\":\\\"seed_box\\\",\\\"size\\\":[4,2.5,0.05],\\\"divs\\\":[1,1,1]}}],\\\"output\\\":\\\"b\\\"}}\"\n\
                 \x20     visual_mesh box pos=0,0,0.1 color=0.85,0.35,0.2 graph=\"{{\\\"nodes\\\":[{{\\\"id\\\":\\\"b\\\",\\\"op\\\":\\\"seed_box\\\",\\\"size\\\":[0.7,0.7,0.7],\\\"divs\\\":[1,1,1]}}],\\\"output\\\":\\\"b\\\"}}\"\n\
                 \x20   output\n\
                 \x20     cut c1 observer=cam out=0 dur={SEC} world=0\n"
            )),
        ),
        (
            "grade basic",
            with_ops(vec![fx_stdlib(
                "op1",
                "grade.basic",
                &[("p0", 0.4), ("p1", 1.15), ("p2", 1.2), ("p3", 0.15)],
                &[],
            )]),
        ),
        (
            "grade exposure",
            with_ops(vec![fx_stdlib(
                "op1",
                "grade.exposure",
                &[("p0", -0.3), ("p1", 0.85)],
                &[],
            )]),
        ),
        (
            "grade filmic",
            with_ops(vec![fx_stdlib(
                "op1",
                "grade.filmic",
                &[("p0", 0.2), ("p1", 1.15), ("p2", 1.1)],
                &[],
            )]),
        ),
        (
            "grade teal orange",
            with_ops(vec![fx_stdlib("op1", "grade.teal_orange", &[("p0", 0.65)], &[])]),
        ),
        (
            "grade vignette",
            with_ops(vec![fx_stdlib(
                "op1",
                "grade.vignette",
                &[("p0", 0.6), ("p1", 0.5)],
                &[],
            )]),
        ),
        (
            "grade mono silver",
            with_ops(vec![fx_stdlib(
                "op1",
                "grade.mono_silver",
                &[("p0", 1.2), ("p1", 0.04)],
                &[],
            )]),
        ),
        (
            "grade cdl",
            with_ops(vec![fx_stdlib(
                "op1",
                "grade.cdl",
                &[
                    ("p0", 1.1),
                    ("p1", 0.95),
                    ("p2", 1.05),
                    ("p3", 0.02),
                    ("p6", 1.05),
                    ("p7", 1.1),
                ],
                &[],
            )]),
        ),
        (
            "grade film grain",
            with_ops(vec![fx_stdlib(
                "op1",
                "grade.film_grain",
                &[("p0", 0.06), ("p1", 1.5), ("p2", 0.7)],
                &[],
            )]),
        ),
        (
            "stylize duotone",
            with_ops(vec![fx_stdlib(
                "op1",
                "stylize.duotone",
                &[("p0", 1.1)],
                &[("c0", "#ffd080"), ("c1", "#182448")],
            )]),
        ),
        (
            "stylize scanlines",
            with_ops(vec![fx_stdlib(
                "op1",
                "stylize.scanlines",
                &[("p0", 160.0), ("p1", 0.3)],
                &[],
            )]),
        ),
        (
            "stylize glitch",
            with_ops(vec![fx_stdlib(
                "op1",
                "stylize.glitch",
                &[("p0", 0.4), ("p1", 16.0)],
                &[],
            )]),
        ),
        (
            "optics chromatic",
            with_ops(vec![fx_stdlib(
                "op1",
                "optics.chromatic",
                &[("p0", 1.2), ("p1", 1.4)],
                &[],
            )]),
        ),
        (
            "optics lens distort",
            with_ops(vec![fx_stdlib(
                "op1",
                "optics.lens_distort",
                &[("p0", 0.22), ("p1", 0.05)],
                &[],
            )]),
        ),
        (
            "optics halation",
            with_ops(vec![fx_stdlib(
                "op1",
                "optics.film_halation",
                &[("p0", 0.6), ("p1", 0.5), ("p2", 1.2)],
                &[],
            )]),
        ),
        (
            "optics flare",
            with_ops(vec![fx_stdlib(
                "op1",
                "optics.anamorphic_flare",
                &[("p0", 0.6), ("p1", 0.5), ("p2", 1.1)],
                &[("c0", "#66ccff")],
            )]),
        ),
        (
            "fused map chain",
            with_ops(vec![
                fx_stdlib("op1", "grade.basic", &[("p0", 0.25), ("p1", 1.1)], &[]),
                fx_stdlib("op2", "grade.teal_orange", &[("p0", 0.5)], &[]),
                fx_stdlib("op3", "grade.vignette", &[("p0", 0.5), ("p1", 0.4)], &[]),
            ]),
        ),
        ("op blur", with_ops(vec![fx_op("op1", "blur", &[("p0", 8.0)], &[])])),
        (
            "op wide blur",
            with_ops(vec![fx_op("op1", "blur", &[("p0", 36.0)], &[])]),
        ),
        (
            "op unsharp",
            with_ops(vec![fx_op(
                "op1",
                "unsharp",
                &[("p0", 1.2), ("p1", 3.0), ("p2", 0.01)],
                &[],
            )]),
        ),
        (
            "op bloom",
            with_ops(vec![fx_op(
                "op1",
                "bloom",
                &[("p0", 0.6), ("p1", 0.4), ("p2", 0.9), ("p3", 20.0), ("p4", 0.5)],
                &[("c0", "#88ddff")],
            )]),
        ),
        (
            "op bokeh",
            with_ops(vec![fx_op(
                "op1",
                "bokeh",
                &[("p0", 5.0), ("p1", 6.0), ("p2", 15.0)],
                &[],
            )]),
        ),
        (
            "op sdf outline",
            with_cut(|c| {
                c.rect_norm = [0.15, 0.15, 0.7, 0.7];
                c.masks.push(ellipse_mask("k1", 0.5, 0.5, 0.35, 0.35, 0.0));
                c.optical_ops
                    .push(fx_op("op1", "sdf_outline", &[("p0", 5.0)], &[("c0", "#ffee33")]));
            }),
        ),
        (
            "effects masked",
            with_ops(vec![{
                let mut op = fx_code(
                    "op1",
                    "vec4(max(vec3(1.0) - color.xyz, vec3(0.0)), color.w)",
                );
                op.masks.push(rect_mask("k1", 0.2, 0.2, 0.8, 0.8, 8.0));
                op
            }]),
        ),
        (
            "solid under",
            {
                let mut p = base_footage_project(path, "640x360", "");
                let out = world_output_mut(&mut p);
                out.cuts[0].rect_norm = [0.2, 0.2, 0.6, 0.6];
                out.cuts[0].opacity = 0.8;
                out.overlays
                    .push(solid_overlay("bg", "#336699", OverlayStage::PreGrade, -10, SEC));
                p
            },
        ),
        (
            "title over",
            {
                let mut p = base_footage_project(path, "640x360", "");
                world_output_mut(&mut p)
                    .overlays
                    .push(title_overlay("t1", "GAUGE", "0.25", "#ffffff", 1));
                p
            },
        ),
        (
            "adjusted faint",
            with_ops(vec![{
                let mut op = fx_stdlib("op1", "grade.basic", &[("p0", 0.4)], &[]);
                op.opacity = 0.5;
                op
            }]),
        ),
        (
            "adjusted masked",
            with_ops(vec![{
                let mut op = fx_op("op1", "blur", &[("p0", 6.0)], &[]);
                op.masks.push(ellipse_mask("k1", 0.5, 0.5, 0.3, 0.3, 20.0));
                op
            }]),
        ),
        (
            "adjusted blended",
            with_ops(vec![{
                let mut op = fx_stdlib("op1", "grade.basic", &[("p0", 0.5)], &[]);
                op.blend = Some("screen".into());
                op.opacity = 0.7;
                op
            }]),
        ),
    ];

    for mode in [
        "add",
        "multiply",
        "screen",
        "overlay",
        "darken",
        "lighten",
        "difference",
    ] {
        let name: &'static str = Box::leak(format!("blend {mode}").into_boxed_str());
        scenes.push((name, with_over(mode)));
    }
    scenes
}

#[test]
fn every_scene_draws_as_the_cpu_draws_it() {
    if gauge_gpu_missing() {
        return;
    }
    let dir = tempfile::tempdir().expect("a folder");
    let path = footage(dir.path());
    let mut failures = Vec::new();
    for (name, project) in build_scenes(&path) {
        let gpu = compositor_from(&project, Accel::Always, false);
        let cpu = compositor_from(&project, Accel::Never, false);
        for at in [0, 11] {
            let time = Rate::FPS_24.time_of(at);
            assert!(gpu.draws_on_gpu(time, 1.0), "{name} goes to the CPU");
            let on_gpu = gpu.frame(time, 1.0);
            let on_cpu = cpu.frame(time, 1.0);
            let (mean, off) = difference(&on_gpu, &on_cpu, 2);
            if mean > 0.6 || off > 0.002 {
                failures.push(format!(
                    "{name} at {at}: mean {mean:.3}, {:.3}% off",
                    off * 100.0
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Every standard-library transition on `ObserverCut` drawn on GPU vs CPU across the cut.
#[test]
fn every_transition_draws_as_the_cpu_draws_it() {
    if gauge_gpu_missing() {
        return;
    }
    let dir = tempfile::tempdir().expect("a folder");
    let path = footage(dir.path());
    let mut failures = Vec::new();
    let transitions = gauge_kernel::stdlib::ALL
        .iter()
        .filter(|k| k.kind == gauge_kernel::stdlib::StdlibKind::Transition);
    for kernel in transitions {
        let id = kernel.id;
        let mut project = base_footage_project(&path, "320x180", "");
        let out = world_output_mut(&mut project);
        out.cuts = vec![
            ObserverCut {
                id: "c1".into(),
                observer_id: "cam".into(),
                out_start_flicks: 0,
                duration_flicks: 12 * F24,
                world_start_flicks: 0,
                ..Default::default()
            },
            ObserverCut {
                id: "c2".into(),
                observer_id: "cam".into(),
                out_start_flicks: 12 * F24,
                duration_flicks: 12 * F24,
                world_start_flicks: 6 * F24,
                transition: Some(id.to_owned()),
                transition_flicks: 12 * F24,
                ..Default::default()
            },
        ];
        let gpu = compositor_from(&project, Accel::Always, false);
        let cpu = compositor_from(&project, Accel::Never, false);
        for moment in [7, 11, 15] {
            let time = Rate::FPS_24.time_of(moment);
            if !gpu.draws_on_gpu(time, 1.0) {
                failures.push(format!("{id}: the CPU drew {moment}f"));
                continue;
            }
            let (mean, off) = difference(&gpu.frame(time, 1.0), &cpu.frame(time, 1.0), 2);
            if mean > 0.6 || off > 0.005 {
                failures.push(format!(
                    "{id} at {moment}f: mean {mean:.3}, {:.3}% off by more than 2",
                    off * 100.0
                ));
            }
            assert!(gpu.draws_on_gpu(time, 1.0), "{id} failed the device");
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// What goes around a transition's kernel: per-cut grading/masking, blend over backdrop, 3D, and HDR.
#[test]
fn a_transition_keeps_what_its_clips_are() {
    if gauge_gpu_missing() {
        return;
    }
    let dir = tempfile::tempdir().expect("a folder");
    let path = footage(dir.path());

    let placed_masked_graded = {
        let mut p = base_footage_project(&path, "320x180", "");
        let out = world_output_mut(&mut p);
        out.cuts = vec![
            ObserverCut {
                id: "u".into(),
                observer_id: "cam".into(),
                layer: 0,
                out_start_flicks: 0,
                duration_flicks: 24 * F24,
                world_start_flicks: 0,
                ..Default::default()
            },
            ObserverCut {
                id: "c1".into(),
                observer_id: "cam".into(),
                layer: 1,
                out_start_flicks: 0,
                duration_flicks: 12 * F24,
                world_start_flicks: 0,
                rect_norm: [0.15, 0.15, 0.7, 0.7],
                masks: vec![ellipse_mask("k1", 0.5, 0.5, 0.4, 0.4, 0.0)],
                optical_ops: vec![fx_stdlib("g1", "grade.basic", &[("p0", 0.3)], &[])],
                ..Default::default()
            },
            ObserverCut {
                id: "c2".into(),
                observer_id: "cam".into(),
                layer: 1,
                out_start_flicks: 12 * F24,
                duration_flicks: 12 * F24,
                world_start_flicks: 6 * F24,
                rect_norm: [0.3, 0.25, 0.5, 0.5],
                transition: Some("transition.iris_reveal".into()),
                transition_flicks: 12 * F24,
                ..Default::default()
            },
        ];
        p
    };

    let over_from_nothing = {
        let mut p = base_footage_project(&path, "320x180", "");
        let out = world_output_mut(&mut p);
        out.cuts = vec![
            ObserverCut {
                id: "u".into(),
                observer_id: "cam".into(),
                layer: 0,
                out_start_flicks: 0,
                duration_flicks: 24 * F24,
                world_start_flicks: 0,
                ..Default::default()
            },
            ObserverCut {
                id: "c1".into(),
                observer_id: "cam".into(),
                layer: 1,
                out_start_flicks: 12 * F24,
                duration_flicks: 12 * F24,
                world_start_flicks: 6 * F24,
                rect_norm: [0.1, 0.1, 0.8, 0.8],
                blend: Some("screen".into()),
                transition: Some("transition.radial_wave".into()),
                transition_flicks: 8 * F24,
                ..Default::default()
            },
        ];
        p
    };

    let in_hdr = {
        let mut p = base_footage_project(&path, "320x180", " color=rec2100-pq");
        let out = world_output_mut(&mut p);
        let mut tr_params = BTreeMap::new();
        tr_params.insert("c0".into(), color_val("#ff8833"));
        out.cuts = vec![
            ObserverCut {
                id: "c1".into(),
                observer_id: "cam".into(),
                out_start_flicks: 0,
                duration_flicks: 12 * F24,
                world_start_flicks: 0,
                optical_ops: vec![fx_stdlib("g1", "grade.basic", &[("p0", 1.5)], &[])],
                ..Default::default()
            },
            ObserverCut {
                id: "c2".into(),
                observer_id: "cam".into(),
                out_start_flicks: 12 * F24,
                duration_flicks: 12 * F24,
                world_start_flicks: 6 * F24,
                transition: Some("transition.burn_edge".into()),
                transition_flicks: 12 * F24,
                transition_params: tr_params,
                ..Default::default()
            },
        ];
        p
    };

    let in_depth = {
        let mut p = parse_project(&format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n\
             \x20 world seconds=1\n\
             \x20   physics gravity=0,0,0 substeps=1\n\
             \x20     sensor cam1 kind=camera pos=-0.8,0.2,2.4 q=1,0,0,0 fov=45\n\
             \x20     sensor cam2 kind=camera pos=0.8,-0.2,2.4 q=1,0,0,0 fov=45\n\
             \x20     light key kind=directional pos=-1,1.5,2 color=1,0.95,0.9 intensity=1.4\n\
             \x20     visual_mesh box pos=0,0,0 color=0.85,0.4,0.2 graph=\"{{\\\"nodes\\\":[{{\\\"id\\\":\\\"b\\\",\\\"op\\\":\\\"seed_box\\\",\\\"size\\\":[0.8,0.8,0.8],\\\"divs\\\":[1,1,1]}}],\\\"output\\\":\\\"b\\\"}}\"\n\
             \x20   output\n\
             \x20     cut c1 observer=cam1 out=0 dur={} world=0\n\
             \x20     cut c2 observer=cam2 out={} dur={} world=0 transition=transition.wipe trans_dur={}\n",
            12 * F24,
            12 * F24,
            12 * F24,
            12 * F24,
        ));
        let _ = world_output_mut(&mut p);
        p
    };

    for (name, project) in [
        ("placed, masked, and graded", placed_masked_graded),
        (
            "over what is below, from nothing, by its blend",
            over_from_nothing,
        ),
        ("in depth", in_depth),
        ("in HDR, whose values go past 1", in_hdr),
    ] {
        let gpu = compositor_from(&project, Accel::Always, false);
        let cpu = compositor_from(&project, Accel::Never, false);
        for moment in [8, 12, 15] {
            let time = Rate::FPS_24.time_of(moment);
            assert!(gpu.draws_on_gpu(time, 1.0), "{name} at {moment}f");
            let (mean, off) = difference(&gpu.frame(time, 1.0), &cpu.frame(time, 1.0), 2);
            assert!(
                mean <= 0.6 && off <= 0.005,
                "{name} at {moment}f: mean {mean:.3}, {:.3}% off by more than 2",
                off * 100.0
            );
            assert!(gpu.draws_on_gpu(time, 1.0), "{name} failed the device");
        }
    }
}

/// A compositor that draws each frame it is asked for, so that a kept frame cannot pass for a drawn one.
fn drawing_every_frame(project: &Project) -> Compositor {
    Compositor::new(
        project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Always,
            keep_frames: false,
            frame_folder: None,
            captions: true,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
}

/// A title's picture stays deterministic across repeated GPU draws, whether masked, filtered,
/// placed, or combined with captions, and updates immediately when text or animated parameters change.
#[test]
fn a_kept_title_draws_what_it_drew() {
    if gauge_gpu_missing() {
        return;
    }
    let make_title_project = |mutate: fn(&mut OutputGraph)| {
        let mut p = empty_world_project("640x360", 1.0, "");
        let out = world_output_mut(&mut p);
        out.overlays
            .push(title_overlay("t1", "Kept", "0.3", "#ffffff", 1));
        mutate(out);
        p
    };

    let scenes: Vec<(&str, Project)> = vec![
        ("flat", make_title_project(|_| {})),
        (
            "placed",
            make_title_project(|out| {
                out.overlays[0].rect_norm = [0.15, 0.15, 0.7, 0.7];
            }),
        ),
        (
            "masked",
            make_title_project(|out| {
                out.overlays[0]
                    .masks
                    .push(ellipse_mask("k1", 0.5, 0.5, 0.3, 0.3, 12.0));
            }),
        ),
        (
            "blurred",
            make_title_project(|out| {
                out.overlays[0]
                    .effects
                    .push(fx_op("b1", "blur", &[("p0", 6.0)], &[]));
            }),
        ),
        (
            "graded",
            make_title_project(|out| {
                out.overlays[0]
                    .effects
                    .push(fx_stdlib("g1", "grade.basic", &[("p0", 0.5)], &[]));
            }),
        ),
        (
            "over solid wall",
            make_title_project(|out| {
                out.overlays.push(solid_overlay(
                    "w1",
                    "#808080",
                    OverlayStage::PreGrade,
                    -1,
                    SEC,
                ));
            }),
        ),
        (
            "under a caption",
            make_title_project(|out| {
                out.overlays.push(OutputOverlay {
                    id: "k1".into(),
                    kind: OverlayKind::Subtitle,
                    stage: OverlayStage::BurnIn,
                    z_order: 2,
                    start_flicks: 0,
                    duration_flicks: SEC,
                    text: Some("Line".into()),
                    ..Default::default()
                });
            }),
        ),
    ];

    let time = Rate::FPS_24.time_of(10);
    for (name, project) in &scenes {
        let comp = drawing_every_frame(project);
        assert!(comp.draws_on_gpu(time, 1.0), "{name}");
        let drawn = comp.frame(time, 1.0);
        assert!(
            drawn
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .any(|pixel| pixel[0] > 40),
            "{name} draws nothing"
        );
        for _ in 0..3 {
            assert_eq!(comp.frame(time, 1.0), drawn, "{name}");
        }
        assert!(comp.draws_on_gpu(time, 1.0), "{name} failed the device");
    }

    // What was drawn from a kept picture leaves it as it was, in another compositor too.
    let plain_proj = make_title_project(|out| {
        out.overlays[0].rect_norm = [0.05, 0.05, 0.9, 0.9];
    });
    let plain = drawing_every_frame(&plain_proj);
    let before = plain.frame(time, 1.0);

    let blurred_proj = make_title_project(|out| {
        out.overlays[0].rect_norm = [0.05, 0.05, 0.9, 0.9];
        out.overlays[0]
            .masks
            .push(ellipse_mask("k1", 0.5, 0.5, 0.2, 0.2, 0.0));
        out.overlays[0]
            .effects
            .push(fx_op("b1", "blur", &[("p0", 8.0)], &[]));
        out.overlays[0].effects.push(fx_code(
            "inv",
            "vec4(max(vec3(1.0) - color.xyz, vec3(0.0)), color.w)",
        ));
    });
    let blurred = drawing_every_frame(&blurred_proj);
    for _ in 0..3 {
        assert_ne!(blurred.frame(time, 1.0), before);
    }
    for _ in 0..3 {
        assert_eq!(plain.frame(time, 1.0), before);
    }

    // Other words, and an animated parameter, are not what was kept.
    let other_proj = make_title_project(|out| {
        out.overlays[0].text = Some("Tept".into());
        out.overlays[0].rect_norm = [0.05, 0.05, 0.9, 0.9];
    });
    let other = drawing_every_frame(&other_proj);
    for _ in 0..2 {
        assert_ne!(other.frame(time, 1.0), before);
    }

    let moving_proj = make_title_project(|out| {
        out.overlays[0].style.remove("size");
        out.overlays[0]
            .params
            .insert("size".into(), anim_num(&[(0, 0.12), (24, 0.36)]));
    });
    let moving = drawing_every_frame(&moving_proj);
    let frames: Vec<Frame> = (6..10)
        .map(|at| moving.frame(Rate::FPS_24.time_of(at), 1.0))
        .collect();
    for pair in frames.windows(2) {
        assert_ne!(pair[0], pair[1], "an animated title stayed where it was");
    }
    assert!(plain.draws_on_gpu(time, 1.0), "the device failed");
}

#[test]
fn small_frames_stay_on_the_cpu_unless_asked() {
    if gauge_gpu_missing() {
        return;
    }
    let dir = tempfile::tempdir().expect("a folder");
    let mut project = base_footage_project(&footage(dir.path()), "320x180", "");
    world_output_mut(&mut project).cuts[0].rect_norm = [0.05, 0.05, 0.9, 0.9];
    let time = Rate::FPS_24.time_of(0);
    let auto = compositor_from(&project, Accel::Auto, false);
    let cpu = compositor_from(&project, Accel::Never, false);
    // Exactly the reference: it is the reference that drew it.
    assert_eq!(auto.frame(time, 1.0), cpu.frame(time, 1.0));
}

#[test]
fn burned_in_captions_draw_as_the_cpu_draws_them() {
    if gauge_gpu_missing() {
        return;
    }
    let dir = tempfile::tempdir().expect("a folder");
    let mut project = base_footage_project(&footage(dir.path()), "640x360", "");
    let out = world_output_mut(&mut project);
    out.cuts[0].rect_norm = [0.05, 0.05, 0.9, 0.9];
    out.overlays.push(OutputOverlay {
        id: "cap1".into(),
        kind: OverlayKind::Subtitle,
        stage: OverlayStage::BurnIn,
        z_order: 1,
        start_flicks: 0,
        duration_flicks: SEC,
        text: Some("Where are we?".into()),
        ..Default::default()
    });
    let time = Rate::FPS_24.time_of(3);
    let gpu = compositor_from(&project, Accel::Always, true);
    let cpu = compositor_from(&project, Accel::Never, true);
    assert!(gpu.draws_on_gpu(time, 1.0));
    let (mean, off) = difference(&gpu.frame(time, 1.0), &cpu.frame(time, 1.0), 2);
    assert!(
        mean < 0.6 && off < 0.002,
        "mean {mean:.3}, {:.3}% off",
        off * 100.0
    );
}

/// Whether there is no GPU to compare with.
fn gauge_gpu_missing() -> bool {
    let missing = compositor(
        &format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=64x36 audio=48000\n\
             \x20 world seconds=1\n\
             \x20   output\n\
             \x20     overlay g1 kind=solid start=0 dur={SEC} style=\"{{\\\"color\\\":\\\"#336699\\\"}}\"\n"
        ),
        Accel::Always,
        false,
    )
    .draws_on_gpu(Rate::FPS_24.time_of(0), 1.0)
    .eq(&false);
    if missing {
        eprintln!("no GPU: nothing to compare");
    }
    missing
}

/// A second of test footage in `pixel` format, with what `args` says of its color.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn made_as(dir: &Path, name: &str, codec: &[&str], filter: &str) -> Option<String> {
    let path = dir.join(name);
    let output = Command::new(ffmpeg())
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi"])
        .args(["-i", "testsrc2=s=320x180:r=24:d=1"])
        .args(["-vf", filter])
        .args(codec)
        .arg(&path)
        .output()
        .expect("ffmpeg runs");
    // Not every FFmpeg has every encoder at every depth.
    output.status.success().then(|| path.display().to_string())
}

/// How far the GPU's frame of `project` is from the CPU's, as the mean and the worst of 999 in 1000
/// of its channels, and the worst of them all.
fn apart(project: &Project) -> Option<(f64, u8, u8)> {
    let make = |accel| {
        Compositor::new(
            project,
            Catalog::builtin(),
            &ComposeOptions {
                accel,
                keep_frames: false,
                ..ComposeOptions::default()
            },
        )
        .expect("composes")
    };
    let at = Rate::FPS_24.time_of(5);
    let gpu = make(Accel::Always);
    if !gpu.draws_on_gpu(at, 1.0) {
        return None;
    }
    let (on_gpu, on_cpu) = (gpu.frame(at, 1.0), make(Accel::Never).frame(at, 1.0));
    let mut off: Vec<u8> = on_gpu
        .rgba
        .iter()
        .zip(&on_cpu.rgba)
        .map(|(a, b)| a.abs_diff(*b))
        .collect();
    let mean = off.iter().map(|value| f64::from(*value)).sum::<f64>() / off.len() as f64;
    off.sort_unstable();
    Some((mean, off[off.len() * 999 / 1000], off[off.len() - 1]))
}

#[test]
fn frames_the_gpu_makes_from_their_planes_match_what_the_cpu_makes_of_them() {
    let dir = tempfile::tempdir().expect("a folder");
    let x264 = ["-c:v", "libx264", "-crf", "6"];
    let tagged = |matrix: &str, trc: &str, primaries: &str, pixel: &str, range: &str| {
        format!(
            "scale=out_color_matrix={matrix}:out_range={range},format={pixel},setparams=range={range}:colorspace={matrix}:color_trc={trc}:color_primaries={primaries}"
        )
    };
    let cases: Vec<(&str, Vec<&str>, String, &str)> = vec![
        ("plain", x264.to_vec(), "format=yuv420p".to_owned(), ""),
        (
            "bt709",
            x264.to_vec(),
            tagged("bt709", "bt709", "bt709", "yuv420p", "tv"),
            "",
        ),
        (
            "bt601",
            x264.to_vec(),
            tagged("smpte170m", "smpte170m", "smpte170m", "yuv420p", "tv"),
            "",
        ),
        (
            "bt2020",
            x264.to_vec(),
            tagged("bt2020nc", "bt709", "bt2020", "yuv420p", "tv"),
            "",
        ),
        (
            "full",
            x264.to_vec(),
            tagged("bt709", "bt709", "bt709", "yuv420p", "pc"),
            "",
        ),
        ("422", x264.to_vec(), "format=yuv422p".to_owned(), ""),
        ("444", x264.to_vec(), "format=yuv444p".to_owned(), ""),
        (
            "422_10",
            x264.to_vec(),
            "format=yuv422p10le".to_owned(),
            " bits=10",
        ),
        (
            "420_10",
            x264.to_vec(),
            "format=yuv420p10le".to_owned(),
            " bits=10",
        ),
        (
            "prores",
            vec!["-c:v", "prores_ks", "-profile:v", "3"],
            "format=yuv422p10le".to_owned(),
            " bits=10",
        ),
    ];
    let mut read = 0;
    for (name, codec, filter, fields) in cases {
        let extension = if name == "prores" { "mov" } else { "mp4" };
        let Some(path) = made_as(dir.path(), &format!("{name}.{extension}"), &codec, &filter)
        else {
            eprintln!("{name}: this FFmpeg cannot make it");
            continue;
        };
        let mut project = parse_project(&format!(
            "gauge 1\nproject name=\"t\"\n\
             media m path=\"{path}\" rate=24 dur=24f video=320x180{fields}\n\
             sequence s1 rate=24 size=320x180 audio=48000\n\
             \x20 world seconds=1\n\
             \x20   physics\n\
             \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
             \x20     media_source plate kind=backdrop_plate media=\"m\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur={SEC}\n\
             \x20   output\n\
             \x20     cut c1 observer=cam out=0 dur={SEC} world=0 opacity=0.99\n"
        ));
        let _ = &mut project;
        let Some((mean, most, worst)) = apart(&project) else {
            eprintln!("no GPU to compare with");
            return;
        };
        eprintln!("{name}: mean {mean:.3}, 99.9% within {most}, worst {worst}");
        assert!(mean < 0.5 && worst <= 3, "{name}: {mean} {most} {worst}");
        read += 1;
    }
    assert!(read >= 7, "only {read} of the cases could be made");
    let Some(path) = made_as(dir.path(), "odd.mp4", &x264, "scale=330:182,format=yuv420p") else {
        return;
    };
    let project = parse_project(&format!(
        "gauge 1\nproject name=\"t\"\n\
         media m path=\"{path}\" rate=24 dur=24f video=330x182\n\
         sequence s1 rate=24 size=330x182 audio=48000\n\
         \x20 world seconds=1\n\
         \x20   physics\n\
         \x20     sensor cam kind=camera pos=0,0,0 q=1,0,0,0\n\
         \x20     media_source plate kind=backdrop_plate media=\"m\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur={SEC}\n\
         \x20   output\n\
         \x20     cut c1 observer=cam out=0 dur={SEC} world=0 opacity=0.99\n"
    ));
    if let Some((mean, most, worst)) = apart(&project) {
        eprintln!("odd width: mean {mean:.3}, 99.9% within {most}, worst {worst}");
        assert!(mean < 0.5 && worst <= 3, "{mean} {most} {worst}");
    }
}

fn shape_overlay(id: &str, z: i32, dur: i64, params: Vec<(&str, Param)>) -> OutputOverlay {
    OutputOverlay {
        id: id.into(),
        kind: OverlayKind::Shape,
        stage: OverlayStage::PostGrade,
        z_order: z,
        start_flicks: 0,
        duration_flicks: dur,
        params: params.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
        ..Default::default()
    }
}

fn particles_overlay(id: &str, z: i32, dur: i64, params: Vec<(&str, Param)>) -> OutputOverlay {
    OutputOverlay {
        id: id.into(),
        kind: OverlayKind::Particles,
        stage: OverlayStage::PostGrade,
        z_order: z,
        start_flicks: 0,
        duration_flicks: dur,
        params: params.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
        ..Default::default()
    }
}

#[test]
fn shapes_and_particles_rasterize_on_gpu_and_match_cpu() {
    if gauge_gpu::shared().is_none() {
        eprintln!("no GPU; skipping");
        return;
    }
    let check_case = |name: &str, seconds: f64, overlays: Vec<OutputOverlay>, frames: &[i64]| {
        let mut project = empty_world_project("320x180", seconds, "");
        world_output_mut(&mut project).overlays = overlays;
        let gpu = compositor_from(&project, Accel::Always, false);
        let cpu = compositor_from(&project, Accel::Never, false);
        let mut outs = Vec::with_capacity(frames.len());
        for &frame_idx in frames {
            let at = Rate::FPS_24.time_of(frame_idx);
            let on_gpu = gpu
                .frame_on_gpu(at, 1.0)
                .unwrap_or_else(|| panic!("{name}@{frame_idx} fell back to CPU"));
            let on_cpu = cpu.frame(at, 1.0);
            let mut sum = 0u64;
            let mut worst = 0u8;
            for (&a, &b) in on_gpu.rgba.iter().zip(&on_cpu.rgba) {
                let d = a.abs_diff(b);
                sum += u64::from(d);
                worst = worst.max(d);
            }
            let mean = sum as f64 / on_gpu.rgba.len() as f64;
            assert!(
                mean < 0.3 && worst <= 3,
                "{name}@{frame_idx}: mean {mean:.3}, worst {worst}"
            );
            outs.push(on_gpu);
        }
        outs
    };

    // 1. Offset + Paint::Corners + trimmed/tapered stroke across repeated frames.
    let repeated = check_case(
        "shape corners tapered stroke",
        1.0,
        vec![shape_overlay(
            "s",
            1,
            SEC,
            vec![
                ("kind", text_val("rect")),
                ("width", num_val(0.85)),
                ("height", num_val(0.7)),
                ("round", num_val(0.08)),
                ("offset", num_val(0.02)),
                ("fill_kind", text_val("corners")),
                ("fill", color_val("#ff3040")),
                ("fill_2", color_val("#20d080")),
                ("fill_3", color_val("#3060ff")),
                ("fill_4", color_val("#f0e020")),
                ("stroke", color_val("#ffffff")),
                ("stroke_width", num_val(0.04)),
                ("trim_start", num_val(0.1)),
                ("trim_end", num_val(0.85)),
                ("trim_offset", num_val(0.2)),
                ("taper_start", num_val(0.25)),
                ("taper_end", num_val(0.2)),
            ],
        )],
        &[0, 1, 2],
    );
    assert_eq!(repeated[0].rgba, repeated[2].rgba);

    // 2. Remaining Paint modes: Radial, Checker, Grid + open smooth path.
    check_case(
        "shape radial star align-left",
        1.0,
        vec![shape_overlay(
            "s",
            1,
            SEC,
            vec![
                ("kind", text_val("star")),
                ("sides", num_val(5.0)),
                ("inner", num_val(0.45)),
                ("width", num_val(0.9)),
                ("height", num_val(0.9)),
                ("align", text_val("left")),
                ("fill_kind", text_val("radial")),
                ("fill", color_val("#ffe040")),
                ("fill_2", color_val("#8010c0")),
                ("fill_start_x", num_val(0.0)),
                ("fill_start_y", num_val(0.0)),
                ("fill_end_x", num_val(0.45)),
                ("fill_end_y", num_val(0.0)),
            ],
        )],
        &[4],
    );
    check_case(
        "shape checker polygon clipped-left",
        1.0,
        vec![shape_overlay(
            "s",
            1,
            SEC,
            vec![
                ("kind", text_val("polygon")),
                ("sides", num_val(6.0)),
                ("width", num_val(1.4)),
                ("height", num_val(0.85)),
                ("align", text_val("right")),
                ("fill_kind", text_val("checker")),
                ("fill_cell", num_val(0.1)),
                ("fill", color_val("#e06020")),
                ("fill_2", color_val("#182840")),
            ],
        )],
        &[4],
    );
    check_case(
        "shape grid + open smooth path",
        1.0,
        vec![
            shape_overlay(
                "bg",
                1,
                SEC,
                vec![
                    ("kind", text_val("rect")),
                    ("width", num_val(1.2)),
                    ("height", num_val(0.9)),
                    ("fill_kind", text_val("grid")),
                    ("fill_cell", num_val(0.12)),
                    ("fill_line", num_val(0.02)),
                    ("fill", color_val("#f0f0f0")),
                    ("fill_2", color_val("#203048")),
                ],
            ),
            shape_overlay(
                "curve",
                2,
                SEC,
                vec![
                    ("kind", text_val("path")),
                    ("closed", bool_val(false)),
                    ("smooth", bool_val(true)),
                    ("points", text_val("-0.6,-0.2 -0.2,0.3 0.2,-0.3 0.6,0.2")),
                    ("fill", color_val("#ffffff00")),
                    ("stroke", color_val("#ff8020")),
                    ("stroke_width", num_val(0.05)),
                    ("trim_end", num_val(0.8)),
                ],
            ),
        ],
        &[4],
    );

    // 3. Animated shape changing every frame (verifies GPU rasterizer does not serve stale cache).
    let anim = check_case(
        "shape animated linear",
        1.0,
        vec![shape_overlay(
            "s",
            1,
            SEC,
            vec![
                ("kind", text_val("rect")),
                ("width", anim_num(&[(0, 0.2), (12, 0.9)])),
                ("height", num_val(0.5)),
                ("fill_kind", text_val("linear")),
                ("fill", color_val("#ff2040")),
                ("fill_2", color_val("#20a0ff")),
            ],
        )],
        &[0, 4, 8],
    );
    assert_ne!(anim[0].rgba, anim[1].rgba);
    assert_ne!(anim[1].rgba, anim[2].rgba);

    // 4. Ballistic soft overlapping particles with color + size fade.
    check_case(
        "particles ballistic soft",
        2.0,
        vec![particles_overlay(
            "p",
            1,
            2 * SEC,
            vec![
                ("rate", num_val(180.0)),
                ("life", num_val(1.2)),
                ("velocity", num_val(0.35)),
                ("spread", num_val(240.0)),
                ("gravity", num_val(0.25)),
                ("size", num_val(0.06)),
                ("size_end", num_val(0.015)),
                ("soft", num_val(0.7)),
                ("color", color_val("#ff6020cc")),
                ("color_end", color_val("#2080ff40")),
                ("area_width", num_val(0.3)),
                ("area_height", num_val(0.15)),
                ("seed", num_val(42.0)),
            ],
        )],
        &[12, 24],
    );

    // 5. Simulated physics particles (drag + floor bounce + curl turbulence via gauge-sim).
    check_case(
        "particles simulated physics",
        2.0,
        vec![particles_overlay(
            "p",
            1,
            2 * SEC,
            vec![
                ("rate", num_val(90.0)),
                ("life", num_val(1.5)),
                ("velocity", num_val(0.25)),
                ("direction", num_val(90.0)),
                ("spread", num_val(60.0)),
                ("gravity", num_val(0.9)),
                ("drag", num_val(0.4)),
                ("bounce", num_val(0.75)),
                ("floor", num_val(0.35)),
                ("turbulence", num_val(0.2)),
                ("size", num_val(0.045)),
                ("size_end", num_val(0.02)),
                ("soft", num_val(0.5)),
                ("color", color_val("#40e0ffdd")),
                ("color_end", color_val("#ff40a060")),
                ("seed", num_val(7.0)),
            ],
        )],
        &[16, 28],
    );
}

#[test]
fn yuv420p_yuv420p10_and_async_stream_match_cpu() {
    use gauge_compose::PassOutput;
    if gauge_gpu::shared().is_none() {
        eprintln!("no GPU; skipping");
        return;
    }

    for (label, color_clause, fmt) in [
        ("sdr yuv420p", "", PassOutput::Yuv420p),
        ("sdr yuv420p10", "", PassOutput::Yuv420p10),
        ("pq yuv420p", " color=rec2100-pq", PassOutput::Yuv420p),
        ("pq yuv420p10", " color=rec2100-pq", PassOutput::Yuv420p10),
        ("hlg yuv420p10", " color=rec2100-hlg", PassOutput::Yuv420p10),
    ] {
        let mut project = empty_world_project("320x180", 0.5, color_clause);
        let mut plate = shape_overlay(
            "plate",
            1,
            12 * F24,
            vec![
                ("kind", text_val("rect")),
                ("width", num_val(1.0)),
                ("height", num_val(1.0)),
                ("fill_kind", text_val("corners")),
                ("fill", color_val("#e04030")),
                ("fill_2", color_val("#30d070")),
                ("fill_3", color_val("#2050e0")),
                ("fill_4", color_val("#f0c020")),
            ],
        );
        plate.stage = OverlayStage::PreGrade;
        let mut grade = fx_stdlib("g1", "grade.basic", &[("p2", 1.15)], &[]);
        grade
            .typed_params
            .insert("p0".into(), anim_num(&[(0, -0.2), (11, 0.5)]));
        let out = world_output_mut(&mut project);
        out.overlays.push(plate);
        out.optical_ops.push(grade);

        let gpu = compositor_from(&project, Accel::Always, false);
        let cpu = compositor_from(&project, Accel::Never, false);
        let times: Vec<_> = (0..6).map(|i| Rate::FPS_24.time_of(i)).collect();

        let mut streamed = Vec::new();
        gpu.stream_frames_as::<()>(
            &times,
            1.0,
            fmt,
            || Ok(()),
            |frame| {
                streamed.push(frame);
                Ok(())
            },
        )
        .expect("stream succeeds");
        assert_eq!(streamed.len(), times.len(), "{label}");

        for (idx, (&at, got)) in times.iter().zip(&streamed).enumerate() {
            let sync_gpu = gpu.frame_as(at, 1.0, fmt);
            assert_eq!(
                got.rgba, sync_gpu.rgba,
                "{label} frame {idx}: stream_frames_as must match frame_as byte-for-byte"
            );
            let on_cpu = cpu.frame_as(at, 1.0, fmt);
            assert_eq!(got.rgba.len(), on_cpu.rgba.len(), "{label} len");
            if fmt == PassOutput::Yuv420p {
                let worst = got
                    .rgba
                    .iter()
                    .zip(&on_cpu.rgba)
                    .map(|(a, b)| a.abs_diff(*b))
                    .max()
                    .unwrap_or(0);
                assert!(worst <= 2, "{label} frame {idx}: worst diff {worst} > 2");
            } else {
                let worst = got
                    .rgba
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(on_cpu.rgba.as_chunks::<2>().0.iter())
                    .map(|(a, b)| u16::from_le_bytes(*a).abs_diff(u16::from_le_bytes(*b)))
                    .max()
                    .unwrap_or(0);
                assert!(worst <= 4, "{label} frame {idx}: worst diff {worst} > 4");
            }
        }

        // Cancellation mid-stream returns caller error cleanly without deadlocking.
        let mut emitted = 0usize;
        let stopped = gpu.stream_frames_as::<&'static str>(
            &times,
            1.0,
            fmt,
            || Ok(()),
            |_frame| {
                emitted += 1;
                if emitted == 2 {
                    Err("cancelled")
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(stopped, Err("cancelled"));
        assert_eq!(emitted, 2);
    }
}

#[test]
fn dod_roi_tight_overlays_and_conservative_fullframe_match_cpu() {
    if gauge_gpu::shared().is_none() {
        eprintln!("no GPU; skipping");
        return;
    }
    let check = |name: &str, overlays: Vec<OutputOverlay>, captions: bool, frame_idx: i64| {
        let mut project = empty_world_project("640x360", 1.0, "");
        world_output_mut(&mut project).overlays = overlays;
        let gpu = compositor_from(&project, Accel::Always, captions);
        let cpu = compositor_from(&project, Accel::Never, captions);
        let at = Rate::FPS_24.time_of(frame_idx);
        let on_gpu = gpu
            .frame_on_gpu(at, 1.0)
            .unwrap_or_else(|| panic!("{name} fell back to CPU"));
        let on_cpu = cpu.frame(at, 1.0);
        let mut sum = 0u64;
        let mut worst = 0u8;
        for (&a, &b) in on_gpu.rgba.iter().zip(&on_cpu.rgba) {
            let d = a.abs_diff(b);
            sum += u64::from(d);
            worst = worst.max(d);
        }
        let mean = sum as f64 / on_gpu.rgba.len() as f64;
        assert!(
            mean < 0.3 && worst <= 3,
            "{name}: mean {mean:.4}, worst {worst}"
        );
    };

    // 1. Tight-RoI multi-overlay scene: small title + blur + sdf_outline + small linear-gradient
    //    stroked shape + particles + burned-in caption over a dark backdrop.
    {
        let mut badge = shape_overlay(
            "badge",
            2,
            SEC,
            vec![
                ("kind", text_val("ellipse")),
                ("width", num_val(0.18)),
                ("height", num_val(0.22)),
                ("fill_kind", text_val("linear")),
                ("fill", color_val("#ff6020")),
                ("fill_2", color_val("#ffe040")),
                ("stroke", color_val("#ffffff")),
                ("stroke_width", num_val(4.0)),
            ],
        );
        badge.rect_norm = [0.05, 0.1, 0.5, 0.5];
        badge.effects = vec![
            fx_op("b1", "blur", &[("p0", 5.0)], &[]),
            fx_stdlib("g1", "grade.basic", &[("p2", 1.3)], &[]),
        ];

        let mut title1 = title_overlay("title1", "GAUGE", "0.09", "#f0f8ff", 3);
        title1.rect_norm = [0.35, 0.15, 0.6, 0.5];
        title1.effects = vec![fx_op(
            "o1",
            "sdf_outline",
            &[("p0", 4.0)],
            &[("c0", "#30c0ff")],
        )];

        let mut sparks = particles_overlay(
            "sparks",
            4,
            SEC,
            vec![
                ("rate", num_val(30.0)),
                ("spread", num_val(0.15)),
                ("velocity", num_val(0.12)),
                ("size", num_val(6.0)),
                ("color", color_val("#60e0ff")),
            ],
        );
        sparks.effects = vec![fx_op("b2", "blur", &[("p0", 3.0)], &[])];

        let sub1 = OutputOverlay {
            id: "sub1".into(),
            kind: OverlayKind::Subtitle,
            stage: OverlayStage::BurnIn,
            z_order: 5,
            start_flicks: 0,
            duration_flicks: SEC,
            text: Some("Tight RoI caption".into()),
            ..Default::default()
        };

        check(
            "tight roi overlays + blur + outline + caption",
            vec![
                solid_overlay("bg", "#182436", OverlayStage::PreGrade, 0, SEC),
                badge,
                title1,
                sparks,
                sub1,
            ],
            true,
            8,
        );
    }

    // 2. Masked solid overlay + downscaled overlay.
    {
        let mut pip = solid_overlay("pip", "#40d090", OverlayStage::PostGrade, 2, SEC);
        pip.rect_norm = [0.55, 0.12, 0.35, 0.35];
        pip.masks.push(ellipse_mask("m1", 0.5, 0.5, 0.2, 0.25, 8.0));
        check(
            "tight roi masked solid + downscaled",
            vec![
                solid_overlay("bg", "#101820", OverlayStage::PreGrade, 0, SEC),
                pip,
            ],
            false,
            4,
        );
    }

    // 3. Transparency-breaking ops MUST match CPU without RoI clipping artifacts.
    {
        let mut dot = shape_overlay(
            "dot",
            2,
            SEC,
            vec![
                ("kind", text_val("ellipse")),
                ("width", num_val(0.16)),
                ("height", num_val(0.16)),
                ("fill", color_val("#20a0ff")),
            ],
        );
        dot.effects.push(fx_code(
            "inv",
            "vec4(color.xyz, clamp(1.0 - color.w, 0.0, 1.0))",
        ));
        check(
            "invariant fullframe invert alpha",
            vec![
                solid_overlay("bg", "#c04020", OverlayStage::PreGrade, 0, SEC),
                dot,
            ],
            false,
            2,
        );
    }
    {
        let mut t = title_overlay("t", "Hi", "0.08", "#ffffff", 2);
        t.effects.push(fx_stdlib(
            "fg",
            "grade.film_grain",
            &[("p0", 0.08), ("p1", 2.0)],
            &[],
        ));
        check(
            "invariant fullframe film grain",
            vec![
                solid_overlay("bg", "#203040", OverlayStage::PreGrade, 0, SEC),
                t,
            ],
            false,
            3,
        );
    }
    {
        let mut s = shape_overlay(
            "s",
            2,
            SEC,
            vec![
                ("kind", text_val("ellipse")),
                ("width", num_val(0.18)),
                ("height", num_val(0.18)),
                ("fill", color_val("#305080")),
            ],
        );
        s.effects = vec![
            fx_op("b1", "blur", &[("p0", 6.0)], &[]),
            fx_stdlib(
                "cdl",
                "grade.cdl",
                &[("p3", 0.12), ("p4", 0.12), ("p5", 0.12)],
                &[],
            ),
        ];
        check(
            "invariant fullframe nonzero offset color",
            vec![
                solid_overlay("bg", "#101018", OverlayStage::PreGrade, 0, SEC),
                s,
            ],
            false,
            2,
        );
    }

    // 4. Off-screen overlay produces exact backdrop match.
    {
        let mut off = shape_overlay(
            "off",
            2,
            SEC,
            vec![
                ("kind", text_val("rect")),
                ("width", num_val(0.2)),
                ("height", num_val(0.2)),
                ("fill", color_val("#ff00ff")),
            ],
        );
        off.rect_norm = [3.0, 3.0, 0.2, 0.2];
        off.effects.push(fx_op("b1", "blur", &[("p0", 8.0)], &[]));
        check(
            "offscreen empty roi early cull",
            vec![
                solid_overlay("bg", "#224466", OverlayStage::PreGrade, 0, SEC),
                off,
            ],
            false,
            2,
        );
    }
}

#[test]
fn wave7_gpu_source_sound_spectrum_and_waveform_match_cpu() {
    if gauge_gpu::shared().is_none() {
        eprintln!("no GPU; skipping");
        return;
    }
    // Synthesize a deterministic 1-second 48 kHz stereo PCM WAV without external tools.
    let dir = tempfile::tempdir().expect("tempdir");
    let wav_path = dir.path().join("tone.wav");
    {
        let rate = 48_000u32;
        let frames = rate as usize;
        let data_bytes = (frames * 2 * 2) as u32;
        let mut buf = Vec::with_capacity(44 + data_bytes as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        buf.extend_from_slice(b"WAVEfmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&2u16.to_le_bytes()); // stereo
        buf.extend_from_slice(&rate.to_le_bytes());
        buf.extend_from_slice(&(rate * 4).to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..frames {
            let t = i as f64 / f64::from(rate);
            let s = 0.45 * (std::f64::consts::TAU * 330.0 * t).sin()
                + 0.35 * (std::f64::consts::TAU * 1320.0 * t).sin()
                + 0.15 * (std::f64::consts::TAU * 4200.0 * t).sin();
            let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            buf.extend_from_slice(&q.to_le_bytes());
            buf.extend_from_slice(&q.to_le_bytes());
        }
        std::fs::write(&wav_path, &buf).expect("write wav");
    }
    let path_str = wav_path.to_string_lossy().replace('\\', "/");

    for (label, style_json) in [
        (
            "spectrum",
            r##"{\"kind\":\"spectrum\",\"width\":\"1.1\",\"height\":\"0.55\",\"bars\":\"32\",\"color\":\"#ff8830\"}"##,
        ),
        (
            "waveform",
            r##"{\"kind\":\"waveform\",\"width\":\"1.1\",\"height\":\"0.55\",\"bars\":\"64\",\"line\":\"0.015\",\"color\":\"#30d0ff\"}"##,
        ),
    ] {
        let document = format!(
            "gauge 1\n\
             project name=\"w7_sound\"\n\
             media a path=\"{path_str}\" rate=24 dur=24f audio=2ch@48000\n\
             sequence s1 rate=24 size=480x270 audio=48000\n\
             \x20 world seconds=1\n\
             \x20   physics\n\
             \x20     media_source a1 kind=audio_bed media=\"a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur={SEC}\n\
             \x20   output\n\
             \x20     overlay bg kind=solid start=0 dur={SEC} stage=pre_grade z=0 style=\"{{\\\"color\\\":\\\"#121824\\\"}}\"\n\
             \x20     overlay viz kind=sound_viz start=0 dur={SEC} stage=post_grade z=1 style=\"{style_json}\"\n"
        );
        let gpu = compositor(&document, Accel::Always, false);
        let cpu = compositor(&document, Accel::Never, false);
        let at = Rate::FPS_24.time_of(10);
        let on_gpu = gpu
            .frame_on_gpu(at, 1.0)
            .unwrap_or_else(|| panic!("SoundViz {label} fell back to CPU"));
        let on_cpu = cpu.frame(at, 1.0);
        let mut sum = 0u64;
        let mut worst = 0u8;
        let mut lit_pixels = 0usize;
        for (a, b) in on_gpu
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(on_cpu.rgba.as_chunks::<4>().0)
        {
            if a[0] > 40 || a[2] > 40 {
                lit_pixels += 1;
            }
            for c in 0..4 {
                let d = a[c].abs_diff(b[c]);
                sum += u64::from(d);
                worst = worst.max(d);
            }
        }
        let mean = sum as f64 / on_gpu.rgba.len() as f64;
        assert!(
            lit_pixels > 500,
            "SoundViz {label} drew too few pixels ({lit_pixels})"
        );
        assert!(
            mean < 0.3 && worst <= 3,
            "SoundViz {label} GPU vs CPU drifted: mean {mean:.4}, worst {worst}"
        );
    }
}
