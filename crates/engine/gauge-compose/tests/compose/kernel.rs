//! Layer-E `OutputGraph` programmable optical kernels (`optical_op` chain fusion, 4-AOV camera
//! optics `depth`/`normal`/`velocity`/`ids`, unified non-`map` operators `blur`/`unsharp`/`bloom`,
//! and programmable binary `ObserverCut` transitions).

use gauge_compose::{Accel, ComposeOptions, Compositor, Frame, Pass};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};

const HALF_SEC: i64 = 352_800_000;
const ONE_SEC: i64 = 705_600_000;

fn render_pass(document: &str, accel: Accel, pass: Pass, frame_idx: i64) -> Frame {
    let project = parse_document(document, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("parse failed: {errors:?}"))
        .project;
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel,
            pass,
            ..ComposeOptions::default()
        },
    )
    .expect("compositor builds")
    .frame(Rate::FPS_24.time_of(frame_idx), 1.0)
}

fn render(document: &str, accel: Accel, frame_idx: i64) -> Frame {
    render_pass(document, accel, Pass::Picture, frame_idx)
}

fn max_channel_diff(a: &Frame, b: &Frame) -> u8 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    a.rgba
        .iter()
        .zip(b.rgba.iter())
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

fn mean_channel_diff(a: &Frame, b: &Frame) -> f64 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let sum: u64 = a
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.rgba.as_chunks::<4>().0.iter())
        .map(|(pa, pb)| u64::from((0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0)))
        .sum();
    sum as f64 / (a.width as usize * a.height as usize).max(1) as f64
}

fn mean_rgb(f: &Frame) -> [f64; 3] {
    let mut sums = [0.0f64; 3];
    let n = (f.width as usize * f.height as usize).max(1) as f64;
    for px in f.rgba.as_chunks::<4>().0 {
        sums[0] += f64::from(px[0]);
        sums[1] += f64::from(px[1]);
        sums[2] += f64::from(px[2]);
    }
    [sums[0] / n, sums[1] / n, sums[2] / n]
}

fn pixel(f: &Frame, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * f.width + x) * 4) as usize;
    [f.rgba[i], f.rgba[i + 1], f.rgba[i + 2], f.rgba[i + 3]]
}

#[test]
fn programmable_optical_op_fuses_chain_and_matches_cpu_gpu_parity() {
    let doc = format!(
        concat!(
            "gauge 1\nproject name=\"KernelFxFusion\"\n",
            "sequence main rate=24 size=160x90 audio=48000\n",
            "  world seconds=1.0\n",
            "    physics gravity=0,0,0\n",
            "      sensor cam kind=camera pos=0,0,3 fov=50\n",
            "    output\n",
            "      cut c0 observer=cam out=0 dur={ONE_SEC} world=0\n",
            "      overlay bg kind=solid stage=pre_grade start=0 dur={ONE_SEC} style=\"{{\\\"color\\\":\\\"#cc6633\\\"}}\"\n",
            "      optical_op k0 kind=kernel.fx code=\"let s = lin_to_srgb(color.xyz); vec4(srgb_to_lin(clamp(s * vec3(1.1, 0.9, 1.2) + vec3(p0), vec3(0.0), vec3(1.0))), color.w)\" params=\"{{\\\"p0\\\":0.04}}\"\n",
            "      optical_op k1 kind=grade.teal_orange params=\"{{\\\"p0\\\":0.6}}\"\n",
            "      optical_op k2 kind=grade.vignette params=\"{{\\\"p0\\\":0.55,\\\"p1\\\":0.4}}\"\n",
        ),
        ONE_SEC = ONE_SEC,
    );
    let cpu = render(&doc, Accel::Never, 6);
    let center = ((45 * 160 + 80) * 4) as usize;
    let corner = ((4 * 160 + 4) * 4) as usize;
    assert!(
        cpu.rgba[center] > cpu.rgba[corner] + 15,
        "center={:?} corner={:?}",
        &cpu.rgba[center..center + 3],
        &cpu.rgba[corner..corner + 3]
    );
    if gauge_gpu::shared().is_some() {
        let gpu = render(&doc, Accel::Always, 6);
        let diff = max_channel_diff(&cpu, &gpu);
        assert!(
            diff <= 3,
            "CPU/GPU fused optical_op mismatch: max_diff={diff}"
        );
    }
}

#[test]
fn layer_e_3d_aov_optical_pipeline_reads_depth_normal_and_ids() {
    let base_scene = format!(
        concat!(
            "gauge 1\nproject name=\"LayerEAovOptics\"\n",
            "sequence main rate=24 size=160x90 audio=48000\n",
            "  world seconds=1.0\n",
            "    physics gravity=0,0,0\n",
            "      sensor cam kind=camera pos=0,0,3.2 fov=45\n",
            "      visual_mesh left_box pos=-0.7,0,0.4 color=0.85,0.15,0.1 graph=\"{{\\\"nodes\\\":[{{\\\"id\\\":\\\"b\\\",\\\"op\\\":\\\"seed_box\\\",\\\"size\\\":[0.8,0.8,0.8],\\\"divs\\\":[1,1,1]}}],\\\"output\\\":\\\"b\\\"}}\"\n",
            "      visual_mesh right_ball pos=0.75,0,-0.4 color=0.1,0.3,0.9 graph=\"{{\\\"nodes\\\":[{{\\\"id\\\":\\\"s\\\",\\\"op\\\":\\\"seed_sphere\\\",\\\"radius\\\":0.45,\\\"subdivisions\\\":3}}],\\\"output\\\":\\\"s\\\"}}\"\n",
            "      light key kind=directional pos=0.5,0.8,1.0 intensity=1.5\n",
            "      light amb kind=ambient intensity=0.25\n",
            "    output\n",
            "      cut c0 observer=cam out=0 dur={ONE_SEC} world=0\n",
        ),
        ONE_SEC = ONE_SEC,
    );
    let with_fog = format!(
        "{base_scene}      optical_op fog kind=optics.depth_fog aux=#a8c8f0 params=\"{{\\\"p0\\\":0.75,\\\"p1\\\":0.15}}\"\n      optical_op relight kind=optics.normal_relight aux=#ffe0b0 params=\"{{\\\"p0\\\":0.7,\\\"p1\\\":-0.4,\\\"p2\\\":0.8,\\\"p3\\\":0.6}}\"\n"
    );
    let plain = render(&base_scene, Accel::Never, 6);
    let optics = render(&with_fog, Accel::Never, 6);
    let m_plain = mean_rgb(&plain);
    let m_optics = mean_rgb(&optics);
    assert!(
        (m_optics[2] - m_plain[2]).abs() > 10.0,
        "AOV optics must modulate 3D render: plain={m_plain:?} optics={m_optics:?}"
    );

    // Pass::Ids 4th AOV (`optics.id_isolate`) isolates left_box and dims right_ball.
    let ids_frame = render_pass(&base_scene, Accel::Never, Pass::Ids, 6);
    let left_id = pixel(&ids_frame, 52, 45);
    let right_id = pixel(&ids_frame, 108, 45);
    assert!(
        left_id[..3] != right_id[..3],
        "left={left_id:?} right={right_id:?}"
    );
    let target_hex = format!("#{:02x}{:02x}{:02x}", left_id[0], left_id[1], left_id[2]);
    let isolated_doc = format!(
        "{base_scene}      optical_op iso kind=optics.id_isolate aux={target_hex} params=\"{{\\\"p0\\\":0.12,\\\"p1\\\":1.0,\\\"p2\\\":0.75}}\"\n"
    );
    let iso_cpu = render(&isolated_doc, Accel::Never, 6);
    let left_plain = pixel(&plain, 52, 45);
    let right_plain = pixel(&plain, 108, 45);
    let left_iso = pixel(&iso_cpu, 52, 45);
    let right_iso = pixel(&iso_cpu, 108, 45);
    assert!(
        left_iso[0].abs_diff(left_plain[0]) <= 5,
        "plain={left_plain:?} iso={left_iso:?}"
    );
    assert!(
        right_iso[2] + 25 < right_plain[2],
        "plain={right_plain:?} iso={right_iso:?}"
    );
    if gauge_gpu::shared().is_some() {
        let iso_gpu = render(&isolated_doc, Accel::Always, 6);
        assert!(mean_channel_diff(&iso_cpu, &iso_gpu) < 3.0);
    }
}

#[test]
fn observer_cut_dissolve_transition_blends_two_cameras() {
    let doc = format!(
        concat!(
            "gauge 1\nproject name=\"CutDissolve\"\n",
            "sequence main rate=24 size=160x90 audio=48000\n",
            "  world seconds=1.0\n",
            "    physics gravity=0,0,0\n",
            "      sensor cam_red kind=camera pos=-3,0,2 fov=50\n",
            "      sensor cam_blue kind=camera pos=3,0,2 fov=50\n",
            "      visual_mesh red_wall pos=-3,0,0 unlit=true color=0.9,0.05,0.05 graph=\"{{\\\"nodes\\\":[{{\\\"id\\\":\\\"b\\\",\\\"op\\\":\\\"seed_box\\\",\\\"size\\\":[4,4,0.1],\\\"divs\\\":[1,1,1]}}],\\\"output\\\":\\\"b\\\"}}\"\n",
            "      visual_mesh blue_wall pos=3,0,0 unlit=true color=0.05,0.05,0.9 graph=\"{{\\\"nodes\\\":[{{\\\"id\\\":\\\"b\\\",\\\"op\\\":\\\"seed_box\\\",\\\"size\\\":[4,4,0.1],\\\"divs\\\":[1,1,1]}}],\\\"output\\\":\\\"b\\\"}}\"\n",
            "    output\n",
            "      cut c0 observer=cam_red out=0 dur={HALF_SEC} world=0\n",
            "      cut c1 observer=cam_blue out={HALF_SEC} dur={HALF_SEC} world={HALF_SEC} transition=transition.dissolve trans_dur=352800000\n",
        ),
        HALF_SEC = HALF_SEC,
    );
    let before = pixel(&render(&doc, Accel::Never, 2), 80, 45);
    let mid = pixel(&render(&doc, Accel::Never, 12), 80, 45);
    let after = pixel(&render(&doc, Accel::Never, 22), 80, 45);
    assert!(before[0] > 200 && before[2] < 80, "before={before:?}");
    assert!(after[2] > 200 && after[0] < 80, "after={after:?}");
    assert!(mid[0] > 80 && mid[2] > 80, "mid={mid:?}");
}
