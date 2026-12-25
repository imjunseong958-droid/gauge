//! End-to-end integration and CPU/GPU parity tests for programmable kernels (`kernel.fx`),
//! 3D camera-attached 4-AOV optical pipelines (`depth`, `normal`, `velocity`, `ids`), unified
//! non-`map` operators (`blur`, `unsharp`, `bloom`, `bokeh`, `sdf_outline`), operator-monoid
//! multi-stage fusion, and programmable binary transitions (`kernel.transition`).

use gauge_compose::{Accel, ComposeOptions, Compositor, Frame, Pass};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};

fn render(document: &str, accel: Accel, frame_idx: i64) -> Frame {
    render_pass(document, accel, Pass::Picture, frame_idx)
}

fn render_pass(document: &str, accel: Accel, pass: Pass, frame_idx: i64) -> Frame {
    let project = parse_document(document, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("parse failed: {errors:?}"))
        .project;
    let comp = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel,
            pass,
            ..ComposeOptions::default()
        },
    )
    .expect("compositor builds");
    let at = Rate::FPS_24.time_of(frame_idx);
    comp.frame(at, 1.0)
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
    let mut sum_diff = 0u64;
    let pixels = (a.width as usize * a.height as usize).max(1) as f64;
    for (pa, pb) in a
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.rgba.as_chunks::<4>().0.iter())
    {
        let d = (0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
        sum_diff += u64::from(d);
    }
    sum_diff as f64 / pixels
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
fn programmable_kernel_fx_fuses_chain_and_matches_cpu_gpu_parity() {
    let doc = r#"gauge 1
project name="KernelFxFusion"
sequence main rate=24 size=160x90
  track V1 video
    clip bg gen=solid@1 at=0f dur=24f
      set color=#cc6633
      fx kernel.fx@1 code="let s = lin_to_srgb(color.xyz); vec4(srgb_to_lin(clamp(s * vec3(1.1, 0.9, 1.2) + vec3(p0), vec3(0.0), vec3(1.0))), color.w)" p0=0.04
      fx kernel.fx@1 stdlib="grade.teal_orange" p0=0.6
      fx kernel.fx@1 stdlib="grade.vignette" p0=0.55 p1=0.4
"#;
    let cpu = render(doc, Accel::Never, 6);
    let center = ((45 * 160 + 80) * 4) as usize;
    let corner = ((4 * 160 + 4) * 4) as usize;
    assert!(
        cpu.rgba[center] > cpu.rgba[corner] + 15,
        "vignette + fused chain should keep center brighter than corner: center={:?} corner={:?}",
        &cpu.rgba[center..center + 3],
        &cpu.rgba[corner..corner + 3]
    );

    if gauge_gpu::shared().is_some() {
        let gpu = render(doc, Accel::Always, 6);
        let diff = max_channel_diff(&cpu, &gpu);
        assert!(
            diff <= 2,
            "CPU vs GPU parity exceeded tolerance on fused kernel.fx chain: max_diff={diff}"
        );
    }
}

#[test]
fn camera_attached_3d_aov_optical_pipeline_reads_depth_normal_and_velocity() {
    let base_scene = r#"gauge 1
project name="CameraAovOptics"
sequence main rate=24 size=160x90
  track V1 video
    clip near_box gen=mesh@1 at=0f dur=24f
      set kind=box width=0.55 height=0.55 length=0.55 color=#e05030 z=0.3 x={0f:-0.25 23f:0.25} rotate_y={0f:-25 23f:25} rotate_x=15
  track V2 video
    clip far_ball gen=mesh@1 at=0f dur=24f
      set kind=sphere width=0.75 height=0.75 length=0.75 color=#3080e0 z=1.4 x=0.30
  track V3 video
    clip key_light gen=light@1 at=0f dur=24f
      set kind=directional x=0.5 y=-0.6 z=0.8 intensity=1.4
  track V4 video
    clip cam gen=camera@1 at=0f dur=24f
      set fov=40
"#;
    let with_camera_optics = format!(
        "{base_scene}      fx kernel.fx@1 stdlib=\"optics.depth_fog\" p0=0.75 p1=0.15 c0=#a8c8f0\n      fx kernel.fx@1 stdlib=\"optics.normal_relight\" p0=0.7 p1=-0.4 p2=0.8 p3=0.6 c0=#ffe0b0\n      fx kernel.fx@1 stdlib=\"optics.velocity_blur\" p0=1.2\n"
    );

    let plain_cpu = render(base_scene, Accel::Never, 10);
    let optics_cpu = render(&with_camera_optics, Accel::Never, 10);

    // Depth fog adds cool blue-white atmosphere to the far background while preserving rich 3D
    // tonal variation across the moving foreground box and background sphere.
    let m_plain = mean_rgb(&plain_cpu);
    let m_optics = mean_rgb(&optics_cpu);
    assert!(
        m_optics[2] > m_plain[2] + 30.0 && m_optics[0] < 210.0 && m_optics[2] < 245.0,
        "camera Depth+Normal+Velocity AOV pipeline must modulate 3D scene without clipping: plain={m_plain:?} optics={m_optics:?}"
    );
    let unique_r: std::collections::BTreeSet<u8> = optics_cpu
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| px[0])
        .collect();
    assert!(
        unique_r.len() > 20,
        "camera AOV render should preserve rich 3D tonal variation, got only {} unique R values",
        unique_r.len()
    );

    if gauge_gpu::shared().is_some() {
        let optics_gpu = render(&with_camera_optics, Accel::Always, 10);
        let mean_diff = mean_channel_diff(&optics_cpu, &optics_gpu);
        assert!(
            mean_diff < 2.5,
            "CPU vs GPU parity on 3D Camera AOV Optical Pipeline diverged: mean_diff={mean_diff}"
        );
    }
}

#[test]
fn camera_4th_aov_ids_isolates_3d_mesh_with_cpu_gpu_parity() {
    let base_scene = r#"gauge 1
project name="CameraIdsAov"
sequence main rate=24 size=160x90
  track V1 video
    clip left_box gen=mesh@1 at=0f dur=24f
      set kind=box width=0.55 height=0.55 length=0.55 color=#e03020 z=0.4 x=-0.32 rotate_y=-20 rotate_x=10
  track V2 video
    clip right_ball gen=mesh@1 at=0f dur=24f
      set kind=sphere width=0.55 height=0.55 length=0.55 color=#2060e0 z=0.4 x=0.32
  track V3 video
    clip key_light gen=light@1 at=0f dur=24f
      set kind=directional x=0.0 y=-0.4 z=0.9 intensity=1.5
  track V4 video
    clip cam gen=camera@1 at=0f dur=24f
      set fov=40
"#;
    let plain = render(base_scene, Accel::Never, 6);
    let ids_frame = render_pass(base_scene, Accel::Never, Pass::Ids, 6);

    // Find a solid interior pixel on the left box and on the right ball.
    let (lx, ly) = (44, 45);
    let (rx, ry) = (116, 45);
    let left_id = pixel(&ids_frame, lx, ly);
    let right_id = pixel(&ids_frame, rx, ry);
    assert!(
        left_id[3] > 200 && right_id[3] > 200 && left_id[..3] != right_id[..3],
        "expected distinct Pass::Ids colors for left_box and right_ball: left={left_id:?} right={right_id:?}"
    );
    let left_plain = pixel(&plain, lx, ly);
    let right_plain = pixel(&plain, rx, ry);
    assert!(
        left_plain[0] > left_plain[2] + 40 && right_plain[2] > right_plain[0] + 40,
        "base scene should have red left box and blue right ball: left={left_plain:?} right={right_plain:?}"
    );

    let target_hex = format!("#{:02x}{:02x}{:02x}", left_id[0], left_id[1], left_id[2]);
    let isolated_doc = format!(
        "{base_scene}      fx kernel.fx@1 stdlib=\"optics.id_isolate\" c0={target_hex} p0=0.12 p1=1.0 p2=0.75\n"
    );
    let iso_cpu = render(&isolated_doc, Accel::Never, 6);
    let left_iso = pixel(&iso_cpu, lx, ly);
    let right_iso = pixel(&iso_cpu, rx, ry);

    // Target mesh (`left_box`) stays vivid red (matches plain picture).
    assert!(
        left_iso[0].abs_diff(left_plain[0]) <= 3 && left_iso[0] > left_iso[2] + 40,
        "isolated left_box should preserve vivid color: plain={left_plain:?} isolated={left_iso:?}"
    );
    // Non-target mesh (`right_ball`) is desaturated and dimmed sharply.
    let right_chroma = right_iso[2].abs_diff(right_iso[0]);
    assert!(
        right_chroma <= 3 && right_iso[2] + 35 < right_plain[2],
        "non-target right_ball should be desaturated and dimmed: plain={right_plain:?} isolated={right_iso:?}"
    );

    if gauge_gpu::shared().is_some() {
        let iso_gpu = render(&isolated_doc, Accel::Always, 6);
        let mean_diff = mean_channel_diff(&iso_cpu, &iso_gpu);
        assert!(
            mean_diff < 2.5,
            "CPU vs GPU parity on Pass::Ids 4th AOV (`optics.id_isolate`) diverged: mean_diff={mean_diff}"
        );
    }
}

#[test]
fn kernel_fx_unified_ops_blur_unsharp_bloom_bokeh_sdf_outline_match_cpu_gpu_parity() {
    // High-contrast scene: bright center square over dark navy background, nested so clip effects
    // see the full composite picture. (`sequence main` must come first as the program sequence.)
    let base_nested = |fx_lines: &str| -> String {
        format!(
            r#"gauge 1
project name="UnifiedOps"
sequence main rate=24 size=160x90
  track V1 video
    clip c1 seq=inner src=0f at=0f dur=24f
{fx_lines}sequence inner rate=24 size=160x90
  track V1 video
    clip bg gen=solid@1 at=0f dur=24f
      set color=#182030
  track V2 video
    clip sq gen=solid@1 at=0f dur=24f
      set color=#ffffff scale=0.25
"#
        )
    };

    let plain = render(&base_nested(""), Accel::Never, 4);

    // 1. op=blur (Dual Kawase multiscale pyramid blur)
    let blur_doc = base_nested("      fx kernel.fx@1 op=blur p0=6\n");
    let blur_cpu = render(&blur_doc, Accel::Never, 4);
    // Just outside the sharp square border, blur spreads light from the white square into dark bg.
    let border_plain = pixel(&plain, 56, 45);
    let border_blur = pixel(&blur_cpu, 56, 45);
    assert!(
        border_blur[0] > border_plain[0] + 15,
        "op=blur should soften edges outward: plain={border_plain:?} blur={border_blur:?}"
    );
    if gauge_gpu::shared().is_some() {
        let blur_gpu = render(&blur_doc, Accel::Always, 4);
        let diff = max_channel_diff(&blur_cpu, &blur_gpu);
        assert!(diff <= 2, "op=blur CPU/GPU parity failed: max_diff={diff}");
    }

    // 2. op=unsharp (pyramid unsharp mask with threshold)
    let unsharp_doc = base_nested(
        "      fx kernel.fx@1 op=blur p0=2\n      fx kernel.fx@1 op=unsharp p0=1.5 p1=2.0 p2=0.01\n",
    );
    let soft_only = render(
        &base_nested("      fx kernel.fx@1 op=blur p0=2\n"),
        Accel::Never,
        4,
    );
    let unsharp_cpu = render(&unsharp_doc, Accel::Never, 4);
    assert!(
        max_channel_diff(&soft_only, &unsharp_cpu) > 10,
        "op=unsharp should visibly sharpen blurred edges"
    );
    if gauge_gpu::shared().is_some() {
        let unsharp_gpu = render(&unsharp_doc, Accel::Always, 4);
        let diff = max_channel_diff(&unsharp_cpu, &unsharp_gpu);
        assert!(
            diff <= 2,
            "op=unsharp CPU/GPU parity failed: max_diff={diff}"
        );
    }

    // 3. op=bloom (multiscale HDR anamorphic optical bloom)
    let bloom_doc =
        base_nested("      fx kernel.fx@1 op=bloom p0=0.4 p1=0.3 p2=1.4 p3=18 p4=0.5 c0=#88ddff\n");
    let bloom_cpu = render(&bloom_doc, Accel::Never, 4);
    let halo_plain = pixel(&plain, 48, 45);
    let halo_bloom = pixel(&bloom_cpu, 48, 45);
    assert!(
        halo_bloom[2] > halo_plain[2] + 15,
        "op=bloom should emit cyan-tinted optical halo into surround: plain={halo_plain:?} bloom={halo_bloom:?}"
    );
    if gauge_gpu::shared().is_some() {
        let bloom_gpu = render(&bloom_doc, Accel::Always, 4);
        let diff = max_channel_diff(&bloom_cpu, &bloom_gpu);
        assert!(diff <= 3, "op=bloom CPU/GPU parity failed: max_diff={diff}");
    }

    // 4. op=bokeh (SVD low-rank polygonal aperture bokeh)
    let bokeh_doc = base_nested("      fx kernel.fx@1 op=bokeh p0=5 p1=6 p2=15\n");
    let bokeh_cpu = render(&bokeh_doc, Accel::Never, 4);
    let bokeh_edge = pixel(&bokeh_cpu, 57, 45);
    assert!(
        bokeh_edge[0] > border_plain[0] + 10,
        "op=bokeh should convolve bright square with polygonal PSF: plain={border_plain:?} bokeh={bokeh_edge:?}"
    );
    if gauge_gpu::shared().is_some() {
        let bokeh_gpu = render(&bokeh_doc, Accel::Always, 4);
        let diff = max_channel_diff(&bokeh_cpu, &bokeh_gpu);
        assert!(diff <= 2, "op=bokeh CPU/GPU parity failed: max_diff={diff}");
    }

    // 5. op=sdf_outline (JFA alpha distance outline)
    let outline_doc = r#"gauge 1
project name="SdfOutlineOp"
sequence main rate=24 size=160x90
  track V1 video
    clip fg gen=solid@1 at=0f dur=24f
      set color=#2266dd
      mask m rect=0.35,0.3,0.65,0.7
      fx kernel.fx@1 op=sdf_outline p0=4 c0=#ffdd22
"#;
    let outline_cpu = render(outline_doc, Accel::Never, 4);
    // Inside mask stays blue; 2px outside mask border (x=54, y=45) is yellow outline; far corner is black.
    let inside = pixel(&outline_cpu, 80, 45);
    let rim = pixel(&outline_cpu, 54, 45);
    let far = pixel(&outline_cpu, 8, 8);
    assert!(
        inside[2] > 180 && inside[0] < 80,
        "sdf_outline must preserve interior fill: {inside:?}"
    );
    assert!(
        rim[0] > 200 && rim[1] > 180 && rim[2] < 80,
        "sdf_outline must draw yellow outline outside alpha contour: {rim:?}"
    );
    assert_eq!(far, [0, 0, 0, 255], "far outside should remain dark");
    if gauge_gpu::shared().is_some() {
        let outline_gpu = render(outline_doc, Accel::Always, 4);
        let diff = max_channel_diff(&outline_cpu, &outline_gpu);
        assert!(
            diff <= 2,
            "op=sdf_outline CPU/GPU parity failed: max_diff={diff}"
        );
    }
}

#[test]
fn programmable_kernel_transition_mixes_and_matches_cpu_gpu_parity() {
    let doc = r#"gauge 1
project name="KernelTransition"
sequence main rate=24 size=160x90
  track V1 video
    clip a gen=solid@1 at=0f dur=24f
      set color=#dd3322
    clip b gen=solid@1 at=24f dur=24f
      set color=#2266dd
    transition t1 from=a to=b fx=kernel.transition@1 dur=12f stdlib="transition.radial_wave" p0=20 p1=0.9
"#;
    let before = render(doc, Accel::Never, 6);
    let mid_cpu = render(doc, Accel::Never, 24);
    let after = render(doc, Accel::Never, 40);

    let m_before = mean_rgb(&before);
    let m_mid = mean_rgb(&mid_cpu);
    let m_after = mean_rgb(&after);

    assert!(
        m_before[0] > 180.0 && m_before[2] < 80.0,
        "before cut should be clip A red: {m_before:?}"
    );
    assert!(
        m_after[2] > 180.0 && m_after[0] < 80.0,
        "after cut should be clip B blue: {m_after:?}"
    );
    assert!(
        m_mid[0] > 40.0 && m_mid[2] > 40.0,
        "midpoint of kernel.transition should blend both A and B: {m_mid:?}"
    );

    if gauge_gpu::shared().is_some() {
        let mid_gpu = render(doc, Accel::Always, 24);
        let diff = max_channel_diff(&mid_cpu, &mid_gpu);
        assert!(
            diff <= 2,
            "CPU vs GPU parity failed on kernel.transition: max_diff={diff}"
        );
    }
}

#[test]
fn all_stdlib_kernels_compile_valid_gpu_compute_pipelines() {
    assert_eq!(
        gauge_kernel::stdlib::ALL.len(),
        38,
        "expected all 38 stdlib kernels"
    );
    assert_eq!(
        gauge_model::kernel_stdlib::ALL.len(),
        gauge_kernel::stdlib::ALL.len(),
        "gauge_model::kernel_stdlib::ALL drifted from gauge_kernel::stdlib::ALL"
    );
    for (meta, k) in gauge_model::kernel_stdlib::ALL
        .iter()
        .zip(gauge_kernel::stdlib::ALL.iter())
    {
        assert_eq!(meta.id, k.id, "stdlib id mismatch");
        assert_eq!(
            meta.summary, k.summary,
            "stdlib summary mismatch for {}",
            k.id
        );
        assert_eq!(
            meta.defaults, k.defaults,
            "stdlib defaults mismatch for {}",
            k.id
        );
        let expected_kind = match k.kind {
            gauge_kernel::stdlib::StdlibKind::Optics => {
                gauge_model::kernel_stdlib::KernelStdlibKind::Optics
            }
            gauge_kernel::stdlib::StdlibKind::Effect => {
                gauge_model::kernel_stdlib::KernelStdlibKind::Effect
            }
            gauge_kernel::stdlib::StdlibKind::Transition => {
                gauge_model::kernel_stdlib::KernelStdlibKind::Transition
            }
            gauge_kernel::stdlib::StdlibKind::Surface => {
                gauge_model::kernel_stdlib::KernelStdlibKind::Surface
            }
        };
        assert_eq!(
            meta.kind, expected_kind,
            "stdlib kind mismatch for {}",
            k.id
        );
    }
    let Some(gpu) = gauge_gpu::shared() else {
        return;
    };
    for entry in gauge_kernel::stdlib::ALL {
        let is_surface = entry.kind == gauge_kernel::stdlib::StdlibKind::Surface;
        let prog = match entry.kind {
            gauge_kernel::stdlib::StdlibKind::Surface => {
                gauge_kernel::program::CompiledProgram::compile_surface(entry.code)
            }
            // A transition's `aux` is its third picture, on a binding of its own.
            gauge_kernel::stdlib::StdlibKind::Transition => {
                gauge_kernel::program::CompiledProgram::compile_transition(entry.code)
            }
            _ => gauge_kernel::program::CompiledProgram::compile(entry.code),
        }
        .unwrap_or_else(|e| panic!("stdlib `{}` failed to compile: {e}", entry.id));
        let shader = prog.emit_wgsl();
        let aov = shader.inputs.needs_aov_layout();
        gpu.build(|device| {
            let layout = if is_surface {
                gauge_gpu::surface_kernel_layout(device)
            } else if aov {
                gauge_gpu::aov_kernel_layout(device)
            } else {
                gauge_gpu::kernel_layout(device)
            };
            let module = device.create_shader_module(gauge_gpu::wgpu::ShaderModuleDescriptor {
                label: Some(entry.id),
                source: gauge_gpu::wgpu::ShaderSource::Wgsl(shader.wgsl.into()),
            });
            let pl = device.create_pipeline_layout(&gauge_gpu::wgpu::PipelineLayoutDescriptor {
                label: Some(entry.id),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let _pipe =
                device.create_compute_pipeline(&gauge_gpu::wgpu::ComputePipelineDescriptor {
                    label: Some(entry.id),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(shader.entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                });
        })
        .unwrap_or_else(|e| {
            panic!(
                "stdlib `{}` WGSL failed Vulkan compilation: {e:?}",
                entry.id
            )
        });
    }
}

fn subdivided_icosphere(radius: f64, subdivisions: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let phi = 0.5 * (1.0 + 5.0f64.sqrt());
    let norm = |p: [f64; 3]| -> [f64; 3] {
        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        [p[0] / l * radius, p[1] / l * radius, p[2] / l * radius]
    };
    let mut verts = vec![
        norm([-1.0, phi, 0.0]),
        norm([1.0, phi, 0.0]),
        norm([-1.0, -phi, 0.0]),
        norm([1.0, -phi, 0.0]),
        norm([0.0, -1.0, phi]),
        norm([0.0, 1.0, phi]),
        norm([0.0, -1.0, -phi]),
        norm([0.0, 1.0, -phi]),
        norm([phi, 0.0, -1.0]),
        norm([phi, 0.0, 1.0]),
        norm([-phi, 0.0, -1.0]),
        norm([-phi, 0.0, 1.0]),
    ];
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..subdivisions {
        let mut midpoints = std::collections::HashMap::<(u32, u32), u32>::new();
        let mut next = Vec::with_capacity(tris.len() * 4);
        let mut mid = |a: u32, b: u32, vs: &mut Vec<[f64; 3]>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            *midpoints.entry(key).or_insert_with(|| {
                let pa = vs[a as usize];
                let pb = vs[b as usize];
                let idx = vs.len() as u32;
                vs.push(norm([
                    0.5 * (pa[0] + pb[0]),
                    0.5 * (pa[1] + pb[1]),
                    0.5 * (pa[2] + pb[2]),
                ]));
                idx
            })
        };
        for [a, b, c] in tris {
            let ab = mid(a, b, &mut verts);
            let bc = mid(b, c, &mut verts);
            let ca = mid(c, a, &mut verts);
            next.push([a, ab, ca]);
            next.push([b, bc, ab]);
            next.push([c, ca, bc]);
            next.push([ab, bc, ca]);
        }
        tris = next;
    }
    (verts, tris)
}

#[test]
fn dec_icosphere_surface_kernel_opencl_and_vulkan_gpu_parity() {
    use gauge_geom::dec::CotangentOperator;
    use gauge_kernel::program::{
        pack_surface_points, CompiledProgram, ProgramUniforms, StageParams, SurfacePoint,
        SURFACE_WORKGROUP_SIZE,
    };

    // 2 subdivisions => 162 vertices (intentionally not a multiple of workgroup_size 64).
    let radius = 1.5f64;
    let (verts, tris) = subdivided_icosphere(radius, 2);
    assert_eq!(verts.len(), 162);
    let normals: Vec<[f64; 3]> = verts
        .iter()
        .map(|p| [p[0] / radius, p[1] / radius, p[2] / radius])
        .collect();
    let op = CotangentOperator::build(&verts, &tris).expect("CotangentOperator builds");
    let curv = op
        .signed_mean_curvature(&verts, &normals)
        .expect("signed_mean_curvature succeeds");
    let expected_h = 1.0 / radius;
    let mean_h = curv.iter().sum::<f64>() / curv.len() as f64;
    assert!(
        (mean_h - expected_h).abs() / expected_h < 0.02,
        "icosphere mean curvature {mean_h} diverged from 1/R={expected_h}"
    );

    let eye = [0.0f64, 0.8, 4.2];
    let points: Vec<SurfacePoint> = verts
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let n = normals[i];
            let dv = [eye[0] - p[0], eye[1] - p[1], eye[2] - p[2]];
            let vl = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
            let u = 0.5 + n[2].atan2(n[0]) / std::f64::consts::TAU;
            let v = 0.5 - n[1].clamp(-1.0, 1.0).asin() / std::f64::consts::PI;
            SurfacePoint {
                uv: [u as f32, v as f32],
                world_pos: [p[0] as f32, p[1] as f32, p[2] as f32],
                normal: [n[0] as f32, n[1] as f32, n[2] as f32],
                view_dir: [
                    (dv[0] / vl) as f32,
                    (dv[1] / vl) as f32,
                    (dv[2] / vl) as f32,
                ],
                base_color: [
                    0.2 + 0.6 * u as f32,
                    0.15 + 0.55 * v as f32,
                    0.3 + 0.4 * (0.5 + 0.5 * n[1] as f32),
                    0.92,
                ],
                roughness: 0.2 + 0.6 * v as f32,
                metallic: 0.1 + 0.7 * (0.5 + 0.5 * n[0] as f32),
                curvature: curv[i] as f32,
            }
        })
        .collect();

    // Multi-stage Surface PBR shader with Schlick Fresnel, GGX-style roughness lobe,
    // DEC curvature ridge highlight, integer lattice hash21, and an adjacent sRGB gauge pair.
    let s0 = r#"
        let n = normalize(normal);
        let v = normalize(view_dir);
        let l = normalize(vec3(0.45, 0.75, 0.48));
        let h = normalize(v + l);
        let ndotl = max(dot(n, l), 0.0);
        let ndoth = max(dot(n, h), 0.0);
        let ndotv = max(dot(n, v), 0.0);
        let a = max(roughness * roughness, 0.02);
        let denom = ndoth * ndoth * (a * a - 1.0) + 1.0;
        let d_ggx = (a * a) / max(PI * denom * denom, 1e-4);
        let f0 = mix(vec3(0.04), base_color.xyz, metallic);
        let f = f0 + (vec3(1.0) - f0) * pow(1.0 - ndotv, 5.0);
        let diff = base_color.xyz * (1.0 - metallic) * ndotl / PI;
        let ridge = clamp(curvature * p0, -0.5, 0.8);
        let grain = (hash21(uv * 32.0) - 0.5) * 0.015;
        let lit = max(diff + f * d_ggx * 0.18 + c0.xyz * ridge * 0.25 + vec3(grain), vec3(0.0));
        vec4(srgb_to_lin(clamp(lin_to_srgb(lit), vec3(0.0), vec3(1.0))), base_color.w)
    "#;
    let s1 = r#"
        let s = lin_to_srgb(base_color.xyz);
        let tone = clamp(s * (1.0 + p0 * sin(world_pos.y + time)), vec3(0.0), vec3(1.0));
        vec4(srgb_to_lin(tone), base_color.w)
    "#;
    let prog = CompiledProgram::compose_surface(&[s0, s1]).expect("compose_surface compiles");
    assert!(prog.stats().gauge_cancellations > 0);
    let shader = prog.emit_surface_wgsl().expect("emit_surface_wgsl");

    // 1. Validate WGSL via Naga AND translate every entry point to OpenCL C (`exact=false/true`),
    //    including minimal shaders that leave most surface storage slots unused.
    assert_eq!(
        gauge_gpu::written_for_opencl(&shader.wgsl),
        Ok(1),
        "Surface WGSL must translate cleanly to OpenCL C"
    );
    for minimal in [
        "vec4(1.0, 0.0, 0.0, 1.0)",
        "vec4(roughness, 0.0, 0.0, 1.0)",
        "vec4(metallic, curvature, uv.x, 1.0)",
    ] {
        let min_wgsl = CompiledProgram::compile_surface(minimal)
            .unwrap()
            .emit_surface_wgsl()
            .unwrap()
            .wgsl;
        assert_eq!(
            gauge_gpu::written_for_opencl(&min_wgsl),
            Ok(1),
            "minimal surface shader `{minimal}` must translate cleanly to OpenCL C"
        );
    }

    // 2. Live Vulkan / software-Vulkan GPU == CPU parity across unaligned 162 vertices,
    //    exercising partial mix, dry short-circuit, clamped extremes, and NaN mix.
    let Some(gpu) = gauge_gpu::shared() else {
        return;
    };
    let (layout, pipeline) = gpu
        .build(|device| {
            let layout = gauge_gpu::surface_kernel_layout(device);
            let module = device.create_shader_module(gauge_gpu::wgpu::ShaderModuleDescriptor {
                label: Some("dec-surface-pbr"),
                source: gauge_gpu::wgpu::ShaderSource::Wgsl(shader.wgsl.clone().into()),
            });
            let pl = device.create_pipeline_layout(&gauge_gpu::wgpu::PipelineLayoutDescriptor {
                label: Some("dec-surface-pbr-pl"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipe =
                device.create_compute_pipeline(&gauge_gpu::wgpu::ComputePipelineDescriptor {
                    label: Some("dec-surface-pbr-pipe"),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(shader.entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                });
            (layout, pipe)
        })
        .expect("Surface PBR WGSL compiles on GPU");

    let packed_pts = pack_surface_points(&points);
    for mix in [0.65f32, 0.0f32, 1.0f32, -0.5f32, 1.5f32, f32::NAN] {
        let uniforms = ProgramUniforms {
            time: 1.2,
            progress: 0.5,
            onset: 0.1,
            mix,
            audio: [0.0; 4],
            stages: vec![
                StageParams {
                    p: [0.45, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    c0: [0.95, 0.85, 0.7, 1.0],
                    ..StageParams::default()
                },
                StageParams {
                    p: [0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    ..StageParams::default()
                },
            ],
        };
        let cpu = prog.eval_surface_slice(&points, &uniforms);
        let gpu_out = gpu
            .dispatch_surface_kernel(
                &layout,
                &pipeline,
                &uniforms.pack_padded(),
                &packed_pts,
                points.len(),
                SURFACE_WORKGROUP_SIZE,
            )
            .expect("dispatch_surface_kernel succeeds");
        assert_eq!(gpu_out.len(), cpu.len());
        let mut max_diff = 0.0f32;
        for (i, (c, g)) in cpu.iter().zip(gpu_out.iter()).enumerate() {
            for ch in 0..4 {
                assert!(g[ch].is_finite(), "non-finite GPU output at v={i} ch={ch}");
                max_diff = max_diff.max((c[ch] - g[ch]).abs());
            }
        }
        assert!(
            max_diff < 1e-4,
            "Surface GPU vs CPU parity failed for mix={mix}: max_diff={max_diff}"
        );
    }

    // Constant shader at mix=1.0 must bypass non-finite base_color without NaN on GPU too.
    let const_shader = CompiledProgram::compile_surface("vec4(0.25, 0.5, 0.75, 1.0)")
        .unwrap()
        .emit_surface_wgsl()
        .unwrap();
    let const_pipe = gpu
        .build(|device| {
            let module = device.create_shader_module(gauge_gpu::wgpu::ShaderModuleDescriptor {
                label: Some("const-surface"),
                source: gauge_gpu::wgpu::ShaderSource::Wgsl(const_shader.wgsl.into()),
            });
            let pl = device.create_pipeline_layout(&gauge_gpu::wgpu::PipelineLayoutDescriptor {
                label: Some("const-surface-pl"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&gauge_gpu::wgpu::ComputePipelineDescriptor {
                label: Some("const-surface-pipe"),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(const_shader.entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        })
        .expect("const Surface WGSL compiles on GPU");
    let inf_pt = SurfacePoint {
        base_color: [f32::INFINITY, f32::NAN, 0.0, 1.0],
        ..SurfacePoint::default()
    };
    let u_one = ProgramUniforms::default().pack_padded();
    let const_out = gpu
        .dispatch_surface_kernel(
            &layout,
            &const_pipe,
            &u_one,
            &pack_surface_points(&[inf_pt]),
            1,
            SURFACE_WORKGROUP_SIZE,
        )
        .expect("const dispatch succeeds");
    assert_eq!(const_out, vec![[0.25, 0.5, 0.75, 1.0]]);

    // Empty dispatch succeeds cleanly; mis-sized/truncated/invalid calls return None.
    let empty_u = ProgramUniforms::default().pack_padded();
    let empty = gpu
        .dispatch_surface_kernel(&layout, &pipeline, &empty_u, &[], 0, SURFACE_WORKGROUP_SIZE)
        .expect("empty dispatch succeeds");
    assert!(empty.is_empty());
    assert!(gpu
        .dispatch_surface_kernel(
            &layout,
            &pipeline,
            &empty_u,
            &packed_pts[..packed_pts.len() - 1],
            points.len(),
            SURFACE_WORKGROUP_SIZE,
        )
        .is_none());
    assert!(gpu
        .dispatch_surface_kernel(
            &layout,
            &pipeline,
            &empty_u,
            &packed_pts[..4],
            1,
            SURFACE_WORKGROUP_SIZE,
        )
        .is_none());
    assert!(gpu
        .dispatch_surface_kernel(
            &layout,
            &pipeline,
            &empty_u,
            &packed_pts[..5],
            0,
            SURFACE_WORKGROUP_SIZE,
        )
        .is_none());
    assert!(gpu
        .dispatch_surface_kernel(&layout, &pipeline, &empty_u, &packed_pts, points.len(), 0)
        .is_none());
    let unpadded_u = ProgramUniforms::default().pack();
    assert!(gpu
        .dispatch_surface_kernel(
            &layout,
            &pipeline,
            &unpadded_u,
            &packed_pts,
            points.len(),
            SURFACE_WORKGROUP_SIZE,
        )
        .is_none());
}

#[test]
fn mesh_surface_kernel_dec_curvature_fuses_and_matches_cpu_gpu_and_resolution_invariance() {
    let base_scene = |size: &str, effects: &str| {
        format!(
            r#"gauge 1
project name="SurfaceKernelMesh"
sequence main rate=24 size={size}
  track V1 video
    clip orb gen=mesh@1 at=0f dur=24f
      set kind=sphere width=0.72 height=0.72 length=0.72 color=#887766 roughness=0.55 z=0.45 rotate_y=25
{effects}  track V2 video
    clip cube gen=mesh@1 at=0f dur=24f
      set kind=box width=0.40 height=0.40 length=0.40 color=#5588aa x=0.42 z=0.60 rotate_x=22 rotate_y=-30
      fx kernel.fx@1 op=surface stdlib="surface.rim_fresnel" p0=2.5 p1=0.9 c0=#55ddff
  track V3 video
    clip key_light gen=light@1 at=0f dur=24f
      set kind=directional x=0.4 y=-0.5 z=0.8 intensity=1.3
  track V4 video
    clip cam gen=camera@1 at=0f dur=24f
      set fov=40
"#
        )
    };

    let plain = render(&base_scene("160x90", ""), Accel::Never, 6);
    let curved_fx = r#"      fx kernel.fx@1 op=surface stdlib="surface.curvature_cavity" p0=1.2 p1=0.35 c0=#ff4422 c1=#112233
      fx kernel.fx@1 op=surface code="let s = lin_to_srgb(base_color.xyz); let w = clamp(s + vec3(0.0, 0.05 * sin(world_pos.y * 6.0 + time), 0.08 * clamp(curvature, 0.0, 3.0)), vec3(0.0), vec3(1.0)); vec4(srgb_to_lin(w), base_color.w)"
"#;
    let doc_160 = base_scene("160x90", curved_fx);
    let doc_320 = base_scene("320x180", curved_fx);

    let cpu_160 = render(&doc_160, Accel::Never, 6);
    let center_plain = pixel(&plain, 80, 45);
    let center_curved = pixel(&cpu_160, 80, 45);
    assert!(
        center_curved[0] > center_plain[0] + 15 || center_curved[2] > center_plain[2] + 10,
        "DEC curvature + surface shader must visibly modulate rendered mesh center: plain={center_plain:?} curved={center_curved:?}"
    );

    // Resolution invariance: world_pos and DEC curvature are evaluated in frame-height units, so
    // the same screen-space point at 160x90 and 320x180 must agree tightly.
    let cpu_320 = render(&doc_320, Accel::Never, 6);
    let center_320 = pixel(&cpu_320, 160, 90);
    for ch in 0..3 {
        assert!(
            center_curved[ch].abs_diff(center_320[ch]) <= 4,
            "surface kernel curvature/world_pos must be resolution-invariant (160x90={center_curved:?} vs 320x180={center_320:?})"
        );
    }

    // Also smoke-test the third Surface stdlib shader (`surface.iridescent`).
    let irid_doc = base_scene(
        "160x90",
        "      fx kernel.fx@1 op=surface stdlib=\"surface.iridescent\" p0=0.8 p1=2.0 p2=0.2\n",
    );
    let irid_cpu = render(&irid_doc, Accel::Never, 6);
    assert!(
        mean_channel_diff(&plain, &irid_cpu) > 2.0,
        "surface.iridescent must modulate mesh appearance"
    );

    // HDR surface albedo (> 1.0) on a partially metallic lit mesh must stay energy-conserving
    // (never negative/dark bands from unclamped F0 > 1.0) and match CPU vs GPU.
    let hdr_metallic_doc = r#"gauge 1
project name="HdrMetallicSurface"
sequence main rate=24 size=160x90
  track V1 video
    clip orb gen=mesh@1 at=0f dur=24f
      set kind=sphere width=0.72 height=0.72 length=0.72 color=#aa9988 roughness=0.5 metallic=0.5 z=0.45
      fx kernel.fx@1 op=surface code="vec4(base_color.xyz * 4.0, 1.0)"
  track V2 video
    clip key_light gen=light@1 at=0f dur=24f
      set kind=directional x=0.3 y=-0.3 z=0.9 intensity=1.2
  track V3 video
    clip cam gen=camera@1 at=0f dur=24f
      set fov=40
"#;
    let hdr_cpu = render(hdr_metallic_doc, Accel::Never, 6);
    let hdr_center = pixel(&hdr_cpu, 80, 45);
    assert!(
        hdr_center[0] > 180 && hdr_center[1] > 150 && hdr_center[2] > 120,
        "HDR op=surface on metallic=0.5 mesh must remain bright (not dark/inverted): {hdr_center:?}"
    );
    if gauge_gpu::shared().is_some() {
        let hdr_gpu = render(hdr_metallic_doc, Accel::Always, 6);
        assert!(
            mean_channel_diff(&hdr_cpu, &hdr_gpu) < 1.0,
            "HDR metallic surface CPU vs GPU parity failed"
        );
    }

    if gauge_gpu::shared().is_some() {
        let gpu_160 = render(&doc_160, Accel::Always, 6);
        let mean_diff = mean_channel_diff(&cpu_160, &gpu_160);
        let max_diff = max_channel_diff(&cpu_160, &gpu_160);
        assert!(
            mean_diff < 1.0 && max_diff <= 16,
            "CPU vs GPU parity diverged on 3D mesh op=surface: mean_diff={mean_diff} max_diff={max_diff}"
        );
    }
}

#[test]
fn validate_kernels_and_warnings_enforce_surface_domain_contracts() {
    // Valid Surface inline shader on a mesh produces zero compile errors and zero warnings.
    let ok_doc = r#"gauge 1
project name="ValidSurface"
sequence main rate=24 size=160x90
  track V1 video
    clip orb gen=mesh@1 at=0f dur=24f
      set kind=sphere color=#cccccc
      fx kernel.fx@1 op=surface code="vec4(base_color.xyz * (0.5 + 0.2 * curvature), 1.0)"
"#;
    let ok_proj = parse_document(ok_doc, Catalog::builtin())
        .expect("valid surface parses")
        .project;
    assert!(gauge_compose::validate_kernels(&ok_proj).is_empty());
    assert!(gauge_compose::kernel_scene_warnings(&ok_proj).is_empty());

    // Inline `code` overrides `stdlib` (matching catalog docs and runtime resolution).
    let override_doc = r#"gauge 1
project name="CodeOverridesStdlib"
sequence main rate=24 size=160x90
  track V1 video
    clip orb gen=mesh@1 at=0f dur=24f
      set kind=sphere color=#cccccc
      fx kernel.fx@1 op=surface code="vec4(base_color.xyz, 1.0)" stdlib="grade.filmic"
"#;
    let override_proj = parse_document(override_doc, Catalog::builtin())
        .expect("inline code overrides stdlib cleanly")
        .project;
    assert!(gauge_compose::validate_kernels(&override_proj).is_empty());

    // 2D-only `sample(color, uv)` inside `op=surface` must be caught by `validate_kernels`.
    let bad_dsl_doc = r#"gauge 1
project name="BadSurfaceDsl"
sequence main rate=24 size=160x90
  track V1 video
    clip orb gen=mesh@1 at=0f dur=24f
      set kind=sphere
      fx kernel.fx@1 op=surface code="sample(color, uv)"
"#;
    let bad_dsl_proj = parse_document(bad_dsl_doc, Catalog::builtin())
        .expect("syntax parses before DSL compile")
        .project;
    let errs = gauge_compose::validate_kernels(&bad_dsl_proj);
    assert_eq!(errs.len(), 1, "expected 1 surface DSL error, got {errs:?}");

    // `op=surface` on a non-mesh clip (`gen=solid@1`) must emit a scene warning.
    let wrong_clip_doc = r#"gauge 1
project name="SurfaceOnSolid"
sequence main rate=24 size=160x90
  track V1 video
    clip bg gen=solid@1 at=0f dur=24f
      fx kernel.fx@1 op=surface stdlib="surface.rim_fresnel"
"#;
    let wrong_clip_proj = parse_document(wrong_clip_doc, Catalog::builtin())
        .expect("parses")
        .project;
    assert!(gauge_compose::validate_kernels(&wrong_clip_proj).is_empty());
    let warns = gauge_compose::kernel_scene_warnings(&wrong_clip_proj);
    assert_eq!(
        warns.len(),
        1,
        "expected warning for op=surface on solid clip, got {warns:?}"
    );
    assert!(warns[0].message.contains("gen=mesh@1"));

    // Cross-domain stdlib misuse (`surface.*` on `op=map`, or `grade.*` on `op=surface`) must be
    // rejected by `gauge_model::validate` at parse time.
    let bad_map_stdlib = r#"gauge 1
project name="SurfaceStdlibOnMap"
sequence main rate=24 size=160x90
  track V1 video
    clip bg gen=solid@1 at=0f dur=24f
      fx kernel.fx@1 op=map stdlib="surface.rim_fresnel"
"#;
    assert!(parse_document(bad_map_stdlib, Catalog::builtin()).is_err());
    let bad_surface_stdlib = r#"gauge 1
project name="GradeStdlibOnSurface"
sequence main rate=24 size=160x90
  track V1 video
    clip orb gen=mesh@1 at=0f dur=24f
      fx kernel.fx@1 op=surface stdlib="grade.filmic"
"#;
    assert!(parse_document(bad_surface_stdlib, Catalog::builtin()).is_err());
}

#[test]
fn aux_track_matte_luma_and_alpha_cutout_cpu_and_gpu() {
    // V3 is disabled so it never appears directly in the main composite, yet `aux=V3`
    // samples its rendered frame to cut out the red foreground on V2 over the blue bg on V1.
    for stdlib in ["matte.track_luma", "matte.track_alpha"] {
        let doc = format!(
            r#"gauge 1
project name="AuxTrackMatte"
sequence main rate=24 size=64x64
  track V1 video
    clip bg gen=solid@1 at=0f dur=24f
      set color=#0000ff
  track V2 video
    clip fg gen=solid@1 at=0f dur=24f
      set color=#ff0000
      fx kernel.fx@1 stdlib="{stdlib}" aux=V3 p0=0.1 p1=0.9
  track V3 video enabled=false
    clip matte gen=shape@1 at=0f dur=24f
      set kind=rect width=0.5 height=0.5 fill=#ffffff
"#
        );
        let cpu = render(&doc, Accel::Never, 0);
        let px = |f: &Frame, x: usize, y: usize| {
            let i = (y * f.width as usize + x) * 4;
            [f.rgba[i], f.rgba[i + 1], f.rgba[i + 2], f.rgba[i + 3]]
        };
        // Center pixel is inside the white matte -> red foreground shows through.
        let center = px(&cpu, 32, 32);
        assert!(
            center[0] > 200 && center[2] < 30,
            "{stdlib}: expected red center, got {center:?}"
        );
        // Corner pixel is outside the matte -> cut out to blue background.
        let corner = px(&cpu, 2, 2);
        assert!(
            corner[2] > 200 && corner[0] < 30,
            "{stdlib}: expected blue corner, got {corner:?}"
        );
        if gauge_gpu::shared().is_some() {
            let gpu = render(&doc, Accel::Always, 0);
            let diff = max_channel_diff(&cpu, &gpu);
            assert!(diff <= 2, "{stdlib}: CPU vs GPU mismatch max_diff={diff}");
        }
        // During guide/AOV passes (e.g. Pass::Ids), `aux` must still render in Pass::Picture so
        // the luma/alpha matte keeps the center clip ID distinct from the cut-out background ID.
        let ids_cpu = render_pass(&doc, Accel::Never, Pass::Ids, 0);
        assert_ne!(
            px(&ids_cpu, 32, 32),
            px(&ids_cpu, 2, 2),
            "{stdlib}: Pass::Ids lost aux matte cutout"
        );
    }

    // Self-reference `aux=V1` on track V1 is rejected at parse/validation time.
    let self_ref_doc = r#"gauge 1
project name="AuxSelfRef"
sequence main rate=24 size=32x32
  track V1 video
    clip c1 gen=solid@1 at=0f dur=24f
      set color=#ff0000
      fx kernel.fx@1 stdlib="matte.track_luma" aux=V1
"#;
    assert!(parse_document(self_ref_doc, Catalog::builtin()).is_err());

    // Mutual cycle: V1 reading aux=V2 while V2 reads aux=V1 is also rejected at validation time.
    let mutual_cycle_doc = r#"gauge 1
project name="AuxMutualCycle"
sequence main rate=24 size=32x32
  track V1 video
    clip c1 gen=solid@1 at=0f dur=24f
      set color=#ff0000
      fx kernel.fx@1 stdlib="matte.track_luma" aux=V2
  track V2 video enabled=false
    clip c2 gen=solid@1 at=0f dur=24f
      set color=#ffffff
      fx kernel.fx@1 stdlib="matte.track_luma" aux=V1
"#;
    assert!(parse_document(mutual_cycle_doc, Catalog::builtin()).is_err());
}

/// Red `a` cut to blue `b` over 12 frames, and a hidden track `M` whose left half is white.
fn mapped_cut(transition: &str) -> String {
    format!(
        r#"gauge 1
project name="TransitionAux"
sequence main rate=24 size=64x64
  track V1 video
    clip a gen=solid@1 at=0f dur=24f
      set color=#ff0000
    clip b gen=solid@1 at=24f dur=24f
      set color=#0000ff
    transition t1 from=a to=b fx=kernel.transition@1 dur=12f {transition}
  track M video enabled=false
    clip map gen=shape@1 at=0f dur=48f
      set kind=rect width=0.5 height=1 x=-0.25 fill=#ffffff
"#
    )
}

#[test]
fn a_transition_reads_the_track_its_aux_names() {
    let is_a = |px: [u8; 4]| px[0] > 200 && px[2] < 30;
    let is_b = |px: [u8; 4]| px[2] > 200 && px[0] < 30;
    // The map's dark half goes first: half way, `b` is there and `a` is still where it is white.
    let wipe = mapped_cut(r#"stdlib="transition.track_wipe" aux=M"#);
    let half = render(&wipe, Accel::Never, 24);
    assert!(is_a(pixel(&half, 8, 32)), "{:?}", pixel(&half, 8, 32));
    assert!(is_b(pixel(&half, 56, 32)), "{:?}", pixel(&half, 56, 32));
    // Its ends are the two clips whole, whatever the map.
    let first = render(&wipe, Accel::Never, 18);
    let after = render(&wipe, Accel::Never, 30);
    for x in [8, 56] {
        assert!(is_a(pixel(&first, x, 32)), "{:?}", pixel(&first, x, 32));
        assert!(is_b(pixel(&after, x, 32)), "{:?}", pixel(&after, x, 32));
    }
    // Inverted, the white half goes first.
    let inverted = mapped_cut(r#"stdlib="transition.track_wipe" aux=M p1=1"#);
    let half_inverted = render(&inverted, Accel::Never, 24);
    assert!(is_b(pixel(&half_inverted, 8, 32)));
    assert!(is_a(pixel(&half_inverted, 56, 32)));
    // Code of its own reads the same picture, and `b` is still `b` beside it.
    let own = mapped_cut(
        r#"code="mix(sample(a, uv), sample(b, uv), step(0.5, sample(aux, uv).x))" aux=M"#,
    );
    let own_half = render(&own, Accel::Never, 24);
    assert!(is_b(pixel(&own_half, 8, 32)));
    assert!(is_a(pixel(&own_half, 56, 32)));
    // The GPU draws what the CPU draws, and a pass that is not the picture reads the map too.
    for doc in [&wipe, &inverted, &own] {
        if gauge_gpu::shared().is_some() {
            let cpu = render(doc, Accel::Never, 24);
            let gpu = render(doc, Accel::Always, 24);
            let diff = max_channel_diff(&cpu, &gpu);
            assert!(diff <= 2, "CPU vs GPU mismatch max_diff={diff}");
        }
        let ids = render_pass(doc, Accel::Never, Pass::Ids, 24);
        assert_ne!(pixel(&ids, 8, 32), pixel(&ids, 56, 32));
    }
}

#[test]
fn a_transition_that_names_no_track_reads_b_as_aux() {
    // Before a transition could name a track, `aux` in its code was `b`.
    let as_b = mapped_cut(r#"code="sample(aux, uv)""#);
    let as_named = mapped_cut(r#"code="sample(b, uv)""#);
    let cpu = render(&as_b, Accel::Never, 24);
    assert_eq!(cpu, render(&as_named, Accel::Never, 24));
    assert_eq!(pixel(&cpu, 8, 32), [0, 0, 255, 255]);
    if gauge_gpu::shared().is_some() {
        let diff = max_channel_diff(&cpu, &render(&as_b, Accel::Always, 24));
        assert!(diff <= 2, "CPU vs GPU mismatch max_diff={diff}");
    }
}

#[test]
fn a_transitions_track_is_checked_as_an_effects_is() {
    let refused = |transition: &str| {
        let errors = parse_document(&mapped_cut(transition), Catalog::builtin())
            .err()
            .unwrap_or_else(|| panic!("`{transition}` should be refused"));
        format!("{errors:?}")
    };
    assert!(refused(r#"stdlib="transition.track_wipe" aux=V1"#).contains("track.read"));
    assert!(refused(r#"stdlib="transition.track_wipe" aux=V9"#).contains("track.read"));
    // A frame whose transition reads a track is not kept: what the track shows is not hashed.
    let key = |transition: &str, frame: i64| {
        let project = parse_document(&mapped_cut(transition), Catalog::builtin())
            .unwrap_or_else(|errors| panic!("{errors:?}"))
            .project;
        Compositor::new(&project, Catalog::builtin(), &ComposeOptions::default())
            .expect("composes")
            .frame_key(Rate::FPS_24.time_of(frame), 1.0)
    };
    let named = r#"stdlib="transition.track_wipe" aux=M"#;
    assert!(key(r#"stdlib="transition.track_wipe""#, 24).is_some());
    assert_eq!(key(named, 24), None);
    assert!(key(named, 6).is_some(), "a frame outside it is kept");
}

#[test]
fn all_27_blend_modes_parse_and_compose() {
    assert_eq!(gauge_draw::Blend::ALL.len(), 27);
    for blend in gauge_draw::Blend::ALL {
        let name = blend.name();
        let doc = format!(
            r#"gauge 1
project name="BlendModeTest"
sequence main rate=24 size=32x32
  track V1 video
    clip bg gen=solid@1 at=0f dur=24f
      set color=#2a589e
  track V2 video
    clip fg gen=solid@1 at=0f dur=24f
      set color=#d4703a blend={name}
"#
        );
        let cpu = render(&doc, Accel::Never, 0);
        assert_eq!(cpu.width, 32, "blend={name}");
        if gauge_gpu::shared().is_some() {
            let gpu = render(&doc, Accel::Always, 0);
            let diff = max_channel_diff(&cpu, &gpu);
            assert!(
                diff <= 3,
                "blend={name}: CPU vs GPU mismatch max_diff={diff}"
            );
        }
    }
}

#[test]
fn title_rich_spans_render_multi_color_cpu_and_gpu() {
    let doc = r##"gauge 1
project name="RichTitle"
sequence main rate=24 size=320x120
  track V1 video
    clip bg gen=solid@1 at=0f dur=24f
      set color=#10141c
  track V2 video
    clip t gen=title@1 at=0f dur=24f
      set text="GAUGE RICH!" size=0.42 color=#1e50ff spans="[{\"start\":5,\"end\":10,\"color\":\"#ff2814\",\"style\":\"Bold\",\"scale\":1.15,\"underline\":true}]"
"##;
    let cpu = render(doc, Accel::Never, 0);
    let (mut blue_px, mut red_px) = (0usize, 0usize);
    for y in 0..cpu.height {
        for x in 0..cpu.width {
            let p = pixel(&cpu, x, y);
            if p[2] > p[0].saturating_add(70) && p[2] > 140 {
                blue_px += 1;
            } else if p[0] > p[2].saturating_add(70) && p[0] > 140 {
                red_px += 1;
            }
        }
    }
    assert!(
        blue_px > 40 && red_px > 40,
        "expected distinct base blue and rich-span red pixels: blue={blue_px} red={red_px}"
    );
    if gauge_gpu::shared().is_some() {
        let gpu = render(doc, Accel::Always, 0);
        let diff = max_channel_diff(&cpu, &gpu);
        assert!(diff <= 2, "rich title CPU vs GPU mismatch: max_diff={diff}");
    }
}

#[test]
fn cube_lut_3d_applies_tetrahedral_cpu_and_gpu_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let lut_path = dir.path().join("swap_rb.cube");
    // 2x2x2 cube that swaps R and B channels and boosts G slightly (exact linear map inside cube).
    let cube = "\
TITLE \"SwapRB\"
LUT_3D_SIZE 2
0.0 0.0 0.0
0.0 0.0 1.0
0.0 1.0 0.0
0.0 1.0 1.0
1.0 0.0 0.0
1.0 0.0 1.0
1.0 1.0 0.0
1.0 1.0 1.0
";
    std::fs::write(&lut_path, cube).expect("write cube");
    let lut_str = lut_path.to_str().unwrap().replace('\\', "/");

    let doc = format!(
        r#"gauge 1
project name="CubeLut"
sequence main rate=24 size=32x32
  track V1 video
    clip bg gen=solid@1 at=0f dur=24f
      set color=#cc5522
      fx kernel.fx@1 op=lut file="{lut_str}" mix=1
"#
    );
    let cpu = render(&doc, Accel::Never, 0);
    let px = pixel(&cpu, 16, 16);
    // Input #cc5522 (204, 85, 34) with R/B swap -> ~(34, 85, 204).
    assert!(
        px[0].abs_diff(34) <= 2 && px[1].abs_diff(85) <= 2 && px[2].abs_diff(204) <= 2,
        "expected R/B swapped pixel ~(34, 85, 204), got {px:?}"
    );
    if gauge_gpu::shared().is_some() {
        let gpu = render(&doc, Accel::Always, 0);
        let diff = max_channel_diff(&cpu, &gpu);
        assert!(diff <= 2, "LUT CPU vs GPU mismatch: max_diff={diff}");
    }

    // Half mix (0.5) blends dry and LUT-graded pixels cleanly.
    let doc_half = format!(
        r#"gauge 1
project name="CubeLutHalf"
sequence main rate=24 size=32x32
  track V1 video
    clip bg gen=solid@1 at=0f dur=24f
      set color=#cc5522
      fx kernel.fx@1 op=lut file="{lut_str}" mix=0.5
"#
    );
    let cpu_half = render(&doc_half, Accel::Never, 0);
    let px_half = pixel(&cpu_half, 16, 16);
    assert!(
        px_half[0] > 100 && px_half[0] < 180 && px_half[2] > 100 && px_half[2] < 180,
        "expected blended mid pixel for mix=0.5, got {px_half:?}"
    );
}

#[test]
fn geometry_wrangle_gpu_matches_cpu_parity() {
    use gauge_geom::sop::seed_sphere;
    use gauge_kernel::program::{CompiledProgram, ProgramUniforms, StageParams};
    use gauge_kernel::wrangle::{apply_wrangle, WrangleTarget};

    let geo = seed_sphere(1.0, 3).expect("seed sphere");
    assert!(geo.point_count() > 500);

    // Non-trivial procedural Geometry Wrangle reading @P, @N, ptnum/numpt, and DEC curvature.
    let prog = CompiledProgram::compile_geometry(
        "let disp = sin(P.x * 3.0 + time) * p0 + curvature * p1 + (ptnum / numpt) * 0.05; \
         vec4(P.x + N.x * disp, P.y + N.y * disp, P.z + N.z * disp, 1.0)",
    )
    .expect("compile geometry wrangle");
    let shader = prog.wgsl_cached();
    assert_eq!(shader.entry_point, "fused_geometry");

    // 1. Validate OpenCL-C portability of emitted `fused_geometry` WGSL unconditionally.
    let cl_kernels = gauge_gpu::written_for_opencl(&shader.wgsl)
        .expect("fused_geometry WGSL must translate cleanly to OpenCL C");
    assert_eq!(cl_kernels, 1);

    let uniforms = ProgramUniforms {
        time: 0.75,
        progress: 0.25,
        onset: 0.0,
        mix: 1.0,
        audio: [0.0; 4],
        stages: vec![StageParams {
            p: [0.18, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ..StageParams::default()
        }],
    };

    let cpu = apply_wrangle(&geo, &prog, &uniforms, &WrangleTarget::Position, None, true)
        .expect("CPU geometry wrangle");

    // 2. Unified cached point-kernel dispatch (uses GPU if available, CPU fallback otherwise).
    let gpu_res = gauge_compose::apply_geometry_wrangle_gpu(
        gauge_gpu::shared(),
        &geo,
        &prog,
        &uniforms,
        &WrangleTarget::Position,
        None,
        true,
    )
    .expect("GPU geometry wrangle");

    assert_eq!(gpu_res.point_count(), cpu.point_count());
    let mut max_diff = 0.0_f64;
    for (a, b) in cpu.positions.iter().zip(gpu_res.positions.iter()) {
        for c in 0..3 {
            assert!(b[c].is_finite());
            max_diff = max_diff.max((a[c] - b[c]).abs());
        }
    }
    assert!(
        max_diff < 1e-4,
        "Geometry Wrangle GPU vs CPU parity failed: max_diff={max_diff}"
    );
}

#[test]
fn validate_kernels_compiles_audio_kernels_on_clips_tracks_and_buses() {
    let ok_doc = r#"gauge 1
project name="AudioKernelOk"
sequence main rate=24 size=160x90 audio=48000
  bus B1
    fx audio.kernel@1 code="vec2(left * 0.8, right * 0.8)"
  track A1 audio
    fx audio.kernel@1 code="vec2(left, right)"
    clip s1 gen=audio.foley@1 at=0f dur=24f
      fx audio.kernel@1 code="vec2(sin(phase), cos(phase))"
"#;
    let ok_proj = parse_document(ok_doc, Catalog::builtin())
        .expect("valid audio.kernel document parses")
        .project;
    assert!(
        gauge_compose::validate_kernels(&ok_proj).is_empty(),
        "valid audio.kernel programs must compile cleanly"
    );

    let bad_doc = r#"gauge 1
project name="AudioKernelBad"
sequence main rate=24 size=160x90 audio=48000
  bus B1
    fx audio.kernel@1 code="vec2(missing_bus_var, 0.0)"
  track A1 audio
    fx audio.kernel@1 code="vec2(missing_track_var, 0.0)"
    clip s1 gen=audio.foley@1 at=0f dur=24f
      fx audio.kernel@1 code="vec2(missing_clip_var, 0.0)"
"#;
    let bad_proj = parse_document(bad_doc, Catalog::builtin())
        .expect("document parses before kernel compile check")
        .project;
    let errs = gauge_compose::validate_kernels(&bad_proj);
    assert_eq!(
        errs.len(),
        3,
        "expected 3 audio.kernel compile errors: {errs:?}"
    );
    let entities: Vec<&str> = errs.iter().map(|e| e.entity.as_str()).collect();
    assert!(entities.contains(&"B1"));
    assert!(entities.contains(&"A1"));
    assert!(entities.contains(&"s1"));
}

#[test]
fn phase7_geograph_and_field_wrangle_gpu_auto_dispatch_matches_cpu_parity() {
    use gauge_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
    use gauge_kernel::program::{CompiledProgram, FieldSamplePoint, ProgramUniforms, StageParams};
    use gauge_kernel::wrangle::{apply_wrangle, WrangleTarget};
    use gauge_sim::fluid::{FluidConfig, FluidGrid};
    use gauge_world::geo_graph::{eval_geo_graph_with_context, GeoEvalContext};
    use gauge_world::sim_graph::CompiledFieldKernel;
    use std::time::Instant;

    #[expect(
        clippy::disallowed_methods,
        reason = "gauge-engine, which installs the backends, is above the compositor this tests"
    )]
    gauge_world::backend::register_sim_gpu_backend(gauge_compose::sim_gpu::wgpu_sim_backend());

    // 1. Live GeoGraph Geometry Wrangle (fused_geometry) auto-dispatched through WgpuSimBackend.
    let code = "let disp = sin(P.x * 3.0 + time) * p0 + curvature * p1 + (ptnum / numpt) * 0.05; \
                vec4(P.x + N.x * disp, P.y + N.y * disp, P.z + N.z * disp, 1.0)";
    let spec = GeoGraphSpec {
        nodes: vec![
            GeoNode {
                id: "seed".to_owned(),
                op: GeoOp::SeedSphere {
                    radius: 1.0,
                    subdivisions: 4, // 2,562 points
                },
            },
            GeoNode {
                id: "warp".to_owned(),
                op: GeoOp::Wrangle {
                    input: "seed".to_owned(),
                    code: code.to_owned(),
                    target: "P".to_owned(),
                    group: None,
                    time: 0.0,
                    u: 0.0,
                    params: [0.0; 8],
                    recompute_normals: false,
                },
            },
        ],
        output: "warp".to_owned(),
    };
    let mut overrides = [None; 8];
    overrides[0] = Some(0.18);
    overrides[1] = Some(0.06);
    let ctx = GeoEvalContext {
        time: Some(1.25),
        u: Some(0.5),
        param_overrides: overrides,
    };

    // Warm pipeline cache once, then measure GPU-accelerated vs CPU evaluation.
    let gpu_eval = eval_geo_graph_with_context(&spec, &ctx).expect("eval geograph via backend");
    let t_gpu_geo = Instant::now();
    let gpu_eval_warm = eval_geo_graph_with_context(&spec, &ctx).expect("warm eval geograph");
    let dt_gpu_geo = t_gpu_geo.elapsed();
    assert_eq!(gpu_eval.geo.positions, gpu_eval_warm.geo.positions);

    let base_sphere = gauge_geom::sop::seed_sphere(1.0, 4).expect("seed_sphere");
    let geo_prog = CompiledProgram::compile_geometry(code).expect("compile geometry");
    let geo_u = ProgramUniforms {
        time: 1.25,
        progress: 0.5,
        mix: 1.0,
        stages: vec![StageParams {
            p: [0.18, 0.06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            c0: [1.0; 4],
            c1: [1.0; 4],
        }],
        ..Default::default()
    };
    let t_cpu_geo = Instant::now();
    let cpu_geo = apply_wrangle(
        &base_sphere,
        &geo_prog,
        &geo_u,
        &WrangleTarget::Position,
        None,
        false,
    )
    .expect("cpu wrangle");
    let dt_cpu_geo = t_cpu_geo.elapsed();

    assert_eq!(gpu_eval.geo.point_count(), cpu_geo.point_count());
    let mut max_geo_diff = 0.0_f64;
    for (a, b) in cpu_geo.positions.iter().zip(gpu_eval.geo.positions.iter()) {
        for c in 0..3 {
            assert!(b[c].is_finite());
            max_geo_diff = max_geo_diff.max((a[c] - b[c]).abs());
        }
    }
    assert!(
        max_geo_diff < 1e-4,
        "GeoGraph Geometry Wrangle GPU vs CPU parity failed: max_diff={max_geo_diff}"
    );

    // 2. Field Wrangle (fused_field) auto-dispatched through WgpuSimBackend on 13,824 fluid cells.
    let field_code = "let swirl = sin(P.x * 2.0 + time) * p0; \
                      vec4(-P.z * p1 + swirl, p2 + temperature * 0.001, P.x * p1, density * 0.01)";
    let field_kernel = CompiledFieldKernel::compile(field_code).expect("compile field wrangle");
    let field_shader = field_kernel.program().wgsl_cached();
    assert_eq!(field_shader.entry_point, "fused_field");
    let cl_field = gauge_gpu::written_for_opencl(&field_shader.wgsl)
        .expect("fused_field WGSL must translate cleanly to OpenCL-C");
    assert!(cl_field >= 1, "expected at least one OpenCL-C kernel");

    let n_cells = 24 * 24 * 24; // 13,824 cells
    let samples: Vec<FieldSamplePoint> = (0..n_cells)
        .map(|i| {
            let x = ((i % 24) as f32 - 12.0) * 0.1;
            let y = (((i / 24) % 24) as f32 - 12.0) * 0.1;
            let z = ((i / (24 * 24)) as f32 - 12.0) * 0.1;
            FieldSamplePoint {
                pos: [x, y, z],
                vel: [0.1, -0.2, 0.05],
                density: 0.5 + (i % 7) as f32 * 0.05,
                temperature: 300.0 + (i % 11) as f32 * 5.0,
                ptnum: i as f32,
                numpt: n_cells as f32,
                ..Default::default()
            }
        })
        .collect();
    let params = [2.5, 1.2, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let field_u = ProgramUniforms {
        time: 0.75,
        progress: 0.0,
        mix: 1.0,
        stages: vec![StageParams {
            p: params,
            c0: [1.0; 4],
            c1: [0.0; 4],
        }],
        ..Default::default()
    };

    // Warm pipeline cache once, then measure GPU-dispatched batch vs CPU bytecode.
    let _ = field_kernel.eval_batch(&samples, params, 0.75);
    let t_gpu_field = Instant::now();
    let gpu_field = field_kernel.eval_batch(&samples, params, 0.75);
    let dt_gpu_field = t_gpu_field.elapsed();

    let t_cpu_field = Instant::now();
    let cpu_field = field_kernel.program().eval_field_slice(&samples, &field_u);
    let dt_cpu_field = t_cpu_field.elapsed();

    assert_eq!(gpu_field.len(), cpu_field.len());
    let mut max_field_diff = 0.0_f32;
    for (a, b) in cpu_field.iter().zip(gpu_field.iter()) {
        for c in 0..4 {
            assert!(b[c].is_finite());
            max_field_diff = max_field_diff.max((a[c] - b[c]).abs());
        }
    }
    assert!(
        max_field_diff < 1e-4,
        "Field Wrangle GPU vs CPU parity failed: max_diff={max_field_diff}"
    );

    // 3. FluidGrid::apply_field_force_batch integration through CompiledFieldKernel::apply_to_fluid.
    let mut fluid = FluidGrid::new(FluidConfig {
        dims: [8, 8, 8],
        voxel_size: 0.1,
        origin: [-0.4, 0.0, -0.4],
        ..Default::default()
    })
    .expect("valid fluid grid");
    field_kernel.apply_to_fluid(&mut fluid, params, 0.75, 1.0 / 24.0);
    let stats = fluid.step(&[], 1.0 / 24.0);
    assert!(
        stats.max_speed > 0.05,
        "GPU/CPU batched Field Wrangle must drive FluidGrid velocity, got max_speed={}",
        stats.max_speed
    );

    eprintln!(
        "[phase7-bench] gpu_present={} geo({} pts): auto={:?} cpu={:?} max_diff={:.2e} | field({} cells): auto={:?} cpu={:?} max_diff={:.2e}",
        gauge_gpu::shared().is_some(),
        cpu_geo.point_count(),
        dt_gpu_geo,
        dt_cpu_geo,
        max_geo_diff,
        n_cells,
        dt_gpu_field,
        dt_cpu_field,
        max_field_diff,
    );
}
