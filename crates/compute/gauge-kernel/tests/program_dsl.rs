use gauge_kernel::program::{
    CompiledProgram, DualSeed, EvalContext, ImageView, InputMask, ProgramUniforms, StageParams,
};
use gauge_kernel::stdlib;

fn synthetic_plane(w: usize, h: usize, f: impl Fn(f32, f32) -> [f32; 4]) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h * 4];
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let px = f(u, v);
            let base = (y * w + x) * 4;
            out[base..base + 4].copy_from_slice(&px);
        }
    }
    out
}

#[test]
fn all_stdlib_kernels_compile_emit_wgsl_and_evaluate_finitely() {
    let (w, h) = (16, 12);
    let color = synthetic_plane(w, h, |u, v| [u, v, 0.5 * (u + v), 1.0]);
    let aux = synthetic_plane(w, h, |u, v| [1.0 - u, 0.3, v, 1.0]);
    let depth = synthetic_plane(w, h, |u, v| {
        let z = 0.2 + 0.6 * u * v;
        [z, z, z, 1.0]
    });
    let normal = synthetic_plane(w, h, |u, v| {
        let nx = (u - 0.5) * 0.6;
        let ny = (v - 0.5) * 0.6;
        let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
        [nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5, 1.0]
    });
    let velocity = synthetic_plane(w, h, |u, _| [0.5 + 0.1 * u, 0.52, 1.0, 1.0]);

    let surface_pts = vec![
        gauge_kernel::program::SurfacePoint {
            uv: [0.25, 0.75],
            world_pos: [0.1, -0.2, 0.5],
            normal: [0.0, 0.6, 0.8],
            view_dir: [0.0, 0.0, 1.0],
            base_color: [0.6, 0.4, 0.3, 1.0],
            roughness: 0.4,
            metallic: 0.2,
            curvature: 1.5,
        },
        gauge_kernel::program::SurfacePoint {
            uv: [0.75, 0.25],
            world_pos: [-0.3, 0.1, 0.4],
            normal: [0.8, 0.0, 0.6],
            view_dir: [0.0, 0.0, 1.0],
            base_color: [0.2, 0.5, 0.8, 1.0],
            roughness: 0.7,
            metallic: 0.0,
            curvature: -1.2,
        },
    ];

    for k in stdlib::ALL {
        let stage = StageParams {
            p: k.defaults,
            c0: [0.9, 0.7, 0.5, 1.0],
            c1: [0.1, 0.15, 0.25, 1.0],
        };
        let uniforms = ProgramUniforms {
            time: 1.25,
            progress: 0.45,
            onset: 0.3,
            mix: 1.0,
            audio: [0.4, 0.6, 0.3, 0.2],
            stages: vec![stage],
        };
        if k.kind == stdlib::StdlibKind::Surface {
            let compiled = CompiledProgram::compile_surface(k.code)
                .unwrap_or_else(|e| panic!("surface stdlib `{}` failed to compile: {e}", k.id));
            let shader = compiled
                .emit_surface_wgsl()
                .unwrap_or_else(|e| panic!("surface stdlib `{}` WGSL emit failed: {e}", k.id));
            assert!(
                shader.wgsl.contains("fn fused_surface("),
                "surface stdlib `{}` missing fused_surface entry point",
                k.id
            );
            let out = compiled.eval_surface_slice(&surface_pts, &uniforms);
            assert_eq!(out.len(), surface_pts.len());
            assert!(
                out.iter().flatten().all(|v| v.is_finite()),
                "surface stdlib `{}` produced non-finite output",
                k.id
            );
            continue;
        }
        let compiled = if k.kind == stdlib::StdlibKind::Transition {
            CompiledProgram::compile_transition(k.code)
        } else {
            CompiledProgram::compile(k.code)
        }
        .unwrap_or_else(|e| panic!("stdlib kernel `{}` failed to compile: {e}", k.id));
        let shader = compiled.emit_wgsl();
        assert!(
            shader.wgsl.contains("fn fused("),
            "stdlib `{}` missing fused entry point",
            k.id
        );
        if compiled.inputs().needs_aov_layout() {
            assert!(
                shader.wgsl.contains("@binding(4) var aov_depth"),
                "AOV kernel `{}` must declare AOV bindings",
                k.id
            );
        }

        let ctx = EvalContext {
            color: ImageView::new(&color, w, h),
            aux: Some(ImageView::new(&aux, w, h)),
            depth: Some(ImageView::new(&depth, w, h)),
            normal: Some(ImageView::new(&normal, w, h)),
            velocity: Some(ImageView::new(&velocity, w, h)),
            ids: Some(ImageView::new(&color, w, h)),
            third: Some(ImageView::new(&depth, w, h)),
            uniforms: &uniforms,
        };
        let img = compiled.eval_image(&ctx);
        assert_eq!(img.len(), w * h * 4);
        assert!(
            img.iter().all(|v| v.is_finite()),
            "stdlib `{}` produced non-finite pixel",
            k.id
        );
    }
}

/// A transition's first frame is drawn at `u = 0`, and the frame after its last is clip `b`
/// alone: whatever is not `a` at 0, or not `b` at 1, comes or goes in a single frame. Held on
/// every frame shape and away from the default parameters too, since a front that clears a 16:9
/// frame at its default softness need not clear a wider frame, a softer band or another angle.
#[test]
fn every_stdlib_transition_is_a_at_progress_zero_and_b_at_progress_one() {
    // Float rounding only (`sin(pi)` is not quite zero): far below one step of a 16-bit channel.
    const TOLERANCE: f32 = 1e-5;
    // 16:9, 21:9, 9:16, and an odd square whose middle pixel sits exactly on the frame's center.
    const SHAPES: [(usize, usize); 4] = [(160, 90), (210, 90), (90, 160), (45, 45)];
    // `[p0, p1]` away from an id's defaults: other angles, wide and narrow bands, strong warps.
    const AWAY_FROM_DEFAULT: [(&str, [f32; 2]); 11] = [
        ("transition.luma_wipe", [0.6, 0.0]),
        ("transition.radial_wave", [6.0, 3.0]),
        ("transition.chromatic_dissolve", [4.0, 0.0]),
        ("transition.whip_blur", [4.0, 0.0]),
        ("transition.glitch_cut", [3.0, 4.0]),
        ("transition.iris_reveal", [0.4, 0.0]),
        ("transition.iris_reveal", [0.005, 0.0]),
        ("transition.burn_edge", [0.5, 0.0]),
        ("transition.wipe", [45.0, 0.04]),
        ("transition.wipe", [90.0, 0.3]),
        ("transition.wipe", [-150.0, 0.002]),
    ];

    let is_transition = |k: &stdlib::StdlibKernel| k.kind == stdlib::StdlibKind::Transition;
    for (id, _) in AWAY_FROM_DEFAULT {
        assert!(
            stdlib::get(id).is_some_and(is_transition),
            "`{id}` is not a stdlib transition"
        );
    }

    let mut wrong = Vec::new();
    for (w, h) in SHAPES {
        // The two are 0.5 apart in blue everywhere, so any pixel of the wrong clip shows, and
        // `a` runs brighter than 1 to the right, as linear-light footage does.
        let a = synthetic_plane(w, h, |u, v| [1.6 * u, v, 0.25, 1.0]);
        let b = synthetic_plane(w, h, |u, _| [1.0 - u, 0.3, 0.75, 1.0]);
        for k in stdlib::ALL.iter().filter(|k| is_transition(k)) {
            let compiled = CompiledProgram::compile(k.code)
                .unwrap_or_else(|e| panic!("stdlib kernel `{}` failed to compile: {e}", k.id));
            let away =
                AWAY_FROM_DEFAULT
                    .iter()
                    .filter(|(id, _)| *id == k.id)
                    .map(|(_, [p0, p1])| {
                        let mut p = k.defaults;
                        (p[0], p[1]) = (*p0, *p1);
                        p
                    });
            for p in std::iter::once(k.defaults).chain(away) {
                for (progress, clip, name) in [(0.0, &a, "a"), (1.0, &b, "b")] {
                    let uniforms = ProgramUniforms {
                        progress,
                        stages: vec![StageParams {
                            p,
                            c0: [0.9, 0.7, 0.5, 1.0],
                            c1: [0.1, 0.15, 0.25, 1.0],
                        }],
                        ..ProgramUniforms::default()
                    };
                    let img = compiled.eval_image(&EvalContext {
                        color: ImageView::new(&a, w, h),
                        aux: Some(ImageView::new(&b, w, h)),
                        depth: None,
                        normal: None,
                        velocity: None,
                        ids: None,
                        third: None,
                        uniforms: &uniforms,
                    });
                    let off: Vec<f32> = img
                        .iter()
                        .zip(clip)
                        .map(|(got, want)| (got - want).abs())
                        .collect();
                    // Asked as "not all within", so a pixel that is not a number is off too.
                    let pixels = off
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .filter(|px| !px.iter().all(|d| *d <= TOLERANCE))
                        .count();
                    if pixels > 0 {
                        let worst = off.iter().copied().fold(0.0f32, f32::max);
                        wrong.push(format!(
                            "{} p0={} p1={} on {w}x{h} at u={progress}: {pixels} of {} pixels are not `{name}`, off by up to {worst}",
                            k.id,
                            p[0],
                            p[1],
                            w * h
                        ));
                    }
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "transitions that do not start on `a` and end on `b`:\n{}",
        wrong.join("\n")
    );
}

#[test]
fn operator_monoid_fusion_matches_sequential_and_cancels_color_gauge() {
    let (w, h) = (12, 8);
    let src = synthetic_plane(w, h, |u, v| [0.1 + 0.7 * u, 0.15 + 0.6 * v, 0.35, 1.0]);

    // Stage 0 outputs linear after an sRGB round-trip; Stage 1 immediately converts linear->sRGB,
    // tweaks contrast, and converts back to linear; Stage 2 applies vignette.
    // Composing all 3 stages into one SSA graph cancels the adjacent srgb_to_lin / lin_to_srgb
    // gauge boundary between stages 0 and 1!
    let s0 = r#"
        let s = lin_to_srgb(color.xyz);
        let lifted = clamp(s * (1.0 + p0) + vec3(0.02), vec3(0.0), vec3(1.0));
        vec4(srgb_to_lin(lifted), color.w)
    "#;
    let s1 = r#"
        let s = lin_to_srgb(color.xyz);
        let ctr = clamp((s - vec3(0.5)) * p0 + vec3(0.5), vec3(0.0), vec3(1.0));
        vec4(srgb_to_lin(ctr), color.w)
    "#;
    let s2 = stdlib::get("grade.vignette").unwrap().code;

    let p0 = StageParams {
        p: [0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ..StageParams::default()
    };
    let p1 = StageParams {
        p: [1.18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ..StageParams::default()
    };
    let p2 = StageParams {
        p: [0.6, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ..StageParams::default()
    };

    // Sequential 3-pass reference
    let c0 = CompiledProgram::compile(s0).unwrap();
    let c1 = CompiledProgram::compile(s1).unwrap();
    let c2 = CompiledProgram::compile(s2).unwrap();

    let u0 = ProgramUniforms::single(p0);
    let u1 = ProgramUniforms::single(p1);
    let u2 = ProgramUniforms::single(p2);

    let img0 = c0.eval_image(&EvalContext {
        color: ImageView::new(&src, w, h),
        aux: None,
        depth: None,
        normal: None,
        velocity: None,
        ids: None,
        third: None,
        uniforms: &u0,
    });
    let img1 = c1.eval_image(&EvalContext {
        color: ImageView::new(&img0, w, h),
        aux: None,
        depth: None,
        normal: None,
        velocity: None,
        ids: None,
        third: None,
        uniforms: &u1,
    });
    let seq_out = c2.eval_image(&EvalContext {
        color: ImageView::new(&img1, w, h),
        aux: None,
        depth: None,
        normal: None,
        velocity: None,
        ids: None,
        third: None,
        uniforms: &u2,
    });

    // Fused single-pass operator monoid
    let fused = CompiledProgram::compose(&[s0, s1, s2]).unwrap();
    assert_eq!(fused.stage_count(), 3);
    assert!(
        fused.stats().gauge_cancellations >= 3,
        "expected >=3 RGB cross-stage gauge cancellations, got {:?}",
        fused.stats()
    );

    let u_fused = ProgramUniforms {
        stages: vec![p0, p1, p2],
        ..ProgramUniforms::default()
    };
    let fused_out = fused.eval_image(&EvalContext {
        color: ImageView::new(&src, w, h),
        aux: None,
        depth: None,
        normal: None,
        velocity: None,
        ids: None,
        third: None,
        uniforms: &u_fused,
    });

    let max_diff = seq_out
        .iter()
        .zip(fused_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "fused operator monoid diverged from sequential passes: max_diff={max_diff}"
    );
}

#[test]
fn dual_ad_matches_finite_differences_across_spatial_aov_and_transition_kernels() {
    let (w, h) = (32, 24);
    // Smooth bilinear field so spatial derivatives match central finite differences accurately.
    let color = synthetic_plane(w, h, |u, v| {
        [
            0.2 + 0.5 * u + 0.1 * v,
            0.15 + 0.2 * u + 0.55 * v,
            0.3 + 0.3 * u * v,
            1.0,
        ]
    });
    let aux = synthetic_plane(w, h, |u, v| [0.8 - 0.4 * u, 0.2 + 0.4 * v, 0.5, 1.0]);
    let depth = synthetic_plane(w, h, |u, v| {
        let z = 0.25 + 0.5 * u + 0.1 * v;
        [z, z, z, 1.0]
    });

    // 1. Chromatic aberration (differentiates through bilinear `sample(color, uv + shift)`!)
    let chrom = CompiledProgram::compile(stdlib::get("optics.chromatic").unwrap().code).unwrap();
    assert!(chrom.inputs().contains(InputMask::SPATIAL));
    let eps = 1e-3f32;
    let base_stage = StageParams {
        p: [0.8, 1.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ..StageParams::default()
    };
    let u_base = ProgramUniforms::single(base_stage);
    let dual = chrom.eval_dual(
        &EvalContext {
            color: ImageView::new(&color, w, h),
            aux: None,
            depth: None,
            normal: None,
            velocity: None,
            ids: None,
            third: None,
            uniforms: &u_base,
        },
        11,
        9,
        DualSeed::Param { stage: 0, index: 0 },
    );

    let mut plus = base_stage;
    plus.p[0] += eps;
    let mut minus = base_stage;
    minus.p[0] -= eps;
    let u_plus = ProgramUniforms::single(plus);
    let u_minus = ProgramUniforms::single(minus);
    let f_plus = chrom.eval_pixel(
        &EvalContext {
            color: ImageView::new(&color, w, h),
            aux: None,
            depth: None,
            normal: None,
            velocity: None,
            ids: None,
            third: None,
            uniforms: &u_plus,
        },
        11,
        9,
    );
    let f_minus = chrom.eval_pixel(
        &EvalContext {
            color: ImageView::new(&color, w, h),
            aux: None,
            depth: None,
            normal: None,
            velocity: None,
            ids: None,
            third: None,
            uniforms: &u_minus,
        },
        11,
        9,
    );
    for ch in 0..3 {
        let fd = (f_plus[ch] - f_minus[ch]) / (2.0 * eps);
        assert!(
            (dual[ch].deriv - fd).abs() < 2e-3,
            "chromatic AD mismatch on ch {ch}: dual={} fd={fd}",
            dual[ch].deriv
        );
    }

    // 2. Depth fog AOV kernel w.r.t. fog density `p0`
    let fog = CompiledProgram::compile(stdlib::get("optics.depth_fog").unwrap().code).unwrap();
    assert!(fog.inputs().contains(InputMask::DEPTH));
    let fog_stage = StageParams {
        p: [0.75, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        c0: [0.7, 0.8, 0.95, 1.0],
        ..StageParams::default()
    };
    let u_fog = ProgramUniforms::single(fog_stage);
    let fog_dual = fog.eval_dual(
        &EvalContext {
            color: ImageView::new(&color, w, h),
            aux: None,
            depth: Some(ImageView::new(&depth, w, h)),
            normal: None,
            velocity: None,
            ids: None,
            third: None,
            uniforms: &u_fog,
        },
        14,
        10,
        DualSeed::Param { stage: 0, index: 0 },
    );
    let mut fp = fog_stage;
    fp.p[0] += eps;
    let mut fm = fog_stage;
    fm.p[0] -= eps;
    let u_fp = ProgramUniforms::single(fp);
    let u_fm = ProgramUniforms::single(fm);
    let y_p = fog.eval_pixel(
        &EvalContext {
            color: ImageView::new(&color, w, h),
            aux: None,
            depth: Some(ImageView::new(&depth, w, h)),
            normal: None,
            velocity: None,
            ids: None,
            third: None,
            uniforms: &u_fp,
        },
        14,
        10,
    );
    let y_m = fog.eval_pixel(
        &EvalContext {
            color: ImageView::new(&color, w, h),
            aux: None,
            depth: Some(ImageView::new(&depth, w, h)),
            normal: None,
            velocity: None,
            ids: None,
            third: None,
            uniforms: &u_fm,
        },
        14,
        10,
    );
    for ch in 0..3 {
        let fd = (y_p[ch] - y_m[ch]) / (2.0 * eps);
        assert!(
            (fog_dual[ch].deriv - fd).abs() < 1e-3,
            "depth_fog AD mismatch on ch {ch}: dual={} fd={fd}",
            fog_dual[ch].deriv
        );
    }

    // 3. Binary transition w.r.t. progress `u`
    let wave =
        CompiledProgram::compile(stdlib::get("transition.radial_wave").unwrap().code).unwrap();
    assert!(wave.inputs().contains(InputMask::AUX));
    let st = StageParams {
        p: [18.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ..StageParams::default()
    };
    let u_mid = ProgramUniforms {
        progress: 0.42,
        stages: vec![st],
        ..ProgramUniforms::default()
    };
    let d_u = wave.eval_dual(
        &EvalContext {
            color: ImageView::new(&color, w, h),
            aux: Some(ImageView::new(&aux, w, h)),
            depth: None,
            normal: None,
            velocity: None,
            ids: None,
            third: None,
            uniforms: &u_mid,
        },
        18,
        11,
        DualSeed::Progress,
    );
    let u_up = ProgramUniforms {
        progress: 0.42 + eps,
        stages: vec![st],
        ..ProgramUniforms::default()
    };
    let u_dn = ProgramUniforms {
        progress: 0.42 - eps,
        stages: vec![st],
        ..ProgramUniforms::default()
    };
    let a_up = wave.eval_pixel(
        &EvalContext {
            color: ImageView::new(&color, w, h),
            aux: Some(ImageView::new(&aux, w, h)),
            depth: None,
            normal: None,
            velocity: None,
            ids: None,
            third: None,
            uniforms: &u_up,
        },
        18,
        11,
    );
    let a_dn = wave.eval_pixel(
        &EvalContext {
            color: ImageView::new(&color, w, h),
            aux: Some(ImageView::new(&aux, w, h)),
            depth: None,
            normal: None,
            velocity: None,
            ids: None,
            third: None,
            uniforms: &u_dn,
        },
        18,
        11,
    );
    for ch in 0..3 {
        let fd = (a_up[ch] - a_dn[ch]) / (2.0 * eps);
        assert!(
            (d_u[ch].deriv - fd).abs() < 3e-3,
            "radial_wave progress AD mismatch on ch {ch}: dual={} fd={fd}",
            d_u[ch].deriv
        );
    }
}

/// The ember of `transition.burn_edge` is a band around the burn front, not a tint over all that
/// has burned through. Where the front is, is read off the pictures and not off the kernel's
/// arithmetic: a pixel that was all `b` well before the middle of the transition is far behind
/// the front at the middle, one that is still all `a` well after it is far ahead, and one that
/// is half of each at the middle is on the front.
#[test]
fn burn_edge_glows_on_the_front_and_not_behind_or_ahead_of_it() {
    // Below one step of a 16-bit channel.
    const NO_EMBER: f32 = 1e-5;
    const BLACK: [f32; 3] = [0.0; 3];
    // `#ff4a0a` in linear light. Its red is 1, so what it adds to a pixel's red is how strongly
    // the rim glows there.
    const EMBER: [f32; 3] = [1.0, 0.068, 0.003];

    let (w, h) = (96, 54);
    // `a` has no blue and `b` is all blue, so under a black ember a pixel's blue is how much of
    // `b` shows there. `a` brightens to the right, past 1 as linear-light footage does, so the
    // front crosses the frame and leaves pixels on both sides of it at the middle.
    let a = synthetic_plane(w, h, |u, _| [1.2 * u, 1.2 * u, 0.0, 1.0]);
    let b = synthetic_plane(w, h, |_, v| [0.2, 0.5 * v, 1.0, 1.0]);
    let kernel = stdlib::get("transition.burn_edge").unwrap();
    let compiled = CompiledProgram::compile(kernel.code).unwrap();
    let render = |progress: f32, ember: [f32; 3]| {
        let uniforms = ProgramUniforms {
            progress,
            stages: vec![StageParams {
                p: kernel.defaults,
                c0: [ember[0], ember[1], ember[2], 1.0],
                ..StageParams::default()
            }],
            ..ProgramUniforms::default()
        };
        compiled.eval_image(&EvalContext {
            color: ImageView::new(&a, w, h),
            aux: Some(ImageView::new(&b, w, h)),
            depth: None,
            normal: None,
            velocity: None,
            ids: None,
            third: None,
            uniforms: &uniforms,
        })
    };
    let share_of_b = |img: &[f32], pixel: usize| img[pixel * 4 + 2];

    let earlier = render(0.3, BLACK);
    let later = render(0.7, BLACK);
    let plain = render(0.5, BLACK);
    let lit = render(0.5, EMBER);
    // The most the ember adds to any of a pixel's three colours at the middle.
    let added = |pixel: usize| {
        (0..3)
            .map(|ch| (lit[pixel * 4 + ch] - plain[pixel * 4 + ch]).abs())
            .fold(0.0f32, f32::max)
    };

    let (mut behind, mut ahead, mut on_front) = (0, 0, 0);
    for pixel in 0..w * h {
        let (x, y) = (pixel % w, pixel / w);
        if share_of_b(&earlier, pixel) >= 1.0 - 1e-6 {
            behind += 1;
            assert!(
                added(pixel) <= NO_EMBER,
                "pixel {x},{y} burned through by u=0.3, yet at u=0.5 the ember adds {} to it",
                added(pixel)
            );
        } else if share_of_b(&later, pixel) <= 1e-6 {
            ahead += 1;
            assert!(
                added(pixel) <= NO_EMBER,
                "pixel {x},{y} is untouched past u=0.7, yet at u=0.5 the ember adds {} to it",
                added(pixel)
            );
        } else if (0.4..=0.6).contains(&share_of_b(&plain, pixel)) {
            on_front += 1;
            assert!(
                added(pixel) >= 1.0,
                "pixel {x},{y} is half burned at u=0.5, yet the ember adds only {} to it",
                added(pixel)
            );
        }
    }
    // Each of the three is asked of some pixel, or the test says nothing.
    assert!(
        behind > 0 && ahead > 0 && on_front > 0,
        "pixels behind the front: {behind}, ahead of it: {ahead}, on it: {on_front}"
    );
}

#[test]
fn sandbox_limits_reject_unsafe_or_malformed_kernels() {
    // Excessive loop bound
    assert!(CompiledProgram::compile("for i in 0..100 (s = vec4(0.0)) { s + color }").is_err());
    // Nested loop explosion (> 256 total iterations)
    assert!(CompiledProgram::compile(
        "for i in 0..20 (a = vec4(0.0)) { for j in 0..20 (b = a) { b + color } }"
    )
    .is_err());
    // Wrong output arity (float instead of vec3/vec4)
    assert!(CompiledProgram::compile("luma(color.xyz)").is_err());
    // Unknown identifier
    assert!(CompiledProgram::compile("vec4(nope, 0.0, 0.0, 1.0)").is_err());
    // Spatial stage after stage 0 in fused chain
    let spatial = "sample(color, uv + vec2(0.01, 0.0))";
    assert!(CompiledProgram::compose(&["color", spatial]).is_err());
    // Empty loop range and accumulator shadowing loop variable
    assert!(CompiledProgram::compile("for i in 0..0 (s = color) { s }").is_err());
    assert!(CompiledProgram::compile("for i in 0..4 (i = color) { i }").is_err());
}

#[test]
fn parser_and_numeric_edge_cases() {
    // Parenthesized LHS expression inside `if` condition
    let p_if = CompiledProgram::compile(
        "if (uv.x + uv.y) < 1.0 { vec4(1.0, 0.0, 0.0, 1.0) } else { vec4(0.0, 1.0, 0.0, 1.0) }",
    )
    .expect("parenthesized LHS in if");
    let color = vec![0.0f32; 4 * 4 * 4];
    let uniforms = ProgramUniforms::default();
    let ctx = EvalContext {
        color: ImageView::new(&color, 4, 4),
        aux: None,
        depth: None,
        normal: None,
        velocity: None,
        ids: None,
        third: None,
        uniforms: &uniforms,
    };
    assert_eq!(p_if.eval_pixel(&ctx, 0, 0), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(p_if.eval_pixel(&ctx, 3, 3), [0.0, 1.0, 0.0, 1.0]);

    // Constant-fold overflow / div-by-zero must never emit `inf` or `NaN` tokens in WGSL
    let p_edge = CompiledProgram::compile(
        "let a = 1.0 / 0.0; let b = min(exp(100.0), 1.0); vec4(a, b, mod(uv.x, 0.0), 1.0)",
    )
    .expect("compile edge arithmetic");
    let wgsl = p_edge.emit_wgsl().wgsl;
    assert!(
        !wgsl.contains("inf") && !wgsl.contains("NaN"),
        "invalid WGSL literal: {wgsl}"
    );

    // Black pixel `rgb_to_hsv` stays finite in both CPU and Forward-mode AD
    let p_hsv = CompiledProgram::compile("vec4(rgb_to_hsv(color.xyz), 1.0)").unwrap();
    let px = p_hsv.eval_pixel(&ctx, 1, 1);
    let dual = p_hsv.eval_dual(&ctx, 1, 1, DualSeed::ColorChannel(0));
    assert!(
        px.iter().all(|v| v.is_finite()),
        "non-finite rgb_to_hsv: {px:?}"
    );
    assert!(
        dual.iter()
            .all(|d| d.value.is_finite() && d.deriv.is_finite()),
        "non-finite rgb_to_hsv dual: {dual:?}"
    );
}

#[test]
fn hardened_semantics_nan_depth_nearest_ids_velocity_and_hdr_grain() {
    let base_img = vec![0.5f32; 4 * 4 * 4];
    let uniforms = ProgramUniforms::default();

    // 1. IEEE-754 runtime NaN comparisons (`NaN < x`, `NaN > x`, `NaN <= NaN`) must be false (`else`).
    let nan_img = [f32::NAN, 0.5, 0.5, 1.0];
    let ctx_nan = EvalContext {
        color: ImageView::new(&nan_img, 1, 1),
        aux: None,
        depth: None,
        normal: None,
        velocity: None,
        ids: None,
        third: None,
        uniforms: &uniforms,
    };
    let p_gt = CompiledProgram::compile(
        "if color.x > 0.0 { vec4(1.0, 0.0, 0.0, 1.0) } else { vec4(0.0, 1.0, 0.0, 1.0) }",
    )
    .expect("compile runtime NaN > 0");
    let p_lt = CompiledProgram::compile(
        "if color.x < 0.0 { vec4(1.0, 0.0, 0.0, 1.0) } else { vec4(0.0, 1.0, 0.0, 1.0) }",
    )
    .expect("compile runtime NaN < 0");
    let p_le_self = CompiledProgram::compile(
        "if color.x <= color.x { vec4(1.0, 0.0, 0.0, 1.0) } else { vec4(0.0, 1.0, 0.0, 1.0) }",
    )
    .expect("compile runtime NaN <= NaN");
    assert_eq!(p_gt.eval_pixel(&ctx_nan, 0, 0), [0.0, 1.0, 0.0, 1.0]);
    assert_eq!(p_lt.eval_pixel(&ctx_nan, 0, 0), [0.0, 1.0, 0.0, 1.0]);
    assert_eq!(p_le_self.eval_pixel(&ctx_nan, 0, 0), [0.0, 1.0, 0.0, 1.0]);

    // 1b. Distinct uniform slots (`p0` vs `p4`, `c0` vs `c1`) must never collide on fingerprint().
    let fp_p0 = CompiledProgram::compile("vec4(color.xyz * p0, color.w)")
        .unwrap()
        .fingerprint();
    let fp_p4 = CompiledProgram::compile("vec4(color.xyz * p4, color.w)")
        .unwrap()
        .fingerprint();
    let fp_c0 = CompiledProgram::compile("vec4(c0.xyz, color.w)")
        .unwrap()
        .fingerprint();
    let fp_c1 = CompiledProgram::compile("vec4(c1.xyz, color.w)")
        .unwrap()
        .fingerprint();
    assert_ne!(
        fp_p0, fp_p4,
        "p0 and p4 must produce distinct GPU cache fingerprints"
    );
    assert_ne!(
        fp_c0, fp_c1,
        "c0 and c1 must produce distinct GPU cache fingerprints"
    );

    // 2. Long left-associative chains must respect MAX_AST_DEPTH instead of recursing unboundedly.
    let chain = std::iter::repeat_n("p0", 128)
        .collect::<Vec<_>>()
        .join(" + ");
    let long_src = format!("vec4({chain}, 0.0, 0.0, 1.0)");
    assert!(
        CompiledProgram::compile(&long_src).is_err(),
        "128-term addition chain must exceed MAX_AST_DEPTH"
    );

    // 3. `ids(uv)` must use nearest-neighbor sampling (never blend two adjacent IDs).
    let mut ids_buf = vec![0.0f32; 4 * 2 * 4];
    for y in 0..2 {
        for x in 0..4 {
            let base = (y * 4 + x) * 4;
            let px = if x < 2 {
                [1.0, 0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, 1.0, 1.0]
            };
            ids_buf[base..base + 4].copy_from_slice(&px);
        }
    }
    let p_ids = CompiledProgram::compile("ids(vec2(0.49, 0.5))").unwrap();
    let ctx_ids = EvalContext {
        color: ImageView::new(&base_img, 4, 2),
        aux: None,
        depth: None,
        normal: None,
        velocity: None,
        ids: Some(ImageView::new(&ids_buf, 4, 2)),
        third: None,
        uniforms: &uniforms,
    };
    assert_eq!(p_ids.eval_pixel(&ctx_ids, 0, 0), [1.0, 0.0, 0.0, 1.0]);

    // 4. `optics.id_isolate` separates adjacent dark-ring sRGB ID colors (125/255 vs 135/255).
    let srgb_to_lin = |v: f32| -> f32 {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let target_lin = srgb_to_lin(125.0 / 255.0);
    let neighbor_lin = srgb_to_lin(135.0 / 255.0);
    let color_buf = [0.8, 0.2, 0.1, 1.0, 0.8, 0.2, 0.1, 1.0];
    let id_pair = [target_lin, 0.0, 0.0, 1.0, neighbor_lin, 0.0, 0.0, 1.0];
    let iso_k = stdlib::get("optics.id_isolate").unwrap();
    let p_iso = CompiledProgram::compile(iso_k.code).unwrap();
    let mut iso_stage = StageParams {
        p: iso_k.defaults,
        c0: [target_lin, 0.0, 0.0, 1.0],
        c1: [0.0, 0.0, 0.0, 1.0],
    };
    iso_stage.p[1] = 1.0; // full desat on background
    iso_stage.p[2] = 0.9; // strong dim on background
    let iso_u = ProgramUniforms::single(iso_stage);
    let ctx_iso = EvalContext {
        color: ImageView::new(&color_buf, 2, 1),
        aux: None,
        depth: None,
        normal: None,
        velocity: None,
        ids: Some(ImageView::new(&id_pair, 2, 1)),
        third: None,
        uniforms: &iso_u,
    };
    let hit = p_iso.eval_pixel(&ctx_iso, 0, 0);
    let miss = p_iso.eval_pixel(&ctx_iso, 1, 0);
    assert!(
        (hit[0] - 0.8).abs() < 1e-4,
        "target ID must stay full color: {hit:?}"
    );
    assert!(
        miss[0] < 0.15,
        "adjacent sRGB ID (135 vs 125) must be suppressed: {miss:?}"
    );

    // 5. `velocity(uv)` unpremultiplies by coverage so zero motion at cov=0.5 stays 0.0.
    let zero_vel_lin = srgb_to_lin(0.5);
    let cov = 0.5f32;
    let vel_buf = [zero_vel_lin * cov, zero_vel_lin * cov, cov, cov];
    let p_vel = CompiledProgram::compile("let v = velocity(uv); vec4(v.x, v.y, 0.0, 1.0)").unwrap();
    let ctx_vel = EvalContext {
        color: ImageView::new(&base_img[..4], 1, 1),
        aux: None,
        depth: None,
        normal: None,
        velocity: Some(ImageView::new(&vel_buf, 1, 1)),
        ids: None,
        third: None,
        uniforms: &uniforms,
    };
    let v_out = p_vel.eval_pixel(&ctx_vel, 0, 0);
    assert!(
        v_out[0].abs() < 1e-4 && v_out[1].abs() < 1e-4,
        "semi-covered zero velocity must decode to ~0, got {v_out:?}"
    );

    // 6. `grade.film_grain` changes every 60fps frame and preserves HDR > 1.0 & negative BT.2020.
    let grain_k = stdlib::get("grade.film_grain").unwrap();
    let p_grain = CompiledProgram::compile(grain_k.code).unwrap();
    let hdr_px = [2.4f32, -0.08, 0.5, 1.0];
    let mut g_u0 = ProgramUniforms::single(StageParams {
        p: [0.08, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        ..StageParams::default()
    });
    g_u0.time = 0.0;
    let mut g_u1 = g_u0.clone();
    g_u1.time = 1.0 / 60.0;
    let ctx_g0 = EvalContext {
        color: ImageView::new(&hdr_px, 1, 1),
        aux: None,
        depth: None,
        normal: None,
        velocity: None,
        ids: None,
        third: None,
        uniforms: &g_u0,
    };
    let ctx_g1 = EvalContext {
        uniforms: &g_u1,
        ..ctx_g0
    };
    let out0 = p_grain.eval_pixel(&ctx_g0, 0, 0);
    let out1 = p_grain.eval_pixel(&ctx_g1, 0, 0);
    assert!(out0[0] > 2.0, "HDR headroom must be preserved: {out0:?}");
    assert!(
        out0[1] < -0.05,
        "negative BT.2020 channel must be preserved: {out0:?}"
    );
    assert!(
        (out0[2] - out1[2]).abs() > 1e-5,
        "60fps consecutive frames must produce distinct grain: {out0:?} vs {out1:?}"
    );

    // 7. `mix = 0.0` short-circuits in `eval_dual` (zero param derivative, unit color derivative).
    let p_gain = CompiledProgram::compile("vec4(color.xyz * p0, color.w)").unwrap();
    let mut u_zero_mix = ProgramUniforms::single(StageParams {
        p: [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ..StageParams::default()
    });
    u_zero_mix.mix = 0.0;
    let ctx_zm = EvalContext {
        color: ImageView::new(&base_img, 4, 4),
        aux: None,
        depth: None,
        normal: None,
        velocity: None,
        ids: None,
        third: None,
        uniforms: &u_zero_mix,
    };
    let d_param = p_gain.eval_dual(&ctx_zm, 0, 0, DualSeed::Param { stage: 0, index: 0 });
    let d_col = p_gain.eval_dual(&ctx_zm, 0, 0, DualSeed::ColorChannel(0));
    assert_eq!(d_param[0].value, 0.5);
    assert_eq!(d_param[0].deriv, 0.0);
    assert_eq!(d_col[0].deriv, 1.0);
}

#[test]
fn surface_domain_pbr_shader_masks_fingerprint_composition_and_mix() {
    use gauge_kernel::program::{
        pack_surface_points, CpuScratch, KernelDomain, SurfacePoint, SURFACE_POINT_VEC4S,
        SURFACE_WORKGROUP_SIZE,
    };

    let pbr_src = r#"
        let n = normalize(normal);
        let v = normalize(view_dir);
        let l = normalize(vec3(0.4, 0.8, 0.45));
        let h = normalize(v + l);
        let ndotl = max(dot(n, l), 0.0);
        let ndoth = max(dot(n, h), 0.0);
        let ndotv = max(dot(n, v), 0.0);
        let f0 = mix(vec3(0.04), base_color.xyz, metallic);
        let fresnel = f0 + (vec3(1.0) - f0) * pow(1.0 - ndotv, 5.0);
        let r = clamp(roughness, 0.08, 1.0);
        let spec_exp = 2.0 / (r * r) - 1.5;
        let spec = fresnel * pow(ndoth, spec_exp) * p0;
        let diff = base_color.xyz * (1.0 - metallic) * ndotl;
        let cavity = 1.0 + clamp(curvature, -2.0, 2.0) * p1;
        let pulse = 0.02 * sin(world_pos.x * 3.0 + time) + 0.01 * hash21(uv * 16.0);
        let lit = max((diff + spec) * cavity + vec3(pulse), vec3(0.0));
        vec4(srgb_to_lin(clamp(lin_to_srgb(lit), vec3(0.0), vec3(1.0))), base_color.w)
    "#;

    let prog = CompiledProgram::compile_surface(pbr_src).expect("surface PBR shader compiles");
    assert_eq!(prog.domain(), KernelDomain::Surface);
    let m = prog.inputs();
    for flag in [
        InputMask::COLOR,
        InputMask::WORLD_POS,
        InputMask::SURFACE_NORMAL,
        InputMask::VIEW_DIR,
        InputMask::ROUGHNESS,
        InputMask::METALLIC,
        InputMask::CURVATURE,
        InputMask::UV,
    ] {
        assert!(m.contains(flag), "missing expected InputMask bit {flag:?}");
    }
    assert!(!m.needs_aov_layout());
    assert!(m.needs_surface_inputs());
    assert!(m.is_pointwise_in_color());

    // Identical constant expression must yield distinct fingerprints across Image vs Surface.
    let img_const = CompiledProgram::compile("vec4(0.25, 0.5, 0.75, 1.0)").unwrap();
    let srf_const = CompiledProgram::compile_surface("vec4(0.25, 0.5, 0.75, 1.0)").unwrap();
    assert_ne!(img_const.fingerprint(), srf_const.fingerprint());

    let shader = prog
        .emit_surface_wgsl()
        .expect("emit_surface_wgsl succeeds");
    assert_eq!(shader.domain, KernelDomain::Surface);
    assert_eq!(shader.entry_point, "fused_surface");
    assert!(shader
        .wgsl
        .contains(&format!("@workgroup_size({SURFACE_WORKGROUP_SIZE}, 1, 1)")));
    assert!(shader.wgsl.contains("fn fused_surface("));
    assert!(!shader.wgsl.contains("texture_2d"));
    assert_eq!(prog.wgsl_cached().wgsl, shader.wgsl);

    // Multi-stage Surface composition chains `base_color`, preserves alpha on `vec3` return,
    // and cancels adjacent `lin_to_srgb ∘ srgb_to_lin` gauge boundaries.
    let stage1 = r#"
        let s = lin_to_srgb(base_color.xyz);
        let graded = clamp((s - vec3(0.5)) * p0 + vec3(0.5) + c0.xyz * 0.05, vec3(0.0), vec3(1.0));
        srgb_to_lin(graded)
    "#;
    let fused =
        CompiledProgram::compose_surface(&[pbr_src, stage1]).expect("compose_surface succeeds");
    assert_eq!(fused.domain(), KernelDomain::Surface);
    assert_eq!(fused.stage_count(), 2);
    assert!(
        fused.stats().gauge_cancellations > 0,
        "expected E-Graph gauge cancellation across composed surface stages, got {:?}",
        fused.stats()
    );
    let p_stage1 = CompiledProgram::compile_surface(stage1).unwrap();

    let pt = SurfacePoint {
        uv: [0.37, 0.62],
        world_pos: [0.4, -0.2, 0.9],
        normal: [0.2, 0.85, 0.48],
        view_dir: [0.1, 0.5, 0.86],
        base_color: [0.65, 0.32, 0.18, 0.82],
        roughness: 0.35,
        metallic: 0.25,
        curvature: 0.67,
    };
    assert_eq!(pack_surface_points(&[pt]).len(), SURFACE_POINT_VEC4S);

    let st0 = StageParams {
        p: [0.8, 0.18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ..StageParams::default()
    };
    let st1 = StageParams {
        p: [1.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        c0: [0.9, 0.6, 0.4, 1.0],
        ..StageParams::default()
    };
    let u_fused = ProgramUniforms {
        time: 0.75,
        progress: 0.4,
        onset: 0.2,
        mix: 1.0,
        audio: [0.1, 0.2, 0.3, 0.4],
        stages: vec![st0, st1],
    };
    let mut scratch = CpuScratch::new();
    let out_fused = fused.eval_surface(&pt, &u_fused, &mut scratch);

    let u0 = ProgramUniforms {
        stages: vec![st0],
        ..u_fused.clone()
    };
    let mid = prog.eval_surface(&pt, &u0, &mut scratch);
    let pt_mid = SurfacePoint {
        base_color: mid,
        ..pt
    };
    let u1 = ProgramUniforms {
        stages: vec![st1],
        ..u_fused.clone()
    };
    let out_seq = p_stage1.eval_surface(&pt_mid, &u1, &mut scratch);
    for c in 0..4 {
        assert!(
            (out_fused[c] - out_seq[c]).abs() < 1e-5,
            "channel {c} fused={out_fused:?} seq={out_seq:?}"
        );
    }
    assert!((out_fused[3] - pt.base_color[3]).abs() < 1e-6);

    // Dry/wet mix parity (`mix = 0.0` short-circuit and `mix = 0.5` blend) across eval & Dual AD.
    let mut u_zero = u_fused.clone();
    u_zero.mix = 0.0;
    assert_eq!(
        fused.eval_surface(&pt, &u_zero, &mut scratch),
        pt.base_color
    );
    let dz_curv = fused.eval_surface_dual(&pt, &u_zero, DualSeed::Curvature);
    let dz_col = fused.eval_surface_dual(&pt, &u_zero, DualSeed::ColorChannel(1));
    assert_eq!(dz_curv[1].deriv, 0.0);
    assert_eq!(dz_col[1].deriv, 1.0);

    let mut u_half = u_fused.clone();
    u_half.mix = 0.5;
    let out_half = fused.eval_surface_slice(&[pt], &u_half)[0];
    let dual_full = fused.eval_surface_dual(&pt, &u_fused, DualSeed::ColorChannel(0));
    let dual_half = fused.eval_surface_dual(&pt, &u_half, DualSeed::ColorChannel(0));
    for c in 0..4 {
        let expected = pt.base_color[c] + 0.5 * (out_fused[c] - pt.base_color[c]);
        let expected_d = if c == 0 { 0.5 } else { 0.0 } + 0.5 * dual_full[c].deriv;
        assert!((out_half[c] - expected).abs() < 1e-6);
        assert!((dual_half[c].value - expected).abs() < 1e-5);
        assert!(
            (dual_half[c].deriv - expected_d).abs() < 1e-5,
            "mix=0.5 deriv mismatch ch {c}: got {} expected {expected_d}",
            dual_half[c].deriv
        );
    }

    // Dry-path ColorChannel derivative when shader ignores base_color.
    let srf_const = CompiledProgram::compile_surface("vec4(0.25, 0.5, 0.75, 1.0)").unwrap();
    let d_const_half = srf_const.eval_surface_dual(&pt, &u_half, DualSeed::ColorChannel(2));
    assert!((d_const_half[2].deriv - 0.5).abs() < 1e-6);

    // NaN / negative / >1 mix semantics + non-finite base_color bypass at mix >= 1.0.
    for bad_mix in [-0.5f32, f32::NAN] {
        let mut um = u_fused.clone();
        um.mix = bad_mix;
        assert_eq!(fused.eval_surface(&pt, &um, &mut scratch), pt.base_color);
        let dm = fused.eval_surface_dual(&pt, &um, DualSeed::Curvature);
        assert_eq!(dm[0].deriv, 0.0);
    }
    let mut pt_inf = pt;
    pt_inf.base_color[0] = f32::INFINITY;
    let u_over = ProgramUniforms {
        mix: 1.5,
        ..ProgramUniforms::default()
    };
    assert_eq!(
        srf_const.eval_surface(&pt_inf, &u_over, &mut scratch),
        [0.25, 0.5, 0.75, 1.0]
    );
    assert_eq!(
        srf_const.eval_surface_dual(&pt_inf, &u_over, DualSeed::ColorChannel(0))[0].value,
        0.25
    );
    // Empty packed slice defaults mix to 0.0 (matching zero-filled WGSL uniforms).
    assert_eq!(
        fused.eval_surface_packed(&pt, &[], &mut scratch),
        pt.base_color
    );
    // `eval_surface_packed` honors `packed[0][3]` directly.
    let mut packed_mod = u_fused.pack();
    packed_mod[0][3] = 0.0;
    assert_eq!(
        fused.eval_surface_packed(&pt, &packed_mod, &mut scratch),
        pt.base_color
    );
    // Empty `uniforms.stages` reads 0.0 safely without panicking.
    let u_empty_stages = ProgramUniforms {
        stages: Vec::new(),
        ..ProgramUniforms::default()
    };
    assert!(fused
        .eval_surface(&pt, &u_empty_stages, &mut scratch)
        .iter()
        .all(|v| v.is_finite()));

    // Conditional storage-buffer loads omit unused slots in WGSL.
    let const_wgsl = srf_const.emit_surface_wgsl().unwrap().wgsl;
    assert!(!const_wgsl.contains("src[base + 1u]"));
    assert!(!const_wgsl.contains("src[base + 4u]"));

    // Pairwise fingerprint distinctness across all surface inputs, stage counts, and low-bit avalanche.
    let img_const = CompiledProgram::compile("vec4(0.25, 0.5, 0.75, 1.0)").unwrap();
    assert_ne!(
        img_const.fingerprint().0 & !(1u64 << 63),
        srf_const.fingerprint().0 & !(1u64 << 63),
        "domain bit should avalanche across lower 63 bits of h1"
    );
    let distinct_srcs = [
        "vec4(world_pos.x, 0.0, 0.0, 1.0)",
        "vec4(world_pos.y, 0.0, 0.0, 1.0)",
        "vec4(world_pos.z, 0.0, 0.0, 1.0)",
        "vec4(normal.x, 0.0, 0.0, 1.0)",
        "vec4(normal.y, 0.0, 0.0, 1.0)",
        "vec4(normal.z, 0.0, 0.0, 1.0)",
        "vec4(view_dir.x, 0.0, 0.0, 1.0)",
        "vec4(view_dir.y, 0.0, 0.0, 1.0)",
        "vec4(view_dir.z, 0.0, 0.0, 1.0)",
        "vec4(roughness, 0.0, 0.0, 1.0)",
        "vec4(metallic, 0.0, 0.0, 1.0)",
        "vec4(curvature, 0.0, 0.0, 1.0)",
        "vec4(uv.x, 0.0, 0.0, 1.0)",
        "vec4(uv.y, 0.0, 0.0, 1.0)",
    ];
    let mut fps = std::collections::HashSet::new();
    for src in distinct_srcs {
        let fp = CompiledProgram::compile_surface(src).unwrap().fingerprint();
        assert!(fps.insert(fp), "fingerprint collision on `{src}`");
    }
    let s1_id = CompiledProgram::compose_surface(&["base_color"]).unwrap();
    let s2_id = CompiledProgram::compose_surface(&["base_color", "base_color"]).unwrap();
    assert_ne!(s1_id.fingerprint(), s2_id.fingerprint());

    // Image identifier `b` sets both `AUX` and `UV`.
    let img_b = CompiledProgram::compile("b").unwrap();
    assert!(img_b.inputs().contains(InputMask::AUX));
    assert!(img_b.inputs().contains(InputMask::UV));
}

#[test]
fn surface_domain_forward_mode_ad_matches_finite_differences_all_seeds() {
    use gauge_kernel::program::{CpuScratch, SurfacePoint};

    let stage0 = r#"
        let n = normalize(normal);
        let v = normalize(view_dir);
        let r = clamp(roughness, 0.1, 0.95);
        let m = clamp(metallic, 0.0, 1.0);
        let k = curvature;
        let pos_term = sin(world_pos.x * 1.7 + pos.y * 0.9 - world_pos.z * 1.3);
        let fres = pow(1.0 - max(dot(n, v), 0.05), 3.0);
        let c_r = base_color.x * (0.4 + 0.6 * m) + 0.8 * fres * (1.0 - r) + 0.4 * v.x + 0.35 * k * p0 + 0.35 * pos_term;
        let c_g = base_color.y * exp(-r * 0.8) + 0.5 * uv.x * uv.y + 0.4 * v.y + 0.35 * cos(time * 1.4 + u * 2.1);
        let c_b = base_color.z * (1.0 - 0.35 * m) + 0.45 * (n.x * v.y + v.z - n.z * pos.z) + 0.3 * k * k;
        let c_a = base_color.w * (0.7 + 0.3 * p1);
        vec4(c_r, c_g, c_b, c_a)
    "#;
    let stage1 = r#"
        vec4(base_color.xyz + vec3(p5 * 0.4, p0 * 0.25, 0.0), base_color.w)
    "#;
    let prog =
        CompiledProgram::compose_surface(&[stage0, stage1]).expect("AD surface shader compiles");
    let base_pt = SurfacePoint {
        uv: [0.42, 0.71],
        world_pos: [0.35, -0.45, 0.6],
        normal: [0.25, 0.78, 0.57],
        view_dir: [-0.18, 0.46, 0.87],
        base_color: [0.55, 0.4, 0.72, 0.9],
        roughness: 0.44,
        metallic: 0.33,
        curvature: 0.52,
    };
    let base_u = ProgramUniforms {
        time: 0.85,
        progress: 0.37,
        onset: 0.1,
        mix: 0.8,
        audio: [0.0; 4],
        stages: vec![
            StageParams {
                p: [1.3, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ..StageParams::default()
            },
            StageParams {
                p: [0.5, 0.0, 0.0, 0.0, 0.0, -0.3, 0.0, 0.0],
                ..StageParams::default()
            },
        ],
    };
    let eps = 2e-4f32;
    let mut scratch = CpuScratch::new();

    type SeedPerturb = Box<dyn Fn(&mut SurfacePoint, &mut ProgramUniforms, f32)>;
    let seeds: Vec<(DualSeed, SeedPerturb)> = vec![
        (
            DualSeed::Param { stage: 0, index: 0 },
            Box::new(|_, u, d| u.stages[0].p[0] += d),
        ),
        (
            DualSeed::Param { stage: 0, index: 1 },
            Box::new(|_, u, d| u.stages[0].p[1] += d),
        ),
        (
            DualSeed::Param { stage: 1, index: 0 },
            Box::new(|_, u, d| u.stages[1].p[0] += d),
        ),
        (
            DualSeed::Param { stage: 1, index: 5 },
            Box::new(|_, u, d| u.stages[1].p[5] += d),
        ),
        (DualSeed::Time, Box::new(|_, u, d| u.time += d)),
        (DualSeed::Progress, Box::new(|_, u, d| u.progress += d)),
        (DualSeed::UvX, Box::new(|p, _, d| p.uv[0] += d)),
        (DualSeed::UvY, Box::new(|p, _, d| p.uv[1] += d)),
        (
            DualSeed::ColorChannel(0),
            Box::new(|p, _, d| p.base_color[0] += d),
        ),
        (
            DualSeed::ColorChannel(1),
            Box::new(|p, _, d| p.base_color[1] += d),
        ),
        (
            DualSeed::ColorChannel(2),
            Box::new(|p, _, d| p.base_color[2] += d),
        ),
        (
            DualSeed::ColorChannel(3),
            Box::new(|p, _, d| p.base_color[3] += d),
        ),
        (
            DualSeed::WorldPos(0),
            Box::new(|p, _, d| p.world_pos[0] += d),
        ),
        (
            DualSeed::WorldPos(1),
            Box::new(|p, _, d| p.world_pos[1] += d),
        ),
        (
            DualSeed::WorldPos(2),
            Box::new(|p, _, d| p.world_pos[2] += d),
        ),
        (DualSeed::Normal(0), Box::new(|p, _, d| p.normal[0] += d)),
        (DualSeed::Normal(1), Box::new(|p, _, d| p.normal[1] += d)),
        (DualSeed::Normal(2), Box::new(|p, _, d| p.normal[2] += d)),
        (DualSeed::ViewDir(0), Box::new(|p, _, d| p.view_dir[0] += d)),
        (DualSeed::ViewDir(1), Box::new(|p, _, d| p.view_dir[1] += d)),
        (DualSeed::ViewDir(2), Box::new(|p, _, d| p.view_dir[2] += d)),
        (DualSeed::Roughness, Box::new(|p, _, d| p.roughness += d)),
        (DualSeed::Metallic, Box::new(|p, _, d| p.metallic += d)),
        (DualSeed::Curvature, Box::new(|p, _, d| p.curvature += d)),
    ];

    let mut any_nonzero = 0usize;
    for (seed, perturb) in &seeds {
        let dual = prog.eval_surface_dual(&base_pt, &base_u, *seed);
        let mut pt_p = base_pt;
        let mut u_p = base_u.clone();
        perturb(&mut pt_p, &mut u_p, eps);
        let mut pt_m = base_pt;
        let mut u_m = base_u.clone();
        perturb(&mut pt_m, &mut u_m, -eps);
        let fp = prog.eval_surface(&pt_p, &u_p, &mut scratch);
        let fm = prog.eval_surface(&pt_m, &u_m, &mut scratch);
        let mut max_abs_deriv = 0.0f32;
        for c in 0..4 {
            let fd = (fp[c] - fm[c]) / (2.0 * eps);
            let err = (dual[c].deriv - fd).abs();
            let tol = 2e-3 + 2e-3 * dual[c].deriv.abs();
            assert!(
                err < tol,
                "AD mismatch for {seed:?} ch {c}: dual={} fd={} err={err} tol={tol}",
                dual[c].deriv,
                fd
            );
            max_abs_deriv = max_abs_deriv.max(dual[c].deriv.abs());
        }
        if max_abs_deriv > 0.02 {
            any_nonzero += 1;
        }
    }
    assert_eq!(
        any_nonzero,
        seeds.len(),
        "every tested DualSeed must have a strongly non-zero derivative (> 0.02)"
    );

    // Out-of-range axes & overflowing stage indices return 0 derivative without panicking or aliasing.
    for bad in [
        DualSeed::ColorChannel(4),
        DualSeed::WorldPos(3),
        DualSeed::Normal(3),
        DualSeed::ViewDir(3),
        DualSeed::Param { stage: 0, index: 8 },
        DualSeed::Param {
            stage: usize::MAX,
            index: 0,
        },
        DualSeed::Param {
            stage: 1usize << (usize::BITS - 2),
            index: 0,
        },
    ] {
        let d = prog.eval_surface_dual(&base_pt, &base_u, bad);
        assert!(
            d.iter().all(|v| v.deriv == 0.0),
            "expected 0 deriv for {bad:?}"
        );
    }
}

#[test]
fn surface_and_image_domains_are_strictly_isolated() {
    use gauge_kernel::program::{CpuScratch, SurfacePoint};

    let forbidden_in_surface = [
        "sample(color, uv)",
        "sample(aux, uv)",
        "vec4(depth(uv), 0.0, 0.0, 1.0)",
        "vec4(normal(uv), 1.0)",
        "vec4(velocity(uv), 0.0, 1.0)",
        "ids(uv)",
        "vec4(px, 0.0, 1.0)",
        "vec4(size, 0.0, 1.0)",
        "a",
        "b",
        "if curvature > 0.0 { vec4(px, 0.0, 1.0) } else { base_color }",
        "for i in 0..2 with acc = base_color { let z = depth(uv); acc + vec4(z) }",
    ];
    for src in forbidden_in_surface {
        assert!(
            CompiledProgram::compile_surface(src).is_err(),
            "Surface domain must reject image construct `{src}`"
        );
    }
    assert!(CompiledProgram::compose_surface(&["base_color", "vec4(px, 0.0, 1.0)"]).is_err());

    let forbidden_in_image = [
        "vec4(world_pos, 1.0)",
        "vec4(pos, 1.0)",
        "vec4(view_dir, 1.0)",
        "base_color",
        "vec4(roughness, 0.0, 0.0, 1.0)",
        "vec4(metallic, 0.0, 0.0, 1.0)",
        "vec4(curvature, 0.0, 0.0, 1.0)",
        "vec4(normal, 1.0)",
        "if uv.x > 0.5 { vec4(curvature) } else { color }",
    ];
    for src in forbidden_in_image {
        assert!(
            CompiledProgram::compile(src).is_err(),
            "Image domain must reject surface construct `{src}`"
        );
    }
    assert!(CompiledProgram::compose(&["color", "vec4(roughness)"]).is_err());

    // Local `let` bindings named `pos` / `normal` remain valid inside Image kernels.
    let shadowed = CompiledProgram::compile(
        "let pos = uv; let normal = normal(uv); vec4(normal * 0.5 + vec3(pos.x * 0.1), 1.0)",
    );
    assert!(
        shadowed.is_ok(),
        "local let shadowing must stay valid in Image domain"
    );

    // Calling emit_surface_wgsl on an Image program fails cleanly.
    let img = CompiledProgram::compile("color").unwrap();
    let srf = CompiledProgram::compile_surface("base_color").unwrap();
    assert!(img.emit_surface_wgsl().is_err());

    // Empty Surface composition chain fails cleanly.
    assert!(CompiledProgram::compose_surface(&[]).is_err());

    // Cross-domain CPU / Dual calls panic explicitly rather than silently using zeroed inputs.
    let px = [0.5f32, 0.25, 0.75, 1.0];
    let u = ProgramUniforms::default();
    let ctx = EvalContext {
        color: ImageView::new(&px, 1, 1),
        aux: None,
        depth: None,
        normal: None,
        velocity: None,
        ids: None,
        third: None,
        uniforms: &u,
    };
    let pt = SurfacePoint::default();
    assert!(std::panic::catch_unwind(|| srf.eval_pixel(&ctx, 0, 0)).is_err());
    assert!(std::panic::catch_unwind(|| srf.eval_image(&ctx)).is_err());
    assert!(std::panic::catch_unwind(|| srf.eval_dual(&ctx, 0, 0, DualSeed::Time)).is_err());
    assert!(std::panic::catch_unwind(|| {
        let mut sc = CpuScratch::new();
        img.eval_surface(&pt, &u, &mut sc)
    })
    .is_err());
    assert!(std::panic::catch_unwind(|| img.eval_surface_slice(&[], &u)).is_err());
    assert!(std::panic::catch_unwind(|| img.eval_surface_dual(&pt, &u, DualSeed::Time)).is_err());
}

fn one_stage(progress: f32, p: [f32; 8], c0: [f32; 4]) -> ProgramUniforms {
    ProgramUniforms {
        time: 0.0,
        progress,
        onset: 0.0,
        mix: 1.0,
        audio: [0.0; 4],
        stages: vec![StageParams {
            p,
            c0,
            c1: [0.0, 0.0, 0.0, 1.0],
        }],
    }
}

/// A transition's pictures: the two it mixes and the third its `aux` reads.
fn mixing<'a>(
    (a, b, third): (&'a [f32], &'a [f32], Option<&'a [f32]>),
    (w, h): (usize, usize),
    uniforms: &'a ProgramUniforms,
) -> EvalContext<'a> {
    EvalContext {
        color: ImageView::new(a, w, h),
        aux: Some(ImageView::new(b, w, h)),
        depth: None,
        normal: None,
        velocity: None,
        ids: None,
        third: third.map(|px| ImageView::new(px, w, h)),
        uniforms,
    }
}

/// `aux` is an effect's second picture, the same as its `b`, and a transition's third, beside the
/// `b` it mixes in. Only a program that reads the third is bound the wider layout.
#[test]
fn a_transitions_aux_is_a_third_picture() {
    let (w, h) = (8, 6);
    let red = synthetic_plane(w, h, |_, _| [1.0, 0.0, 0.0, 1.0]);
    let green = synthetic_plane(w, h, |_, _| [0.0, 1.0, 0.0, 1.0]);
    let blue = synthetic_plane(w, h, |_, _| [0.0, 0.0, 1.0, 1.0]);
    let uniforms = one_stage(0.5, [0.0; 8], [1.0; 4]);
    let bound = |third| mixing((&red, &green, third), (w, h), &uniforms);
    let all = |img: &[f32], want: [f32; 4]| img.chunks(4).all(|px| px == want);

    let effect = CompiledProgram::compile("sample(aux, uv)").unwrap();
    assert!(effect.inputs().contains(InputMask::AUX));
    assert!(!effect.inputs().contains(InputMask::THIRD));
    assert!(!effect.inputs().needs_aov_layout());
    assert!(all(
        &effect.eval_image(&bound(Some(&blue[..]))),
        [0.0, 1.0, 0.0, 1.0]
    ));

    let transition = CompiledProgram::compile_transition("sample(aux, uv)").unwrap();
    assert!(transition.inputs().contains(InputMask::THIRD));
    assert!(!transition.inputs().contains(InputMask::AUX));
    assert!(transition.inputs().needs_aov_layout());
    assert!(all(
        &transition.eval_image(&bound(Some(&blue[..]))),
        [0.0, 0.0, 1.0, 1.0]
    ));
    // With no track named, it reads nothing.
    assert!(all(&transition.eval_image(&bound(None)), [0.0; 4]));
    let wgsl = transition.emit_wgsl().wgsl;
    assert!(wgsl.contains("@group(0) @binding(8) var third: texture_2d<f32>;"));
    assert!(wgsl.contains("fn sample_2d_third(") && wgsl.contains("= sample_2d_third("));
    assert_ne!(effect.fingerprint(), transition.fingerprint());

    // `b` is the second picture in both, and a transition that reads no third picture is the
    // program an effect of the same source is.
    let mixes = "mix(sample(a, uv), sample(b, uv), u)";
    let (as_effect, as_transition) = (
        CompiledProgram::compile(mixes).unwrap(),
        CompiledProgram::compile_transition(mixes).unwrap(),
    );
    assert!(all(
        &as_transition.eval_image(&bound(Some(&blue[..]))),
        [0.5, 0.5, 0.0, 1.0]
    ));
    assert!(!as_transition.inputs().needs_aov_layout());
    assert_eq!(as_effect.fingerprint(), as_transition.fingerprint());
    let wgsl = as_transition.emit_wgsl().wgsl;
    assert!(wgsl.contains("fn sample_2d_src(") && wgsl.contains("fn sample_2d_aux("));
    assert!(!wgsl.contains("third"));
}

/// A track wipe is all of `a` when it starts and all of `b` when it ends, whatever the frame's
/// shape, its softness, its glow, and the way round it goes: between the two, `b` is where the
/// track's picture is dark, or bright when it is inverted.
#[test]
fn a_track_wipe_starts_as_a_and_ends_as_b() {
    let wipe = stdlib::get("transition.track_wipe").unwrap();
    let program = CompiledProgram::compile_transition(wipe.code).unwrap();
    for (w, h) in [(32, 18), (42, 18), (18, 32)] {
        let a = synthetic_plane(w, h, |u, v| [0.05 + 0.9 * u, 0.05 + 0.9 * v, 0.4, 1.0]);
        let b = synthetic_plane(w, h, |u, v| [0.9 - 0.8 * v, 0.2, 0.1 + 0.8 * u, 1.0]);
        // Dark on the left, bright on the right, and nothing at all along the top row.
        let map = synthetic_plane(w, h, |u, v| {
            if v < 1.0 / h as f32 {
                [0.0; 4]
            } else {
                [u, u, u, 1.0]
            }
        });
        for (softness, invert, glow) in [(0.05, 0.0, 0.0), (0.3, 0.0, 2.0), (0.05, 1.0, 2.0)] {
            let mut p = wipe.defaults;
            (p[0], p[1], p[2]) = (softness, invert, glow);
            let drawn = |progress: f32| {
                let uniforms = one_stage(progress, p, [1.0, 0.5, 0.1, 1.0]);
                program.eval_image(&mixing((&a, &b, Some(&map)), (w, h), &uniforms))
            };
            let far = |img: &[f32], want: &[f32]| {
                img.iter()
                    .zip(want)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
            };
            let said = format!("{w}x{h} softness={softness} invert={invert} glow={glow}");
            assert!(far(&drawn(0.0), &a) < 1e-5, "starts as a: {said}");
            assert!(far(&drawn(1.0), &b) < 1e-5, "ends as b: {said}");
            if softness < 0.1 {
                let half = drawn(0.5);
                let at = |x: usize| (h / 2 * w + x) * 4;
                let (first, last) = if invert > 0.5 { (w - 1, 0) } else { (0, w - 1) };
                let (first, last) = (at(first), at(last));
                assert!(
                    far(&half[first..first + 4], &b[first..first + 4]) < 1e-3,
                    "{said}"
                );
                assert!(
                    far(&half[last..last + 4], &a[last..last + 4]) < 1e-3,
                    "{said}"
                );
            }
        }
    }
}
