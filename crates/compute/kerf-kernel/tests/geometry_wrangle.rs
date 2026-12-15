use kerf_geom::geo::AttrColumn;
use kerf_geom::sop::seed_icosphere;
use kerf_kernel::program::{
    CompiledProgram, InputMask, KernelDomain, ProgramUniforms, StageParams,
};
use kerf_kernel::wrangle::{apply_wrangle, wrangle_param_jacobian, WrangleTarget};

#[test]
fn geometry_wrangle_displaces_positions_and_emits_fused_geometry_wgsl() {
    let sphere = seed_icosphere(1.0, 2).unwrap();
    let prog = CompiledProgram::compile_geometry("P + N * (p0 * sin(P.x * 3.0 + p1))").unwrap();
    assert_eq!(prog.domain(), KernelDomain::Geometry);
    assert!(prog.inputs().contains(InputMask::WORLD_POS));
    assert!(prog.inputs().contains(InputMask::SURFACE_NORMAL));

    let wgsl = prog.emit_wgsl();
    assert_eq!(wgsl.entry_point, "fused_geometry");
    assert!(wgsl.wgsl.contains("fn fused_geometry"));
    assert!(wgsl.wgsl.contains("@workgroup_size(64, 1, 1)"));

    let uniforms = ProgramUniforms {
        mix: 1.0,
        stages: vec![StageParams {
            p: [0.25, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            c0: [1.0; 4],
            c1: [1.0; 4],
        }],
        ..Default::default()
    };

    let displaced = apply_wrangle(
        &sphere,
        &prog,
        &uniforms,
        &WrangleTarget::Position,
        None,
        true,
    )
    .unwrap();
    assert_eq!(displaced.point_count(), sphere.point_count());
    assert!(displaced.manifold_report().watertight);
    assert_ne!(displaced.content_hash(), sphere.content_hash());
}

#[test]
fn geometry_wrangle_forward_ad_matches_finite_differences() {
    let sphere = seed_icosphere(1.2, 1).unwrap();
    let prog = CompiledProgram::compile_geometry("P + N * (p0 * cos(P.y * 2.0 + p1))").unwrap();
    let base_p0 = 0.3f32;
    let base_p1 = 0.7f32;
    let eps = 1e-3f32;

    let make_u = |p0: f32, p1: f32| ProgramUniforms {
        mix: 1.0,
        stages: vec![StageParams {
            p: [p0, p1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            c0: [1.0; 4],
            c1: [1.0; 4],
        }],
        ..Default::default()
    };

    let jac_p1 = wrangle_param_jacobian(&sphere, &prog, &make_u(base_p0, base_p1), 1).unwrap();
    let plus = apply_wrangle(
        &sphere,
        &prog,
        &make_u(base_p0, base_p1 + eps),
        &WrangleTarget::Position,
        None,
        false,
    )
    .unwrap();
    let minus = apply_wrangle(
        &sphere,
        &prog,
        &make_u(base_p0, base_p1 - eps),
        &WrangleTarget::Position,
        None,
        false,
    )
    .unwrap();

    for i in 0..sphere.point_count() {
        for c in 0..3 {
            let fd = ((plus.positions[i][c] - minus.positions[i][c]) / (2.0 * eps as f64)) as f32;
            let ad = jac_p1[i][c];
            assert!(
                (ad - fd).abs() < 2e-3,
                "pt {i} axis {c}: AD={ad} vs FD={fd}"
            );
        }
    }
}

#[test]
fn geometry_wrangle_lazily_computes_dec_curvature_and_writes_groups_and_attrs() {
    let sphere = seed_icosphere(2.0, 2).unwrap();
    assert!(!sphere.point_attrs.contains_key("curvature"));

    let prog_attr = CompiledProgram::compile_geometry("curvature * 2.0").unwrap();
    assert!(prog_attr.inputs().contains(InputMask::CURVATURE));
    let u = ProgramUniforms::default();
    let with_scaled = apply_wrangle(
        &sphere,
        &prog_attr,
        &u,
        &WrangleTarget::FloatAttr("scaled_curv".to_owned()),
        None,
        false,
    )
    .unwrap();
    let AttrColumn::Float(vals) = with_scaled.point_attrs.get("scaled_curv").unwrap() else {
        panic!("expected float attr");
    };
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    // Sphere R=2 => H ~ 0.5 => curvature * 2.0 ~ 1.0.
    assert!((mean - 1.0).abs() < 0.15, "expected ~1.0, got {mean}");

    let prog_grp = CompiledProgram::compile_geometry("if P.y > 0.0 { 1.0 } else { 0.0 }").unwrap();
    let with_grp = apply_wrangle(
        &sphere,
        &prog_grp,
        &u,
        &WrangleTarget::PointGroup("upper".to_owned()),
        None,
        false,
    )
    .unwrap();
    let mask = with_grp.point_groups.get("upper").unwrap();
    assert!(mask.iter().any(|&b| b) && mask.iter().any(|&b| !b));
}

#[test]
fn audio_and_field_domains_match_cpu_dual_ad_and_emit_wgsl() {
    use kerf_kernel::program::{
        pack_audio_samples, pack_field_points, AudioSamplePoint, DualSeed, FieldSamplePoint,
    };

    // 1. Audio DSP domain: composed 2-stage stereo gain + soft saturation (`fn fused_audio`).
    let audio_prog = CompiledProgram::compose_audio(&[
        "vec2(left * p0 + sin(phase) * p1, right * p0 + cos(phase) * p1)",
        "let x = sample; vec2(x.x / (1.0 + abs(x.x)), x.y / (1.0 + abs(x.y)))",
    ])
    .unwrap();
    assert_eq!(audio_prog.domain(), KernelDomain::Audio);
    let audio_wgsl = audio_prog.emit_wgsl();
    assert_eq!(audio_wgsl.entry_point, "fused_audio");
    assert!(audio_wgsl.wgsl.contains("fn fused_audio"));
    assert!(audio_wgsl.wgsl.contains("@workgroup_size(64, 1, 1)"));

    let s = AudioSamplePoint {
        left: 0.4,
        right: -0.3,
        phase: 0.7,
        freq_hz: 440.0,
        ..Default::default()
    };
    assert_eq!(pack_audio_samples(&[s]).len(), 5);
    let make_au = |p0: f32| ProgramUniforms {
        mix: 1.0,
        stages: vec![
            StageParams {
                p: [p0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ..Default::default()
            },
            StageParams::default(),
        ],
        ..Default::default()
    };
    let u0 = make_au(1.5);
    let cpu_out = audio_prog.eval_audio_slice(&[s], &u0)[0];
    let dual_out = audio_prog.eval_audio_dual(&s, &u0, DualSeed::Param { stage: 0, index: 0 });
    assert!((dual_out[0].value - cpu_out[0]).abs() < 1e-6);
    let eps = 1e-3f32;
    let p_plus = audio_prog.eval_audio_slice(&[s], &make_au(1.5 + eps))[0];
    let p_minus = audio_prog.eval_audio_slice(&[s], &make_au(1.5 - eps))[0];
    let fd_l = (p_plus[0] - p_minus[0]) / (2.0 * eps);
    assert!(
        (dual_out[0].deriv - fd_l).abs() < 2e-3,
        "Audio AD={} vs FD={fd_l}",
        dual_out[0].deriv
    );

    // 2. Field domain: 3D buoyancy/density/SDF field expression (`fn fused_field`).
    let field_prog =
        CompiledProgram::compile_field("vec4(v.x, v.y + p0 * (temp - 293.15) * rho, v.z, sdf)")
            .unwrap();
    assert_eq!(field_prog.domain(), KernelDomain::Field);
    let field_wgsl = field_prog.emit_wgsl();
    assert_eq!(field_wgsl.entry_point, "fused_field");
    assert!(field_wgsl.wgsl.contains("fn fused_field"));

    let fp = FieldSamplePoint {
        pos: [0.2, 0.5, -0.1],
        vel: [0.1, 0.4, -0.2],
        density: 0.8,
        temperature: 1293.15,
        sdf: -0.05,
        ..Default::default()
    };
    assert_eq!(pack_field_points(&[fp]).len(), 5);
    let fu = ProgramUniforms::single(StageParams {
        p: [0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ..Default::default()
    });
    let f_out = field_prog.eval_field_slice(&[fp], &fu)[0];
    assert!((f_out[1] - 8.4).abs() < 1e-4, "got {:?}", f_out);
    assert!((f_out[3] + 0.05).abs() < 1e-6);
    let f_dual = field_prog.eval_field_dual(&fp, &fu, DualSeed::Roughness);
    assert!(
        (f_dual[1].deriv - 10.0).abs() < 1e-4,
        "got {}",
        f_dual[1].deriv
    );
}
