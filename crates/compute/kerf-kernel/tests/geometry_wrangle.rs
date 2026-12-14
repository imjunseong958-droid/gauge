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
