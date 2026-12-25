//! Pure GEODE 0006 integration tests (`fm.*` Transolver-3 BNN Deflation + `mz.*` Mori–Zwanzig
//! GENERIC closure + warm-start head + zero-legacy contract verification).

use gauge_geode::{
    build_geode_0006_capsule, GeodeConfig, GeodeFMConfig, GeodeRuntime, MoriZwanzigConfig,
};
use gauge_geom::dec::{CellComplex, HodgeStar};
use gauge_gmdl::ModelCapsule;
use gauge_sim::accel::{
    solve_csr_pcg, AmortizedDeflationCache, AxiomMask, BnnDeflatedOperator,
    DimensionlessOperatorSpec, PhysicsAccelerator,
};
use std::sync::Arc;

#[test]
fn geode_0006_embedded_nano_pure_contract_and_bnn_mz_passivity() {
    // 1. Embedded Nano must be a pure GEODE 0006 capsule (fm.* + mz.*, zero legacy 0004 Sheaf).
    let rt = GeodeRuntime::embedded_nano().expect("pure GEODE 0006 embedded Nano");
    assert!(rt.weights().has_fm_deflation());
    assert!(rt.weights().has_mori_zwanzig());
    assert_eq!(rt.mori_zwanzig_dims(), Some((1, 4)));
    assert!((rt.deflation_drift_tol().unwrap() - 0.15).abs() < 1e-6);
    assert!(rt.prefers_hodge_aux());

    // 2. Transolver-3 forward pass produces finite rank-8 basis columns for 8-axiom bitmasks.
    let n_fm = 6usize;
    let mut feats = vec![0.0f32; n_fm * 12];
    for i in 0..n_fm {
        for j in 0..12 {
            feats[i * 12 + j] = (0.37f64 * ((i * 12 + j + 1) as f64)).sin() as f32 * 0.5;
        }
    }
    let cols = rt
        .eval_fm_raw_basis(&feats, n_fm, AxiomMask::CHIP_PDE)
        .expect("FM raw basis");
    assert_eq!(cols.len(), 8);
    assert!(cols
        .iter()
        .all(|c| c.len() == n_fm && c.iter().all(|v| v.is_finite())));

    // 3. Mori–Zwanzig graph GENERIC midpoint passivity & graph-edge coupling (`B_z_nbr`).
    let n_mz = 5usize;
    let dz = 4usize;
    let edges = vec![(0u32, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)];
    let mut p_c = vec![1.0, -0.5, 0.75, -1.25, 0.4];
    let mut z_c: Vec<f64> = (0..n_mz * dz)
        .map(|k| 0.1 * ((k % 5) as f64 - 2.0))
        .collect();
    let rep = rt
        .apply_mori_zwanzig_closure(&mut p_c, &mut z_c, &edges, 0.05)
        .expect("MZ closure");
    assert!(rep.verify_passivity(1e-11), "MZ passivity failed: {rep:?}");

    // Empty edges (local-only B_z) must differ from non-empty graph edges when B_z_nbr != 0.
    let mut p_local = vec![1.0, -0.5, 0.75, -1.25, 0.4];
    let mut z_local: Vec<f64> = (0..n_mz * dz)
        .map(|k| 0.1 * ((k % 5) as f64 - 2.0))
        .collect();
    let rep_loc = rt
        .apply_mori_zwanzig_closure(&mut p_local, &mut z_local, &[], 0.05)
        .expect("MZ local-only");
    assert!(rep_loc.verify_passivity(1e-11));
    let graph_diff: f64 = p_c
        .iter()
        .zip(&p_local)
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>();
    assert!(
        graph_diff > 1e-6,
        "graph edge coupling B_z_nbr should affect state vs local-only: diff={graph_diff}"
    );

    // 4. Stiff dt adaptive substepping with large adversarial weights (no silent post-hoc rescaling).
    let stiff_cap = ModelCapsule::builder("geode.mz.stiff", "0006", "geode")
        .with_config(&GeodeConfig {
            fm_config: None,
            mz_config: Some(MoriZwanzigConfig {
                state_dim: 2,
                internal_dim: 4,
                hidden_dim: 8,
                two_hop: true,
                spd_floor: 1e-4,
                dissipative_floor: 1e-5,
            }),
        })
        .add_tensor_f32(
            "mz.L_Q_raw",
            vec![4, 4],
            &[
                3.0, 99.0, 99.0, 99.0, // upper triangle MUST be ignored by strict tril!
                1.2, 2.5, 99.0, 99.0, //
                -0.8, 0.9, 2.0, 99.0, //
                0.4, -0.5, 1.1, 2.2,
            ],
        )
        .add_tensor_f32(
            "mz.A_J",
            vec![4, 4],
            &[
                0.0, 4.0, -3.0, 2.0, -1.0, 0.0, 5.0, -2.5, 1.5, -2.0, 0.0, 3.5, -0.5, 1.0, -4.0,
                0.0,
            ],
        )
        .add_tensor_f32(
            "mz.L_Rz_raw",
            vec![4, 4],
            &[
                1.5, 50.0, 50.0, 50.0, 0.4, 1.2, 50.0, 50.0, -0.3, 0.5, 1.0, 50.0, 0.2, -0.4, 0.6,
                1.1,
            ],
        )
        .add_tensor_f32("mz.L_Rp_raw", vec![2, 2], &[0.5, 77.0, -0.2, 0.4])
        .add_tensor_f32(
            "mz.B_z",
            vec![4, 2],
            &[2.5, -1.5, 1.8, 2.2, -2.0, 1.4, 0.9, -2.1],
        )
        .add_tensor_f32(
            "mz.B_z_nbr",
            vec![4, 2],
            &[3.0, -2.0, -1.5, 2.5, 2.0, 1.8, -2.2, 1.6],
        )
        .build()
        .expect("stiff MZ capsule");
    let stiff_rt = GeodeRuntime::from_capsule(Arc::new(stiff_cap)).expect("stiff MZ runtime");
    assert_eq!(stiff_rt.mori_zwanzig_dims(), Some((2, 4)));
    let mut p_stiff: Vec<f64> = (0..10).map(|i| ((i as f64) * 1.1).sin() * 3.0).collect();
    let mut z_stiff = vec![0.0; 5 * 4];
    for step in 0..20 {
        let rep_s = stiff_rt
            .apply_mori_zwanzig_closure(&mut p_stiff, &mut z_stiff, &edges, 2.5)
            .expect("stiff MZ");
        assert!(
            rep_s.verify_passivity(1e-9),
            "stiff step {step} violated passivity: {rep_s:?}"
        );
    }

    // 5. End-to-end BNN SPD PCG solve with embedded pure GEODE 0006 Nano + build_geode_0006_capsule.
    let c = CellComplex::from_grid_2d(10, 10, 1.0, 1.0).expect("grid");
    let hs = HodgeStar::unit(&c);
    let k = c
        .assemble_laplacian_0(&hs.star1, Some(&vec![0.15; c.n0]))
        .expect("K");
    let pos: Vec<[f32; 3]> = c
        .node_pos
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();
    let spec =
        DimensionlessOperatorSpec::from_csr(&k, pos, vec![true; c.n0], 0, AxiomMask::POISSON)
            .expect("spec");
    let mut cache = AmortizedDeflationCache::new(rt.deflation_drift_tol().unwrap());
    let v_null = vec![vec![1.0; c.n0]];
    let basis = cache
        .get_or_build(&spec, &rt, &v_null)
        .expect("embedded Nano deflation basis")
        .clone();
    assert!(basis.rank >= 2);
    let bnn = BnnDeflatedOperator::new(&spec, &basis, None, true);
    let rhs: Vec<f64> = (0..c.n0).map(|i| 1.0 + 0.05 * (i % 7) as f64).collect();
    let (mut x_bnn, mut x_jac) = (vec![0.0; c.n0], vec![0.0; c.n0]);
    let (iters_bnn, rel_res) =
        solve_csr_pcg(&k, &rhs, &mut x_bnn, Some(&bnn), None, 1e-10, 400).expect("bnn pcg");
    let (iters_jac, _) =
        solve_csr_pcg(&k, &rhs, &mut x_jac, None, None, 1e-10, 400).expect("jac pcg");
    assert!(rel_res <= 1e-10, "BNN PCG residual too high: {rel_res}");
    assert!(
        iters_bnn < iters_jac,
        "GEODE 0006 BNN PCG ({iters_bnn}) should beat unpreconditioned CG ({iters_jac})"
    );

    // Verify pure 0006 programmatic builder matches embedded Nano contract.
    let prog = build_geode_0006_capsule(
        "gauge.geode.0006.test",
        Some(GeodeFMConfig::small()),
        Some(MoriZwanzigConfig::default_closure()),
        true,
        123,
    )
    .expect("pure 0006 builder");
    let prog_rt = GeodeRuntime::from_capsule(Arc::new(prog)).expect("pure 0006 runtime");
    assert!(prog_rt.weights().has_fm_deflation());
    assert!(prog_rt.weights().has_mori_zwanzig());

    // 6. Pure 0006 embedded_nano must allocate & persist Mori-Zwanzig internal state across MAC steps.
    let mut mz_state = rt
        .create_subgrid_closure_state(8)
        .expect("pure 0006 must allocate MZ subgrid closure state");
    assert_eq!(mz_state.internal_state().unwrap().len(), 3 * 8 * 4);
    assert_eq!(mz_state.internal_state_mut().unwrap().len(), 3 * 8 * 4);
    let dims = [8, 8, 8];
    let mut u_mac = vec![0.0f32; (dims[0] + 1) * dims[1] * dims[2]];
    let mut v_mac = vec![0.0f32; dims[0] * (dims[1] + 1) * dims[2]];
    let mut w_mac = vec![0.0f32; dims[0] * dims[1] * (dims[2] + 1)];
    for (i, val) in u_mac.iter_mut().enumerate() {
        *val = ((i as f32) * 0.37).sin() * 2.0;
    }
    for (i, val) in v_mac.iter_mut().enumerate() {
        *val = ((i as f32) * 0.53).cos() * 1.5;
    }
    for (i, val) in w_mac.iter_mut().enumerate() {
        *val = ((i as f32) * 0.29).sin() * 1.0;
    }
    let mut mac_state: Option<Box<dyn gauge_sim::accel::SubgridClosureState>> = None;
    let rep1 = gauge_sim::fluid::apply_subgrid_closure_mac_velocities(
        dims,
        0.25,
        0.02,
        (&mut u_mac, &mut v_mac, &mut w_mac),
        &rt,
        &mut mac_state,
    )
    .expect("step 1 pure 0006 MZ MAC closure");
    assert!(rep1.sgs_energy_after > 0.0, "step 1 should excite z_c");
    assert!(
        mac_state
            .as_ref()
            .and_then(|s| s.internal_state())
            .is_some_and(|z| z.iter().any(|&v| v.abs() > 1e-6)),
        "pure GEODE 0006 MAC step must persist non-zero MZ internal memory z_c"
    );
    let rep2 = gauge_sim::fluid::apply_subgrid_closure_mac_velocities(
        dims,
        0.25,
        0.02,
        (&mut u_mac, &mut v_mac, &mut w_mac),
        &rt,
        &mut mac_state,
    )
    .expect("step 2 pure 0006 MZ MAC closure");
    assert!(
        rep2.sgs_energy_before > 0.0,
        "step 2 must observe persisted z_c energy from step 1: {rep2:?}"
    );
}
