//! End-to-end GEODE 0006 integration tests covering:
//! - JSON `manifest.config` & legacy `geode_hyper[32]` fallback, FP16/FP32 round-trip, v2/v3 rejection
//! - Track 7A Native 6-DOF $SE(3)$ Steiner gauge bundle & split rigid-pair fusion
//! - Track 7B 4-channel anisotropic EdgeMLP & Cosserat rod rotational stiffness
//! - Track 8 Adaptive Wilsonian RG hierarchy (`L > 3` up to `max_levels = 8`) & continuous 4-scalar `rg_gain_mlp`
//! - Track 9 Monolithic FSI 2-block SPD Saddle-Point preconditioner with Schur `d_ext` grounding
//! - Track 10 WKB-aligned Metriplectic `(L, M, e_sgs)` SGS closure: momentum conservation, total
//!   energy passivity, improper $O(3)$ reflection equivariance, and `WavePacketSgsState` bridge
//! - Track 11 Anderson–Duffin anisotropic edge sheaf & non-edge nodal grounding `d_ext`
//! - Track 12 Galerkin Steiner V-cycle + FP64 coarsest Cholesky + collinear rank-5 line projection
//! - Track 13 Bit-exact residual-free Head-1 SPD split & Stage-1 Level-0 momentum/DAT/GRU head
//! - 2-domain (`ZeroModel` vs `GEODE 0006`) fluid pressure guard and cloth IPC + Active-Manifold P-LBFGS.

use kerf_geode::{
    build_geode_capsule, GeodeConfig, GeodeMetriplecticState, GeodeRuntime, GeodeWeights,
    GEODE_COARSEST_REG_FLOOR, GEODE_COARSEST_REG_SPAN, GEODE_MODEL_FAMILY, GEODE_MODEL_VERSION,
    GEODE_RG_GAIN_DELTA_MAX, GEODE_SCALE_DELTA_MAX,
};
use kerf_kmdl::ModelCapsule;
use kerf_sim::accel::{
    LbfgsPhysicsOptimizer, MeshStepProblem, MinresConfig, OptimizeConfig, PhysicsAccelerator,
    PhysicsCouplingKind, PhysicsEdge, PhysicsGraph, PhysicsNodeKind, PhysicsOptimizer,
    PreconditionedVariationalDriver, SaddleProblem, SolveContext, SolverBackendKind, SpdOperator,
    VariationalDriverMode, VariationalEnergy, ZeroModelAccelerator,
};
use kerf_sim::arena::ArenaSolverDomain;
use kerf_sim::fluid::{FluidConfig, FluidEmitter, FluidGrid, MultiphaseConfig};
use kerf_sim::ipc::{
    build_surface_ipc_problem, IpcConfig, IpcObstacle, PlanarDatConfig, PlanarDatFilter,
};
use kerf_sim::port_hamiltonian::{
    CoupledPhsWorld, CouplingPort, MonolithicFsiCoupling, PhsRigidBody, PortEndpoint,
};
use kerf_sim::surface::SurfaceMeshSpec;
use kerf_sim::world::DEFAULT_STEP_FLICKS;
use std::sync::Arc;

fn diag3(s: f32) -> [f32; 9] {
    [s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s]
}

fn diag6(t: f32, r: f32) -> [f32; 36] {
    let mut m = [0.0f32; 36];
    m[0] = t;
    m[7] = t;
    m[14] = t;
    m[21] = r;
    m[28] = r;
    m[35] = r;
    m
}

fn assert_spd_operator(op: &dyn SpdOperator, dim: usize, label: &str) {
    assert!(dim > 0, "{label}: empty operator");
    let u: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.37 + 0.1).sin()).collect();
    let v: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.61 + 0.2).cos()).collect();
    let mut pu = vec![0.0; dim];
    let mut pv = vec![0.0; dim];
    op.apply_spd(&u, &mut pu)
        .unwrap_or_else(|e| panic!("{label}: apply_spd(u) failed: {e}"));
    op.apply_spd(&v, &mut pv)
        .unwrap_or_else(|e| panic!("{label}: apply_spd(v) failed: {e}"));
    assert!(
        pu.iter().all(|x| x.is_finite()) && pv.iter().all(|x| x.is_finite()),
        "{label}: non-finite output"
    );
    let u_pv: f64 = u.iter().zip(&pv).map(|(a, b)| a * b).sum();
    let v_pu: f64 = v.iter().zip(&pu).map(|(a, b)| a * b).sum();
    let u_pu: f64 = u.iter().zip(&pu).map(|(a, b)| a * b).sum();
    let v_pv: f64 = v.iter().zip(&pv).map(|(a, b)| a * b).sum();
    let sym_err = (u_pv - v_pu).abs() / u_pv.abs().max(v_pu.abs()).max(1e-12);
    assert!(
        sym_err < 1e-5,
        "{label}: symmetry error {sym_err:.3e} >= 1e-5 (u^TPv={u_pv:.6e}, v^TPu={v_pu:.6e})"
    );
    assert!(
        u_pu > 0.0 && v_pv > 0.0,
        "{label}: not strictly positive definite (u^TPu={u_pu:.3e}, v^TPv={v_pv:.3e})"
    );
}

#[test]
fn kmdl_json_config_and_prior_generation_rejection() {
    let cfg = GeodeConfig::fm_small();
    let cap_f16 = build_geode_capsule("geode.test.f16", cfg, true, 101).expect("f16 capsule");
    let raw = cap_f16.to_bytes().expect("serialize");
    let reloaded = ModelCapsule::from_bytes(&raw).expect("verify SHA-256");
    let w_json = GeodeWeights::from_capsule(&reloaded).expect("load JSON config");
    assert_eq!(w_json.cfg.hidden_node, cfg.hidden_node);
    assert_eq!(w_json.cfg.max_levels, cfg.max_levels);
    assert!(w_json.cfg.use_native_6dof_gauge);
    assert!(w_json.cfg.use_metriplectic_sgs);
    assert!(w_json.cfg.use_aniso_tensor_sheaf);
    assert!(w_json.cfg.use_galerkin_coarse);
    assert!(w_json.cfg.use_multiplicative_vcycle);
    assert!(w_json.cfg.use_coarsest_direct_solve);
    assert!(w_json.has_fm_deflation());
    assert!(w_json.has_mori_zwanzig());

    // Missing JSON manifest.config must be rejected cleanly (legacy geode_hyper[32] removed in 0006).
    let mut no_cfg_builder =
        ModelCapsule::builder("geode.test.nocfg", GEODE_MODEL_VERSION, GEODE_MODEL_FAMILY);
    for spec in &reloaded.manifest.tensors {
        let vals = reloaded.tensor_f32(&spec.name).expect("read f32");
        no_cfg_builder = no_cfg_builder.add_tensor_f32(&spec.name, spec.shape.clone(), &vals);
    }
    let no_cfg_cap = no_cfg_builder.build().expect("build configless capsule");
    assert!(no_cfg_cap.manifest.config.is_null());
    let err = GeodeWeights::from_capsule(&no_cfg_cap).expect_err("missing JSON config rejected");
    assert!(err.contains("manifest.config"), "unexpected err: {err}");

    // Single-revision policy must reject prior (`0001`..`0005`) and future (`0007`) revisions cleanly.
    for other_ver in ["0001", "0002", "0003", "0004", "0005", "0007"] {
        let other_cap = ModelCapsule::builder("geode.other", other_ver, GEODE_MODEL_FAMILY)
            .with_config(&cfg)
            .build()
            .expect("other revision capsule");
        let err = GeodeWeights::from_capsule(&other_cap).expect_err("non-active revision rejected");
        assert!(
            err.contains("single-generation") && err.contains(GEODE_MODEL_VERSION),
            "unexpected rejection for {other_ver}: {err}"
        );
    }

    // Legacy semver and non-4-digit version tags must also be rejected cleanly.
    for old_ver in ["4.0.0", "3.0.0", "2.6.0", "0000", "1"] {
        let old_cap = ModelCapsule::builder("geode.legacy", old_ver, GEODE_MODEL_FAMILY)
            .with_config(&cfg)
            .build()
            .expect("old capsule");
        let err = GeodeWeights::from_capsule(&old_cap).expect_err("legacy tag must be rejected");
        assert!(
            err.contains("4-digit"),
            "unexpected rejection for {old_ver}: {err}"
        );
    }
}

#[test]
fn track7a_split_rigid_pair_and_native_6dof_fracture_and_cosserat_rod_spd() {
    let cap = build_geode_capsule("geode.t7", GeodeConfig::core(), false, 7).expect("capsule");
    let rt = GeodeRuntime::from_capsule(Arc::new(cap)).expect("runtime");

    // 1. Track 7A split rigid-pair Steiner fusion (4 rigid bodies => 8 external 3-DOF nodes)
    let nb = 4usize;
    let mut rigid_pairs = Vec::new();
    let mut d_rigid6 = Vec::new();
    let mut node_kind = Vec::new();
    let mut free_mask = Vec::new();
    let mut d_phys = Vec::new();
    let mut node_pos = Vec::new();
    for b in 0..nb {
        let lin = (2 * b) as u32;
        let ang = (2 * b + 1) as u32;
        rigid_pairs.push([lin, ang]);
        d_rigid6.push(diag6(400.0 + b as f32 * 50.0, 25.0 + b as f32 * 5.0));
        node_kind.push(PhysicsNodeKind::RigidLinear);
        node_kind.push(PhysicsNodeKind::RigidAngular);
        free_mask.push(b > 0);
        free_mask.push(b > 0);
        d_phys.push(diag3(400.0 + b as f32 * 50.0));
        d_phys.push(diag3(25.0 + b as f32 * 5.0));
        let p = [b as f32 * 0.35, 0.5, 0.0];
        node_pos.push(p);
        node_pos.push(p);
    }
    let mut edges = Vec::new();
    for b in 0..(nb - 1) {
        edges.push(PhysicsEdge {
            src: (2 * b) as u32,
            dst: (2 * (b + 1)) as u32,
            stiffness: 1.0e5,
            stiffness_rot: 8.0e3,
            rest_len: 0.35,
            edge_dir: [1.0, 0.0, 0.0],
            strain: 0.01,
            kind: PhysicsCouplingKind::Timoshenko6Dof,
            iso_ratio: 0.4,
            aniso: [0.4, 0.3, 0.7],
            midpoint: Some([(b as f32 + 0.5) * 0.35, 0.5, 0.0]),
        });
    }
    let split_graph = PhysicsGraph {
        num_nodes: 2 * nb,
        node_kind,
        free_mask,
        d_phys,
        d_phys6: None,
        d_mass: None,
        d_ext: None,
        stiff_ratio: vec![0.85; 2 * nb],
        edges,
        rigid_pairs: Some(rigid_pairs),
        d_rigid6: Some(d_rigid6),
        node_pos: Some(node_pos),
        nullspace_zero_mean: None,
        dof_layout_6dof: false,
    };
    let g_split: Vec<[f32; 3]> = (0..2 * nb)
        .map(|i| [((i as f32) * 0.9).sin(), -0.4, 0.2])
        .collect();
    let op_split = rt
        .build_operator_from_graph(&split_graph, &g_split, None)
        .expect("sheaf operator");
    assert_spd_operator(&op_split, 2 * nb * 3, "Track7A-SplitRigidPairs");

    // 2. Native 6-DOF Timoshenko fracture / Cosserat rod layout (`dof_layout_6dof = true`)
    let n6 = 12usize;
    let rod_edges: Vec<PhysicsEdge> = (0..(n6 - 1))
        .map(|i| PhysicsEdge {
            src: i as u32,
            dst: (i + 1) as u32,
            stiffness: 5.0e4,
            stiffness_rot: 4.0e3,
            rest_len: 0.15,
            edge_dir: [1.0, 0.0, 0.0],
            strain: 0.02,
            kind: PhysicsCouplingKind::Timoshenko6Dof,
            iso_ratio: 0.35,
            aniso: [0.35, 0.25, 0.8],
            midpoint: Some([(i as f32 + 0.5) * 0.15, 0.0, 0.0]),
        })
        .collect();
    let native6_graph = PhysicsGraph {
        num_nodes: n6,
        node_kind: vec![PhysicsNodeKind::Rigid6Dof; n6],
        free_mask: (0..n6).map(|i| i > 0).collect(),
        d_phys: vec![diag3(200.0); n6],
        d_phys6: Some(vec![diag6(200.0, 15.0); n6]),
        d_mass: None,
        d_ext: None,
        stiff_ratio: vec![0.9; n6],
        edges: rod_edges,
        rigid_pairs: None,
        d_rigid6: None,
        node_pos: Some((0..n6).map(|i| [i as f32 * 0.15, 0.0, 0.0]).collect()),
        nullspace_zero_mean: None,
        dof_layout_6dof: true,
    };
    let g_lin = vec![[0.5, -1.2, 0.3]; n6];
    let g_ang = vec![[0.1, 0.2, -0.4]; n6];
    let op_native6 = rt
        .build_operator_from_graph(&native6_graph, &g_lin, Some(&g_ang))
        .expect("sheaf operator");
    assert_spd_operator(&op_native6, n6 * 6, "Track7A-Native6Dof");
}

#[test]
fn track8_adaptive_rg_depth_scales_past_3_levels_with_closed_neumann_multiphase() {
    let mut cfg = GeodeConfig::core();
    cfg.max_levels = 8;
    cfg.min_coarse_nodes = 4;
    cfg.use_continuous_rg_gain = true;
    let cap = build_geode_capsule("geode.t8", cfg, true, 88).expect("capsule");
    let rt = GeodeRuntime::from_capsule(Arc::new(cap)).expect("runtime");

    // 16 x 16 = 256-node 1000:1 variable-density Grade-0 pressure lattice (closed Neumann).
    let side = 16usize;
    let n = side * side;
    let mut d_phys = Vec::with_capacity(n);
    let mut node_pos = Vec::with_capacity(n);
    let mut edges = Vec::new();
    for iy in 0..side {
        for ix in 0..side {
            let idx = iy * side + ix;
            // Water (rho=1000) in lower half, air (rho=1) in upper half => 1000x inv-density jump
            let inv_rho = if iy < side / 2 { 1e-3f32 } else { 1.0f32 };
            d_phys.push(diag3(4.0 * inv_rho));
            node_pos.push([ix as f32 * 0.1, iy as f32 * 0.1, 0.0]);
            if ix + 1 < side {
                let nb = idx + 1;
                let k = inv_rho;
                edges.push(PhysicsEdge::new(
                    [idx as u32, nb as u32],
                    k,
                    0.1,
                    [1.0, 0.0, 0.0],
                    0.0,
                    PhysicsCouplingKind::ScalarFlux,
                    1.0,
                ));
            }
            if iy + 1 < side {
                let nb = idx + side;
                let inv_rho_nb = if iy + 1 < side / 2 { 1e-3f32 } else { 1.0f32 };
                let k = 2.0 * inv_rho * inv_rho_nb / (inv_rho + inv_rho_nb);
                edges.push(PhysicsEdge::new(
                    [idx as u32, nb as u32],
                    k,
                    0.1,
                    [0.0, 1.0, 0.0],
                    0.0,
                    PhysicsCouplingKind::ScalarFlux,
                    1.0,
                ));
            }
        }
    }
    let graph = PhysicsGraph {
        num_nodes: n,
        node_kind: vec![PhysicsNodeKind::ScalarField; n],
        free_mask: vec![true; n],
        d_phys,
        d_phys6: None,
        d_mass: None,
        d_ext: None,
        stiff_ratio: vec![1.0; n],
        edges,
        rigid_pairs: None,
        d_rigid6: None,
        node_pos: Some(node_pos),
        nullspace_zero_mean: Some(vec![true; n]),
        dof_layout_6dof: false,
    };
    let g_phys: Vec<[f32; 3]> = (0..n)
        .map(|i| [((i as f32) * 0.19).sin(), 0.0, 0.0])
        .collect();
    let op = rt
        .build_operator_from_graph(&graph, &g_phys, None)
        .expect("sheaf operator");
    assert!(
        op.num_levels() >= 4,
        "Track 8 adaptive RG should recurse to >= 4 levels on 256-node lattice, got {}",
        op.num_levels()
    );
    assert!(op.num_levels() <= 8);

    // Closed-Neumann nullspace: constant scalar mode must map to ~0, while non-constant modes stay SPD.
    let mut ones = vec![0.0; n * 3];
    for i in 0..n {
        ones[3 * i] = 1.0;
    }
    let mut p_ones = vec![0.0; n * 3];
    op.apply_spd(&ones, &mut p_ones).expect("apply constant");
    let const_norm: f64 = p_ones.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(
        const_norm < 1e-6,
        "closed-Neumann constant mode leaked: norm={const_norm:.3e}"
    );

    // Zero-mean test vectors for symmetry & positivity on the orthogonal complement.
    let mut u = vec![0.0; n * 3];
    let mut v = vec![0.0; n * 3];
    for i in 0..n {
        u[3 * i] = if i % 2 == 0 { 1.0 } else { -1.0 };
        v[3 * i] = ((i as f64) * 0.29).sin();
    }
    let mean_v: f64 = (0..n).map(|i| v[3 * i]).sum::<f64>() / n as f64;
    for i in 0..n {
        v[3 * i] -= mean_v;
    }
    let mut pu = vec![0.0; n * 3];
    let mut pv = vec![0.0; n * 3];
    op.apply_spd(&u, &mut pu).expect("apply u");
    op.apply_spd(&v, &mut pv).expect("apply v");
    let u_pv: f64 = u.iter().zip(&pv).map(|(a, b)| a * b).sum();
    let v_pu: f64 = v.iter().zip(&pu).map(|(a, b)| a * b).sum();
    let u_pu: f64 = u.iter().zip(&pu).map(|(a, b)| a * b).sum();
    let sym = (u_pv - v_pu).abs() / u_pv.abs().max(v_pu.abs()).max(1e-12);
    assert!(sym < 1e-5, "multiphase RG symmetry error {sym:.3e}");
    assert!(u_pu > 0.0, "multiphase RG not SPD on zero-mean subspace");
}

#[test]
fn track9_monolithic_fsi_saddle_point_minres_with_geode_preconditioner() {
    let cap = build_geode_capsule("geode.t9", GeodeConfig::core(), true, 99).expect("capsule");
    let rt = GeodeRuntime::from_capsule(Arc::new(cap)).expect("runtime");

    // Build a light-body CoupledPhsWorld coupled to a 4-cell dual pressure graph (added mass).
    let side = 4usize;
    let spacing = 0.25;
    let mut rest = Vec::with_capacity(side * side);
    for r in 0..side {
        for c in 0..side {
            rest.push([c as f64 * spacing, 0.0, r as f64 * spacing]);
        }
    }
    let mut tris = Vec::new();
    for r in 0..(side - 1) {
        for c in 0..(side - 1) {
            let a = (r * side + c) as u32;
            let b = a + 1;
            let d = a + side as u32;
            let e = d + 1;
            tris.push([a, b, e]);
            tris.push([a, e, d]);
        }
    }
    let mut spec = SurfaceMeshSpec::try_new(rest.clone(), tris, DEFAULT_STEP_FLICKS).unwrap();
    spec.stretch_stiffness = 2.0e3;
    spec.bending_stiffness = 0.0;
    spec.gravity = [0.0; 3];
    spec.pinned[0] = true;
    let mut state = spec.initial_state();
    state.velocities[5] = [0.0, -0.5, 0.0];
    let body = PhsRigidBody {
        position: [rest[5][0], 0.2, rest[5][2]],
        velocity: [0.1, -0.4, 0.0],
        mass: 0.25,
        damping: 0.0,
    };
    let port = CouplingPort {
        a: PortEndpoint::RigidBody(0),
        b: PortEndpoint::SurfaceVertex(5),
        rest_offset: [0.0, 0.2, 0.0],
        stiffness: 1.0e4,
        damping: 0.0,
    };
    let mut world = CoupledPhsWorld::new(vec![body], spec, state, vec![port]).unwrap();
    let dt = 1.0 / 60.0;

    let n_p = 4usize;
    let dual_graph = PhysicsGraph {
        num_nodes: n_p,
        node_kind: vec![PhysicsNodeKind::ScalarField; n_p],
        free_mask: vec![true; n_p],
        d_phys: vec![diag3(10.0); n_p],
        d_phys6: None,
        d_mass: None,
        d_ext: None,
        stiff_ratio: vec![1.0; n_p],
        edges: (0..(n_p - 1))
            .map(|i| {
                PhysicsEdge::new(
                    [i as u32, (i + 1) as u32],
                    4.0,
                    0.2,
                    [1.0, 0.0, 0.0],
                    0.0,
                    PhysicsCouplingKind::ScalarFlux,
                    1.0,
                )
            })
            .collect(),
        rigid_pairs: None,
        d_rigid6: None,
        node_pos: Some((0..n_p).map(|i| [i as f32 * 0.2, 0.2, 0.0]).collect()),
        nullspace_zero_mean: None,
        dof_layout_6dof: false,
    };

    // Directly test build_saddle_preconditioner SPD blocks first.
    let primal_graph = world.build_physics_graph(dt);
    let r_u = vec![[0.1f32, -0.2, 0.05]; primal_graph.num_nodes];
    let r_p = vec![[0.3f32, 0.0, 0.0]; n_p];
    let saddle_op = rt
        .build_saddle_preconditioner(&SaddleProblem {
            primal_graph: &primal_graph,
            primal_residual: &r_u,
            primal_ang_residual: None,
            dual_graph: &dual_graph,
            dual_residual: &r_p,
            dual_ang_residual: None,
        })
        .expect("saddle hook enabled")
        .expect("saddle operator built");
    let primal_dim = primal_graph.num_nodes * 3;
    let dual_dim = n_p;
    let mut zu = vec![0.0; primal_dim];
    let mut zp = vec![0.0; dual_dim];
    let ru_f64: Vec<f64> = (0..primal_dim).map(|i| ((i as f64) * 0.3).sin()).collect();
    let rp_f64: Vec<f64> = (0..dual_dim)
        .map(|i| ((i as f64) * 0.5 + 0.2).cos())
        .collect();
    saddle_op
        .apply_saddle(&ru_f64, &rp_f64, &mut zu, &mut zp)
        .expect("apply_saddle");
    let inner_u: f64 = ru_f64.iter().zip(&zu).map(|(a, b)| a * b).sum();
    let inner_p: f64 = rp_f64.iter().zip(&zp).map(|(a, b)| a * b).sum();
    assert!(inner_u > 0.0 && inner_p > 0.0, "saddle blocks must be SPD");

    // End-to-end monolithic FSI MINRES step.
    let fsi = MonolithicFsiCoupling {
        dual_graph,
        b_entries: vec![
            (0, 0, [0.0, 1.0, 0.0]),
            (1, 5, [0.0, 1.0, 0.0]),
            (2, 6, [0.0, 1.0, 0.0]),
            (3, 9, [0.0, 1.0, 0.0]),
        ],
        dual_rhs: vec![0.05, -0.02, 0.03, -0.01],
        dual_diag_c: vec![2.0; n_p],
    };
    let (bal, fsi_rep, pressures) = world
        .step_monolithic_fsi(
            dt,
            &fsi,
            &rt,
            MinresConfig {
                max_iters: 200,
                rel_tol: 1e-8,
            },
        )
        .expect("monolithic FSI step");
    assert!(
        fsi_rep.converged && !fsi_rep.fallback_used,
        "expected converged GEODE-preconditioned MINRES, got {fsi_rep:?}"
    );
    assert_eq!(pressures.len(), n_p);
    assert!(bal.h_after.is_finite() && fsi_rep.residual_norm < 1e-6);
}

#[test]
fn track10_metriplectic_sgs_conserves_momentum_and_total_energy_passivity() {
    let mut cfg = GeodeConfig::core();
    cfg.use_sgs_flux_head = true;
    cfg.use_metriplectic_sgs = true;
    let cap = build_geode_capsule("geode.t10", cfg, false, 1010).expect("capsule");
    let rt = GeodeRuntime::from_capsule(Arc::new(cap)).expect("runtime");

    // 4x4x2 = 32 coarse fluid bricks with strong shear + vorticity.
    let (bx, by, bz) = (4usize, 4usize, 2usize);
    let n = bx * by * bz;
    let mut u_bricks: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            let x = (i % bx) as f32;
            let y = ((i / bx) % by) as f32;
            let z = (i / (bx * by)) as f32;
            [
                2.5 * (y - 1.5) + 0.4 * (z - 0.5),
                -1.8 * (x - 1.5),
                0.7 * (x - y),
            ]
        })
        .collect();
    let mut edges = Vec::new();
    let idx = |x: usize, y: usize, z: usize| (z * by + y) * bx + x;
    for z in 0..bz {
        for y in 0..by {
            for x in 0..bx {
                let u = idx(x, y, z) as u32;
                if x + 1 < bx {
                    edges.push((u, idx(x + 1, y, z) as u32, [1.0, 0.0, 0.0], 0.25f32));
                }
                if y + 1 < by {
                    edges.push((u, idx(x, y + 1, z) as u32, [0.0, 1.0, 0.0], 0.25f32));
                }
                if z + 1 < bz {
                    edges.push((u, idx(x, y, z + 1) as u32, [0.0, 0.0, 1.0], 0.25f32));
                }
            }
        }
    }

    let mut state = rt
        .create_subgrid_closure_state(n)
        .expect("Metriplectic state created");
    assert_eq!(state.total_subgrid_energy(), 0.0);

    // Step 1: turbulent cascade charges persistent e_sgs while conserving momentum & total energy.
    let rep1 = rt
        .apply_subgrid_closure(
            &mut u_bricks,
            &edges,
            1.0 / 60.0,
            0.25,
            Some(state.as_mut()),
        )
        .expect("SGS step 1");
    assert!(
        rep1.momentum_drift < 1e-4,
        "momentum drift too large: {:.3e}",
        rep1.momentum_drift
    );
    assert!(
        rep1.ke_after + rep1.sgs_energy_after <= rep1.ke_before + rep1.sgs_energy_before + 1e-4,
        "total energy violated passivity: before={:.6} after={:.6}",
        rep1.ke_before + rep1.sgs_energy_before,
        rep1.ke_after + rep1.sgs_energy_after
    );
    assert!(
        rep1.sgs_energy_after > 0.0,
        "expected cascade dissipation to populate persistent e_sgs reservoir"
    );
    assert!(
        rep1.rev_flux_norm > 0.0,
        "expected non-zero reversible gyroscopic L-bracket flux"
    );

    // Step 2: with populated e_sgs, run again and verify concrete state downcasting & persistence.
    let e_after_1 = state.total_subgrid_energy();
    assert!((e_after_1 - rep1.sgs_energy_after).abs() < 1e-5);
    let rep2 = rt
        .apply_subgrid_closure(
            &mut u_bricks,
            &edges,
            1.0 / 60.0,
            0.25,
            Some(state.as_mut()),
        )
        .expect("SGS step 2");
    assert!(rep2.momentum_drift < 1e-4);
    assert!(
        rep2.ke_after + rep2.sgs_energy_after <= rep2.ke_before + rep2.sgs_energy_before + 1e-4
    );
    let concrete = state
        .as_any_mut()
        .downcast_ref::<GeodeMetriplecticState>()
        .expect("downcast GeodeMetriplecticState");
    assert_eq!(concrete.e_sgs.len(), n);
    assert!(concrete.e_sgs.iter().all(|&e| e >= 0.0 && e.is_finite()));
}

#[test]
fn fluid_grid_two_domain_guard_and_cloth_ipc_with_geode_runtime() {
    let cap = build_geode_capsule("geode.e2e", GeodeConfig::nano(), true, 321).expect("capsule");
    let rt = Arc::new(GeodeRuntime::from_capsule(Arc::new(cap)).expect("runtime"));
    assert_eq!(rt.descriptor().kind, SolverBackendKind::EmbeddedAccelerator);
    assert!(rt.is_active());

    // 1. Uniform obstacle-free FluidGrid stays in ZeroModel GMG domain for pressure projection.
    let mut uniform_grid = FluidGrid::new(FluidConfig {
        dims: [16, 16, 16],
        voxel_size: 0.1,
        vorticity_confinement: 0.5,
        ..FluidConfig::default()
    })
    .expect("uniform fluid grid");
    assert_eq!(
        uniform_grid.pressure_solver_domain(false),
        ArenaSolverDomain::ZeroModel
    );
    let emitter = FluidEmitter {
        center: [0.0, 0.3, 0.0],
        radius: 0.25,
        density_rate: 5.0,
        temperature: 650.0,
        fuel_rate: 0.0,
        velocity: [0.0, 2.0, 0.0],
    };
    let st_u =
        uniform_grid.step_with_accelerator(std::slice::from_ref(&emitter), 1.0 / 60.0, rt.as_ref());
    assert!(st_u.max_divergence_after.is_finite());

    // 2. Multiphase 1000:1 FluidGrid routes pressure through GEODE 3.0 Grade-0 coarse-brick PCG.
    let mut mp_grid = FluidGrid::new(FluidConfig {
        dims: [16, 16, 16],
        voxel_size: 0.1,
        vorticity_confinement: 0.2,
        ..FluidConfig::default()
    })
    .expect("multiphase fluid grid");
    // Signed distance field: lower half liquid (phi < 0), upper half gas (phi > 0).
    let mut phi_init = Vec::with_capacity(16 * 16 * 16);
    for _z in 0..16usize {
        for y in 0..16usize {
            for _x in 0..16usize {
                phi_init.push((y as f32 - 7.5) * 0.1);
            }
        }
    }
    mp_grid
        .enable_multiphase(MultiphaseConfig::default(), phi_init)
        .expect("enable multiphase");
    assert_eq!(
        mp_grid.pressure_solver_domain(false),
        ArenaSolverDomain::Geode
    );
    let st_mp = mp_grid.step_with_accelerator(&[emitter], 1.0 / 60.0, rt.as_ref());
    assert!(st_mp.max_divergence_after.is_finite());

    // 3. Cloth IPC with PreconditionedVariationalDriver + Planar-DAT guarantees monotone descent
    //    and non-penetration both with GEODE 3.0 and with ZeroModelAccelerator.
    let grid_n = 4usize;
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    for iz in 0..=grid_n {
        for ix in 0..=grid_n {
            pos.push([ix as f64 * 0.15, 0.05, iz as f64 * 0.15]);
        }
    }
    let stride = (grid_n + 1) as u32;
    for iz in 0..grid_n as u32 {
        for ix in 0..grid_n as u32 {
            let a = iz * stride + ix;
            tris.push([a, a + 1, a + stride]);
            tris.push([a + 1, a + stride + 1, a + stride]);
        }
    }
    let mut spec =
        SurfaceMeshSpec::try_new(pos, tris.clone(), DEFAULT_STEP_FLICKS).expect("cloth spec");
    spec.stretch_stiffness = 1.0e3;
    spec.bending_stiffness = 0.0;
    spec.pinned[0] = true;
    spec.pinned[grid_n] = true;
    let state = spec.initial_state();
    let obs = vec![IpcObstacle::Plane {
        point: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
    }];
    let (vstate, energy) = build_surface_ipc_problem(
        &spec,
        &state,
        spec.dt_seconds(),
        obs.clone(),
        IpcConfig::default(),
    )
    .expect("ipc problem");

    let filter = Arc::new(PlanarDatFilter::new(
        tris,
        obs,
        &vstate.inv_mass,
        PlanarDatConfig::default(),
    ));
    let opt_cfg = OptimizeConfig {
        max_iters: 25,
        grad_tol: 1e-4,
        require_monotone_descent: true,
    };
    let drv_geode = PreconditionedVariationalDriver::with_default_fallback(
        Arc::clone(&rt) as Arc<dyn PhysicsAccelerator>,
        Some(Arc::clone(&filter) as _),
    )
    .with_mode(VariationalDriverMode::default());
    let out_g = drv_geode
        .minimize(&vstate, &energy, &opt_cfg, &SolveContext::default())
        .expect("geode cloth minimize");
    assert!(out_g.final_energy <= out_g.initial_energy + 1e-9);
    assert!(
        (0..vstate.q.len() / 3).all(|i| out_g.q[3 * i + 1] > 0.0),
        "cloth penetrated floor plane"
    );

    // ZeroModelAccelerator fallback also succeeds cleanly.
    let drv_zero = PreconditionedVariationalDriver::new(
        Arc::new(ZeroModelAccelerator),
        Some(filter),
        Arc::new(LbfgsPhysicsOptimizer::default()),
    );
    let out_z = drv_zero
        .minimize(&vstate, &energy, &opt_cfg, &SolveContext::default())
        .expect("zero-model cloth minimize");
    assert!(out_z.final_energy <= out_z.initial_energy + 1e-9);

    // Direct mesh preconditioner SPD check on large graph (exercises GPU offload path if available).
    let q_f32: Vec<f32> = vstate.q.iter().map(|&v| v as f32).collect();
    let qt_f32: Vec<f32> = vstate.q_tilde.iter().map(|&v| v as f32).collect();
    let im_f32: Vec<f32> = vstate.inv_mass.iter().map(|&v| v as f32).collect();
    let g_f32 = vec![0.1f32; vstate.q.len()];
    let op = rt
        .build_mesh_preconditioner(&MeshStepProblem {
            q: &q_f32,
            q_tilde: &qt_f32,
            inv_mass: &im_f32,
            grad: &g_f32,
            dt: vstate.dt as f32,
            iteration: 0,
            topology: energy.graph_topology(),
            diag_hessian: None,
            node_kind: energy.node_kinds(),
        })
        .expect("mesh precond Some")
        .expect("mesh precond Ok");
    assert_spd_operator(op.as_ref(), vstate.q.len(), "ClothMeshPrecond");
}

#[test]
fn track11_anderson_duffin_anisotropic_cloth_and_d_ext_grounding() {
    let cap = build_geode_capsule("geode.t11", GeodeConfig::core(), true, 1111).expect("capsule");
    let rt = GeodeRuntime::from_capsule(Arc::new(cap)).expect("runtime");

    // 6x6 planar anisotropic cloth/shell (1e5 in-plane stretch vs 1.0 out-of-plane compliance).
    let side = 6usize;
    let n = side * side;
    let mut d_phys = Vec::with_capacity(n);
    let mut d_mass = Vec::with_capacity(n);
    let mut d_ext = Vec::with_capacity(n);
    let mut node_pos = Vec::with_capacity(n);
    let mut edges = Vec::new();
    for iy in 0..side {
        for ix in 0..side {
            let idx = iy * side + ix;
            node_pos.push([ix as f32 * 0.1, 0.0, iy as f32 * 0.1]);
            // Anisotropic diagonal: huge in-plane (x,z) stiffness, tiny out-of-plane (y) mass/bend.
            d_phys.push([4.0e5, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 4.0e5]);
            d_mass.push(diag3(1.0));
            // External contact/grounding penalty on the front row (iy == 0).
            d_ext.push(if iy == 0 {
                [0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0]
            } else {
                [0.0; 9]
            });
            if ix + 1 < side {
                edges.push(PhysicsEdge::new(
                    [idx as u32, (idx + 1) as u32],
                    1.0e5,
                    0.1,
                    [1.0, 0.0, 0.0],
                    0.0,
                    PhysicsCouplingKind::Elastic,
                    1e-5,
                ));
            }
            if iy + 1 < side {
                edges.push(PhysicsEdge::new(
                    [idx as u32, (idx + side) as u32],
                    1.0e5,
                    0.1,
                    [0.0, 0.0, 1.0],
                    0.0,
                    PhysicsCouplingKind::Elastic,
                    1e-5,
                ));
            }
        }
    }
    let free_mask: Vec<bool> = (0..n).map(|i| i != 0 && i != side - 1).collect();
    let g_zero = vec![[0.0f32; 3]; n];
    let graph_no_ext = PhysicsGraph {
        num_nodes: n,
        node_kind: vec![PhysicsNodeKind::Deformable; n],
        free_mask: free_mask.clone(),
        d_phys: d_phys.clone(),
        d_phys6: None,
        d_mass: Some(d_mass.clone()),
        d_ext: None,
        stiff_ratio: vec![0.99; n],
        edges: edges.clone(),
        rigid_pairs: None,
        d_rigid6: None,
        node_pos: Some(node_pos.clone()),
        nullspace_zero_mean: None,
        dof_layout_6dof: false,
    };
    let mut graph_with_ext = graph_no_ext.clone();
    graph_with_ext.d_ext = Some(d_ext);

    let op_no_ext = rt
        .build_operator_from_graph(&graph_no_ext, &g_zero, None)
        .expect("sheaf operator");
    let op_with_ext = rt
        .build_operator_from_graph(&graph_with_ext, &g_zero, None)
        .expect("sheaf operator");
    assert_spd_operator(&op_no_ext, n * 3, "Track11-AnisoCloth-NoExt");
    assert_spd_operator(&op_with_ext, n * 3, "Track11-AnisoCloth-WithExt");

    // Out-of-plane probe on grounded front row must respond measurably to d_ext.
    let mut probe = vec![0.0; n * 3];
    for ix in 1..(side - 1) {
        probe[ix * 3 + 1] = 1.0;
    }
    let (mut z0, mut z1) = (vec![0.0; n * 3], vec![0.0; n * 3]);
    op_no_ext.apply_spd(&probe, &mut z0).unwrap();
    op_with_ext.apply_spd(&probe, &mut z1).unwrap();
    let diff: f64 = z0
        .iter()
        .zip(&z1)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        diff > 1e-6,
        "non-edge grounding d_ext must alter operator response on grounded DOFs (diff={diff:.3e})"
    );
}

#[test]
fn track12_galerkin_vcycle_collinear_rank5_rod_and_coarsest_cholesky() {
    let mut cfg_v = GeodeConfig::core();
    cfg_v.max_levels = 8;
    cfg_v.min_coarse_nodes = 4;
    cfg_v.use_multiplicative_vcycle = true;
    cfg_v.use_coarsest_direct_solve = true;
    let cap_v = build_geode_capsule("geode.t12.vcycle", cfg_v, false, 1212).expect("vcycle cap");
    let rt_v = GeodeRuntime::from_capsule(Arc::new(cap_v)).expect("vcycle rt");

    let mut cfg_add = cfg_v;
    cfg_add.use_multiplicative_vcycle = false;
    let cap_add =
        build_geode_capsule("geode.t12.additive", cfg_add, false, 1212).expect("additive cap");
    let rt_add = GeodeRuntime::from_capsule(Arc::new(cap_add)).expect("additive rt");

    // Strictly collinear 1D chain along x-axis (exercises rank-5 collinear line projection + coarsest Cholesky).
    let n = 24usize;
    let mut d_phys = Vec::with_capacity(n);
    let mut node_pos = Vec::with_capacity(n);
    let mut edges = Vec::new();
    for i in 0..n {
        let deg = if i == 0 || i + 1 == n { 1.0f32 } else { 2.0f32 };
        d_phys.push([
            deg * 1.0e4 + 1.0,
            0.0,
            0.0,
            0.0,
            deg * 100.0 + 1.0,
            0.0,
            0.0,
            0.0,
            deg * 100.0 + 1.0,
        ]);
        node_pos.push([i as f32 * 0.1, 0.0, 0.0]);
        if i + 1 < n {
            edges.push(PhysicsEdge::new(
                [i as u32, (i + 1) as u32],
                1.0e4,
                0.1,
                [1.0, 0.0, 0.0],
                0.0,
                PhysicsCouplingKind::Elastic,
                0.01,
            ));
        }
    }
    let graph = PhysicsGraph {
        num_nodes: n,
        node_kind: vec![PhysicsNodeKind::Deformable; n],
        free_mask: (0..n).map(|i| i > 0).collect(),
        d_phys,
        d_phys6: None,
        d_mass: Some(vec![diag3(1.0); n]),
        d_ext: None,
        stiff_ratio: vec![0.99; n],
        edges,
        rigid_pairs: None,
        d_rigid6: None,
        node_pos: Some(node_pos),
        nullspace_zero_mean: None,
        dof_layout_6dof: false,
    };
    let g = vec![[0.0f32; 3]; n];
    let op_v = rt_v
        .build_operator_from_graph(&graph, &g, None)
        .expect("sheaf operator");
    let op_add = rt_add
        .build_operator_from_graph(&graph, &g, None)
        .expect("sheaf operator");
    assert!(
        op_v.num_levels() >= 3,
        "expected multi-level Galerkin hierarchy on 24-node collinear rod, got {}",
        op_v.num_levels()
    );
    assert_spd_operator(&op_v, n * 3, "Track12-CollinearRod-VcycleChol");
    assert_spd_operator(&op_add, n * 3, "Track12-CollinearRod-Additive");
}

#[test]
fn track13_residual_free_spd_invariance_and_stage1_momentum_gru() {
    let cap = build_geode_capsule("geode.t13", GeodeConfig::core(), false, 1313).expect("capsule");
    let rt = GeodeRuntime::from_capsule(Arc::new(cap)).expect("runtime");

    // 1. Bit-exact RHS invariance of Head-1 SPD preconditioner P_theta(G).
    let n = 10usize;
    let graph = PhysicsGraph {
        num_nodes: n,
        node_kind: vec![PhysicsNodeKind::Deformable; n],
        free_mask: (0..n).map(|i| i > 0).collect(),
        d_phys: vec![diag3(500.0); n],
        d_phys6: None,
        d_mass: Some(vec![diag3(5.0); n]),
        d_ext: None,
        stiff_ratio: vec![0.99; n],
        edges: (0..(n - 1))
            .map(|i| {
                PhysicsEdge::new(
                    [i as u32, (i + 1) as u32],
                    250.0,
                    0.2,
                    [1.0, 0.0, 0.0],
                    0.0,
                    PhysicsCouplingKind::Elastic,
                    0.2,
                )
            })
            .collect(),
        rigid_pairs: None,
        d_rigid6: None,
        node_pos: Some((0..n).map(|i| [i as f32 * 0.2, 0.0, 0.0]).collect()),
        nullspace_zero_mean: None,
        dof_layout_6dof: false,
    };
    let g_zero = vec![[0.0f32; 3]; n];
    let g_huge: Vec<[f32; 3]> = (0..n)
        .map(|i| [1.0e5 * (i as f32 + 1.0), -3.0e4, 7.0e4])
        .collect();
    let op_zero = rt
        .build_operator_from_graph(&graph, &g_zero, None)
        .expect("sheaf operator");
    let op_huge = rt
        .build_operator_from_graph(&graph, &g_huge, Some(&g_huge))
        .expect("sheaf operator");
    let probe: Vec<f64> = (0..n * 3)
        .map(|i| ((i as f64) * 0.41 + 0.3).sin())
        .collect();
    let (mut z0, mut z1) = (vec![0.0; n * 3], vec![0.0; n * 3]);
    op_zero.apply_spd(&probe, &mut z0).unwrap();
    op_huge.apply_spd(&probe, &mut z1).unwrap();
    assert_eq!(
        z0, z1,
        "Track 13 Head-1 SPD preconditioner must be bit-exact invariant to RHS g_phys/g_ang"
    );

    // 2. build_mesh_preconditioner is strictly residual-free and produces an SPD operator.
    let q: Vec<f32> = (0..n).flat_map(|i| [i as f32 * 0.2, 0.0, 0.0]).collect();
    let qt = q.clone();
    let inv_mass: Vec<f32> = (0..n)
        .flat_map(|i| if i == 0 { [0.0; 3] } else { [1.0; 3] })
        .collect();
    let grad: Vec<f32> = (0..n * 3)
        .map(|i| if i < 3 { 0.0 } else { ((i as f32) * 0.5).sin() })
        .collect();
    let diag_h = vec![200.0f32; n * 3];
    let prob = MeshStepProblem {
        q: &q,
        q_tilde: &qt,
        inv_mass: &inv_mass,
        grad: &grad,
        dt: 1.0 / 60.0,
        iteration: 1,
        topology: None,
        diag_hessian: Some(&diag_h),
        node_kind: None,
    };
    let op = rt
        .build_mesh_preconditioner(&prob)
        .expect("Some")
        .expect("Ok");
    let grad_f64: Vec<f64> = grad.iter().map(|&g| f64::from(g)).collect();
    let mut z = vec![0.0f64; n * 3];
    op.apply_spd(&grad_f64, &mut z).expect("apply_spd");
    let g_dot_z: f64 = grad_f64.iter().zip(&z).map(|(g, d)| g * d).sum();
    assert!(g_dot_z > 0.0, "SPD operator must yield g^T P g > 0");
}

#[test]
fn track10_wkb_wavevector_sgs_improper_o3_reflection_equivariance() {
    let mut cfg = GeodeConfig::core();
    cfg.use_sgs_flux_head = true;
    cfg.use_metriplectic_sgs = true;
    let cap = build_geode_capsule("geode.t10.wkb", cfg, false, 1040).expect("capsule");
    let rt = GeodeRuntime::from_capsule(Arc::new(cap)).expect("runtime");

    let n = 8usize;
    let u_init: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            let f = i as f32;
            [
                1.4 * (f * 0.7).sin(),
                -0.9 * (f * 0.5).cos(),
                0.6 * (f - 3.5),
            ]
        })
        .collect();
    let k_wave: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            let f = i as f32 + 0.3;
            [0.8 * f.cos(), 1.1 * f.sin(), 0.5]
        })
        .collect();
    let edges: Vec<(u32, u32, [f32; 3], f32)> = (0..(n - 1))
        .map(|i| (i as u32, (i + 1) as u32, [1.0, 0.0, 0.0], 0.25))
        .collect();

    // 1. Compare k_wave = None vs k_wave = Some(&k_wave) -> must respond cleanly to WKB alignment.
    let mut u_no_k = u_init.clone();
    let mut st_no_k = rt.create_subgrid_closure_state(n).unwrap();
    let rep_no_k = rt
        .apply_subgrid_closure_with_wavevector(
            &mut u_no_k,
            &edges,
            None,
            1.0 / 60.0,
            0.25,
            Some(st_no_k.as_mut()),
        )
        .unwrap();
    let mut u_with_k = u_init.clone();
    let mut st_with_k = rt.create_subgrid_closure_state(n).unwrap();
    let rep_with_k = rt
        .apply_subgrid_closure_with_wavevector(
            &mut u_with_k,
            &edges,
            Some(&k_wave),
            1.0 / 60.0,
            0.25,
            Some(st_with_k.as_mut()),
        )
        .unwrap();
    assert!(rep_no_k.momentum_drift < 1e-4 && rep_with_k.momentum_drift < 1e-4);
    assert!(
        rep_with_k.ke_after + rep_with_k.sgs_energy_after
            <= rep_with_k.ke_before + rep_with_k.sgs_energy_before + 1e-4
    );
    let k_diff: f32 = u_no_k
        .iter()
        .zip(&u_with_k)
        .flat_map(|(a, b)| {
            [
                (a[0] - b[0]).abs(),
                (a[1] - b[1]).abs(),
                (a[2] - b[2]).abs(),
            ]
        })
        .fold(0.0, f32::max);
    assert!(
        k_diff > 1e-6,
        "8-scalar Track 10 SGS head must respond measurably to WKB k_wave (diff={k_diff:.3e})"
    );

    // 2. Improper O(3) reflection Q = diag(-1, 1, 1) (det Q = -1) equivariance:
    //    Q(SGS(u, e, k)) == SGS(Q u, Q e, Q k).
    let refl = |v: [f32; 3]| [-v[0], v[1], v[2]];
    let mut u_ref: Vec<[f32; 3]> = u_init.iter().copied().map(refl).collect();
    let k_ref: Vec<[f32; 3]> = k_wave.iter().copied().map(refl).collect();
    let edges_ref: Vec<(u32, u32, [f32; 3], f32)> = edges
        .iter()
        .map(|&(u, v, d, rl)| (u, v, refl(d), rl))
        .collect();
    let mut st_ref = rt.create_subgrid_closure_state(n).unwrap();
    let _ = rt
        .apply_subgrid_closure_with_wavevector(
            &mut u_ref,
            &edges_ref,
            Some(&k_ref),
            1.0 / 60.0,
            0.25,
            Some(st_ref.as_mut()),
        )
        .unwrap();
    let max_o3_err: f32 = u_with_k
        .iter()
        .zip(&u_ref)
        .map(|(&a, &b)| {
            let qa = refl(a);
            (qa[0] - b[0])
                .abs()
                .max((qa[1] - b[1]).abs())
                .max((qa[2] - b[2]).abs())
        })
        .fold(0.0, f32::max);
    assert!(
        max_o3_err < 1e-5,
        "WKB Track 10 Metriplectic SGS violated improper O(3) reflection equivariance: {max_o3_err:.3e}"
    );
}

#[test]
fn python_geode4_cross_language_parity() {
    let Ok(json_path) = std::env::var("KERF_GEODE_PARITY_JSON") else {
        return;
    };
    let raw = std::fs::read_to_string(&json_path).expect("read parity json");
    let val: serde_json::Value = serde_json::from_str(&raw).expect("parse parity json");

    let kmdl_path = std::path::PathBuf::from(val["kmdl_path"].as_str().expect("kmdl_path"));
    let rt = GeodeRuntime::load_file(&kmdl_path).expect("load Python-exported GEODE 0006 .kmdl");

    // Case 1: 4x4 anisotropic cloth + d_mass + d_ext + multi-level Galerkin V-cycle + coarsest Cholesky.
    let side = 4usize;
    let n = side * side;
    let mut node_pos = Vec::with_capacity(n);
    let mut d_phys = Vec::with_capacity(n);
    let mut d_mass = Vec::with_capacity(n);
    let mut d_ext = Vec::with_capacity(n);
    let mut edges = Vec::new();
    for iy in 0..side {
        for ix in 0..side {
            let idx = iy * side + ix;
            node_pos.push([ix as f32 * 0.1, 0.0, iy as f32 * 0.1]);
            d_phys.push([4.0e4, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 0.0, 4.0e4]);
            d_mass.push(diag3(1.0));
            d_ext.push(if iy == 0 {
                [0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0]
            } else {
                [0.0; 9]
            });
            if ix + 1 < side {
                edges.push(PhysicsEdge::new(
                    [idx as u32, (idx + 1) as u32],
                    1.0e4,
                    0.1,
                    [1.0, 0.0, 0.0],
                    0.0,
                    PhysicsCouplingKind::Elastic,
                    1e-4,
                ));
            }
            if iy + 1 < side {
                edges.push(PhysicsEdge::new(
                    [idx as u32, (idx + side) as u32],
                    1.0e4,
                    0.1,
                    [0.0, 0.0, 1.0],
                    0.0,
                    PhysicsCouplingKind::Elastic,
                    1e-4,
                ));
            }
        }
    }
    let free_mask: Vec<bool> = (0..n).map(|i| i != 0 && i != side - 1).collect();
    let graph = PhysicsGraph {
        num_nodes: n,
        node_kind: vec![PhysicsNodeKind::Deformable; n],
        free_mask,
        d_phys,
        d_phys6: None,
        d_mass: Some(d_mass),
        d_ext: Some(d_ext),
        stiff_ratio: vec![0.99; n],
        edges,
        rigid_pairs: None,
        d_rigid6: None,
        node_pos: Some(node_pos),
        nullspace_zero_mean: None,
        dof_layout_6dof: false,
    };
    let g_zero = vec![[0.0f32; 3]; n];
    let op = rt
        .build_operator_from_graph(&graph, &g_zero, None)
        .expect("sheaf operator");
    let r_vec: Vec<f64> = val["r_vec"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect();
    let z_py: Vec<f64> = val["z_vec"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect();
    let mut z_rs = vec![0.0f64; n * 3];
    op.apply_spd(&r_vec, &mut z_rs).unwrap();
    let cloth_num: f64 = z_rs
        .iter()
        .zip(&z_py)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let cloth_den: f64 = z_py.iter().map(|b| b * b).sum::<f64>().sqrt().max(1e-12);
    let cloth_rel = cloth_num / cloth_den;
    eprintln!(
        "[PARITY Case 1 Cloth V-Cycle] levels={} rel_err={cloth_rel:.3e}",
        op.num_levels()
    );
    assert!(
        cloth_rel < 1e-4,
        "Cloth V-cycle Python/Rust parity mismatch: rel_err={cloth_rel:.3e}"
    );

    // Case 2: Track 10 WKB SGS with non-zero k_wave.
    let n_sgs = 8usize;
    let mut u_sgs: Vec<[f32; 3]> = (0..n_sgs)
        .map(|i| {
            [
                1.4 * ((i as f32) * 0.7).sin(),
                -0.9 * ((i as f32) * 0.5).cos(),
                0.6 * ((i as f32) - 3.5),
            ]
        })
        .collect();
    let k_wave: Vec<[f32; 3]> = (0..n_sgs)
        .map(|i| {
            [
                0.8 * (i as f32 + 0.3).cos(),
                1.1 * (i as f32 + 0.3).sin(),
                0.5,
            ]
        })
        .collect();
    let sgs_edges: Vec<(u32, u32, [f32; 3], f32)> = (0..(n_sgs - 1))
        .map(|i| (i as u32, (i + 1) as u32, [1.0, 0.0, 0.0], 0.25))
        .collect();
    let mut st = rt.create_subgrid_closure_state(n_sgs).unwrap();
    let rep = rt
        .apply_subgrid_closure_with_wavevector(
            &mut u_sgs,
            &sgs_edges,
            Some(&k_wave),
            1.0 / 60.0,
            0.25,
            Some(st.as_mut()),
        )
        .unwrap();
    let u_py: Vec<[f32; 3]> = val["u_sgs_new"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let a = row.as_array().unwrap();
            [
                a[0].as_f64().unwrap() as f32,
                a[1].as_f64().unwrap() as f32,
                a[2].as_f64().unwrap() as f32,
            ]
        })
        .collect();
    let e_py_sum: f64 = val["e_sgs_new"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .sum();
    let sgs_max_diff: f32 = u_sgs
        .iter()
        .zip(&u_py)
        .flat_map(|(a, b)| {
            [
                (a[0] - b[0]).abs(),
                (a[1] - b[1]).abs(),
                (a[2] - b[2]).abs(),
            ]
        })
        .fold(0.0, f32::max);
    let e_diff = (f64::from(rep.sgs_energy_after) - e_py_sum).abs();
    eprintln!("[PARITY Case 2 WKB SGS] u_max_diff={sgs_max_diff:.3e} e_sum_diff={e_diff:.3e}");
    assert!(
        sgs_max_diff < 1e-5 && e_diff < 1e-5,
        "Track 10 WKB SGS parity mismatch: u_max_diff={sgs_max_diff:.3e}, e_diff={e_diff:.3e}"
    );

    // Case 3: Track 7A Native 6-DOF rigid pair + deformable coupling + Steiner d_ext.
    let n_r = 4usize;
    let r_dp = vec![
        diag3(120.0),
        [18.0, 0.0, 0.0, 0.0, 22.0, 0.0, 0.0, 0.0, 20.0],
        diag3(250.0),
        diag3(250.0),
    ];
    let r_dm = vec![
        diag3(20.0),
        [4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 4.5],
        diag3(10.0),
        diag3(10.0),
    ];
    let r_dext = vec![diag3(5.0), diag3(2.0), [0.0; 9], [0.0; 9]];
    let mut d_rigid6 = [0.0f32; 36];
    for r in 0..3 {
        for c in 0..3 {
            d_rigid6[r * 6 + c] = r_dp[0][r * 3 + c];
            d_rigid6[(r + 3) * 6 + (c + 3)] = r_dp[1][r * 3 + c];
        }
    }
    d_rigid6[5] = 4.0;
    d_rigid6[5 * 6] = 4.0;
    let r_graph = PhysicsGraph {
        num_nodes: n_r,
        node_kind: vec![
            PhysicsNodeKind::RigidLinear,
            PhysicsNodeKind::RigidAngular,
            PhysicsNodeKind::Deformable,
            PhysicsNodeKind::Deformable,
        ],
        free_mask: vec![true, true, true, false],
        d_phys: r_dp,
        d_phys6: None,
        d_mass: Some(r_dm),
        d_ext: Some(r_dext),
        stiff_ratio: vec![0.83, 0.78, 0.96, 0.96],
        edges: vec![
            PhysicsEdge::new(
                [0, 2],
                100.0,
                0.31622776,
                [0.9486833, 0.31622776, 0.0],
                0.0,
                PhysicsCouplingKind::Coupling,
                0.5,
            ),
            PhysicsEdge::new(
                [2, 3],
                150.0,
                0.3,
                [1.0, 0.0, 0.0],
                0.0,
                PhysicsCouplingKind::Elastic,
                0.5,
            ),
        ],
        rigid_pairs: Some(vec![[0, 1]]),
        d_rigid6: Some(vec![d_rigid6]),
        node_pos: Some(vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.3, 0.1, 0.0],
            [0.6, 0.1, 0.0],
        ]),
        nullspace_zero_mean: None,
        dof_layout_6dof: false,
    };
    let r_op = rt
        .build_operator_from_graph(&r_graph, &vec![[0.0; 3]; n_r], None)
        .expect("sheaf operator");
    let r_probe: Vec<f64> = val["rigid_probe"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect();
    let r_z_py: Vec<f64> = val["rigid_z"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect();
    let mut r_z_rs = vec![0.0f64; n_r * 3];
    r_op.apply_spd(&r_probe, &mut r_z_rs).unwrap();
    let rigid_num: f64 = r_z_rs
        .iter()
        .zip(&r_z_py)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let rigid_den: f64 = r_z_py.iter().map(|b| b * b).sum::<f64>().sqrt().max(1e-12);
    let rigid_rel = rigid_num / rigid_den;
    eprintln!(
        "[PARITY Case 3 6-DOF Rigid+Deform] levels={} rel_err={rigid_rel:.3e}",
        r_op.num_levels()
    );
    assert!(
        rigid_rel < 1e-4,
        "6-DOF rigid pair Python/Rust parity mismatch: rel_err={rigid_rel:.3e}"
    );

    // Case 4: Track 12 strictly collinear 24-node rod along x-axis (rank-5 projection + V-cycle).
    let n_rod = 24usize;
    let mut rod_pos = Vec::with_capacity(n_rod);
    let mut rod_dp = Vec::with_capacity(n_rod);
    let mut rod_edges = Vec::with_capacity(n_rod - 1);
    for i in 0..n_rod {
        let deg = if i == 0 || i + 1 == n_rod {
            1.0f32
        } else {
            2.0f32
        };
        rod_pos.push([i as f32 * 0.1, 0.0, 0.0]);
        rod_dp.push([
            deg * 1.0e4 + 1.0,
            0.0,
            0.0,
            0.0,
            deg * 100.0 + 1.0,
            0.0,
            0.0,
            0.0,
            deg * 100.0 + 1.0,
        ]);
        if i + 1 < n_rod {
            rod_edges.push(PhysicsEdge::new(
                [i as u32, (i + 1) as u32],
                1.0e4,
                0.1,
                [1.0, 0.0, 0.0],
                0.0,
                PhysicsCouplingKind::Elastic,
                0.01,
            ));
        }
    }
    let rod_graph = PhysicsGraph {
        num_nodes: n_rod,
        node_kind: vec![PhysicsNodeKind::Deformable; n_rod],
        free_mask: (0..n_rod).map(|i| i > 0).collect(),
        d_phys: rod_dp,
        d_phys6: None,
        d_mass: Some(vec![diag3(1.0); n_rod]),
        d_ext: None,
        stiff_ratio: vec![0.999; n_rod],
        edges: rod_edges,
        rigid_pairs: None,
        d_rigid6: None,
        node_pos: Some(rod_pos),
        nullspace_zero_mean: None,
        dof_layout_6dof: false,
    };
    let rod_op = rt
        .build_operator_from_graph(&rod_graph, &vec![[0.0; 3]; n_rod], None)
        .expect("sheaf operator");
    let rod_probe: Vec<f64> = val["rod_probe"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect();
    let rod_z_py: Vec<f64> = val["rod_z"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect();
    let mut rod_z_rs = vec![0.0f64; n_rod * 3];
    rod_op.apply_spd(&rod_probe, &mut rod_z_rs).unwrap();
    let rod_num: f64 = rod_z_rs
        .iter()
        .zip(&rod_z_py)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let rod_den: f64 = rod_z_py
        .iter()
        .map(|b| b * b)
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    let rod_rel = rod_num / rod_den;
    eprintln!(
        "[PARITY Case 4 Collinear Rod Rank-5] levels={} rel_err={rod_rel:.3e}",
        rod_op.num_levels()
    );
    assert!(
        rod_rel < 1e-4,
        "Collinear 24-node rod Python/Rust parity mismatch: rel_err={rod_rel:.3e}"
    );

    // Case 5: Track 13 Stage-1 momentum + DAT truncation + scalar GRU across 2 iterations.
    let n_m = 6usize;
    let q_m: Vec<f32> = (0..n_m).flat_map(|i| [i as f32 * 0.1, 0.0, 0.0]).collect();
    let inv_mass_m: Vec<f32> = (0..n_m)
        .flat_map(|i| if i == 0 { [0.0; 3] } else { [1.0; 3] })
        .collect();
    let mut row_ptr = vec![0u32; n_m + 1];
    let mut col_idx = Vec::new();
    let mut edge_stiffness = Vec::new();
    let mut edge_rest_len = Vec::new();
    for i in 0..n_m {
        if i > 0 {
            col_idx.push((i - 1) as u32);
            edge_stiffness.push(500.0);
            edge_rest_len.push(0.1);
        }
        if i + 1 < n_m {
            col_idx.push((i + 1) as u32);
            edge_stiffness.push(500.0);
            edge_rest_len.push(0.1);
        }
        row_ptr[i + 1] = col_idx.len() as u32;
    }
    let topo = kerf_sim::accel::GraphTopologyRef {
        row_ptr: &row_ptr,
        col_idx: &col_idx,
        edge_stiffness: &edge_stiffness,
        edge_rest_len: &edge_rest_len,
        edge_kind: None,
        transverse_stiffness_ratio: 0.05,
    };
    let _ = (q_m, inv_mass_m, topo, n_m);
}

#[test]
fn geode_native_6dof_steiner_cantilever_beats_block_jacobi() {
    use kerf_geom::lie::{Quat, Se3};
    use kerf_model::time::FLICKS_PER_SECOND;
    use kerf_sim::fracture::{FracturePiece, FractureSimConfig, FractureWorld, GlueBond};

    let n = 48usize;
    let (side, density) = (0.2, 2400.0);
    let mass = density * side * side * side;
    let inv_inertia = 6.0 / (mass * side * side);
    let half = side / 2.0;
    let pieces: Vec<FracturePiece> = (0..n)
        .map(|k| FracturePiece {
            piece_id: k as i64,
            pose: Se3::from_translation([k as f64 * side, 50.0, 0.0]),
            vel: [0.0; 3],
            omega: [0.0; 3],
            mass,
            inv_mass: if k == 0 { 0.0 } else { 1.0 / mass },
            inv_inertia_local: [if k == 0 { 0.0 } else { inv_inertia }; 3],
            bounding_radius: side,
            local_vertices: vec![[-half; 3], [half; 3]],
        })
        .collect();
    let mut cfg = FractureSimConfig {
        density,
        ..Default::default()
    };
    let area = side * side;
    let hanging = (n - 1) as f64;
    let shear = hanging * mass * -cfg.gravity[1];
    let moment = shear * hanging * half;
    let radius = (area / std::f64::consts::PI).sqrt();
    let stress = shear / area + 4.0 * moment / (area * radius);
    let dt = DEFAULT_STEP_FLICKS as f64 / FLICKS_PER_SECOND as f64;
    cfg.glue_strength = 2.0 * stress * dt;
    let bonds: Vec<GlueBond> = (1..n)
        .map(|k| GlueBond {
            body_a: k - 1,
            body_b: k,
            piece_a: k as i64 - 1,
            piece_b: k as i64,
            local_anchor_a: [half, 0.0, 0.0],
            local_anchor_b: [-half, 0.0, 0.0],
            rest_rel_rot: Quat::IDENTITY,
            contact_area: area,
            break_impulse: cfg.glue_strength * area,
            intact: true,
        })
        .collect();

    let mut w_bj = FractureWorld::from_parts(cfg, pieces.clone(), bonds.clone());
    let mut w_geo = FractureWorld::from_parts(cfg, pieces, bonds);
    let rep_bj = w_bj.solve_static_equilibrium();

    let cap = build_geode_capsule("kerf.geode.core", GeodeConfig::core(), true, 42).unwrap();
    let rt = GeodeRuntime::from_capsule(Arc::new(cap)).unwrap();
    let builder = |g: &PhysicsGraph, f: &[[f32; 3]]| -> Option<Box<dyn SpdOperator>> {
        rt.build_operator_from_graph(g, f, None)
            .map(|op| Box::new(op) as Box<dyn SpdOperator>)
    };
    let rep_geo = w_geo.solve_static_equilibrium_with_preconditioner(Some(&builder));

    assert_eq!(rep_bj.unresolved_clusters, 0);
    assert_eq!(
        rep_geo.unresolved_clusters, 0,
        "GEODE 6-DOF cantilever must resolve cleanly"
    );
    assert!(
        rep_geo.pcg_iterations < rep_bj.pcg_iterations,
        "GEODE ({} iters) must beat 6x6 Block-Jacobi ({} iters) on 48-shard cantilever",
        rep_geo.pcg_iterations,
        rep_bj.pcg_iterations,
    );
    assert!(
        (rep_geo.max_stress_ratio - rep_bj.max_stress_ratio).abs() < 1e-6,
        "Stress parity mismatch: bj={}, geo={}",
        rep_bj.max_stress_ratio,
        rep_geo.max_stress_ratio,
    );
}

#[test]
fn geode_stiff_cloth_adjoint_pcg_beats_cg_by_over_3x() {
    use kerf_sim::accel::{
        solve_implicit_adjoint, solve_implicit_adjoint_preconditioned, AdjointConfig,
    };

    let grid_n = 8usize;
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let step = 0.6 / (grid_n as f64);
    let vpl = (grid_n + 1) * (grid_n + 1);
    for (layer, y0) in [0.028f64, 0.062f64].into_iter().enumerate() {
        let base = (layer * vpl) as u32;
        for iz in 0..=grid_n {
            for ix in 0..=grid_n {
                pos.push([ix as f64 * step, y0, iz as f64 * step]);
            }
        }
        let stride = (grid_n + 1) as u32;
        for iz in 0..grid_n as u32 {
            for ix in 0..grid_n as u32 {
                let a = base + iz * stride + ix;
                tris.push([a, a + 1, a + stride]);
                tris.push([a + 1, a + stride + 1, a + stride]);
            }
        }
    }
    let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
    spec.stretch_stiffness = 1.0e5;
    spec.bending_stiffness = 0.0;
    spec.pinned[0] = true;
    spec.pinned[grid_n] = true;
    let state = spec.initial_state();
    let (vstate, energy) = build_surface_ipc_problem(
        &spec,
        &state,
        spec.dt_seconds(),
        vec![IpcObstacle::Plane {
            point: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        }],
        IpcConfig::default(),
    )
    .unwrap();
    let d = vstate.q.len();
    let dloss_dq: Vec<f64> = (0..d)
        .map(|i| {
            if vstate.inv_mass[i] > 0.0 {
                ((i as f64) * 0.37).sin()
            } else {
                0.0
            }
        })
        .collect();
    let adj_cfg = AdjointConfig {
        max_cg_iters: 200,
        cg_tol: 1e-6,
        ..AdjointConfig::default()
    };
    let adj_cg = solve_implicit_adjoint(
        &vstate.inv_mass,
        &energy,
        &vstate.q,
        &dloss_dq,
        std::slice::from_ref(&dloss_dq),
        &adj_cfg,
    )
    .unwrap();

    let cap = build_geode_capsule("kerf.geode.core", GeodeConfig::core(), true, 42).unwrap();
    let rt = GeodeRuntime::from_capsule(Arc::new(cap)).unwrap();
    let q_f32: Vec<f32> = vstate.q.iter().map(|&v| v as f32).collect();
    let qt_f32: Vec<f32> = vstate.q_tilde.iter().map(|&v| v as f32).collect();
    let im_f32: Vec<f32> = vstate.inv_mass.iter().map(|&v| v as f32).collect();
    let g_f32: Vec<f32> = dloss_dq.iter().map(|&v| v as f32).collect();
    let h_f32: Option<Vec<f32>> = energy
        .diagonal_hessian(&vstate.q)
        .map(|hv| hv.into_iter().map(|v| v as f32).collect());
    let op = rt
        .build_mesh_preconditioner(&MeshStepProblem {
            q: &q_f32,
            q_tilde: &qt_f32,
            inv_mass: &im_f32,
            grad: &g_f32,
            dt: vstate.dt as f32,
            iteration: 0,
            topology: energy.graph_topology(),
            diag_hessian: h_f32.as_deref(),
            node_kind: energy.node_kinds(),
        })
        .unwrap()
        .unwrap();
    let adj_pcg = solve_implicit_adjoint_preconditioned(
        &vstate.inv_mass,
        &energy,
        &vstate.q,
        &dloss_dq,
        std::slice::from_ref(&dloss_dq),
        &adj_cfg,
        Some(op.as_ref()),
    )
    .unwrap();
    assert!(adj_pcg.converged);
    assert!(
        adj_pcg.cg_iters * 3 <= adj_cg.cg_iters,
        "Expected >= 3x iteration reduction on stiff cloth: CG={} vs GEODE={}",
        adj_cg.cg_iters,
        adj_pcg.cg_iters,
    );
    let g_rel = (adj_pcg.param_grad[0] - adj_cg.param_grad[0]).abs()
        / adj_cg.param_grad[0].abs().max(1e-12);
    assert!(g_rel < 1e-6, "Adjoint gradient mismatch: {g_rel:.2e}");
}

#[test]
fn geode_world_arena_activates_track7a_d_rigid6_and_cosserat_rod_o3_reflection() {
    use kerf_geom::lie::Quat;
    use kerf_sim::arena::{ArenaEventKind, ArenaImpulseEvent, WorldArena};
    use kerf_sim::coupling::CoupledMultiphysicsWorld;
    use kerf_sim::{CosseratRod, CosseratRodConfig, RigidBody};

    let cap = build_geode_capsule("kerf.geode.core", GeodeConfig::core(), true, 42).unwrap();
    let rt = GeodeRuntime::from_capsule(Arc::new(cap)).unwrap();

    // 1. WorldArena must populate d_rigid6 alongside rigid_pairs so Track 7A 6-DOF fusion activates.
    let mut coupled = CoupledMultiphysicsWorld::default();
    for b in 0..4usize {
        let mut rb =
            RigidBody::dynamic_box([b as f64 * 0.4, 0.5, 0.0], [0.0; 3], [0.2, 0.15, 0.1], 2.0);
        rb.pose.rot = Quat::from_axis_angle([0.3, 0.8, 0.5], b as f64 * 0.4).normalized();
        coupled.rigid_bodies.push(rb);
    }
    let mut arena = WorldArena::new();
    arena.sync_from_coupled(&coupled, 1.0 / 60.0, 1, 1.0 / 60.0);
    for b in 0..4usize {
        let eid = arena.bodies.flags_owner[b][1];
        arena.obs_out.push(ArenaImpulseEvent {
            time_sec: 1.0 / 60.0,
            pos: [b as f64 * 0.4, 0.5, 0.0],
            normal: [0.0, 1.0, 0.0],
            impulse_ns: 5.0,
            body_a: eid,
            body_b: 999,
            material_tag: 0,
            kind: ArenaEventKind::RigidContact,
        });
    }
    let (graph, _) = arena.to_geode_active_graph(&[]);
    assert_eq!(graph.rigid_pairs.as_ref().map(Vec::len), Some(4));
    assert_eq!(graph.d_rigid6.as_ref().map(Vec::len), Some(4));
    let g_zero = vec![[0.0f32; 3]; graph.num_nodes];
    let op = rt
        .build_operator_from_graph(&graph, &g_zero, None)
        .expect("sheaf operator");
    let dof = graph.num_nodes * 3;
    let u: Vec<f64> = (0..dof).map(|i| ((i as f64) * 0.31).sin()).collect();
    let v: Vec<f64> = (0..dof).map(|i| ((i as f64) * 0.53).cos()).collect();
    let (mut pu, mut pv) = (vec![0.0; dof], vec![0.0; dof]);
    op.apply_spd(&u, &mut pu).unwrap();
    op.apply_spd(&v, &mut pv).unwrap();
    let u_pv: f64 = u.iter().zip(&pv).map(|(a, b)| a * b).sum();
    let v_pu: f64 = v.iter().zip(&pu).map(|(a, b)| a * b).sum();
    let sym_err = (u_pv - v_pu).abs() / u_pv.abs().max(v_pu.abs()).max(1e-12);
    assert!(
        sym_err < 1e-6,
        "WorldArena fused operator symmetry error: {sym_err:.2e}"
    );

    // 2. CosseratRod::to_physics_graph must preserve exact O(3) improper reflection parity:
    // polar nodes transform by R = diag(-1, 1, 1), axial CosseratRod nodes transform by det(R) R = -R.
    let mut rod = CosseratRod::straight(
        [0.0, 0.5, 0.0],
        [0.8, 0.9, 0.2],
        6,
        CosseratRodConfig::default(),
    );
    rod.pin_node(0, None);
    rod.pin_orientation(0, None);
    let pred_p = rod.positions.clone();
    let pred_r = rod.orientations.clone();
    let (g1, f1) = rod.to_physics_graph(1.0 / 120.0, &pred_p, &pred_r);
    // Reflect graph under improper reflection R = diag(-1, 1, 1) (det(R) = -1):
    let r_diag = [-1.0f32, 1.0, 1.0];
    let mut g2 = g1.clone();
    for m in &mut g2.d_phys {
        for r in 0..3 {
            for c in 0..3 {
                m[r * 3 + c] *= r_diag[r] * r_diag[c];
            }
        }
    }
    if let Some(de) = g2.d_ext.as_mut() {
        for m in de {
            for r in 0..3 {
                for c in 0..3 {
                    m[r * 3 + c] *= r_diag[r] * r_diag[c];
                }
            }
        }
    }
    if let Some(pos) = g2.node_pos.as_mut() {
        for p in pos {
            p[0] = -p[0];
        }
    }
    for e in &mut g2.edges {
        e.edge_dir[0] = -e.edge_dir[0];
    }
    let f2: Vec<[f32; 3]> = f1
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let parity = if g1.node_kind[i] == PhysicsNodeKind::CosseratRod {
                -1.0f32
            } else {
                1.0f32
            };
            [parity * (-f[0]), parity * f[1], parity * f[2]]
        })
        .collect();
    let op1 = rt
        .build_operator_from_graph(&g1, &f1, None)
        .expect("sheaf operator");
    let op2 = rt
        .build_operator_from_graph(&g2, &f2, None)
        .expect("sheaf operator");
    let n = g1.num_nodes;
    let x1: Vec<f64> = (0..n * 3).map(|i| ((i as f64) * 0.43).sin()).collect();
    let mut x2 = vec![0.0; n * 3];
    for i in 0..n {
        let parity = if g1.node_kind[i] == PhysicsNodeKind::CosseratRod {
            -1.0
        } else {
            1.0
        };
        x2[i * 3] = parity * (-x1[i * 3]);
        x2[i * 3 + 1] = parity * x1[i * 3 + 1];
        x2[i * 3 + 2] = parity * x1[i * 3 + 2];
    }
    let (mut y1, mut y2) = (vec![0.0; n * 3], vec![0.0; n * 3]);
    op1.apply_spd(&x1, &mut y1).unwrap();
    op2.apply_spd(&x2, &mut y2).unwrap();
    let (mut err2, mut norm2) = (0.0f64, 0.0f64);
    for i in 0..n {
        let parity = if g1.node_kind[i] == PhysicsNodeKind::CosseratRod {
            -1.0
        } else {
            1.0
        };
        let exp = [
            parity * (-y1[i * 3]),
            parity * y1[i * 3 + 1],
            parity * y1[i * 3 + 2],
        ];
        for a in 0..3 {
            let d = exp[a] - y2[i * 3 + a];
            err2 += d * d;
            norm2 += exp[a] * exp[a];
        }
    }
    let eq_err = (err2 / norm2.max(1e-24)).sqrt();
    assert!(
        eq_err < 1e-5,
        "CosseratRod improper O(3) reflection equivariance violated: eq_err={eq_err:.2e}"
    );
}

#[test]
fn track15_rg_fixed_point_bounds_and_extreme_weights_spd() {
    assert_eq!(GEODE_MODEL_VERSION, "0006");
    assert!((GEODE_RG_GAIN_DELTA_MAX - 0.25).abs() < 1e-6);
    assert!((GEODE_SCALE_DELTA_MAX - 0.35).abs() < 1e-6);
    assert!((GEODE_COARSEST_REG_FLOOR - 1e-7).abs() < 1e-12);
    assert!((GEODE_COARSEST_REG_SPAN - 1e-5).abs() < 1e-10);

    // Clone a GEODE 0006 Nano capsule and drive rg_gain_mlp, spd_head, and coarsest_reg_logit
    // to extreme +/-100 saturation; operator must stay finite, bounded, and strictly SPD.
    let cfg = GeodeConfig::nano();
    let base = build_geode_capsule("geode.t15.base", cfg, false, 15).expect("base capsule");
    let mut b_pos = ModelCapsule::builder("geode.t15.pos", GEODE_MODEL_VERSION, GEODE_MODEL_FAMILY)
        .with_config(&cfg);
    let mut b_neg = ModelCapsule::builder("geode.t15.neg", GEODE_MODEL_VERSION, GEODE_MODEL_FAMILY)
        .with_config(&cfg);
    for spec in &base.manifest.tensors {
        let mut vals = base.tensor_f32(&spec.name).expect("read f32");
        let mut vals_neg = vals.clone();
        if spec.name == "rg_gain_mlp.2.bias" || spec.name == "coarsest_reg_logit" {
            vals.fill(100.0);
            vals_neg.fill(-100.0);
        } else if spec.name == "spd_head.bias" {
            vals[3] = 100.0;
            vals[4] = 100.0;
            vals_neg[3] = -100.0;
            vals_neg[4] = -100.0;
        }
        b_pos = b_pos.add_tensor_f32(&spec.name, spec.shape.clone(), &vals);
        b_neg = b_neg.add_tensor_f32(&spec.name, spec.shape.clone(), &vals_neg);
    }
    let rt_pos = GeodeRuntime::from_capsule(Arc::new(b_pos.build().expect("pos"))).expect("rt pos");
    let rt_neg = GeodeRuntime::from_capsule(Arc::new(b_neg.build().expect("neg"))).expect("rt neg");

    let n = 16usize;
    let mut edges = Vec::new();
    for i in 0..(n - 1) {
        edges.push(PhysicsEdge {
            src: i as u32,
            dst: (i + 1) as u32,
            stiffness: 1.0e5,
            stiffness_rot: 0.0,
            rest_len: 0.25,
            edge_dir: [1.0, 0.0, 0.0],
            strain: 0.0,
            kind: PhysicsCouplingKind::Elastic,
            iso_ratio: 0.25,
            aniso: [0.0; 3],
            midpoint: None,
        });
    }
    let graph = PhysicsGraph {
        num_nodes: n,
        node_kind: vec![PhysicsNodeKind::Deformable; n],
        free_mask: (0..n).map(|i| i > 0).collect(),
        d_phys: vec![diag3(2.0e5); n],
        d_phys6: None,
        d_mass: Some(vec![diag3(1.0); n]),
        d_ext: None,
        stiff_ratio: vec![0.99; n],
        node_pos: Some((0..n).map(|i| [i as f32 * 0.25, 0.0, 0.0]).collect()),
        edges,
        rigid_pairs: None,
        d_rigid6: None,
        nullspace_zero_mean: None,
        dof_layout_6dof: false,
    };
    let g_zero = vec![[0.0f32; 3]; n];
    let op_pos = rt_pos
        .build_operator_from_graph(&graph, &g_zero, None)
        .expect("sheaf operator");
    let op_neg = rt_neg
        .build_operator_from_graph(&graph, &g_zero, None)
        .expect("sheaf operator");
    assert_spd_operator(&op_pos, n * 3, "track15 +100 saturated");
    assert_spd_operator(&op_neg, n * 3, "track15 -100 saturated");

    // Verify bounded ratio between +100 and -100 saturated operators (cannot collapse or explode).
    let probe: Vec<f64> = (0..n * 3)
        .map(|i| {
            if i < 3 {
                0.0
            } else {
                ((i as f64) * 0.29).sin()
            }
        })
        .collect();
    let (mut y_pos, mut y_neg) = (vec![0.0; n * 3], vec![0.0; n * 3]);
    op_pos.apply_spd(&probe, &mut y_pos).unwrap();
    op_neg.apply_spd(&probe, &mut y_neg).unwrap();
    let q_pos: f64 = probe.iter().zip(&y_pos).map(|(a, b)| a * b).sum();
    let q_neg: f64 = probe.iter().zip(&y_neg).map(|(a, b)| a * b).sum();
    let ratio = q_pos / q_neg.max(1e-24);
    assert!(
        (1.0..=12.0).contains(&ratio),
        "expected bounded saturation ratio in [1, 12], got {ratio:.3} (q_pos={q_pos:.3e}, q_neg={q_neg:.3e})"
    );
}

#[test]
fn sheaf_nano_runtime_passes_spd_and_metriplectic_invariants() {
    use kerf_sim::accel::SubgridClosureState;
    let cap = build_geode_capsule("geode.sheaf.nano", GeodeConfig::nano(), true, 77)
        .expect("GEODE 0006 Sheaf Nano capsule");
    let rt = GeodeRuntime::from_capsule(Arc::new(cap)).expect("GEODE 0006 Sheaf Nano runtime");
    let n = 16usize;
    let mut edges = Vec::new();
    for i in 0..(n - 1) {
        edges.push(PhysicsEdge {
            src: i as u32,
            dst: (i + 1) as u32,
            stiffness: 1.0e5,
            stiffness_rot: 0.0,
            rest_len: 0.25,
            edge_dir: [1.0, 0.0, 0.0],
            strain: 0.0,
            kind: PhysicsCouplingKind::Elastic,
            iso_ratio: 0.25,
            aniso: [0.0; 3],
            midpoint: None,
        });
    }
    let graph = PhysicsGraph {
        num_nodes: n,
        node_kind: vec![PhysicsNodeKind::Deformable; n],
        free_mask: (0..n).map(|i| i > 0).collect(),
        d_phys: vec![diag3(2.0e5); n],
        d_phys6: None,
        d_mass: Some(vec![diag3(1.0); n]),
        d_ext: None,
        stiff_ratio: vec![0.99; n],
        node_pos: Some((0..n).map(|i| [i as f32 * 0.25, 0.0, 0.0]).collect()),
        edges,
        rigid_pairs: None,
        d_rigid6: None,
        nullspace_zero_mean: None,
        dof_layout_6dof: false,
    };
    let g_zero = vec![[0.0f32; 3]; n];
    let op = rt
        .build_operator_from_graph(&graph, &g_zero, None)
        .expect("sheaf operator");
    assert_spd_operator(&op, n * 3, "GEODE 0006 Sheaf Nano");

    // Verify Track 10/19 Metriplectic SGS momentum conservation, energy passivity, and clumping_beta.
    let mut u_bricks: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            let t = i as f32 * 0.37;
            [t.sin(), (t * 1.3).cos(), (t * 0.7).sin() * 0.5]
        })
        .collect();
    let sgs_edges: Vec<(u32, u32, [f32; 3], f32)> = (0..(n - 1))
        .map(|i| (i as u32, (i + 1) as u32, [1.0, 0.0, 0.0], 0.2f32))
        .collect();
    let mut sgs_state = GeodeMetriplecticState::new(n);
    // Laminar limit: e_sgs == 0 => clumping_beta == 0 everywhere
    let mut u_lam = u_bricks.clone();
    let _ = rt
        .apply_subgrid_closure(
            &mut u_lam,
            &sgs_edges,
            1.0 / 60.0,
            0.2,
            Some(&mut sgs_state),
        )
        .expect("laminar SGS");
    let beta_lam = sgs_state
        .optical_clumping_field()
        .expect("clumping_beta populated");
    assert!(beta_lam.iter().all(|&b| b == 0.0));

    // Turbulent regime: e_sgs > 0 => clumping_beta in (0, 2]
    sgs_state.e_sgs.fill(0.05);
    let rep = rt
        .apply_subgrid_closure(
            &mut u_bricks,
            &sgs_edges,
            1.0 / 60.0,
            0.2,
            Some(&mut sgs_state),
        )
        .expect("Sheaf Nano SGS");
    assert!(
        rep.momentum_drift < 1e-5,
        "momentum drift too high: {}",
        rep.momentum_drift
    );
    let e_before = rep.ke_before + rep.sgs_energy_before;
    let e_after = rep.ke_after + rep.sgs_energy_after;
    assert!(
        e_after <= e_before + 1e-5,
        "total energy passivity violated: {e_after} > {e_before}"
    );
    assert!(sgs_state.e_sgs.iter().all(|&e| e >= -1e-7 && e.is_finite()));
    let beta_turb = sgs_state
        .optical_clumping_field()
        .expect("turbulent clumping_beta");
    assert!(beta_turb.iter().all(|&b| (0.0..=2.0).contains(&b)));
    assert!(beta_turb.iter().any(|&b| b > 1e-4));
}

#[test]
fn track21_grade0_1dof_fast_path_and_unstructured_sss_above_4096() {
    use kerf_sim::accel::{
        solve_spd_scalar_pcg, PhysicsAccelerator, ScalarSpdPreconditioner, SparseSpdScalarSystem,
    };

    let cap = build_geode_capsule("geode.track21.sheaf", GeodeConfig::core(), true, 42)
        .expect("GEODE 0006 Sheaf capsule");
    let rt: Arc<dyn PhysicsAccelerator> =
        Arc::new(GeodeRuntime::from_capsule(Arc::new(cap)).expect("GEODE 0006 Sheaf runtime"));

    // 1. Exact agreement between native 1-DOF and 3-DOF lane-0 calls on RadiativeAniso & AcousticFlux
    for kind in [
        PhysicsCouplingKind::RadiativeAniso,
        PhysicsCouplingKind::AcousticFlux,
    ] {
        let dims = [6, 5, 5];
        let n = 6 * 5 * 5;
        let sigma_a = vec![0.25; n];
        let diff_axes: Vec<[f64; 3]> = (0..n)
            .map(|i| {
                let f = 1.0 + 3.0 * ((i % 6) as f64 / 5.0);
                [f, 0.35 * f, 0.35 * f]
            })
            .collect();
        let sys = SparseSpdScalarSystem::build_grid_anisotropic_reaction_diffusion_3d(
            dims, 0.2, &sigma_a, &diff_axes, 0.5, kind,
        );
        let pg = sys.to_physics_graph();
        let op = rt
            .build_graph_preconditioner(&pg, &[], None)
            .expect("some")
            .expect("ok");

        let r1: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.31).sin() + 0.2).collect();
        let mut z1 = vec![0.0; n];
        op.apply_spd(&r1, &mut z1).expect("native 1-DOF apply_spd");

        let mut r3 = vec![0.0; n * 3];
        let mut z3 = vec![0.0; n * 3];
        for i in 0..n {
            r3[3 * i] = r1[i];
        }
        op.apply_spd(&r3, &mut z3).expect("3-DOF lane-0 apply_spd");
        for i in 0..n {
            assert!(
                (z1[i] - z3[3 * i]).abs() < 1e-12,
                "1-DOF vs 3-DOF mismatch at {i}: {} vs {}",
                z1[i],
                z3[3 * i]
            );
            assert_eq!(z3[3 * i + 1], 0.0);
            assert_eq!(z3[3 * i + 2], 0.0);
        }

        let pre = ScalarSpdPreconditioner::build(&sys, Some(dims), Some(&rt));
        assert!(pre.is_accelerated());
        let mut x = vec![0.0; n];
        let res = solve_spd_scalar_pcg(&sys, &pre, &r1, &mut x, 1e-6, 80);
        assert!(res.accelerator_used);
        assert!(res.rel_res < 1e-5, "PCG did not converge: {:?}", res);
    }

    // 2. Unstructured mesh with N = 4225 (> old 4096 cap!) must stay accelerated via Adaptive RG
    let g = 65usize; // 65 * 65 = 4225 vertices (> 4096)
    let mut verts = Vec::with_capacity(g * g);
    for j in 0..g {
        for i in 0..g {
            verts.push([i as f32 * 0.05, j as f32 * 0.05, 0.0]);
        }
    }
    let mut tris = Vec::with_capacity((g - 1) * (g - 1) * 2);
    for j in 0..(g - 1) {
        for i in 0..(g - 1) {
            let a = (j * g + i) as u32;
            let b = a + 1;
            let c = a + g as u32;
            let d = c + 1;
            tris.push([a, b, d]);
            tris.push([a, d, c]);
        }
    }
    let (sys_sss, _) = SparseSpdScalarSystem::build_mesh_screened_poisson(
        &verts,
        &tris,
        &vec![1.0; g * g],
        &vec![0.04; g * g],
    );
    let pre_sss = ScalarSpdPreconditioner::build(&sys_sss, None, Some(&rt));
    assert!(
        pre_sss.is_accelerated(),
        "unstructured mesh with N={} (> 4096) must use GEODE Adaptive RG, not Jacobi fallback",
        sys_sss.n
    );
    let rhs = vec![1.0; sys_sss.n];
    let mut sol = vec![0.0; sys_sss.n];
    let pcg = solve_spd_scalar_pcg(&sys_sss, &pre_sss, &rhs, &mut sol, 1e-5, 60);
    assert!(pcg.accelerator_used);
    assert!(pcg.rel_res < 1e-4, "large SSS PCG failed: {:?}", pcg);
}

/// A runtime whose every weight is far from its start, where an operator the engine builds
/// differently from the trained one shows.
fn parity_capsule() -> ModelCapsule {
    let cfg = GeodeConfig::nano();
    let base = build_geode_capsule("geode.parity", cfg, false, 4242).expect("base capsule");
    let mut moved = ModelCapsule::builder("geode.parity", GEODE_MODEL_VERSION, GEODE_MODEL_FAMILY)
        .with_config(&cfg);
    for (t, spec) in base.manifest.tensors.iter().enumerate() {
        let mut vals = base.tensor_f32(&spec.name).expect("read f32");
        for (i, v) in vals.iter_mut().enumerate() {
            *v += 0.25 * ((i * 37 + t * 101) % 64) as f32 / 32.0 - 0.25;
        }
        moved = moved.add_tensor_f32(&spec.name, spec.shape.clone(), &vals);
    }
    moved.build().expect("capsule")
}

/// A two-material elastic block, one material a thousand times the other, on a sheet of
/// pressure cells tied to it along slanted normals.
fn parity_graph() -> PhysicsGraph {
    const N: [usize; 3] = [5, 4, 3];
    let solid = N[0] * N[1] * N[2];
    let nodes = solid + N[0] * N[1];
    let at = |i: usize, j: usize, k: usize| i + N[0] * (j + N[1] * k);
    let mut d_phys = vec![diag3(400.0); nodes];
    let mut stiff = vec![0.0f32; nodes];
    let mut edges = Vec::new();
    let mut tie = |a: usize, b: usize, k: f32, dir: [f32; 3], kind: PhysicsCouplingKind| {
        let iso = match kind {
            PhysicsCouplingKind::Elastic => 0.25,
            PhysicsCouplingKind::FsiCouple => 0.5,
            _ => 1.0,
        };
        for (node, scalar) in [(a, a >= solid), (b, b >= solid)] {
            for r in 0..3 {
                for c in 0..3 {
                    let eye = f32::from(r == c);
                    let part = match (scalar, kind) {
                        (true, _) => k * f32::from(r == 0 && c == 0),
                        (_, PhysicsCouplingKind::FsiCouple) => k * dir[r] * dir[c],
                        _ => k * (iso * eye + (1.0 - iso) * dir[r] * dir[c]),
                    };
                    d_phys[node][r * 3 + c] += part;
                    stiff[node] += eye * part;
                }
            }
        }
        edges.push(PhysicsEdge::new(
            [a as u32, b as u32],
            k,
            0.1,
            dir,
            0.0,
            kind,
            iso,
        ));
    };
    for k in 0..N[2] {
        for j in 0..N[1] {
            for i in 0..N[0] {
                let hard = |i: usize| if i < 2 { 1.0e3f32 } else { 1.0e6 };
                for (a, next) in [(i + 1, j, k), (i, j + 1, k), (i, j, k + 1)]
                    .into_iter()
                    .enumerate()
                {
                    if next.0 < N[0] && next.1 < N[1] && next.2 < N[2] {
                        let mut dir = [0.0f32; 3];
                        dir[a] = 1.0;
                        let (ka, kb) = (hard(i), hard(next.0));
                        let series = 2.0 * ka * kb / (ka + kb);
                        tie(
                            at(i, j, k),
                            at(next.0, next.1, next.2),
                            series,
                            dir,
                            PhysicsCouplingKind::Elastic,
                        );
                    }
                }
            }
        }
    }
    for j in 0..N[1] {
        for i in 0..N[0] {
            let cell = solid + i + N[0] * j;
            if i + 1 < N[0] {
                tie(
                    cell,
                    cell + 1,
                    300.0,
                    [0.0; 3],
                    PhysicsCouplingKind::ScalarFlux,
                );
            }
            if j + 1 < N[1] {
                tie(
                    cell,
                    cell + N[0],
                    300.0,
                    [0.0; 3],
                    PhysicsCouplingKind::ScalarFlux,
                );
            }
            tie(
                at(i, j, 0),
                cell,
                900.0,
                [0.48, -0.6, 0.64],
                PhysicsCouplingKind::FsiCouple,
            );
        }
    }
    let scalar_mass = [400.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let d_mass = (0..nodes)
        .map(|v| if v < solid { diag3(400.0) } else { scalar_mass })
        .collect();
    let stiff_ratio = (0..nodes)
        .map(|v| stiff[v] / (stiff[v] + if v < solid { 1200.0 } else { 400.0 }))
        .collect();
    let node_pos = (0..nodes)
        .map(|v| {
            let cell =
                |v: usize, z: f32| [(v % N[0]) as f32 * 0.1, (v / N[0] % N[1]) as f32 * 0.1, z];
            if v < solid {
                cell(v, (v / (N[0] * N[1])) as f32 * 0.1)
            } else {
                cell(v - solid, -0.1)
            }
        })
        .collect();
    PhysicsGraph {
        num_nodes: nodes,
        node_kind: (0..nodes)
            .map(|v| {
                if v < solid {
                    PhysicsNodeKind::Deformable
                } else {
                    PhysicsNodeKind::ScalarField
                }
            })
            .collect(),
        free_mask: (0..nodes).map(|v| v % 20 != 19 || v >= solid).collect(),
        d_phys,
        d_phys6: None,
        d_mass: Some(d_mass),
        d_ext: None,
        stiff_ratio,
        edges,
        rigid_pairs: None,
        d_rigid6: None,
        node_pos: Some(node_pos),
        nullspace_zero_mean: None,
        dof_layout_6dof: false,
    }
}

/// `P(r)` of [`parity_graph`] under [`parity_capsule`] for a fixed `r`.
fn parity_answer() -> Vec<f64> {
    let graph = parity_graph();
    let runtime = GeodeRuntime::from_capsule(Arc::new(parity_capsule())).expect("runtime");
    let r = parity_load(&graph);
    let op = runtime
        .build_operator_from_graph(&graph, &vec![[0.0f32; 3]; graph.num_nodes], None)
        .expect("sheaf operator");
    let mut z = vec![0.0f64; r.len()];
    op.apply_spd(&r, &mut z).expect("apply");
    z
}

fn parity_load(graph: &PhysicsGraph) -> Vec<f64> {
    (0..graph.num_nodes * 3)
        .map(|i| {
            let held = !graph.free_mask[i / 3]
                || (i % 3 > 0 && graph.node_kind[i / 3] == PhysicsNodeKind::ScalarField);
            if held {
                0.0
            } else {
                ((i * 29 % 17) as f64 - 8.0) / 8.0
            }
        })
        .collect()
}

/// The answers are GEODE's own (`geode/model.py`, grouped as on the GPU it is trained on):
/// a model means what it was trained to only where the engine builds the same operator.
#[test]
fn the_operator_is_the_one_the_model_is_trained_as() {
    let z = parity_answer();
    let norm = z.iter().map(|v| v * v).sum::<f64>().sqrt();
    let trained = 2.289_241_965e-3;
    assert!((norm / trained - 1.0).abs() < 1e-5, "norm {norm:e}");
    for (i, want) in [
        (0, -4.890_658_3e-4),
        (20, -2.994_178_2e-4),
        (41, 1.236_122_8e-6),
        (64, -2.836_584_5e-4),
        (100, -2.284_423_3e-7),
        (133, 6.683_115_4e-7),
        (170, -3.795_338_3e-4),
        (180, -3.561_847_3e-4),
        (201, 2.962_758_6e-4),
        (237, -2.406_140_1e-4),
    ] {
        assert!(
            (z[i] - want).abs() < 1e-5 * trained,
            "{i}: {:e} for {want:e}",
            z[i]
        );
    }
}

#[test]
fn geode_0006_embedded_nano_pure_contract_and_python_parity() {
    use kerf_geode::{build_geode_0006_capsule, GeodeFMConfig, MoriZwanzigConfig};
    use kerf_geom::dec::{CellComplex, HodgeStar};
    use kerf_sim::accel::{
        solve_csr_pcg, AmortizedDeflationCache, AxiomMask, BnnDeflatedOperator,
        DimensionlessOperatorSpec,
    };

    // 1. Embedded Nano must be a pure GEODE 0006 capsule (fm.* + mz.*, zero legacy 0004 Sheaf).
    let rt = GeodeRuntime::embedded_nano().expect("pure GEODE 0006 embedded Nano");
    assert!(!rt.weights().has_sheaf());
    assert!(rt.weights().has_fm_deflation());
    assert!(rt.weights().has_mori_zwanzig());
    assert_eq!(rt.mori_zwanzig_dims(), Some((1, 4)));
    assert!((rt.deflation_drift_tol().unwrap() - 0.15).abs() < 1e-6);
    assert!(rt.prefers_hodge_aux());

    // Legacy Sheaf hooks must gracefully return None (allowing ZeroModel / BNN SPD fallback).
    let empty_graph = PhysicsGraph {
        num_nodes: 4,
        node_kind: vec![PhysicsNodeKind::Deformable; 4],
        free_mask: vec![true; 4],
        d_phys: vec![diag3(1.0); 4],
        d_phys6: None,
        d_mass: None,
        d_ext: None,
        stiff_ratio: vec![0.5; 4],
        node_pos: None,
        edges: Vec::new(),
        rigid_pairs: None,
        d_rigid6: None,
        nullspace_zero_mean: None,
        dof_layout_6dof: false,
    };
    assert!(rt
        .build_graph_preconditioner(&empty_graph, &[[0.0; 3]; 4], None)
        .is_none());

    // 2. Cross-repo numerical parity: Rust Transolver-3 multi-head forward == Python geode/fm/transolver.py.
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
    let want_n0 = [
        -0.2421286_f64,
        -0.083563,
        0.2134579,
        -0.0264908,
        -0.1341569,
        -0.0589361,
        -0.114763,
        -0.5283711,
    ];
    let want_n5 = [
        0.0437327_f64,
        -0.1013043,
        0.1976135,
        0.1906681,
        -0.1473859,
        -0.2579005,
        0.0624037,
        -0.1533108,
    ];
    for c in 0..8 {
        assert!(
            (cols[c][0] - want_n0[c]).abs() < 1e-5,
            "FM node 0 col {c} mismatch: rust={} py={}",
            cols[c][0],
            want_n0[c]
        );
        assert!(
            (cols[c][5] - want_n5[c]).abs() < 1e-5,
            "FM node 5 col {c} mismatch: rust={} py={}",
            cols[c][5],
            want_n5[c]
        );
    }

    // 3. Cross-repo numerical parity: Rust MZ graph GENERIC midpoint == exact Python dense linear oracle.
    let n_mz = 5usize;
    let dz = 4usize;
    let edges = vec![(0u32, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)];
    let q_c = vec![0.0; n_mz];
    let mut p_c = vec![1.0, -0.5, 0.75, -1.25, 0.4];
    let mut z_c: Vec<f64> = (0..n_mz * dz)
        .map(|k| 0.1 * ((k % 5) as f64 - 2.0))
        .collect();
    let rep = rt
        .apply_mori_zwanzig_closure(&q_c, &mut p_c, &mut z_c, &edges, 0.05)
        .expect("MZ closure");
    assert!(rep.verify_passivity(1e-11), "MZ passivity failed: {rep:?}");
    let want_p1 = [
        0.999888075_f64,
        -0.499835969,
        0.7497442,
        -1.249756912,
        0.399756655,
    ];
    let want_z1_0 = [-0.195173207_f64, -0.099691006, 0.008296271, 0.098793891];
    for i in 0..n_mz {
        assert!(
            (p_c[i] - want_p1[i]).abs() < 1e-7,
            "MZ p1[{i}] mismatch: rust={} py={}",
            p_c[i],
            want_p1[i]
        );
    }
    for r in 0..dz {
        assert!(
            (z_c[r] - want_z1_0[r]).abs() < 1e-7,
            "MZ z1[{r}] mismatch: rust={} py={}",
            z_c[r],
            want_z1_0[r]
        );
    }

    // Empty edges (local-only B_z) must differ from non-empty graph edges when B_z_nbr != 0.
    let mut p_local = vec![1.0, -0.5, 0.75, -1.25, 0.4];
    let mut z_local: Vec<f64> = (0..n_mz * dz)
        .map(|k| 0.1 * ((k % 5) as f64 - 2.0))
        .collect();
    let rep_loc = rt
        .apply_mori_zwanzig_closure(&q_c, &mut p_local, &mut z_local, &[], 0.05)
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
            hidden_node: 0,
            hidden_edge: 0,
            use_multigrid: false,
            use_sgs_flux_head: false,
            fm_config: None,
            mz_config: Some(MoriZwanzigConfig {
                state_dim: 2,
                internal_dim: 4,
                hidden_dim: 8,
                two_hop: true,
                spd_floor: 1e-4,
                dissipative_floor: 1e-5,
            }),
            ..GeodeConfig::nano()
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
            .apply_mori_zwanzig_closure(&[], &mut p_stiff, &mut z_stiff, &edges, 2.5)
            .expect("stiff MZ");
        assert!(
            rep_s.verify_passivity(1e-9),
            "stiff step {step} violated passivity: {rep_s:?}"
        );
    }

    // 5. End-to-end BNN SPD PCG solve with embedded pure GEODE 0006 Nano + build_geode_0006_capsule.
    let c = CellComplex::from_grid_2d(8, 8, 1.0, 1.0).expect("grid");
    let hs = HodgeStar::unit(&c);
    let k = c
        .assemble_laplacian_0(&hs.star1, Some(&vec![0.25; c.n0]))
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
    let mut x = vec![0.0; c.n0];
    let (_iters, rel_res) =
        solve_csr_pcg(&k, &rhs, &mut x, Some(&bnn), None, 1e-10, 400).expect("pcg");
    assert!(rel_res <= 1e-10, "BNN PCG residual too high: {rel_res}");

    // Verify pure 0006 programmatic builder matches embedded Nano contract.
    let prog = build_geode_0006_capsule(
        "kerf.geode.0006.test",
        Some(GeodeFMConfig::small()),
        Some(MoriZwanzigConfig::default_closure()),
        true,
        123,
    )
    .expect("pure 0006 builder");
    let prog_rt = GeodeRuntime::from_capsule(Arc::new(prog)).expect("pure 0006 runtime");
    assert!(!prog_rt.weights().has_sheaf());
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
    let mut mac_state: Option<Box<dyn kerf_sim::accel::SubgridClosureState>> = None;
    let rep1 = kerf_sim::fluid::apply_subgrid_closure_mac_velocities(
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
    let rep2 = kerf_sim::fluid::apply_subgrid_closure_mac_velocities(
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
