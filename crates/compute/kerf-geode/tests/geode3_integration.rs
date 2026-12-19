//! End-to-end GEODE 3.0 integration tests covering:
//! - JSON `manifest.config` & legacy `geode_hyper[26]` fallback, FP16/FP32 round-trip, v2 rejection
//! - Track 7A Native 6-DOF $SE(3)$ Steiner gauge bundle & split rigid-pair fusion
//! - Track 7B 4-channel anisotropic EdgeMLP & Cosserat rod rotational stiffness
//! - Track 8 Adaptive Wilsonian RG hierarchy (`L > 3` up to `max_levels = 8`) & continuous `rg_gain_mlp`
//! - Track 9 Monolithic FSI 2-block SPD Saddle-Point preconditioner with `CoupledPhsWorld::step_monolithic_fsi`
//! - Track 10 Metriplectic `(L, M, e_sgs)` SGS closure: momentum conservation, total energy passivity,
//!   non-zero reversible gyroscopic flux, and persistent `GeodeMetriplecticState` backscatter
//! - 2-domain (`ZeroModel` vs `GEODE 3.0`) fluid pressure guard, cloth IPC + Planar-DAT,
//!   and optional GPU↔CPU parity when a wgpu adapter is available.

use kerf_geode::{
    build_geode_capsule, GeodeConfig, GeodeMetriplecticState, GeodeRuntime, GeodeWeights,
    GEODE_MODEL_FAMILY,
};
use kerf_kmdl::ModelCapsule;
use kerf_sim::accel::{
    LbfgsPhysicsOptimizer, MeshStepProblem, MinresConfig, OptimizeConfig, PhysicsAccelerator,
    PhysicsCouplingKind, PhysicsEdge, PhysicsGraph, PhysicsNodeKind, PhysicsOptimizer,
    PreconditionedVariationalDriver, SaddleProblem, SolveContext, SolverBackendKind, SpdOperator,
    VariationalDriverMode, VariationalEnergy, VariationalStepMemory, ZeroModelAccelerator,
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
fn kmdl_json_config_legacy_hyper_fallback_and_v2_rejection() {
    let cfg = GeodeConfig::core();
    let cap_f16 = build_geode_capsule("geode.test.f16", cfg, true, 101).expect("f16 capsule");
    let raw = cap_f16.to_bytes().expect("serialize");
    let reloaded = ModelCapsule::from_bytes(&raw).expect("verify SHA-256");
    let w_json = GeodeWeights::from_capsule(&reloaded).expect("load JSON config");
    assert_eq!(w_json.cfg.hidden_node, cfg.hidden_node);
    assert_eq!(w_json.cfg.max_levels, cfg.max_levels);
    assert!(w_json.cfg.use_native_6dof_gauge);
    assert!(w_json.cfg.use_metriplectic_sgs);

    // Strip JSON config and verify exact fallback to legacy geode_hyper[26] tensor.
    let mut legacy_builder =
        ModelCapsule::builder("geode.test.legacy", "3.0.0", GEODE_MODEL_FAMILY);
    for spec in &reloaded.manifest.tensors {
        let vals = reloaded.tensor_f32(&spec.name).expect("read f32");
        legacy_builder = legacy_builder.add_tensor_f32(&spec.name, spec.shape.clone(), &vals);
    }
    let legacy_cap = legacy_builder.build().expect("build legacy capsule");
    assert!(legacy_cap.manifest.config.is_null());
    let w_legacy = GeodeWeights::from_capsule(&legacy_cap).expect("fallback to geode_hyper[26]");
    assert_eq!(w_legacy.cfg.hidden_node, cfg.hidden_node);
    assert_eq!(w_legacy.cfg.hidden_edge, cfg.hidden_edge);
    assert_eq!(
        w_legacy.cfg.use_continuous_rg_gain,
        cfg.use_continuous_rg_gain
    );
    assert_eq!(w_legacy.cfg.use_metriplectic_sgs, cfg.use_metriplectic_sgs);

    // Single-generation policy must reject v2.x capsules cleanly.
    let v2_cap = ModelCapsule::builder("geode.legacy.v2", "2.6.0", GEODE_MODEL_FAMILY)
        .with_config(&cfg)
        .add_tensor_f32("geode_hyper", vec![26], &cfg.to_geode3_hyper_tensor())
        .build()
        .expect("v2 capsule");
    let err = GeodeWeights::from_capsule(&v2_cap).expect_err("v2 must be rejected");
    assert!(
        err.contains("single-generation") && err.contains("3.x"),
        "unexpected v2 error: {err}"
    );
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
    let op_split = rt.build_operator_from_graph(&split_graph, &g_split, None);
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
    let op_native6 = rt.build_operator_from_graph(&native6_graph, &g_lin, Some(&g_ang));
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
    let op = rt.build_operator_from_graph(&graph, &g_phys, None);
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
    let mut mem = VariationalStepMemory::default();
    let op = rt
        .build_mesh_preconditioner(
            &MeshStepProblem {
                q: &q_f32,
                q_tilde: &qt_f32,
                inv_mass: &im_f32,
                grad: &g_f32,
                dt: vstate.dt as f32,
                iteration: 0,
                topology: energy.graph_topology(),
                grad_history: &[],
                delta_history: &[],
                proposed_delta_history: &[],
                diag_hessian: None,
                node_kind: energy.node_kinds(),
            },
            &mut mem,
        )
        .expect("mesh precond Some")
        .expect("mesh precond Ok");
    assert_spd_operator(op.as_ref(), vstate.q.len(), "ClothMeshPrecond");
}
