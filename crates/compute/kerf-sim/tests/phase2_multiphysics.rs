use std::sync::Arc;

use kerf_geom::sop::{seed_box, seed_grid, voronoi_fracture};
use kerf_oracle::{
    solve_implicit_adjoint, AdjointConfig, BacktrackingGradientOptimizer, EnergyEvaluation,
    MonotoneGuardedOptimizer, OptimizeConfig, OptimizeOutcome, OracleBackendKind, OracleContext,
    OracleDescriptor, OracleResult, PhysicsOptimizer, VariationalEnergy, VariationalState,
};
use kerf_sim::{
    ipc_barrier, step_surface_ipc, CoupledPhsWorld, CouplingPort, FractureSimConfig, FractureWorld,
    IpcConfig, IpcObstacle, PhsRigidBody, PortEndpoint, SurfaceMeshSpec, DEFAULT_STEP_FLICKS,
};

#[test]
fn ipc_barrier_derivatives_match_finite_differences_and_vanish_at_d_hat() {
    let d_hat = 0.05;
    let (b_edge, db_edge, d2b_edge) = ipc_barrier(d_hat, d_hat);
    assert_eq!((b_edge, db_edge, d2b_edge), (0.0, 0.0, 0.0));
    assert!(ipc_barrier(0.0, d_hat).0.is_infinite());

    let eps = 1e-6;
    for d in [0.005, 0.015, 0.03, 0.045] {
        let (b, db, d2b) = ipc_barrier(d, d_hat);
        let (bp, dbp, _) = ipc_barrier(d + eps, d_hat);
        let (bm, dbm, _) = ipc_barrier(d - eps, d_hat);
        assert!(b > 0.0 && db < 0.0 && d2b > 0.0);
        let fd1 = (bp - bm) / (2.0 * eps);
        let fd2 = (dbp - dbm) / (2.0 * eps);
        assert!((db - fd1).abs() < 1e-5, "d={d}: db={db} vs fd1={fd1}");
        assert!((d2b - fd2).abs() < 1e-3, "d={d}: d2b={d2b} vs fd2={fd2}");
    }
}

#[test]
fn ipc_cloth_drop_and_self_collision_remain_strictly_intersection_free() {
    // 2x2 planar cloth sheet elevated above a floor plane y = 0, dropped at high speed.
    let grid = seed_grid(1.0, 1.0, 2, 2).unwrap();
    let tris = grid.triangulate_point_indices();
    let rest: Vec<[f64; 3]> = grid
        .positions
        .iter()
        .map(|p| [p[0], p[1] + 0.15, p[2]])
        .collect();
    let mut spec = SurfaceMeshSpec::try_new(rest.clone(), tris, DEFAULT_STEP_FLICKS).unwrap();
    spec.stretch_stiffness = 80.0;
    spec.bending_stiffness = 1.0;
    spec.gravity = [0.0, -9.81, 0.0];

    let mut state = spec.initial_state();
    // High downward velocity that would tunnel through y=0 in one tick without CCD.
    for v in &mut state.velocities {
        v[1] = -8.0;
    }

    let obstacles = vec![
        IpcObstacle::Plane {
            point: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        },
        IpcObstacle::Sphere {
            center: [0.0, -0.35, 0.0],
            radius: 0.4,
        },
    ];
    let ipc_cfg = IpcConfig {
        d_hat: 0.04,
        kappa: 2.0e3,
        enable_self_collision: true,
        ccd_eta: 0.8,
        ..IpcConfig::default()
    };
    let opt = BacktrackingGradientOptimizer::default();
    let opt_cfg = OptimizeConfig {
        max_iters: 48,
        grad_tol: 1e-5,
        require_monotone_descent: true,
    };
    let ctx = OracleContext::default();

    for tick in 0..25 {
        let (next, outcome) = step_surface_ipc(
            &spec,
            &state,
            1.0 / 60.0,
            &obstacles,
            ipc_cfg,
            &opt,
            &opt_cfg,
            &ctx,
        )
        .unwrap();
        assert!(
            outcome.final_energy <= outcome.initial_energy + 1e-9,
            "tick {tick}: IPC energy must decrease monotonically"
        );
        for (vi, p) in next.positions.iter().enumerate() {
            assert!(
                p[1] > 0.0,
                "tick {tick} vertex {vi} penetrated floor plane: y={}",
                p[1]
            );
            let ds = ((p[0]).powi(2) + (p[1] + 0.35).powi(2) + (p[2]).powi(2)).sqrt() - 0.4;
            assert!(
                ds > 0.0,
                "tick {tick} vertex {vi} penetrated sphere obstacle: d={ds}"
            );
        }
        state = next;
    }

    // Verify MonotoneGuardedOptimizer rejects a tunneling neural proposer via CCD guard!
    struct TunnelingProposer;
    impl PhysicsOptimizer for TunnelingProposer {
        fn descriptor(&self) -> OracleDescriptor {
            OracleDescriptor {
                id: "test.tunnel".to_owned(),
                name: "Tunneling Neural Proposer".to_owned(),
                kind: OracleBackendKind::LocalModel,
                deterministic: true,
                version: "0.0.1".to_owned(),
            }
        }
        fn minimize(
            &self,
            st: &VariationalState,
            _energy: &dyn VariationalEnergy,
            _cfg: &OptimizeConfig,
            _ctx: &OracleContext,
        ) -> OracleResult<OptimizeOutcome> {
            let mut q = st.q.clone();
            // Propose every free vertex teleports below y = -0.5 (through the floor!).
            for i in 0..(q.len() / 3) {
                if st.inv_mass[i * 3] > 0.0 {
                    q[i * 3 + 1] = -0.5;
                }
            }
            Ok(OptimizeOutcome {
                q,
                initial_energy: 0.0,
                final_energy: 0.0,
                grad_norm: 0.0,
                iterations: 1,
                converged: true,
                fallback_used: false,
                source: self.descriptor(),
            })
        }
    }

    let guarded = MonotoneGuardedOptimizer::new(
        Arc::new(TunnelingProposer),
        Arc::new(BacktrackingGradientOptimizer::default()),
    );
    let (safe_next, safe_out) = step_surface_ipc(
        &spec,
        &state,
        1.0 / 60.0,
        &obstacles,
        ipc_cfg,
        &guarded,
        &opt_cfg,
        &ctx,
    )
    .unwrap();
    assert!(
        safe_out.fallback_used,
        "MonotoneGuardedOptimizer must reject tunneling proposer via CCD guard"
    );
    assert!(safe_next.positions.iter().all(|p| p[1] > 0.0));
}

#[test]
fn rbd_fracture_glue_network_holds_cohesively_then_shatters_under_impact() {
    let cube = seed_box([2.0, 2.0, 2.0], [1, 1, 1]).unwrap();
    let sites = vec![
        [-0.5, -0.4, -0.3],
        [0.5, -0.4, -0.3],
        [-0.5, 0.5, -0.2],
        [0.5, 0.5, 0.1],
        [-0.4, -0.2, 0.5],
        [0.4, 0.3, 0.5],
    ];
    let frac = voronoi_fracture(&cube, &sites, "inside").unwrap();

    // 1. High glue strength: total mass matches rho * 8.0 and all bonds stay intact in free fall.
    let cfg_strong = FractureSimConfig {
        density: 1000.0,
        gravity: [0.0, -9.81, 0.0],
        glue_strength: 1.0e6,
        ..Default::default()
    };
    let mut world_strong = FractureWorld::from_fracture_result(&frac, cfg_strong).unwrap();
    let total_mass: f64 = world_strong.pieces.iter().map(|p| p.mass).sum();
    assert!(
        (total_mass - 8000.0).abs() < 1.0,
        "expected mass ~8000, got {total_mass}"
    );
    let initial_bonds = world_strong.intact_bond_count();
    assert!(initial_bonds >= 6);

    for _ in 0..20 {
        world_strong.step();
    }
    assert_eq!(
        world_strong.intact_bond_count(),
        initial_bonds,
        "strong glue must remain intact during free fall"
    );
    assert!(world_strong.break_events.is_empty());

    // 2. Realistic breakable glue + localized high-energy projectile impact -> bonds snap and
    //    shards settle onto floor y = -2.0 without penetrating.
    let cfg_break = FractureSimConfig {
        density: 1000.0,
        gravity: [0.0, -9.81, 0.0],
        glue_strength: 150.0,
        ..Default::default()
    };
    let mut world = FractureWorld::from_fracture_result(&frac, cfg_break).unwrap();
    world.add_plane([0.0, -2.0, 0.0], [0.0, 1.0, 0.0]);
    world.apply_impact_impulse([-0.6, 0.2, 0.0], 1.4, [18_000.0, 4_000.0, 2_000.0]);

    for _ in 0..80 {
        world.step();
    }
    assert!(
        world.intact_bond_count() < initial_bonds,
        "impact must break overstressed glue bonds"
    );
    assert!(!world.break_events.is_empty());
    // All piece centers remain safely above the floor plane y = -2.0.
    for p in &world.pieces {
        assert!(
            p.pose.trans[1] > -2.05,
            "piece {} sank below floor: y={}",
            p.piece_id,
            p.pose.trans[1]
        );
    }
}

#[test]
fn port_hamiltonian_coupler_conserves_energy_exactly_and_enforces_strict_passivity() {
    let grid = seed_grid(1.0, 1.0, 2, 2).unwrap();
    let tris = grid.triangulate_point_indices();
    let mut spec =
        SurfaceMeshSpec::try_new(grid.positions.clone(), tris, DEFAULT_STEP_FLICKS).unwrap();
    spec.stretch_stiffness = 120.0;
    spec.bending_stiffness = 5.0;
    // Pin one corner vertex so the cloth is anchored in space.
    spec.pinned[0] = true;

    let surface_state = spec.initial_state();
    // Attach a heavy dynamic rigid body to vertex 8 (opposite corner) via a stiff Dirac port.
    let attach_v = grid.point_count() - 1;
    let body_pos = [
        grid.positions[attach_v][0],
        grid.positions[attach_v][1] + 0.5,
        grid.positions[attach_v][2],
    ];
    let body = PhsRigidBody {
        position: body_pos,
        velocity: [0.0, 2.5, 0.8],
        mass: 2.0,
        damping: 0.0,
    };
    let port = CouplingPort {
        a: PortEndpoint::RigidBody(0),
        b: PortEndpoint::SurfaceVertex(attach_v),
        rest_offset: [0.0, 0.5, 0.0],
        stiffness: 500.0,
        damping: 0.0,
    };

    // Case A: zero damping, zero gravity -> EXACT discrete Hamiltonian conservation across 40 ticks!
    let mut conservative =
        CoupledPhsWorld::new(vec![body], spec.clone(), surface_state.clone(), vec![port]).unwrap();
    let (h0, _, _, _) = conservative.hamiltonian().unwrap();
    assert!(h0 > 5.0);
    let mut max_surface_h = 0.0f64;

    for tick in 0..40 {
        let rep = conservative.step(1.0 / 60.0, 256, 1e-12).unwrap();
        assert!(rep.converged, "tick {tick} CG did not converge");
        assert!(
            rep.balance_residual < 1e-9,
            "tick {tick}: discrete energy balance residual {} too large",
            rep.balance_residual
        );
        assert!(
            (rep.h_after - h0).abs() < 1e-8,
            "tick {tick}: Hamiltonian drifted from {h0} to {}",
            rep.h_after
        );
        max_surface_h = max_surface_h.max(rep.h_surface_after);
    }
    assert!(
        max_surface_h > 0.2,
        "energy must actively transfer across the Dirac port from rigid body to DEC surface"
    );

    // Case B: positive Rayleigh damping -> STRICT unconditional passivity H_{n+1} <= H_n!
    let damped_body = PhsRigidBody {
        damping: 2.0,
        ..body
    };
    let damped_port = CouplingPort {
        damping: 3.0,
        ..port
    };
    let mut passive =
        CoupledPhsWorld::new(vec![damped_body], spec, surface_state, vec![damped_port]).unwrap();
    passive.surface_rayleigh_damping = 1.0;

    for tick in 0..40 {
        let rep = passive.step(1.0 / 60.0, 256, 1e-12).unwrap();
        assert!(rep.converged);
        assert!(rep.dissipated >= 0.0);
        assert!(
            rep.h_after <= rep.h_before + 1e-10,
            "tick {tick}: passive system gained energy ({} -> {})",
            rep.h_before,
            rep.h_after
        );
        assert!(
            rep.balance_residual < 1e-9,
            "tick {tick}: dissipative energy balance residual {}",
            rep.balance_residual
        );
    }
    let (h_end, _, _, _) = passive.hamiltonian().unwrap();
    assert!(
        h_end < h0 * 0.7,
        "damping must dissipate energy smoothly: h0={h0}, h_end={h_end}"
    );
}

#[test]
fn ift_solver_agnostic_adjoint_matches_finite_differences_on_nonlinear_equilibrium() {
    // Nonlinear anharmonic potential:
    // E(q; k, target) = 0.5 * sum_i k * (q_i - target_i)^2 + 0.25 * sum_i (q_i - target_i)^4
    //                 + 0.5 * 3.0 * (q_0 - q_1)^2
    // Notice q_0 and q_1 are coupled and nonlinear!
    struct AnharmonicEnergy {
        k: f64,
        target: [f64; 2],
    }

    impl VariationalEnergy for AnharmonicEnergy {
        fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
            let d0 = q[0] - self.target[0];
            let d1 = q[1] - self.target[1];
            let c01 = q[0] - q[1];
            let energy = 0.5 * self.k * (d0 * d0 + d1 * d1)
                + 0.25 * (d0.powi(4) + d1.powi(4))
                + 0.5 * 3.0 * c01 * c01;
            let g0 = self.k * d0 + d0.powi(3) + 3.0 * c01;
            let g1 = self.k * d1 + d1.powi(3) - 3.0 * c01;
            EnergyEvaluation {
                energy,
                residual_grad: vec![g0, g1],
            }
        }
    }

    let solve_eq = |k: f64, target: [f64; 2]| -> Vec<f64> {
        let energy = AnharmonicEnergy { k, target };
        let state = VariationalState {
            q: vec![0.0, 0.0],
            q_tilde: vec![0.0, 0.0],
            inv_mass: vec![1.0, 1.0],
            dt: 1.0,
        };
        let opt = BacktrackingGradientOptimizer::default();
        let cfg = OptimizeConfig {
            max_iters: 256,
            grad_tol: 1e-7,
            require_monotone_descent: true,
        };
        let out = opt
            .minimize(&state, &energy, &cfg, &OracleContext::default())
            .unwrap();
        assert!(out.converged, "grad_norm={}", out.grad_norm);
        out.q
    };

    let k = 4.0;
    let target = [1.2, -0.5];
    let q_star = solve_eq(k, target);
    let energy = AnharmonicEnergy { k, target };

    // Downstream loss L(q*) = 0.5 * ((q0 - 2.0)^2 + (q1 + 1.0)^2)
    let loss = |q: &[f64]| 0.5 * ((q[0] - 2.0).powi(2) + (q[1] + 1.0).powi(2));
    let dloss_dq = vec![q_star[0] - 2.0, q_star[1] + 1.0];

    // Mixed partial derivatives d(grad E) / d(theta) for theta = [k, target_0, target_1]:
    let dgrad_dk = vec![q_star[0] - target[0], q_star[1] - target[1]];
    let dgrad_dt0 = vec![-(k + 3.0 * (q_star[0] - target[0]).powi(2)), 0.0];
    let dgrad_dt1 = vec![0.0, -(k + 3.0 * (q_star[1] - target[1]).powi(2))];

    let adj = solve_implicit_adjoint(
        &[1.0, 1.0],
        &energy,
        &q_star,
        &dloss_dq,
        &[dgrad_dk, dgrad_dt0, dgrad_dt1],
        &AdjointConfig::default(),
    )
    .unwrap();
    assert!(adj.converged);

    let eps = 1e-5;
    let fd_k = (loss(&solve_eq(k + eps, target)) - loss(&solve_eq(k - eps, target))) / (2.0 * eps);
    let fd_t0 = (loss(&solve_eq(k, [target[0] + eps, target[1]]))
        - loss(&solve_eq(k, [target[0] - eps, target[1]])))
        / (2.0 * eps);
    let fd_t1 = (loss(&solve_eq(k, [target[0], target[1] + eps]))
        - loss(&solve_eq(k, [target[0], target[1] - eps])))
        / (2.0 * eps);

    assert!(
        (adj.param_grad[0] - fd_k).abs() < 1e-5,
        "dL/dk: IFT={} vs FD={fd_k}",
        adj.param_grad[0]
    );
    assert!(
        (adj.param_grad[1] - fd_t0).abs() < 1e-5,
        "dL/dt0: IFT={} vs FD={fd_t0}",
        adj.param_grad[1]
    );
    assert!(
        (adj.param_grad[2] - fd_t1).abs() < 1e-5,
        "dL/dt1: IFT={} vs FD={fd_t1}",
        adj.param_grad[2]
    );
}
