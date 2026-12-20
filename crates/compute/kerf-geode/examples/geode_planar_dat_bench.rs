//! GEODE Suite C architectural benchmark & runtime verification harness.
//!
//! Loads a real `.kmdl` capsule from `KERF_GEODE_KMDL` (or falls back to a deterministic
//! pure-Rust baseline capsule when unset) and measures every Kerf GEODE architectural path:
//! - C-1: Capsule budget, SHA-256 verification, hot-swap latency, exact SPD symmetry, and $O(3)$
//!   equivariance on the loaded weights.
//! - C-2: Multi-layer colliding `IpcCloth` across $10^4\times$ stiffness (`10 -> 1e5`):
//!   L-BFGS vs GEODE P-LBFGS vs GEODE DirectStep (with Planar-DAT + CCD guards).
//! - C-3: `CoupledPhsWorld` (Rigid + DEC Cloth Dirac coupling): Jacobi-PCG vs GEODE SPD-PCG.
//! - C-4: `FractureWorld` static structural equilibrium: 6×6 Block-Jacobi vs GEODE SPD-PCG.
//! - C-5: IFT Adjoint PCG (`solve_implicit_adjoint_preconditioned`): unpreconditioned CG vs GEODE.
//! - C-6: `WorldArena` mixed multiphysics Sheaf graph (`to_geode_sheaf_graph` + SPD operator).
//! - C-7: Adversarial `.kmdl` capsule & deterministic Lyapunov fallback safety check.

use std::sync::Arc;
use std::time::Instant;

use kerf_geode::{build_geode_capsule, GeodeConfig, GeodeRuntime};
use kerf_geom::lie::{Quat, Se3};
use kerf_kmdl::ModelCapsule;
use kerf_model::time::FLICKS_PER_SECOND;
use kerf_sim::accel::{
    solve_implicit_adjoint, solve_implicit_adjoint_preconditioned, AdjointConfig,
    LbfgsPhysicsOptimizer, MeshStepProblem, OptimizeConfig, PhysicsAccelerator,
    PhysicsCouplingKind, PhysicsEdge, PhysicsGraph, PhysicsOptimizer,
    PreconditionedVariationalDriver, SolveContext, SpdOperator, VariationalDriverMode,
    VariationalEnergy, VariationalStepMemory,
};
use kerf_sim::arena::{ArenaEventKind, ArenaImpulseEvent, WorldArena};
use kerf_sim::coupling::CoupledMultiphysicsWorld;
use kerf_sim::fracture::{FracturePiece, FractureSimConfig, FractureWorld, GlueBond};
use kerf_sim::ipc::{
    build_surface_ipc_problem, IpcConfig, IpcObstacle, PlanarDatConfig, PlanarDatFilter,
};
use kerf_sim::port_hamiltonian::{CoupledPhsWorld, CouplingPort, PhsRigidBody, PortEndpoint};
use kerf_sim::surface::SurfaceMeshSpec;
use kerf_sim::world::DEFAULT_STEP_FLICKS;
use kerf_sim::{CosseratRod, CosseratRodConfig, RigidBody};

fn load_or_build_capsule() -> (ModelCapsule, String) {
    if let Ok(path) = std::env::var("KERF_GEODE_KMDL")
        && !path.is_empty()
        && !path.eq_ignore_ascii_case("off")
        && path != "0"
    {
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("failed reading KERF_GEODE_KMDL={path}: {e}"));
        let cap = ModelCapsule::from_bytes(&bytes)
            .unwrap_or_else(|e| panic!("failed validating KERF_GEODE_KMDL={path}: {e}"));
        return (cap, format!("file:{path}"));
    }
    let cap = build_geode_capsule("kerf.geode.core", GeodeConfig::core(), true, 42)
        .expect("GEODE 0002 FP16 capsule");
    (cap, "synthetic:GeodeConfig::core(seed=42)".to_owned())
}

fn build_two_layer_cloth(grid_n: usize, stretch_k: f64) -> (SurfaceMeshSpec, Vec<[u32; 3]>) {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let span = 0.6;
    let step = span / (grid_n as f64);
    let verts_per_layer = (grid_n + 1) * (grid_n + 1);
    for (layer, y0) in [0.028f64, 0.062f64].into_iter().enumerate() {
        let base = (layer * verts_per_layer) as u32;
        for iz in 0..=grid_n {
            for ix in 0..=grid_n {
                pos.push([ix as f64 * step, y0, iz as f64 * step]);
            }
        }
        let stride = (grid_n + 1) as u32;
        for iz in 0..grid_n as u32 {
            for ix in 0..grid_n as u32 {
                let a = base + iz * stride + ix;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                tris.push([a, b, c]);
                tris.push([b, d, c]);
            }
        }
    }
    let mut spec =
        SurfaceMeshSpec::try_new(pos, tris.clone(), DEFAULT_STEP_FLICKS).expect("cloth spec");
    spec.stretch_stiffness = stretch_k;
    spec.bending_stiffness = 0.0;
    spec.gravity = [0.0, -9.81, 0.0];
    spec.pinned[0] = true;
    spec.pinned[grid_n] = true;
    (spec, tris)
}

fn build_stiff_coupled_phs(side: usize, stretch_k: f64, port_k: f64) -> CoupledPhsWorld {
    let spacing = 0.2f64;
    let mut rest = Vec::with_capacity(side * side);
    for r in 0..side {
        for c in 0..side {
            rest.push([c as f64 * spacing, 0.0, r as f64 * spacing]);
        }
    }
    let mut tris = Vec::new();
    for r in 0..side - 1 {
        for c in 0..side - 1 {
            let a = (r * side + c) as u32;
            let b = a + 1;
            let d = a + side as u32;
            let e = d + 1;
            tris.push([a, b, e]);
            tris.push([a, e, d]);
        }
    }
    let mut spec = SurfaceMeshSpec::try_new(rest.clone(), tris, DEFAULT_STEP_FLICKS).unwrap();
    spec.stretch_stiffness = stretch_k;
    spec.bending_stiffness = 0.0;
    spec.area_density = 1.0;
    spec.gravity = [0.0; 3];
    spec.pinned[0] = true;

    let mut state = spec.initial_state();
    for (i, v) in state.velocities.iter_mut().enumerate() {
        if !spec.pinned[i] {
            *v = [0.0, -0.5 * ((i as f64) * 0.3).sin(), 0.2];
        }
    }
    let p0 = (side / 3) * side + (side / 3);
    let p1 = (2 * side / 3) * side + (2 * side / 3);
    let bodies = vec![
        PhsRigidBody {
            position: [rest[p0][0], 0.3, rest[p0][2]],
            velocity: [0.2, -0.8, 0.1],
            mass: 2.0,
            damping: 0.0,
        },
        PhsRigidBody {
            position: [rest[p1][0], 0.3, rest[p1][2]],
            velocity: [-0.3, 0.6, -0.2],
            mass: 1.5,
            damping: 0.0,
        },
    ];
    let sub3 = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let ports = vec![
        CouplingPort {
            a: PortEndpoint::RigidBody(0),
            b: PortEndpoint::SurfaceVertex(p0),
            rest_offset: sub3(bodies[0].position, rest[p0]),
            stiffness: port_k,
            damping: 0.0,
        },
        CouplingPort {
            a: PortEndpoint::RigidBody(1),
            b: PortEndpoint::SurfaceVertex(p1),
            rest_offset: sub3(bodies[1].position, rest[p1]),
            stiffness: port_k,
            damping: 0.0,
        },
    ];
    CoupledPhsWorld::new(bodies, spec, state, ports).unwrap()
}

fn build_cantilever_bracket(n: usize) -> FractureWorld {
    let (side, density) = (0.2, 2400.0);
    let mass = density * side * side * side;
    let inv_inertia = 6.0 / (mass * side * side);
    let half = side / 2.0;
    let pieces = (0..n)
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
    let mut config = FractureSimConfig {
        density,
        ..Default::default()
    };
    let area = side * side;
    let hanging = (n - 1) as f64;
    let shear = hanging * mass * -config.gravity[1];
    let moment = shear * hanging * half;
    let radius = (area / std::f64::consts::PI).sqrt();
    let stress = shear / area + 4.0 * moment / (area * radius);
    let dt = DEFAULT_STEP_FLICKS as f64 / FLICKS_PER_SECOND as f64;
    config.glue_strength = 2.0 * stress * dt;
    let bonds = (1..n)
        .map(|k| GlueBond {
            body_a: k - 1,
            body_b: k,
            piece_a: k as i64 - 1,
            piece_b: k as i64,
            local_anchor_a: [half, 0.0, 0.0],
            local_anchor_b: [-half, 0.0, 0.0],
            rest_rel_rot: Quat::IDENTITY,
            contact_area: area,
            break_impulse: config.glue_strength * area,
            intact: true,
        })
        .collect();
    FractureWorld::from_parts(config, pieces, bonds)
}

fn mat3_mul_v(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

fn main() {
    println!("=== [C-1] .kmdl GEODE 0002 Capsule Budget, Hot-Swap & Invariants ===");
    let t0 = Instant::now();
    let (cap, source) = load_or_build_capsule();
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let slab_kb = cap.slab_bytes().len() as f64 / 1024.0;
    let bytes = cap.to_bytes().expect("serialize kmdl");
    let t1 = Instant::now();
    let reloaded = ModelCapsule::from_bytes(&bytes).expect("verify SHA-256");
    let raw_slot = Arc::new(GeodeRuntime::from_capsule(Arc::new(reloaded)).expect("GeodeRuntime"));
    let swap_ms = t1.elapsed().as_secs_f64() * 1e3;
    let h = raw_slot.config();
    println!(
        "  source={source}\n  id={} ver={} params={} | slab={:.1} KB (file={:.1} KB) | cfg=(hn={}, he={}, dm={}, L_max={}, poly={}, phi={})\n  load={:.2} ms | SHA-256 verify + hot-swap={:.3} ms",
        cap.manifest.model_id,
        cap.manifest.version,
        cap.manifest
            .metadata
            .get("params")
            .map(String::as_str)
            .unwrap_or("?"),
        slab_kb,
        bytes.len() as f64 / 1024.0,
        h.hidden_node,
        h.hidden_edge,
        h.mem_dim,
        h.max_levels,
        h.coarse_poly_order,
        h.use_phi_gating,
        load_ms,
        swap_ms,
    );

    let geode_slot: Arc<dyn PhysicsAccelerator> = Arc::clone(&raw_slot) as _;

    println!(
        "\n=== [C-2] Multi-Layer Colliding Cloth across 10^4x Stiffness (L-BFGS vs GEODE P-LBFGS vs Direct) ==="
    );
    let obs = vec![IpcObstacle::Plane {
        point: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
    }];
    let ipc_cfg = IpcConfig {
        d_hat: 0.02,
        kappa: 350.0,
        enable_self_collision: true,
        ccd_eta: 0.85,
        ..IpcConfig::default()
    };
    let opt_cfg = OptimizeConfig {
        max_iters: 40,
        grad_tol: 1e-4,
        require_monotone_descent: true,
    };
    let ctx = SolveContext::default();
    let lbfgs = LbfgsPhysicsOptimizer::default();

    for &(grid_n, label) in &[(4usize, "4x4x2 (50v)"), (10usize, "10x10x2 (242v)")] {
        println!("  -- Mesh {label} --");
        for &stretch_k in &[10.0f64, 1.0e3, 1.0e5] {
            let (spec, tris) = build_two_layer_cloth(grid_n, stretch_k);
            let state = spec.initial_state();
            let (vstate, energy) =
                build_surface_ipc_problem(&spec, &state, spec.dt_seconds(), obs.clone(), ipc_cfg)
                    .expect("ipc problem");

            let t_lb = Instant::now();
            let lb_out = lbfgs
                .minimize(&vstate, &energy, &opt_cfg, &ctx)
                .expect("lbfgs");
            let lb_ms = t_lb.elapsed().as_secs_f64() * 1e3;

            let filter_pl = Arc::new(PlanarDatFilter::new(
                tris.clone(),
                obs.clone(),
                &vstate.inv_mass,
                PlanarDatConfig::default(),
            ));
            let drv_pl = PreconditionedVariationalDriver::with_default_fallback(
                Arc::clone(&geode_slot),
                Some(filter_pl),
            );
            let t_pl = Instant::now();
            let pl_out = drv_pl
                .minimize(&vstate, &energy, &opt_cfg, &ctx)
                .expect("geode plbfgs");
            let pl_ms = t_pl.elapsed().as_secs_f64() * 1e3;

            let filter_dir = Arc::new(PlanarDatFilter::new(
                tris,
                obs.clone(),
                &vstate.inv_mass,
                PlanarDatConfig::default(),
            ));
            let drv_dir = PreconditionedVariationalDriver::with_default_fallback(
                Arc::clone(&geode_slot),
                Some(filter_dir),
            )
            .with_mode(VariationalDriverMode::DirectStep);
            let t_dir = Instant::now();
            let dir_out = drv_dir
                .minimize(&vstate, &energy, &opt_cfg, &ctx)
                .expect("geode direct");
            let dir_ms = t_dir.elapsed().as_secs_f64() * 1e3;

            let count_pens = |q: &[f64]| {
                let nv = q.len() / 3;
                let half = nv / 2;
                let min_y = (0..nv).map(|v| q[v * 3 + 1]).fold(f64::INFINITY, f64::min);
                let lower_max = (0..half)
                    .map(|v| q[v * 3 + 1])
                    .fold(f64::NEG_INFINITY, f64::max);
                let upper_min = (half..nv)
                    .map(|v| q[v * 3 + 1])
                    .fold(f64::INFINITY, f64::min);
                usize::from(min_y <= 0.0) + usize::from(upper_min <= lower_max)
            };

            println!(
                "  k={stretch_k:>7.0} | L-BFGS: {:>6.2}ms ({:>2}it E={:.4} cvg={}) | P-LBFGS: {:>6.2}ms ({:>2}it E={:.4} cvg={} fb={} pen={}) | Direct: {:>6.2}ms ({:>2}it E={:.4} cvg={} fb={} pen={})",
                lb_ms,
                lb_out.iterations,
                lb_out.final_energy,
                lb_out.converged,
                pl_ms,
                pl_out.iterations,
                pl_out.final_energy,
                pl_out.converged,
                pl_out.fallback_used,
                count_pens(&pl_out.q),
                dir_ms,
                dir_out.iterations,
                dir_out.final_energy,
                dir_out.converged,
                dir_out.fallback_used,
                count_pens(&dir_out.q),
            );
        }
    }

    println!("\n=== [C-3] CoupledPhsWorld (Rigid + DEC Cloth Dirac Coupling): Jacobi-PCG vs GEODE SPD-PCG ===");
    for &(side, stretch_k, port_k) in &[
        (6usize, 1.0e4, 1.0e5),
        (10usize, 1.0e4, 1.0e6),
        (14usize, 1.0e5, 1.0e6),
    ] {
        let dt = 1.0 / 60.0;
        let mut w_jac = build_stiff_coupled_phs(side, stretch_k, port_k);
        let mut w_geo = w_jac.clone();

        let t_j = Instant::now();
        let rep_j = w_jac.step(dt, 400, 1e-12).expect("phs jacobi");
        let j_ms = t_j.elapsed().as_secs_f64() * 1e3;

        let t_build = Instant::now();
        let graph = w_geo.build_physics_graph(dt);
        let g_zero = vec![[0.0f32; 3]; graph.num_nodes];
        let op = raw_slot.build_operator_from_graph(&graph, &g_zero, None);
        let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

        let t_g = Instant::now();
        let rep_g = w_geo
            .step_with_preconditioner(dt, 400, 1e-12, Some(&op))
            .expect("phs geode");
        let g_ms = t_g.elapsed().as_secs_f64() * 1e3;

        println!(
            "  side={side:>2} ({:>3} nodes) k_s={stretch_k:.0e} k_p={port_k:.0e} | Jacobi: {:>3}it {:>6.2}ms (|dH|={:.1e}) | GEODE: {:>3}it {:>6.2}ms (+build {:.2}ms, |dH|={:.1e}, iter_ratio={:.2}x)",
            graph.num_nodes,
            rep_j.cg_iters,
            j_ms,
            rep_j.balance_residual,
            rep_g.cg_iters,
            g_ms,
            build_ms,
            rep_g.balance_residual,
            rep_j.cg_iters as f64 / rep_g.cg_iters.max(1) as f64,
        );
    }

    println!("\n=== [C-4] FractureWorld Static Equilibrium: 6x6 Block-Jacobi vs GEODE SPD-PCG ===");
    for &n_shards in &[6usize, 12, 24, 48] {
        let mut w_bj = build_cantilever_bracket(n_shards);
        let mut w_geo = w_bj.clone();

        let t_bj = Instant::now();
        let rep_bj = w_bj.solve_static_equilibrium();
        let bj_ms = t_bj.elapsed().as_secs_f64() * 1e3;

        let builder = |graph: &PhysicsGraph, g_phys: &[[f32; 3]]| -> Option<Box<dyn SpdOperator>> {
            Some(Box::new(
                raw_slot.build_operator_from_graph(graph, g_phys, None),
            ))
        };
        let t_g = Instant::now();
        let rep_g = w_geo.solve_static_equilibrium_with_preconditioner(Some(&builder));
        let g_ms = t_g.elapsed().as_secs_f64() * 1e3;
        let stress_diff = (rep_g.max_stress_ratio - rep_bj.max_stress_ratio).abs();

        println!(
            "  shards={n_shards:>2} | Block-Jacobi: {:>4}it {:>6.2}ms (unres={}) | GEODE: {:>4}it {:>6.2}ms (unres={}, |d_stress|={:.2e}, iter_ratio={:.2}x)",
            rep_bj.pcg_iterations,
            bj_ms,
            rep_bj.unresolved_clusters,
            rep_g.pcg_iterations,
            g_ms,
            rep_g.unresolved_clusters,
            stress_diff,
            rep_bj.pcg_iterations as f64 / rep_g.pcg_iterations.max(1) as f64,
        );
    }

    println!("\n=== [C-5] IFT Adjoint PCG: Unpreconditioned CG vs GEODE SPD-PCG ===");
    for &(grid_n, stretch_k) in &[(6usize, 1.0e3), (8usize, 1.0e5)] {
        let (spec, _) = build_two_layer_cloth(grid_n, stretch_k);
        let state = spec.initial_state();
        let (vstate, energy) =
            build_surface_ipc_problem(&spec, &state, spec.dt_seconds(), obs.clone(), ipc_cfg)
                .expect("ipc");
        let q_star = vstate.q.clone();
        let d = q_star.len();
        let dloss_dq: Vec<f64> = (0..d)
            .map(|i| {
                if vstate.inv_mass[i] > 0.0 {
                    ((i as f64) * 0.37).sin()
                } else {
                    0.0
                }
            })
            .collect();
        let dgrad_dtheta = vec![dloss_dq.clone()];
        let adj_cfg = AdjointConfig {
            max_cg_iters: 200,
            cg_tol: 1e-6,
            ..AdjointConfig::default()
        };

        let t_cg = Instant::now();
        let adj_cg = solve_implicit_adjoint(
            &vstate.inv_mass,
            &energy,
            &q_star,
            &dloss_dq,
            &dgrad_dtheta,
            &adj_cfg,
        )
        .expect("adj cg");
        let cg_ms = t_cg.elapsed().as_secs_f64() * 1e3;

        let t_op = Instant::now();
        let q_f32: Vec<f32> = q_star.iter().map(|&v| v as f32).collect();
        let qt_f32: Vec<f32> = vstate.q_tilde.iter().map(|&v| v as f32).collect();
        let im_f32: Vec<f32> = vstate.inv_mass.iter().map(|&v| v as f32).collect();
        let g_f32: Vec<f32> = dloss_dq.iter().map(|&v| v as f32).collect();
        let h_f32: Option<Vec<f32>> = energy
            .diagonal_hessian(&q_star)
            .map(|hv| hv.into_iter().map(|v| v as f32).collect());
        let inp = MeshStepProblem {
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
            diag_hessian: h_f32.as_deref(),
            node_kind: energy.node_kinds(),
        };
        let mut mem = VariationalStepMemory::default();
        let op = raw_slot
            .build_mesh_preconditioner(&inp, &mut mem)
            .expect("geode adj hook")
            .expect("geode adj op");
        let op_ms = t_op.elapsed().as_secs_f64() * 1e3;

        let t_pcg = Instant::now();
        let adj_pcg = solve_implicit_adjoint_preconditioned(
            &vstate.inv_mass,
            &energy,
            &q_star,
            &dloss_dq,
            &dgrad_dtheta,
            &adj_cfg,
            Some(op.as_ref()),
        )
        .expect("adj pcg");
        let pcg_ms = t_pcg.elapsed().as_secs_f64() * 1e3;

        let g_rel = (adj_pcg.param_grad[0] - adj_cg.param_grad[0]).abs()
            / adj_cg.param_grad[0].abs().max(1e-12);
        println!(
            "  cloth {grid_n}x{grid_n}x2 ({}v) k={stretch_k:.0e} | CG: {:>3}it {:>6.2}ms (cvg={}) | GEODE-PCG: {:>3}it {:>6.2}ms (+op {:.2}ms, cvg={}, grad_rel_err={:.2e}, iter_ratio={:.2}x)",
            d / 3,
            adj_cg.cg_iters,
            cg_ms,
            adj_cg.converged,
            adj_pcg.cg_iters,
            pcg_ms,
            op_ms,
            adj_pcg.converged,
            g_rel,
            adj_cg.cg_iters as f64 / adj_pcg.cg_iters.max(1) as f64,
        );
    }

    println!("\n=== [C-6] WorldArena Mixed-Stalk Graph: SPD Symmetry, Positivity & O(3) Equivariance ===");
    let mut coupled = CoupledMultiphysicsWorld::default();
    for b in 0..8usize {
        let mut rb = RigidBody::dynamic_box(
            [b as f64 * 0.4, 0.5, 0.0],
            [0.1, -0.2, 0.0],
            [0.2, 0.15, 0.1],
            2.0,
        );
        rb.pose.rot = Quat::from_axis_angle([0.3, 0.8, 0.5], b as f64 * 0.4).normalized();
        coupled.rigid_bodies.push(rb);
    }
    let (ar_cloth, _) = build_two_layer_cloth(3, 800.0);
    let ar_cloth_state = ar_cloth.initial_state();
    coupled.cloth = Some((ar_cloth, ar_cloth_state));
    coupled.rods.push(CosseratRod::straight(
        [0.0, 1.2, 0.0],
        [0.8, 1.2, 0.0],
        8,
        CosseratRodConfig::default(),
    ));
    let mut arena = WorldArena::new();
    arena.sync_from_coupled(&coupled, 1.0 / 60.0, 1, 1.0 / 60.0);
    let eid0 = arena.bodies.flags_owner[0][1];
    let eid1 = arena.bodies.flags_owner[1][1];
    arena.obs_out.push(ArenaImpulseEvent {
        time_sec: 1.0 / 60.0,
        pos: [0.2, 0.5, 0.0],
        normal: [1.0, 0.0, 0.0],
        impulse_ns: 15.0,
        body_a: eid0,
        body_b: eid1,
        material_tag: 0,
        kind: ArenaEventKind::RigidContact,
    });
    let base_sim = (arena.bodies.len() * 2) as u32;
    let mut extra_edges = Vec::new();
    for i in 0..23u32 {
        extra_edges.push(PhysicsEdge::new(
            [base_sim + i, base_sim + i + 1],
            500.0,
            0.2,
            [1.0, 0.0, 0.0],
            0.02,
            PhysicsCouplingKind::Coupling,
            0.5,
        ));
    }
    let (graph, _) = arena.to_geode_sheaf_graph(&extra_edges);
    let n = graph.num_nodes;
    let g_phys: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            [
                ((i as f32) * 0.7).sin(),
                ((i as f32) * 1.1).cos(),
                ((i as f32) * 0.5).sin(),
            ]
        })
        .collect();
    let t_ar = Instant::now();
    let op_ar = raw_slot.build_operator_from_graph(&graph, &g_phys, None);
    let ar_build_us = t_ar.elapsed().as_secs_f64() * 1e6;

    let u: Vec<f64> = (0..n * 3).map(|i| ((i as f64) * 0.31).sin()).collect();
    let v: Vec<f64> = (0..n * 3).map(|i| ((i as f64) * 0.53).cos()).collect();
    let mut pu = vec![0.0; n * 3];
    let mut pv = vec![0.0; n * 3];
    let t_ap = Instant::now();
    op_ar.apply_spd(&u, &mut pu).unwrap();
    let ar_apply_us = t_ap.elapsed().as_secs_f64() * 1e6;
    op_ar.apply_spd(&v, &mut pv).unwrap();
    let u_pv: f64 = u.iter().zip(&pv).map(|(a, b)| a * b).sum();
    let v_pu: f64 = v.iter().zip(&pu).map(|(a, b)| a * b).sum();
    let u_pu: f64 = u.iter().zip(&pu).map(|(a, b)| a * b).sum();
    let sym_err = (u_pv - v_pu).abs() / u_pv.abs().max(v_pu.abs()).max(1e-12);

    // Check O(3) equivariance (improper reflection * rotation) on pure deformable graph
    let q_rot = Quat::from_axis_angle([0.4, -0.7, 0.58], 1.23).normalized();
    let r_cols = [
        q_rot.rotate_vec([-1.0, 0.0, 0.0]),
        q_rot.rotate_vec([0.0, 1.0, 0.0]),
        q_rot.rotate_vec([0.0, 0.0, 1.0]),
    ];
    let r_mat = [
        [r_cols[0][0], r_cols[1][0], r_cols[2][0]],
        [r_cols[0][1], r_cols[1][1], r_cols[2][1]],
        [r_cols[0][2], r_cols[1][2], r_cols[2][2]],
    ];
    let (spec_eq, _) = build_two_layer_cloth(4, 1.0e3);
    let st_eq = spec_eq.initial_state();
    let (vs_eq, en_eq) =
        build_surface_ipc_problem(&spec_eq, &st_eq, spec_eq.dt_seconds(), vec![], ipc_cfg).unwrap();
    let nv_eq = vs_eq.q.len() / 3;
    let q1: Vec<f32> = vs_eq.q.iter().map(|&x| x as f32).collect();
    let qt1: Vec<f32> = vs_eq.q_tilde.iter().map(|&x| x as f32).collect();
    let im1: Vec<f32> = vs_eq.inv_mass.iter().map(|&x| x as f32).collect();
    let g1: Vec<f32> = (0..nv_eq * 3)
        .map(|i| ((i as f32) * 0.41).sin() * 10.0)
        .collect();
    let rot_flat = |src: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; src.len()];
        for i in 0..src.len() / 3 {
            let rv = mat3_mul_v(
                &r_mat,
                [
                    f64::from(src[3 * i]),
                    f64::from(src[3 * i + 1]),
                    f64::from(src[3 * i + 2]),
                ],
            );
            out[3 * i] = rv[0] as f32;
            out[3 * i + 1] = rv[1] as f32;
            out[3 * i + 2] = rv[2] as f32;
        }
        out
    };
    let q2 = rot_flat(&q1);
    let qt2 = rot_flat(&qt1);
    let g2 = rot_flat(&g1);
    let build_op = |q: &[f32], qt: &[f32], g: &[f32]| {
        let mut mem = VariationalStepMemory::default();
        raw_slot
            .build_mesh_preconditioner(
                &MeshStepProblem {
                    q,
                    q_tilde: qt,
                    inv_mass: &im1,
                    grad: g,
                    dt: vs_eq.dt as f32,
                    iteration: 0,
                    topology: en_eq.graph_topology(),
                    grad_history: &[],
                    delta_history: &[],
                    proposed_delta_history: &[],
                    diag_hessian: None,
                    node_kind: None,
                },
                &mut mem,
            )
            .unwrap()
            .unwrap()
    };
    let op1 = build_op(&q1, &qt1, &g1);
    let op2 = build_op(&q2, &qt2, &g2);
    let g1_f64: Vec<f64> = g1.iter().map(|&x| f64::from(x)).collect();
    let g2_f64: Vec<f64> = g2.iter().map(|&x| f64::from(x)).collect();
    let mut y1 = vec![0.0; nv_eq * 3];
    let mut y2 = vec![0.0; nv_eq * 3];
    op1.apply_spd(&g1_f64, &mut y1).unwrap();
    op2.apply_spd(&g2_f64, &mut y2).unwrap();
    let (mut err2, mut norm2) = (0.0f64, 0.0f64);
    for i in 0..nv_eq {
        let ry1 = mat3_mul_v(&r_mat, [y1[3 * i], y1[3 * i + 1], y1[3 * i + 2]]);
        for a in 0..3 {
            let d = ry1[a] - y2[3 * i + a];
            err2 += d * d;
            norm2 += ry1[a] * ry1[a];
        }
    }
    let o3_err = (err2 / norm2.max(1e-24)).sqrt();
    println!(
        "  WorldArena ({n} mixed nodes, {} edges): build={ar_build_us:.1}us | apply={ar_apply_us:.1}us | sym_err={sym_err:.2e} | u^T P u={u_pu:.3e} (>0: {}) | O(3) eq_err={o3_err:.2e}",
        graph.edges.len(),
        u_pu > 0.0,
    );

    println!("\n=== [C-7] Adversarial .kmdl Capsule & Guarded Fallback ===");
    let mut adv_cfg = GeodeConfig::core();
    adv_cfg.spd_floor = 100.0;
    adv_cfg.edge_gain_max = 10.0;
    let adv_cap = build_geode_capsule("kerf.geode.adversarial", adv_cfg, true, 999)
        .expect("adversarial capsule");
    let adv_slot: Arc<dyn PhysicsAccelerator> =
        Arc::new(GeodeRuntime::from_capsule(Arc::new(adv_cap)).expect("adversarial runtime"));
    let (spec, tris) = build_two_layer_cloth(4, 1.0e4);
    let state = spec.initial_state();
    let (vstate, energy) =
        build_surface_ipc_problem(&spec, &state, spec.dt_seconds(), obs.clone(), ipc_cfg)
            .expect("ipc problem");
    let filter = Arc::new(PlanarDatFilter::new(
        tris,
        obs,
        &vstate.inv_mass,
        PlanarDatConfig::default(),
    ));
    let adv_driver = PreconditionedVariationalDriver::with_default_fallback(adv_slot, Some(filter));
    let adv_out = adv_driver
        .minimize(&vstate, &energy, &opt_cfg, &ctx)
        .expect("adversarial guarded minimize");
    let min_y = (0..vstate.q.len() / 3)
        .map(|v| adv_out.q[v * 3 + 1])
        .fold(f64::INFINITY, f64::min);
    println!(
        "  Adversarial capsule: fallback_used={} | monotone={} | min_y={:.5} | telemetry={:?}",
        adv_out.fallback_used,
        adv_out.final_energy <= adv_out.initial_energy,
        min_y,
        adv_driver.telemetry()
    );
}
