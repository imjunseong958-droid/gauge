//! Phase 2 Suite A benchmark: Pure-Rust Rigid, Destruction, Robotics, and Planar-DAT SOTA checks.
//!
//! Measures:
//! - A-1: 500-shard spatial-pruned parallel Voronoi fracture speed + tall concrete tower
//!   static equilibrium pre-impact sag (0.000 mm target) & high-energy shatter.
//! - A-2: BVH + 3D GJK/EPA broadphase/narrowphase scaling (`64 -> 256 -> 512` convex polyhedra)
//!   & island-sleeping throughput gain.
//! - A-3: Closed-loop 4-bar linkage operational-space KKT closure accuracy + $C^1$ Hydroelastic
//!   contact derivative continuity & torsional friction.
//! - A-4: Planar-DAT + `GuardedVariationalDriver` zero-penetration guarantee and anti-stalling
//!   gain under $10^4\times$ stiffness contrast & adversarial step proposals.

use std::sync::Arc;
use std::time::Instant;

use kerf_geom::lie::{Quat, Se3};
use kerf_geom::skel::{JointSpec, JointType, LinkInertia, Skeleton};
use kerf_geom::sop::{seed_box, voronoi_fracture};
use kerf_sim::accel::{
    MeshStepProblem, OptimizeConfig, PhysicsAccelerator, PhysicsOptimizer,
    PreconditionedVariationalDriver, SimSolveResult, SolveContext, SolverBackendKind,
    SolverDescriptor, SpdOperator, VariationalStepMemory,
};
use kerf_sim::articulation::{
    hydroelastic_normal_force, hydroelastic_sphere_plane, ArticulationConfig, ArticulationState,
    HydroelasticParams, LoopClosureConstraint,
};
use kerf_sim::fracture::{
    broadphase_aabb_pairs, compute_convex_aabb, gjk_epa_convex, FractureSimConfig, FractureWorld,
};
use kerf_sim::ipc::{
    build_surface_ipc_problem, IpcConfig, IpcObstacle, PlanarDatConfig, PlanarDatFilter,
};
use kerf_sim::surface::SurfaceMeshSpec;
use kerf_sim::world::DEFAULT_STEP_FLICKS;

fn next_f64(rng: &mut u64) -> f64 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    (*rng >> 11) as f64 / ((1u64 << 53) as f64)
}

fn bench_a1_voronoi_and_equilibrium() {
    println!("=== [A-1] 500-Shard Voronoi Fracture & Tall Tower Static Equilibrium ===");
    let cube = seed_box([2.0, 2.0, 2.0], [1, 1, 1]).expect("cube");
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut sites = Vec::with_capacity(500);
    for _ in 0..500 {
        sites.push([
            -0.95 + 1.90 * next_f64(&mut rng),
            -0.95 + 1.90 * next_f64(&mut rng),
            -0.95 + 1.90 * next_f64(&mut rng),
        ]);
    }
    let t0 = Instant::now();
    let frac500 = voronoi_fracture(&cube, &sites, "inside").expect("500-site voronoi");
    let vor_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "  500-shard Voronoi: {:.2} ms | pieces={} | shared_bonds={}",
        vor_ms,
        frac500.piece_count,
        frac500.constraints.len()
    );

    // 1m x 10m x 1m concrete tower split into 40 Voronoi shards.
    let mut tower = seed_box([1.0, 10.0, 1.0], [1, 1, 1]).expect("tower");
    for p in &mut tower.positions {
        p[1] += 5.0;
    }
    let mut t_sites = Vec::with_capacity(40);
    for iy in 0..20 {
        let y = 0.25 + 0.5 * iy as f64;
        t_sites.push([-0.22, y, 0.08 * ((iy % 3) as f64 - 1.0)]);
        t_sites.push([0.22, y + 0.04, -0.08 * ((iy % 3) as f64 - 1.0)]);
    }
    let t_frac = voronoi_fracture(&tower, &t_sites, "inside").expect("tower voronoi");
    let mut world = FractureWorld::from_fracture_result(
        &t_frac,
        FractureSimConfig {
            density: 2400.0,
            glue_strength: 800.0,
            ..Default::default()
        },
    )
    .expect("tower world");
    world.add_plane([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    let eq_report = world.solve_static_equilibrium();
    let p0: Vec<[f64; 3]> = world.pieces.iter().map(|p| p.pose.trans).collect();
    let b0 = world.intact_bond_count();

    let t1 = Instant::now();
    for _ in 0..120 {
        world.step();
    }
    let steady_ms = t1.elapsed().as_secs_f64() * 1e3;
    let max_sag_mm = world
        .pieces
        .iter()
        .zip(p0.iter())
        .map(|(p, &orig)| {
            let dx = p.pose.trans[0] - orig[0];
            let dy = p.pose.trans[1] - orig[1];
            let dz = p.pose.trans[2] - orig[2];
            (dx * dx + dy * dy + dz * dz).sqrt() * 1e3
        })
        .fold(0.0f64, f64::max);
    let pre_breaks = b0 - world.intact_bond_count();

    world.apply_impact_impulse([0.0, 5.0, 0.0], 2.0, [220_000.0, 15_000.0, 0.0]);
    let t2 = Instant::now();
    for _ in 0..60 {
        world.step();
    }
    let shatter_ms = t2.elapsed().as_secs_f64() * 1e3;
    println!(
        "  10m Tower (40 shards): eq_locked={}/{} | pcg_iters={} | max_stress_ratio={:.3} | 120-step steady={:.2} ms | sag={:.6} mm | pre_breaks={} | post_impact_breaks={} ({:.2} ms)",
        eq_report.locked_pieces,
        world.pieces.len(),
        eq_report.pcg_iterations,
        eq_report.max_stress_ratio,
        steady_ms,
        max_sag_mm,
        pre_breaks,
        b0 - world.intact_bond_count(),
        shatter_ms
    );
}

fn bench_a2_bvh_gjk_scaling() {
    println!("=== [A-2] BVH Broadphase + 3D GJK/EPA Convex Polyhedra Scaling ===");
    let verts = vec![
        [-0.25, -0.25, -0.25],
        [0.25, -0.25, -0.25],
        [-0.25, 0.25, -0.25],
        [0.25, 0.25, -0.25],
        [-0.25, -0.25, 0.25],
        [0.25, -0.25, 0.25],
        [-0.25, 0.25, 0.25],
        [0.25, 0.25, 0.25],
    ];
    for &n in &[64usize, 256, 512] {
        let mut rng = 0x517c_c1b7_2722_0a95u64 ^ (n as u64);
        let side = (n as f64).cbrt() * 0.72;
        let mut poses = Vec::with_capacity(n);
        for _ in 0..n {
            let pos = [
                next_f64(&mut rng) * side,
                next_f64(&mut rng) * side,
                next_f64(&mut rng) * side,
            ];
            let rot =
                Quat::from_axis_angle([0.3, 0.7, 0.6], next_f64(&mut rng) * std::f64::consts::TAU);
            poses.push(Se3::new(rot, pos));
        }
        let t0 = Instant::now();
        let aabbs: Vec<_> = poses
            .iter()
            .map(|&p| compute_convex_aabb(p, &verts, 0.45, 0.0))
            .collect();
        let pairs = broadphase_aabb_pairs(&aabbs);
        let bp_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let mut hits = 0usize;
        for &(i, j) in &pairs {
            if gjk_epa_convex(poses[i], &verts, poses[j], &verts).is_some() {
                hits += 1;
            }
        }
        let np_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "  N={n:>3}: broadphase={bp_ms:.3} ms ({} pairs) | GJK+EPA={np_ms:.3} ms ({hits} contacts)",
            pairs.len()
        );
    }
}

fn bench_a3_kkt_and_hydroelastic() {
    println!("=== [A-3] Closed-Loop 4-Bar KKT & C1 Hydroelastic Contact ===");
    let mut skel = Skeleton::new("four_bar_bench");
    skel.add_joint(JointSpec {
        name: "crank".into(),
        parent: None,
        rest_local: Se3::IDENTITY,
        joint_type: JointType::Continuous {
            axis: [0.0, 0.0, 1.0],
        },
        limits: None,
        inertia: LinkInertia::from_box(1.0, [0.08, 1.0, 0.08], [0.0, 0.5, 0.0]),
        collider: None,
        extra_colliders: Vec::new(),
    })
    .unwrap();
    skel.add_joint(JointSpec {
        name: "coupler".into(),
        parent: Some(0),
        rest_local: Se3::from_translation([0.0, 1.0, 0.0]),
        joint_type: JointType::Continuous {
            axis: [0.0, 0.0, 1.0],
        },
        limits: None,
        inertia: LinkInertia::from_box(1.0, [1.0, 0.08, 0.08], [0.5, 0.0, 0.0]),
        collider: None,
        extra_colliders: Vec::new(),
    })
    .unwrap();
    skel.add_joint(JointSpec {
        name: "rocker".into(),
        parent: None,
        rest_local: Se3::from_translation([1.0, 0.0, 0.0]),
        joint_type: JointType::Continuous {
            axis: [0.0, 0.0, 1.0],
        },
        limits: None,
        inertia: LinkInertia::from_box(1.0, [0.08, 1.0, 0.08], [0.0, 0.5, 0.0]),
        collider: None,
        extra_colliders: Vec::new(),
    })
    .unwrap();

    let mut state = ArticulationState::new(skel, ArticulationConfig::default());
    state.add_loop_constraint(LoopClosureConstraint::ball(
        1,
        [1.0, 0.0, 0.0],
        Some(2),
        [0.0, 1.0, 0.0],
    ));
    state.qd = vec![1.5, -1.5, 1.5];
    state.refresh_kinematics();

    let mut bodies = [];
    let t0 = Instant::now();
    let mut max_err = 0.0f64;
    for _ in 0..480 {
        state.step(1.0 / 480.0, &[], &mut bodies);
        max_err = max_err.max(state.max_loop_closure_error());
    }
    let kkt_ms = t0.elapsed().as_secs_f64() * 1e3;

    let eps = 1e-6;
    let r = 0.1;
    let eh = 2.0e6;
    let (fm, _, _) = hydroelastic_normal_force(r - eps, r, eh);
    let (f0, _, _) = hydroelastic_normal_force(r, r, eh);
    let (fp, _, _) = hydroelastic_normal_force(r + eps, r, eh);
    let d_jump = (((fp - f0) - (f0 - fm)) / eps).abs() / ((fp - f0) / eps).abs().max(1.0);
    let patch = hydroelastic_sphere_plane(
        [0.0, 0.085, 0.0],
        0.1,
        [0.1, -0.2, 0.0],
        [0.0, 4.0, 0.0],
        [0.0, 1.0, 0.0],
        0.0,
        HydroelasticParams::default(),
    )
    .expect("patch");
    println!(
        "  4-Bar KKT (480 steps = 1.0s): {:.2} ms | max_closure_err={:.3e} m",
        kkt_ms, max_err
    );
    println!(
        "  Hydroelastic C1: rel_deriv_jump_at_R={:.3e} | Fn={:.2} N | |tau_tors|={:.4} N*m",
        d_jump,
        patch.normal_force[1],
        patch.torsional_torque[1].abs()
    );
}

struct DiagScaleSpd(Vec<f64>);
impl SpdOperator for DiagScaleSpd {
    fn apply_spd(&self, r: &[f64], z: &mut [f64]) -> SimSolveResult<()> {
        for (zi, (&ri, &di)) in z.iter_mut().zip(r.iter().zip(&self.0)) {
            *zi = ri * di;
        }
        Ok(())
    }
}

struct SteepDescentAccel;
impl PhysicsAccelerator for SteepDescentAccel {
    fn descriptor(&self) -> SolverDescriptor {
        SolverDescriptor {
            id: "bench.steep.accel".into(),
            name: "SteepDescentAccel".into(),
            kind: SolverBackendKind::EmbeddedAccelerator,
            deterministic: true,
            version: "0.1.0".into(),
        }
    }
    fn build_mesh_preconditioner(
        &self,
        problem: &MeshStepProblem<'_>,
        _memory: &mut VariationalStepMemory,
    ) -> Option<SimSolveResult<Box<dyn SpdOperator>>> {
        let diag = problem
            .inv_mass
            .iter()
            .map(|&im| if im > 0.0 { 2e-4 } else { 0.0 })
            .collect();
        Some(Ok(Box::new(DiagScaleSpd(diag))))
    }
}

fn bench_a4_planar_dat() {
    println!("=== [A-4] Planar-DAT Filter across 10^4x Stiffness Contrast ===");
    let obs = vec![IpcObstacle::Plane {
        point: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
    }];
    let pos = vec![
        [0.0, 0.025, 0.0],
        [0.4, 0.025, 0.0],
        [0.0, 0.025, 0.4],
        [0.0, 0.055, 0.0],
        [0.4, 0.055, 0.0],
        [0.0, 0.055, 0.4],
    ];
    let tris = vec![[0, 1, 2], [3, 4, 5]];
    for &stiff in &[1.0f64, 1.0e2, 1.0e4] {
        let mut spec =
            SurfaceMeshSpec::try_new(pos.clone(), tris.clone(), DEFAULT_STEP_FLICKS).expect("spec");
        spec.stretch_stiffness = stiff;
        spec.bending_stiffness = 0.0;
        spec.gravity = [0.0, -9.81, 0.0];
        let state = spec.initial_state();
        let (vstate, energy) = build_surface_ipc_problem(
            &spec,
            &state,
            spec.dt_seconds(),
            obs.clone(),
            IpcConfig {
                d_hat: 0.02,
                kappa: 300.0,
                enable_self_collision: true,
                ccd_eta: 0.85,
                ..IpcConfig::default()
            },
        )
        .expect("ipc problem");
        let filter = Arc::new(PlanarDatFilter::new(
            tris.clone(),
            obs.clone(),
            &vstate.inv_mass,
            PlanarDatConfig::default(),
        ));
        let driver = PreconditionedVariationalDriver::with_default_fallback(
            Arc::new(SteepDescentAccel),
            Some(filter),
        );
        let t0 = Instant::now();
        let out = driver
            .minimize(
                &vstate,
                &energy,
                &OptimizeConfig::default(),
                &SolveContext::default(),
            )
            .expect("minimize");
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let min_y = (0..6)
            .map(|v| out.q[v * 3 + 1])
            .fold(f64::INFINITY, f64::min);
        let lower_max = out.q[1].max(out.q[4]).max(out.q[7]);
        let upper_min = out.q[10].min(out.q[13]).min(out.q[16]);
        let gap = upper_min - lower_max;
        let pens = usize::from(min_y <= 0.0) + usize::from(gap <= 0.0);
        println!(
            "  stretch_k={stiff:>7.0}: {ms:.3} ms | E0={:.3} -> E1={:.3} | min_y={min_y:.5} | layer_gap={gap:.5} | penetrations={pens}",
            out.initial_energy, out.final_energy
        );
    }
}

fn main() {
    bench_a1_voronoi_and_equilibrium();
    bench_a2_bvh_gjk_scaling();
    bench_a3_kkt_and_hydroelastic();
    bench_a4_planar_dat();
}
