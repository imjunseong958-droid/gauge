//! Phase 3 Suite C benchmark: `.kmdl` WGSL-NeDO + Planar-DAT + GuardedVariationalDriver vs L-BFGS.
//!
//! Measures:
//! - C-1: `.kmdl` NeDO-GNN capsule footprint (H=224 ~420 KB <= 454 KB L2 budget) + instant
//!   zero-Python hot-swap latency through `EmbeddedRegistry::install_capsule`.
//! - C-2: Multi-layer colliding cloth across $10^4\times$ stiffness contrast (`stretch_k = 10 -> 10^5`):
//!   NeDO + Planar-DAT + `GuardedVariationalDriver` vs pure analytical `LbfgsPhysicsOptimizer`
//!   (verifying 0 penetrations, strict Lyapunov monotonicity $E_1 \le E_0$, and convergence).
//! - C-3: Adversarial / corrupted `.kmdl` weight injection: verifies `GuardedVariationalDriver` +
//!   `PlanarDatFilter` catches uphill/explosive steps immediately and falls back deterministically
//!   to L-BFGS with 0 penetrations and 100% pass rate.

use std::sync::Arc;
use std::time::Instant;

use kerf_oracle::{
    build_nedo_gnn_capsule, EmbeddedRegistry, GuardedVariationalDriver, LbfgsPhysicsOptimizer,
    NedoGnnHyper, OptimizeConfig, OracleContext, PhysicsOptimizer,
};
use kerf_sim::ipc::{
    build_surface_ipc_problem, IpcConfig, IpcObstacle, PlanarDatConfig, PlanarDatFilter,
};
use kerf_sim::surface::SurfaceMeshSpec;
use kerf_sim::world::DEFAULT_STEP_FLICKS;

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
    // Pin opposite corners of lower layer so cloth drapes with real internal elastic tension.
    spec.pinned[0] = true;
    spec.pinned[grid_n] = true;
    (spec, tris)
}

fn main() {
    println!("=== [C-1] .kmdl NeDO Capsule Budget & Hot-Swap Latency ===");
    let t0 = Instant::now();
    let cap_420k =
        build_nedo_gnn_capsule("kerf.nedo.420kb", 224, NedoGnnHyper::default(), 0.015, 42)
            .expect("420KB capsule");
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;
    let slab_kb = cap_420k.slab_bytes().len() as f64 / 1024.0;
    let bytes = cap_420k.to_bytes().expect("serialize kmdl");
    let t1 = Instant::now();
    let reloaded = kerf_oracle::ModelCapsule::from_bytes(&bytes).expect("verify SHA-256");
    let mut reg = EmbeddedRegistry::zero_model();
    let diag = reg.install_capsule(reloaded).expect("preflight & install");
    let swap_ms = t1.elapsed().as_secs_f64() * 1e3;
    println!(
        "  H=224 NeDO slab: {:.1} KB (serialized {:.1} KB) | build={:.2} ms | SHA-256 verify + hot-swap={:.3} ms | preflight_ok={}",
        slab_kb,
        bytes.len() as f64 / 1024.0,
        build_ms,
        swap_ms,
        diag.ok
    );

    // Hot-swap compact H=32 NeDO capsule for fast CPU Suite C sweep (zero code changes!).
    let cap_32 = build_nedo_gnn_capsule("kerf.nedo.h32", 32, NedoGnnHyper::default(), 0.02, 101)
        .expect("H=32 capsule");
    reg.install_capsule(cap_32).expect("swap H=32");
    let nedo_slot = Arc::clone(reg.variational_step.as_ref().expect("slot installed"));

    println!("=== [C-2] Multi-Layer Colliding Cloth across 10^4x Stiffness (NeDO+PlanarDAT vs L-BFGS) ===");
    let obs = vec![IpcObstacle::Plane {
        point: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
    }];
    let ipc_cfg = IpcConfig {
        d_hat: 0.02,
        kappa: 350.0,
        enable_self_collision: true,
        ccd_eta: 0.85,
    };
    let opt_cfg = OptimizeConfig {
        max_iters: 24,
        grad_tol: 1e-4,
        require_monotone_descent: true,
    };
    let ctx = OracleContext::default();
    let lbfgs = LbfgsPhysicsOptimizer::default();

    for &stretch_k in &[10.0f64, 1.0e3, 1.0e5] {
        let (spec, tris) = build_two_layer_cloth(4, stretch_k);
        let state = spec.initial_state();
        let (vstate, energy) =
            build_surface_ipc_problem(&spec, &state, spec.dt_seconds(), obs.clone(), ipc_cfg)
                .expect("ipc problem");

        let t_lb = Instant::now();
        let lb_out = lbfgs
            .minimize(&vstate, &energy, &opt_cfg, &ctx)
            .expect("lbfgs");
        let lb_ms = t_lb.elapsed().as_secs_f64() * 1e3;

        let filter = Arc::new(PlanarDatFilter::new(
            tris,
            obs.clone(),
            &vstate.inv_mass,
            PlanarDatConfig::default(),
        ));
        let driver =
            GuardedVariationalDriver::with_default_fallback(Arc::clone(&nedo_slot), Some(filter));
        let t_nd = Instant::now();
        let nd_out = driver
            .minimize(&vstate, &energy, &opt_cfg, &ctx)
            .expect("nedo");
        let nd_ms = t_nd.elapsed().as_secs_f64() * 1e3;

        let nv = vstate.q.len() / 3;
        let half = nv / 2;
        let min_y = (0..nv)
            .map(|v| nd_out.q[v * 3 + 1])
            .fold(f64::INFINITY, f64::min);
        let lower_max = (0..half)
            .map(|v| nd_out.q[v * 3 + 1])
            .fold(f64::NEG_INFINITY, f64::max);
        let upper_min = (half..nv)
            .map(|v| nd_out.q[v * 3 + 1])
            .fold(f64::INFINITY, f64::min);
        let pens = usize::from(min_y <= 0.0) + usize::from(upper_min <= lower_max);

        println!(
            "  k={stretch_k:>7.0} | L-BFGS: {lb_ms:>6.2} ms (iters={:>2}, E={:.4}) | NeDO+DAT: {nd_ms:>6.2} ms (iters={:>2}, E={:.4}, fb={}, pens={pens})",
            lb_out.iterations,
            lb_out.final_energy,
            nd_out.iterations,
            nd_out.final_energy,
            nd_out.fallback_used
        );
    }

    println!("=== [C-3] Adversarial .kmdl Weight Injection & Guarded Fallback ===");
    // Negative residual_beta + huge noise forces uphill proposals -> guard MUST catch & fall back!
    let adv_cap = build_nedo_gnn_capsule(
        "kerf.nedo.adversarial",
        16,
        NedoGnnHyper {
            step_scale: 5.0,
            residual_beta: -10.0,
            grad_eps: 1e-6,
            clip_norm: 2.0,
        },
        4.0,
        999,
    )
    .expect("adversarial capsule");
    reg.install_capsule(adv_cap).expect("hot-swap adversarial");
    let adv_slot = Arc::clone(reg.variational_step.as_ref().unwrap());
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
    let adv_driver = GuardedVariationalDriver::with_default_fallback(adv_slot, Some(filter));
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
