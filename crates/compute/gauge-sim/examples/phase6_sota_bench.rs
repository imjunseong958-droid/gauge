//! Phase 6 Suite E release benchmark:
//! - E-1: Conservative-Advancement Rigid Body CCD (200 m/s sphere & box vs 2 cm wall & thin mesh).
//! - E-2: Extended Colliders (`ConvexHull` GJK+EPA stacking, `Compound` L-bracket, `SparseSdf` bowl).
//! - E-3: Matrix-Free Implicit MPM (`iMPM` SPD CG) vs Explicit APIC on stiff Neo-Hookean (`E = 5e5 Pa`).
//! - E-4: Narrow-Band FLIP-APIC (`flip_ratio = 0.95`) vs Pure APIC (`0.0`) splash kinetic energy.

use std::sync::Arc;
use std::time::Instant;

use gauge_geom::lie::Se3;
use gauge_geom::vdb::SparseSdf;
use gauge_sim::{
    step_world, Collider, MpmConfig, MpmIntegrator, MpmMaterial, MpmSolver, RigidBody, WorldSpec,
};

fn hex_prism(radius: f64, half_h: f64) -> Vec<[f64; 3]> {
    let mut verts = Vec::with_capacity(12);
    for k in 0..6 {
        let a = (k as f64) * std::f64::consts::TAU / 6.0;
        let x = radius * a.cos();
        let z = radius * a.sin();
        verts.push([x, -half_h, z]);
        verts.push([x, half_h, z]);
    }
    verts
}

fn seed_cube(solver: &mut MpmSolver, center: [f64; 3], half: f64, n: usize, vel: [f64; 3]) {
    let step = (2.0 * half) / n as f64;
    let vol0 = step * step * step;
    let mass = 1000.0 * vol0;
    for iz in 0..n {
        for iy in 0..n {
            for ix in 0..n {
                let p = [
                    center[0] - half + (ix as f64 + 0.5) * step,
                    center[1] - half + (iy as f64 + 0.5) * step,
                    center[2] - half + (iz as f64 + 0.5) * step,
                ];
                solver.add_particle(p, vel, mass, vol0).unwrap();
            }
        }
    }
}

fn main() {
    println!(
        "=== [E-1] Conservative-Advancement Rigid Body CCD (200 m/s vs 2 cm Wall & Thin Mesh) ==="
    );
    let mut wall = RigidBody::dynamic_box([0.0, 0.0, 0.0], [0.0; 3], [0.01, 2.0, 2.0], 1.0);
    wall.inv_mass = 0.0;
    wall.inv_inertia = [0.0; 3];
    wall.restitution = 0.8;
    let mut bullet_s = RigidBody::dynamic_sphere([-0.5, 0.0, 0.0], [200.0, 0.0, 0.0], 0.05, 0.5);
    bullet_s.restitution = 0.8;
    let mut bullet_b =
        RigidBody::dynamic_box([-0.5, 0.5, 0.0], [200.0, 0.0, 0.0], [0.04, 0.04, 0.04], 0.5);
    bullet_b.restitution = 0.8;
    let spec_ccd = WorldSpec {
        gravity: [0.0; 3],
        substeps: 4,
        bodies: vec![wall, bullet_s, bullet_b],
        ..Default::default()
    };
    let mut st_ccd = spec_ccd.initial_state();
    let mut tunnel_count = 0usize;
    let t0 = Instant::now();
    for _ in 0..16 {
        step_world(&spec_ccd, &mut st_ccd);
        if st_ccd.bodies[1].pose.trans[0] >= 0.0 || st_ccd.bodies[2].pose.trans[0] >= 0.0 {
            tunnel_count += 1;
        }
    }
    let ccd_us = t0.elapsed().as_secs_f64() * 1e6 / 16.0;
    println!(
        "  200 m/s vs 2 cm wall: tunnels={tunnel_count} | sphere_vx={:.1} m/s | box_vx={:.1} m/s | {:.1} us/tick",
        st_ccd.bodies[1].twist.v[0], st_ccd.bodies[2].twist.v[0], ccd_us
    );

    println!(
        "=== [E-2] Extended Colliders (ConvexHull GJK+EPA, Compound L-Bracket, SparseSdf) ==="
    );
    let floor = RigidBody::static_plane([0.0, -1.0, 0.0], 0.0);
    let mut p1 =
        RigidBody::dynamic_convex_hull([0.0, -0.20, 0.0], [0.0; 3], hex_prism(0.25, 0.15), 2.0);
    p1.restitution = 0.0;
    let mut p2 =
        RigidBody::dynamic_convex_hull([0.0, -0.55, 0.0], [0.0; 3], hex_prism(0.25, 0.15), 1.0);
    p2.restitution = 0.0;
    let parts = vec![
        (
            Se3::from_translation([0.0, 0.0, 0.0]),
            Collider::Box {
                half_extents: [0.3, 0.08, 0.08],
            },
        ),
        (
            Se3::from_translation([0.22, -0.2, 0.0]),
            Collider::Box {
                half_extents: [0.08, 0.2, 0.08],
            },
        ),
    ];
    let mut bracket = RigidBody::dynamic_compound([1.5, -0.4, 0.0], [0.0; 3], parts, 2.0);
    bracket.restitution = 0.0;
    let sdf = SparseSdf::from_analytic(([-0.8, -0.2, -0.8], [0.8, 0.4, 0.8]), 0.08, 3.0, |p| -p[1])
        .unwrap();
    let mut sdf_body = RigidBody::static_sdf(Arc::new(sdf), 0.1, 0.4);
    sdf_body.pose = Se3::from_translation([-1.5, 0.0, 0.0]);
    let mut sdf_ball = RigidBody::dynamic_sphere([-1.5, -0.35, 0.0], [0.0; 3], 0.12, 1.0);
    sdf_ball.restitution = 0.0;
    let spec_ext = WorldSpec {
        bodies: vec![floor, p1, p2, bracket, sdf_body, sdf_ball],
        ..Default::default()
    };
    let mut st_ext = spec_ext.initial_state();
    let t1 = Instant::now();
    for _ in 0..180 {
        step_world(&spec_ext, &mut st_ext);
    }
    let ext_us = t1.elapsed().as_secs_f64() * 1e6 / 180.0;
    println!(
        "  180 ticks ({:.1} us/tick): prism1_y={:.4} prism2_y={:.4} (gap={:.4}) | compound_y={:.4} | sdf_ball_y={:.4}",
        ext_us,
        st_ext.bodies[1].pose.trans[1],
        st_ext.bodies[2].pose.trans[1],
        st_ext.bodies[1].pose.trans[1] - st_ext.bodies[2].pose.trans[1],
        st_ext.bodies[3].pose.trans[1],
        st_ext.bodies[5].pose.trans[1],
    );

    println!("=== [E-3] Matrix-Free Implicit MPM (iMPM SPD CG) vs Explicit APIC (E = 5e5 Pa) ===");
    let make_stiff = |integrator: MpmIntegrator, max_substeps: usize| {
        let mut s = MpmSolver::new(MpmConfig {
            dims: [12, 12, 12],
            voxel_size: 0.06,
            origin: [-0.36, 0.0, -0.36],
            material: MpmMaterial::NeoHookean {
                youngs_modulus: 5e5,
                poisson_ratio: 0.35,
            },
            integrator,
            max_substeps,
            ..MpmConfig::default()
        })
        .unwrap();
        seed_cube(&mut s, [0.0, 0.34, 0.0], 0.09, 4, [0.0, -1.0, 0.0]);
        s
    };
    let mut explicit = make_stiff(MpmIntegrator::ExplicitApic, 64);
    let mut implicit = make_stiff(
        MpmIntegrator::ImplicitCg {
            max_cg_iters: 24,
            tol: 1e-4,
        },
        4,
    );
    let t_exp = Instant::now();
    let mut exp_subs = 0usize;
    let mut exp_peak_v = 0.0f64;
    for _ in 0..30 {
        let st = explicit.step(1.0 / 60.0).unwrap();
        exp_subs += st.substeps;
        exp_peak_v = exp_peak_v.max(st.max_speed);
    }
    let exp_ms = t_exp.elapsed().as_secs_f64() * 1e3;

    let t_imp = Instant::now();
    let mut imp_subs = 0usize;
    let mut imp_peak_v = 0.0f64;
    for _ in 0..30 {
        let st = implicit.step(1.0 / 60.0).unwrap();
        imp_subs += st.substeps;
        imp_peak_v = imp_peak_v.max(st.max_speed);
    }
    let imp_ms = t_imp.elapsed().as_secs_f64() * 1e3;
    println!(
        "  Explicit APIC (30 frames): substeps={exp_subs} ({:.1}/frame) | {:.2} ms | peak_v={exp_peak_v:.2} m/s",
        exp_subs as f64 / 30.0,
        exp_ms
    );
    println!(
        "  Implicit iMPM (30 frames): substeps={imp_subs} ({:.1}/frame, {:.1}x fewer substeps) | {:.2} ms | peak_v={imp_peak_v:.2} m/s",
        imp_subs as f64 / 30.0,
        exp_subs as f64 / imp_subs.max(1) as f64,
        imp_ms
    );

    println!(
        "=== [E-4] Narrow-Band FLIP-APIC (alpha=0.95) vs Pure APIC (alpha=0.0) Liquid Splash ==="
    );
    let run_liquid = |flip_ratio: f64| -> (f64, f64) {
        let mut s = MpmSolver::new(MpmConfig {
            dims: [14, 14, 14],
            voxel_size: 0.08,
            origin: [-0.56, 0.0, -0.56],
            material: MpmMaterial::Liquid {
                bulk_modulus: 600.0,
                gamma: 4.0,
                viscosity: 0.005,
            },
            linear_damping: 0.0,
            boundary_friction: 0.05,
            flip_ratio,
            ..MpmConfig::default()
        })
        .unwrap();
        seed_cube(&mut s, [-0.14, 0.56, 0.0], 0.08, 4, [2.5, 0.0, 0.0]);
        seed_cube(&mut s, [0.14, 0.56, 0.0], 0.08, 4, [-2.5, 0.0, 0.0]);
        let t = Instant::now();
        for _ in 0..18 {
            s.step(1.0 / 60.0).unwrap();
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let ke: f64 = s
            .particles()
            .iter()
            .map(|p| {
                0.5 * p.mass * (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2])
            })
            .sum();
        (ke, ms)
    };
    let (ke_apic, ms_apic) = run_liquid(0.0);
    let (ke_flip, ms_flip) = run_liquid(0.95);
    println!(
        "  Pure APIC (alpha=0.00): KE={ke_apic:.5} J | {:.2} ms",
        ms_apic
    );
    println!(
        "  NB-FLIP   (alpha=0.95): KE={ke_flip:.5} J ({:.2}x KE retention vs APIC) | {:.2} ms",
        ke_flip / ke_apic.max(1e-12),
        ms_flip
    );
}
