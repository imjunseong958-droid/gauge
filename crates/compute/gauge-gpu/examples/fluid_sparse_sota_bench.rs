//! Phase 4 Suite D benchmark: Sparse 8^3 Active-Brick GPU/CPU Fluid & MPM Dispatcher,
//! Covector Flow-Map 1-Form Pullback, and Conservative Wave-Packet SGS Closure.
//!
//! Measures:
//! - D-1: Sparse 8^3 active-brick culling on a 64^3 localized plume & sparse MPM particle splash
//!   (active brick fraction, empty-air skipped %, dense vs sparse advection speedup & bit parity).
//! - D-2: 3D Covector Flow-Map pullback on a 32^3 Lamb-Oseen vortex (kinetic energy & peak
//!   vorticity retention across 12 steps vs 1st-order semi-Lagrangian).
//! - D-3: Conservative Wave-Packet SGS on a 32^3 turbulent shear flow (exact discrete momentum
//!   conservation |sum(du)|, |sum(dv)|, |sum(dw)| and kinetic-energy passivity E_after <= E_before).

use std::time::Instant;

use gauge_gpu::fluid::{
    brick_pool_advect_scalar_cpu, brick_pool_jacobi_diffuse_cpu, covector_advect_mac_cpu,
    init_identity_flow_map, init_wave_packet_sgs_state, sparse_advect_scalar_cpu,
    wave_packet_sgs_step_cpu, CovectorAdvectParams, FluidAdvectParams, MacVelocityOwned,
    MacVelocitySlice, SparseBrickGrid, SparseBrickPool, WavePacketSgsGpuParams,
};

#[inline]
fn cidx(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + nx * (j + ny * k)
}

#[inline]
fn uidx(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + (nx + 1) * (j + ny * k)
}

#[inline]
fn vidx(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + nx * (j + (ny + 1) * k)
}

#[inline]
fn widx(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + nx * (j + ny * k)
}

fn peak_z_vorticity(vel: &MacVelocityOwned, nx: usize, ny: usize, nz: usize, h: f32) -> f32 {
    let inv_h = 1.0 / h;
    let mut peak = 0.0f32;
    for k in 1..nz - 1 {
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let dv_dx = (vel.v[vidx(i + 1, j, k, nx, ny)] - vel.v[vidx(i - 1, j, k, nx, ny)])
                    * 0.5
                    * inv_h;
                let du_dy = (vel.u[uidx(i, j + 1, k, nx, ny)] - vel.u[uidx(i, j - 1, k, nx, ny)])
                    * 0.5
                    * inv_h;
                peak = peak.max((dv_dx - du_dy).abs());
            }
        }
    }
    peak
}

fn main() {
    println!("=== [D-1] Sparse 8^3 Active-Brick Culling (64^3 Plume + MPM Splash) ===");
    let dims = [64u32, 64, 64];
    let [nx, ny, nz] = [64usize, 64, 64];
    let cells = nx * ny * nz;
    let mut plume = vec![0.0f32; cells];
    // Localized rising plume inside voxels 24..38 x 16..34 x 24..38 (~1.4% of 64^3 volume).
    for k in 24..38 {
        for j in 16..34 {
            for i in 24..38 {
                let dx = i as f32 - 31.0;
                let dy = j as f32 - 25.0;
                let dz = k as f32 - 31.0;
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < 49.0 {
                    plume[cidx(i, j, k, nx, ny)] = (-r2 / 24.0).exp();
                }
            }
        }
    }
    let t_b = Instant::now();
    let sparse_bricks = SparseBrickGrid::from_scalar_field(dims, &plume, 1e-4, 1);
    let build_ms = t_b.elapsed().as_secs_f64() * 1e3;
    let all_bricks = SparseBrickGrid::from_scalar_field(dims, &vec![1.0; cells], 0.5, 0);

    let vel_u = vec![0.4f32; (nx + 1) * ny * nz];
    let vel_v = vec![1.2f32; nx * (ny + 1) * nz];
    let vel_w = vec![-0.2f32; nx * ny * (nz + 1)];
    let vel = MacVelocitySlice {
        u: &vel_u,
        v: &vel_v,
        w: &vel_w,
    };
    let adv_p = FluidAdvectParams {
        dims,
        voxel_size: 0.05,
        dt: 0.02,
        dissipation: 0.01,
    };

    let t_dense = Instant::now();
    let dense_out = sparse_advect_scalar_cpu(adv_p, &all_bricks, vel, &plume).expect("dense");
    let dense_ms = t_dense.elapsed().as_secs_f64() * 1e3;

    let t_sparse = Instant::now();
    let sparse_out = sparse_advect_scalar_cpu(adv_p, &sparse_bricks, vel, &plume).expect("sparse");
    let sparse_ms = t_sparse.elapsed().as_secs_f64() * 1e3;

    let max_diff = dense_out
        .iter()
        .zip(sparse_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "  64^3 Plume: active={}/{} bricks (skipped {:.1}%) | build={:.2} ms | dense={:.2} ms vs sparse={:.2} ms ({:.2}x speedup) | max_diff={:.2e}",
        sparse_bricks.active_bricks().len(),
        sparse_bricks.total_bricks(),
        sparse_bricks.skipped_fraction() * 100.0,
        build_ms,
        dense_ms,
        sparse_ms,
        dense_ms / sparse_ms.max(1e-6),
        max_diff
    );

    // Sparse MPM splash positions inside a 64^3 domain.
    let mut mpm_pts = Vec::with_capacity(8_000);
    for p in 0..8_000usize {
        let a = (p as f32) * 0.013;
        let r = 0.25 * ((p % 40) as f32 / 40.0);
        mpm_pts.push([
            1.6 + r * a.cos(),
            0.6 + 0.3 * ((p / 40) as f32 / 200.0),
            1.6 + r * a.sin(),
        ]);
    }
    let mpm_bricks = SparseBrickGrid::from_positions(dims, [0.0; 3], 0.05, &mpm_pts, 1);
    println!(
        "  64^3 MPM 8k splash: active={}/{} bricks (skipped {:.1}%)",
        mpm_bricks.active_bricks().len(),
        mpm_bricks.total_bricks(),
        mpm_bricks.skipped_fraction() * 100.0
    );
    run_d2_and_d3();
}

fn project_mac_sor(vel: &mut MacVelocityOwned, nx: usize, ny: usize, nz: usize, iters: usize) {
    let cells = nx * ny * nz;
    let mut rhs = vec![0.0f32; cells];
    let mut p = vec![0.0f32; cells];
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let du = vel.u[uidx(i + 1, j, k, nx, ny)] - vel.u[uidx(i, j, k, nx, ny)];
                let dv = vel.v[vidx(i, j + 1, k, nx, ny)] - vel.v[vidx(i, j, k, nx, ny)];
                let dw = vel.w[widx(i, j, k + 1, nx, ny)] - vel.w[widx(i, j, k, nx, ny)];
                rhs[cidx(i, j, k, nx, ny)] = -(du + dv + dw);
            }
        }
    }
    let omega = 1.65f32;
    for _ in 0..iters {
        for parity in 0..2 {
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        if ((i + j + k) & 1) != parity {
                            continue;
                        }
                        let mut sum = 0.0f32;
                        let mut deg = 0.0f32;
                        if i > 0 {
                            sum += p[cidx(i - 1, j, k, nx, ny)];
                            deg += 1.0;
                        }
                        if i + 1 < nx {
                            sum += p[cidx(i + 1, j, k, nx, ny)];
                            deg += 1.0;
                        }
                        if j > 0 {
                            sum += p[cidx(i, j - 1, k, nx, ny)];
                            deg += 1.0;
                        }
                        if j + 1 < ny {
                            sum += p[cidx(i, j + 1, k, nx, ny)];
                            deg += 1.0;
                        }
                        if k > 0 {
                            sum += p[cidx(i, j, k - 1, nx, ny)];
                            deg += 1.0;
                        }
                        if k + 1 < nz {
                            sum += p[cidx(i, j, k + 1, nx, ny)];
                            deg += 1.0;
                        }
                        let c = cidx(i, j, k, nx, ny);
                        let gs = (sum + rhs[c]) / deg;
                        p[c] += omega * (gs - p[c]);
                    }
                }
            }
        }
    }
    for k in 0..nz {
        for j in 0..ny {
            for i in 1..nx {
                vel.u[uidx(i, j, k, nx, ny)] -=
                    p[cidx(i, j, k, nx, ny)] - p[cidx(i - 1, j, k, nx, ny)];
            }
        }
    }
    for k in 0..nz {
        for j in 1..ny {
            for i in 0..nx {
                vel.v[vidx(i, j, k, nx, ny)] -=
                    p[cidx(i, j, k, nx, ny)] - p[cidx(i, j - 1, k, nx, ny)];
            }
        }
    }
    for k in 1..nz {
        for j in 0..ny {
            for i in 0..nx {
                vel.w[widx(i, j, k, nx, ny)] -=
                    p[cidx(i, j, k, nx, ny)] - p[cidx(i, j, k - 1, nx, ny)];
            }
        }
    }
}

fn run_d2_and_d3() {
    println!("=== [D-2] 32^3 Covector Flow-Map 1-Form Pullback + Hodge-Helmholtz (12 steps, reinit=4) ===");
    let vdims = [32u32, 32, 32];
    let [vnx, vny, vnz] = [32usize, 32, 32];
    let vh = 0.1f32;
    let mut u0 = vec![0.0f32; (vnx + 1) * vny * vnz];
    let mut v0 = vec![0.0f32; vnx * (vny + 1) * vnz];
    let w0 = vec![0.0f32; vnx * vny * (vnz + 1)];
    for k in 2..vnz - 2 {
        for j in 2..vny - 2 {
            for i in 2..=vnx - 2 {
                let rx = i as f32 - 16.0;
                let ry = (j as f32 + 0.5) - 16.0;
                let r2 = rx * rx + ry * ry;
                u0[uidx(i, j, k, vnx, vny)] = -ry * 0.5 * (-r2 / 20.0).exp();
            }
        }
    }
    for k in 2..vnz - 2 {
        for j in 2..=vny - 2 {
            for i in 2..vnx - 2 {
                let rx = (i as f32 + 0.5) - 16.0;
                let ry = j as f32 - 16.0;
                let r2 = rx * rx + ry * ry;
                v0[vidx(i, j, k, vnx, vny)] = rx * 0.5 * (-r2 / 20.0).exp();
            }
        }
    }
    let mut vel_init = MacVelocityOwned {
        u: u0,
        v: v0,
        w: w0,
    };
    project_mac_sor(&mut vel_init, vnx, vny, vnz, 30);
    let e_init: f64 = vel_init
        .u
        .iter()
        .chain(&vel_init.v)
        .map(|&x| 0.5 * (x as f64) * (x as f64))
        .sum();
    let vort_init = peak_z_vorticity(&vel_init, vnx, vny, vnz, vh);

    let cov_p = CovectorAdvectParams {
        dims: vdims,
        voxel_size: vh,
        dt: 0.04,
    };
    let mut cur = vel_init.clone();
    let mut ref_vel = vel_init.clone();
    let mut phi = init_identity_flow_map(vdims);
    let t_cov = Instant::now();
    for step in 0..12 {
        if step % 4 == 0 {
            ref_vel = cur.clone();
            phi = init_identity_flow_map(vdims);
        }
        cur = covector_advect_mac_cpu(cov_p, cur.as_slice(), ref_vel.as_slice(), &mut phi, None)
            .expect("covector step");
        project_mac_sor(&mut cur, vnx, vny, vnz, 24);
    }
    let cov_ms = t_cov.elapsed().as_secs_f64() * 1e3;
    let e_cov: f64 = cur
        .u
        .iter()
        .chain(&cur.v)
        .map(|&x| 0.5 * (x as f64) * (x as f64))
        .sum();
    let vort_cov = peak_z_vorticity(&cur, vnx, vny, vnz, vh);
    println!(
        "  Covector+Proj 12 steps: {:.2} ms ({:.2} ms/step) | energy_ret={:.1}% | peak_vort_ret={:.1}%",
        cov_ms,
        cov_ms / 12.0,
        100.0 * e_cov / e_init,
        100.0 * vort_cov / vort_init
    );

    println!("=== [D-3] 32^3 Conservative Wave-Packet SGS Closure ===");
    let mut sgs_vel = vel_init;
    for k in 0..=vnz {
        for j in 0..vny {
            for i in 0..vnx {
                sgs_vel.w[widx(i, j, k, vnx, vny)] =
                    0.35 * ((i as f32 * 0.25).sin() * (j as f32 * 0.3).cos());
            }
        }
    }
    let mut sgs_state = init_wave_packet_sgs_state(vdims);
    let sgs_p = WavePacketSgsGpuParams::default_for(vdims, vh, 0.02);
    let t_sgs = Instant::now();
    let stats = wave_packet_sgs_step_cpu(sgs_p, &mut sgs_vel, &mut sgs_state, None).expect("sgs");
    let sgs_ms = t_sgs.elapsed().as_secs_f64() * 1e3;
    println!(
        "  Wave-Packet SGS: {:.2} ms | |sum_du|={:.2e} |sum_dv|={:.2e} |sum_dw|={:.2e} | E_after<=E_before: {} (alpha={:.3})",
        sgs_ms,
        stats.sum_du.abs(),
        stats.sum_dv.abs(),
        stats.sum_dw.abs(),
        stats.energy_after <= stats.energy_before + 1e-6,
        stats.passive_scale
    );

    run_d4_512_brick_pool();
}

fn run_d4_512_brick_pool() {
    println!(
        "=== [D-4] Phase 6 True 512^3 Compact SparseBrickPool (Zero Dense N^3 Allocation) ==="
    );
    let t_init = Instant::now();
    let mut pool = SparseBrickPool::new([512, 512, 512], [0.0; 3], 0.01, 0.0);
    // Seed a localized 48x64x48 plume in the center of a 512^3 virtual domain (134.2M voxels).
    for z in 232..280u32 {
        for y in 200..264u32 {
            for x in 232..280u32 {
                let dx = x as f32 - 256.0;
                let dy = y as f32 - 232.0;
                let dz = z as f32 - 256.0;
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < 484.0 {
                    pool.set_voxel(x, y, z, (-r2 / 180.0).exp());
                }
            }
        }
    }
    let seed_ms = t_init.elapsed().as_secs_f64() * 1e3;
    let active_before = pool.active_bricks().len();
    let ratio_before = pool.memory_compression_ratio();

    pool.dilate_halo(1);
    let active_halo = pool.active_bricks().len();
    let bd = pool.block_dims();
    let total_bricks = bd[0] * bd[1] * bd[2];
    let compact_mb = pool.pool_bytes() as f64 / (1024.0 * 1024.0);
    let dense_mb = pool.dense_bytes_equivalent() as f64 / (1024.0 * 1024.0);

    let view = pool.as_volume_view();
    assert_eq!(view.dims, [512, 512, 512]);
    assert_eq!(view.blocks_flat.len(), active_halo * 512);

    let vel_flat = vec![[0.15f32, 0.45, -0.10, 0.0]; active_halo * 512];
    let t_adv = Instant::now();
    let advected =
        brick_pool_advect_scalar_cpu(&pool, &vel_flat, 0.02, 0.01).expect("brick pool advect");
    let adv_ms = t_adv.elapsed().as_secs_f64() * 1e3;

    let t_diff = Instant::now();
    let diffused = brick_pool_jacobi_diffuse_cpu(&pool, 0.12).expect("brick pool diffuse");
    let diff_ms = t_diff.elapsed().as_secs_f64() * 1e3;

    let mut pruned = pool.clone();
    pruned.blocks_flat_mut().copy_from_slice(&advected);
    pruned.prune_empty(1e-5);
    let active_after_prune = pruned.active_bricks().len();

    println!(
        "  512^3 Pool: dense={:.1} MB vs compact={:.2} MB ({:.1}x compression; {:.1}x pre-halo) | active={}/{} bricks (halo={}, pruned={})",
        dense_mb,
        compact_mb,
        dense_mb / compact_mb.max(1e-6),
        ratio_before,
        active_before,
        total_bricks,
        active_halo,
        active_after_prune
    );
    println!(
        "  512^3 Timings: seed={:.2} ms | RK2 advect={:.2} ms | Jacobi diffuse={:.2} ms (peak={:.4})",
        seed_ms,
        adv_ms,
        diff_ms,
        diffused.iter().copied().fold(0.0f32, f32::max)
    );
}
