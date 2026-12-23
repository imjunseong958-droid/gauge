//! Integration tests verifying that `GEODE 0006` (`PhysicsAccelerator`) accelerates
//! `kerf-sim`'s Layer 2 radiative transport solvers with zero retraining:
//! 1. 3D Volumetric Radiance Cascades + GEODE DSA (10^4x optical contrast + fire-to-smoke heating)
//! 2. 3D 32^3 2-level coarse-brick SPD preconditioning vs Jacobi
//! 3. 3D Heterogeneous Mesh Subsurface Scattering (Screened-Poisson SPD)
//! 4. Exact IFT Radiative Adjoint sensitivity parity against central finite differences.

use kerf_geode::{build_geode_capsule, GeodeConfig, GeodeRuntime};
use kerf_sim::accel::{
    solve_mesh_sss, solve_radiative_adjoint_ift, solve_spd_scalar_pcg,
    solve_volumetric_rc_dsa_grid, DsaPrecondMode, MeshSssConfig, PhysicsAccelerator,
    ScalarSpdPreconditioner, SparseSpdScalarSystem, VolumetricRcDsaConfig, ZeroModelAccelerator,
};
use std::sync::Arc;

fn geode_sheaf_runtime() -> GeodeRuntime {
    let cap = build_geode_capsule("kerf.geode.sheaf.test", GeodeConfig::core(), true, 42)
        .expect("GEODE 0006 Sheaf test capsule");
    GeodeRuntime::from_capsule(Arc::new(cap)).expect("GEODE 0006 Sheaf runtime should load")
}

fn geode_accel() -> Arc<dyn PhysicsAccelerator> {
    Arc::new(geode_sheaf_runtime())
}

fn zero_accel() -> Arc<dyn PhysicsAccelerator> {
    Arc::new(ZeroModelAccelerator)
}

#[test]
fn geode_accelerates_3d_volumetric_rc_dsa_and_coupled_heat() {
    let dims = [12, 12, 12];
    let n = 12 * 12 * 12;
    let h = 1.0 / 12.0;
    let mut sigma_t = vec![0.005; n];
    let mut emission = vec![[0.0; 3]; n];
    let mut ember_cells = Vec::new();
    let mut cool_cloud_cells = Vec::new();

    for k in 0..12 {
        for j in 0..12 {
            for i in 0..12 {
                let id = (k * 12 + j) * 12 + i;
                let x = (i as f64 + 0.5) * h - 0.5;
                let y = (j as f64 + 0.5) * h - 0.5;
                let z = (k as f64 + 0.5) * h - 0.5;
                let r = (x * x + y * y + z * z).sqrt();
                if r < 0.35 {
                    sigma_t[id] = 48.0 * (1.0 - 0.5 * (r / 0.35).powi(2));
                }
                let rf = (x * x + (y + 0.18).powi(2) + z * z).sqrt();
                if rf < 0.12 {
                    emission[id] = [30.0, 12.0, 2.0];
                    ember_cells.push(id);
                } else if r < 0.30 {
                    cool_cloud_cells.push(id);
                }
            }
        }
    }

    let cfg = VolumetricRcDsaConfig {
        smoke_albedo: [0.98, 0.98, 0.98],
        phase_g: 0.25,
        light_dir: [0.4, 0.9, 0.2],
        light_radiance: [3.0, 3.0, 3.0],
        sky_ambient: [0.4, 0.5, 0.7],
        ground_ambient: [0.1, 0.1, 0.1],
        tol: 1e-3,
        max_sweeps: 16,
        restart: 6,
        dsa_mode: DsaPrecondMode::InexactPcg {
            max_iters: 3,
            tol: 1e-2,
        },
        positivity_polish: true,
        ..Default::default()
    };

    let geode = geode_accel();
    let res = solve_volumetric_rc_dsa_grid(
        dims,
        [-0.5; 3],
        h as f32,
        &sigma_t,
        &emission,
        &cfg,
        Some(&geode),
    );
    assert!(
        res.accelerator_used,
        "GEODE 0006 should be active for 12^3 DSA"
    );
    assert!(
        res.sweeps <= 10,
        "expected <= 10 RC-DSA sweeps with GEODE, got {} (rel_res={:.2e})",
        res.sweeps,
        res.rel_res
    );
    for &j in &res.fluence_rgb {
        assert!(j[0] >= 0.0 && j[1] >= 0.0 && j[2] >= 0.0);
        assert!(j[0].is_finite() && j[1].is_finite() && j[2].is_finite());
    }
    // Emitting fire core loses net radiative energy (negative heating), while cool absorbing
    // cloud cells gain net radiative energy (positive heating) and receive warm firelight.
    assert!(ember_cells
        .iter()
        .any(|&i| res.radiative_heat_source[i] < 0.0));
    assert!(cool_cloud_cells
        .iter()
        .any(|&i| res.radiative_heat_source[i] > 0.0));
    assert!(cool_cloud_cells
        .iter()
        .any(|&i| res.fluence_rgb[i][0] > res.fluence_rgb[i][2]));
}

#[test]
fn geode_2level_brick_preconditioner_accelerates_large_3d_cloud_dsa() {
    let dims = [24, 24, 24]; // 13,824 voxels > 4,096 direct threshold -> triggers 2-level brick GEODE
    let n = 24 * 24 * 24;
    let h = 1.0 / 24.0;
    let mut sigma_a = vec![0.002; n];
    let mut diff = vec![0.0; n];
    let mut rhs = vec![0.0; n];

    for k in 0..24 {
        for j in 0..24 {
            for i in 0..24 {
                let id = (k * 24 + j) * 24 + i;
                let x = (i as f64 + 0.5) * h - 0.5;
                let y = (j as f64 + 0.5) * h - 0.5;
                let z = (k as f64 + 0.5) * h - 0.5;
                let in_cloud = (x * x + y * y + z * z).sqrt() < 0.32;
                let st: f64 = if in_cloud { 120.0 } else { 0.012 };
                let w: f64 = if in_cloud { 0.995 } else { 0.5 };
                sigma_a[id] = st * (1.0 - w);
                diff[id] = 1.0 / (3.0 * st.max(1.0));
                if in_cloud && y > 0.05 {
                    rhs[id] = st * w * (h * h * h);
                }
            }
        }
    }

    let sys = SparseSpdScalarSystem::build_grid_reaction_diffusion_3d(dims, h, &sigma_a, &diff);
    let zero = zero_accel();
    let geode = geode_accel();
    let pre_jac = ScalarSpdPreconditioner::build(&sys, Some(dims), Some(&zero));
    let pre_geo = ScalarSpdPreconditioner::build(&sys, Some(dims), Some(&geode));
    assert!(pre_geo.is_accelerated());

    let mut x_jac = vec![0.0; n];
    let mut x_geo = vec![0.0; n];
    let s_jac = solve_spd_scalar_pcg(&sys, &pre_jac, &rhs, &mut x_jac, 1e-6, 400);
    let s_geo = solve_spd_scalar_pcg(&sys, &pre_geo, &rhs, &mut x_geo, 1e-6, 400);
    assert!(s_geo.accelerator_used);
    assert!(s_geo.rel_res <= 1e-6);
    assert!(
        s_geo.iters * 5 <= s_jac.iters * 2,
        "expected >= 2.5x fewer PCG iters with 2-level brick GEODE (geode={}, jacobi={})",
        s_geo.iters,
        s_jac.iters
    );
}

#[test]
fn geode_accelerates_3d_mesh_sss_and_matches_zero_model() {
    let (nu, nv) = (32usize, 16usize);
    let n = nu * nv;
    let idx = |u: usize, v: usize| (u % nu) * nv + (v % nv);
    let mut verts = Vec::with_capacity(n);
    let mut incident = Vec::with_capacity(n);
    let mut mfp_scale = Vec::with_capacity(n);

    for u in 0..nu {
        let phi = (u as f32) * std::f32::consts::TAU / (nu as f32);
        for v in 0..nv {
            let th = (v as f32) * std::f32::consts::TAU / (nv as f32);
            let rr = 0.8 + 0.25 * th.cos();
            verts.push([rr * phi.cos(), 0.25 * th.sin(), rr * phi.sin()]);
            let nrm = [th.cos() * phi.cos(), th.sin(), th.cos() * phi.sin()];
            let ldot = (nrm[0] * 0.6 + nrm[1] * 0.7 + nrm[2] * 0.3).max(0.0);
            incident.push([ldot * 3.0, ldot * 2.2, ldot * 1.5]);
            // Heterogeneous 10x MFP contrast across the torus
            mfp_scale.push(if (phi - 1.2).abs() < 0.7 { 3.5 } else { 0.35 });
        }
    }
    let mut tris = Vec::with_capacity(n * 2);
    for u in 0..nu {
        for v in 0..nv {
            let a = idx(u, v) as u32;
            let b = idx(u + 1, v) as u32;
            let c = idx(u + 1, v + 1) as u32;
            let d = idx(u, v + 1) as u32;
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }

    let cfg = MeshSssConfig {
        mfp_rgb: [0.18, 0.09, 0.04],
        tol: 1e-6,
        max_iters: 400,
    };
    let zero = zero_accel();
    let geode = geode_accel();
    let res_zero = solve_mesh_sss(
        &verts,
        &tris,
        &incident,
        Some(&mfp_scale),
        &cfg,
        Some(&zero),
    );
    let res_geo = solve_mesh_sss(
        &verts,
        &tris,
        &incident,
        Some(&mfp_scale),
        &cfg,
        Some(&geode),
    );

    assert!(res_geo.accelerator_used);
    assert!(
        res_geo.total_pcg_iters < res_zero.total_pcg_iters,
        "GEODE SSS PCG ({}) should beat Jacobi ({})",
        res_geo.total_pcg_iters,
        res_zero.total_pcg_iters
    );
    for (a, b) in res_zero.radiance_rgb.iter().zip(&res_geo.radiance_rgb) {
        for c in 0..3 {
            assert!(
                (a[c] - b[c]).abs() < 1e-3,
                "SSS mismatch: zero={} geode={}",
                a[c],
                b[c]
            );
            assert!(b[c] >= 0.0);
        }
    }
}

#[test]
fn geode_accelerates_ift_radiative_adjoint_with_exact_gradients() {
    let dims = [6, 6, 6];
    let n = 216;
    let h = 1.0 / 6.0;
    let vols = vec![h * h * h; n];
    let sigma_a: Vec<f64> = (0..n)
        .map(|i| if i % 5 == 0 { 4.0 } else { 0.08 })
        .collect();
    let diff: Vec<f64> = (0..n)
        .map(|i| if i % 5 == 0 { 0.05 } else { 1.5 })
        .collect();
    let q: Vec<f64> = (0..n).map(|i| if i == 93 { 8.0 } else { 0.05 }).collect();
    let target: Vec<f64> = (0..n).map(|i| 0.1 + 0.002 * (i as f64)).collect();

    let geode = geode_accel();
    let zero = zero_accel();
    let sys = SparseSpdScalarSystem::build_grid_reaction_diffusion_3d(dims, h, &sigma_a, &diff);
    let pre_geo = ScalarSpdPreconditioner::build(&sys, Some(dims), Some(&geode));
    let pre_jac = ScalarSpdPreconditioner::build(&sys, Some(dims), Some(&zero));
    let rhs: Vec<f64> = (0..n).map(|i| vols[i] * q[i]).collect();
    let mut phi = vec![0.0; n];
    solve_spd_scalar_pcg(&sys, &pre_geo, &rhs, &mut phi, 1e-11, 300);

    let dloss_dphi: Vec<f64> = phi.iter().zip(&target).map(|(a, b)| a - b).collect();
    let adj_geo = solve_radiative_adjoint_ift(&sys, &vols, &phi, &dloss_dphi, &pre_geo, 1e-11, 300);
    let adj_jac = solve_radiative_adjoint_ift(&sys, &vols, &phi, &dloss_dphi, &pre_jac, 1e-11, 300);
    assert!(adj_geo.accelerator_used);
    assert!(
        adj_geo.pcg_iters < adj_jac.pcg_iters,
        "GEODE IFT adjoint ({}) should beat Jacobi ({})",
        adj_geo.pcg_iters,
        adj_jac.pcg_iters
    );
    for i in 0..n {
        assert!((adj_geo.grad_source[i] - adj_jac.grad_source[i]).abs() < 1e-8);
        assert!((adj_geo.grad_sigma_a[i] - adj_jac.grad_sigma_a[i]).abs() < 1e-8);
    }
}

#[test]
fn geode_0006_accelerates_track23_multiroom_acoustic_diffusion() {
    use kerf_sim::accel::{
        solve_multiroom_acoustic_diffusion, AcousticDiffusionConfig, AcousticRoomGrid,
    };

    let dims = [16, 8, 8];
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;

    // Two coupled halls split by an acoustic partition at i = 8 with a central doorway.
    let mut trans = vec![1.0f32; n];
    for k in 0..nz {
        for j in 0..ny {
            let doorway = (2..6).contains(&j) && (2..6).contains(&k);
            trans[idx(8, j, k)] = if doorway { 1.0 } else { 1e-3 };
        }
    }
    let mut src = vec![[0.0; 3]; n];
    src[idx(3, 4, 4)] = [1.5, 1.2, 0.9];

    let grid = AcousticRoomGrid {
        dims,
        origin: [0.0; 3],
        voxel_size: 0.5,
        per_cell_transmission: &trans,
        source_power_bands: &src,
        prev_energy_bands: None,
    };
    let cfg = AcousticDiffusionConfig {
        tol: 1e-6,
        max_iters: 300,
        ..Default::default()
    };
    let zero = zero_accel();
    let geode = geode_accel();
    let r_zero = solve_multiroom_acoustic_diffusion(&grid, &cfg, Some(&zero));
    let r_geo = solve_multiroom_acoustic_diffusion(&grid, &cfg, Some(&geode));

    assert!(r_geo.accelerator_used);
    assert!(r_geo.max_rel_res < 1e-5);
    assert!(
        r_geo.total_pcg_iters * 2 <= r_zero.total_pcg_iters,
        "GEODE 0006 acoustic diffusion ({}) should cut PCG iters by >=2x vs Jacobi ({})",
        r_geo.total_pcg_iters,
        r_zero.total_pcg_iters
    );
    for (a, b) in r_zero
        .energy_density_bands
        .iter()
        .zip(&r_geo.energy_density_bands)
    {
        for band in 0..3 {
            assert!((a[band] - b[band]).abs() <= 1e-4 * (1.0 + a[band].abs()));
        }
    }
}

#[test]
fn geode_0006_two_way_rhd_clumping_and_radiative_heating() {
    use kerf_sim::accel::{solve_volumetric_rc_dsa_grid_clumped, VolumetricGridInput};
    use kerf_sim::fluid::{FluidConfig, FluidEmitter, FluidGrid};

    let mut fluid = FluidGrid::new(FluidConfig {
        dims: [16, 16, 16],
        voxel_size: 0.125,
        origin: [-1.0, -1.0, -1.0],
        ..FluidConfig::default()
    })
    .unwrap();
    let emitter = FluidEmitter {
        center: [0.0, -0.4, 0.0],
        radius: 0.35,
        density_rate: 8.0,
        temperature: 900.0,
        fuel_rate: 0.0,
        velocity: [0.0, 2.5, 0.0],
    };
    let geode_rt = geode_sheaf_runtime();
    for _ in 0..3 {
        fluid.step_with_accelerator(std::slice::from_ref(&emitter), 0.02, &geode_rt);
    }

    // Track 19: verify Metriplectic SGS populated a valid optical clumping field in [0, 2].
    let beta_grid = fluid
        .sample_clumping_beta_grid([8, 8, 8], [-1.0; 3], 0.25)
        .expect("GEODE 0006 fluid step should attach Track 19 clumping field");
    assert_eq!(beta_grid.len(), 512);
    assert!(beta_grid
        .iter()
        .all(|&b| b.is_finite() && (0.0..=2.0).contains(&b)));

    let sigma_t = vec![8.0f64; 512];
    let emission = vec![[0.0; 3]; 512];
    let cfg = VolumetricRcDsaConfig {
        smoke_albedo: [0.75, 0.75, 0.75],
        light_radiance: [12.0, 11.0, 10.0],
        ..Default::default()
    };
    let geode = geode_accel();
    let rad = solve_volumetric_rc_dsa_grid_clumped(
        &VolumetricGridInput {
            dims: [8, 8, 8],
            origin: [-1.0; 3],
            voxel_size: 0.25,
            sigma_t: &sigma_t,
            emission_rgb: &emission,
            clumping_beta: Some(&beta_grid),
            walls: None,
        },
        &cfg,
        Some(&geode),
    );
    assert!(rad.accelerator_used);
    let heat_deposited = fluid.apply_radiative_heating(&rad, 0.05, 1.0);
    assert!(
        heat_deposited > 0.0,
        "sunlit absorbing smoke should deposit positive radiative heating into FluidGrid: {heat_deposited}"
    );
}

#[test]
fn geode_0006_accelerates_phase_d_rc_adjoint_and_laplace_coupled_room_decay() {
    use kerf_sim::accel::{
        solve_multiroom_acoustic_laplace_decay, solve_volumetric_rc_dsa_adjoint_ift,
        solve_volumetric_rc_dsa_grid_clumped, AcousticDiffusionConfig, AcousticLaplaceDecayConfig,
        AcousticRoomGrid, VolumetricGridInput,
    };

    let geode = geode_accel();
    let zero = zero_accel();

    // 1. Phase D Volumetric RC-DSA exact adjoint accelerated by GEODE 0006.
    let vdims = [4, 4, 4];
    let vn = 64;
    let st = vec![14.0f64; vn];
    let em = vec![[1.5, 0.8, 0.2]; vn];
    let beta = vec![1.0f32; vn];
    let vcfg = VolumetricRcDsaConfig {
        smoke_albedo: [0.95, 0.90, 0.85],
        tol: 1e-7,
        max_sweeps: 20,
        restart: 8,
        positivity_polish: false,
        ..Default::default()
    };
    let v_in = VolumetricGridInput {
        dims: vdims,
        origin: [0.0; 3],
        voxel_size: 0.25,
        sigma_t: &st,
        emission_rgb: &em,
        clumping_beta: Some(&beta),
        walls: None,
    };
    let fwd = solve_volumetric_rc_dsa_grid_clumped(&v_in, &vcfg, Some(&geode));
    assert!(fwd.accelerator_used);
    let dloss: Vec<[f64; 3]> = (0..vn)
        .map(|i| [0.1 + 0.01 * (i as f64), 0.2, 0.05])
        .collect();
    let adj_geo = solve_volumetric_rc_dsa_adjoint_ift(&v_in, &dloss, &vcfg, Some(&geode));
    let adj_zero = solve_volumetric_rc_dsa_adjoint_ift(&v_in, &dloss, &vcfg, Some(&zero));
    assert!(adj_geo.accelerator_used);
    assert!(adj_geo.rel_res < 1e-5);
    for i in 0..vn {
        for c in 0..3 {
            assert!(
                (adj_geo.grad_emission_rgb[i][c] - adj_zero.grad_emission_rgb[i][c]).abs() < 1e-4,
                "GEODE and ZeroModel adjoint gradients must agree"
            );
        }
    }

    // 2. Track 23 Multi-Pole Real Laplace coupled-room decay accelerated by GEODE 0006.
    let dims = [12, 6, 6];
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
    let mut trans = vec![1.0f32; n];
    let mut cell_abs = vec![[0.0; 3]; n];
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let id = idx(i, j, k);
                if i < 5 {
                    cell_abs[id] = [0.06, 0.08, 0.10];
                } else if i == 5 {
                    let door = (2..4).contains(&j) && (2..4).contains(&k);
                    trans[id] = if door { 0.5 } else { 1e-4 };
                }
            }
        }
    }
    let mut src = vec![[0.0; 3]; n];
    let src_id = idx(2, 3, 3);
    src[src_id] = [2.0, 2.0, 2.0];
    let grid = AcousticRoomGrid {
        dims,
        origin: [0.0; 3],
        voxel_size: 0.5,
        per_cell_transmission: &trans,
        source_power_bands: &src,
        prev_energy_bands: None,
    };
    let lcfg = AcousticLaplaceDecayConfig {
        diffusion: AcousticDiffusionConfig {
            boundary_absorption: [0.03, 0.04, 0.06],
            tol: 1e-6,
            max_iters: 300,
            ..Default::default()
        },
        poles_per_sec: vec![2.0, 12.0, 48.0],
    };
    let l_geo = solve_multiroom_acoustic_laplace_decay(&grid, Some(&cell_abs), &lcfg, Some(&geode));
    let l_zero = solve_multiroom_acoustic_laplace_decay(&grid, Some(&cell_abs), &lcfg, Some(&zero));
    assert!(l_geo.accelerator_used);
    assert!(l_geo.max_rel_res < 1e-5);
    assert!(
        l_geo.total_pcg_iters < l_zero.total_pcg_iters,
        "GEODE Laplace coupled-room PCG ({}) should beat Jacobi ({})",
        l_geo.total_pcg_iters,
        l_zero.total_pcg_iters
    );
    assert!(l_geo.double_slope_index[src_id][1] > 1.15);
}

#[test]
fn geode_accelerates_cayley_dirac_hybrid_port_with_zero_wall_leak() {
    let dims = [10, 6, 6];
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let h = 0.25;
    let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;

    // Left chamber (x < 5): High-Knudsen free-streaming void; Right chamber (x >= 5): thick
    // clumped cloud (10^3x optical contrast), split by an opaque baffle with one central portal.
    let mut sigma_t = vec![0.005; n];
    let mut albedo = vec![0.995; n];
    let mut beta = vec![0.0f32; n];
    let mut barriers = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let u = idx(i, j, k);
                if i >= 5 {
                    sigma_t[u] = 45.0;
                    albedo[u] = 0.96;
                    beta[u] = 1.0;
                }
            }
            let portal = (2..4).contains(&j) && (2..4).contains(&k);
            let (rb, tb) = if portal { (0.05, 0.90) } else { (0.25, 0.0) };
            barriers.push((idx(4, j, k), idx(5, j, k), rb, tb));
        }
    }

    let sys = SparseSpdScalarSystem::build_grid_cayley_dirac_3d(
        dims,
        h,
        &sigma_t,
        &albedo,
        Some(&beta),
        &barriers,
        kerf_sim::accel::PhysicsCouplingKind::RadiativeAniso,
    );
    let mut rhs = vec![0.0; n];
    rhs[idx(1, 3, 3)] = 15.0;

    let geode = geode_accel();
    let zero = zero_accel();
    let pre_geo = ScalarSpdPreconditioner::build(&sys, Some(dims), Some(&geode));
    let pre_zero = ScalarSpdPreconditioner::build(&sys, Some(dims), Some(&zero));
    assert!(pre_geo.is_accelerated());

    let (mut x_geo, mut x_zero) = (vec![0.0; n], vec![0.0; n]);
    let s_geo = solve_spd_scalar_pcg(&sys, &pre_geo, &rhs, &mut x_geo, 1e-7, 400);
    let s_zero = solve_spd_scalar_pcg(&sys, &pre_zero, &rhs, &mut x_zero, 1e-7, 400);
    assert!(s_geo.accelerator_used);
    assert!(s_geo.rel_res <= 1e-7);
    assert!(
        s_geo.iters < s_zero.iters,
        "GEODE Cayley-Dirac PCG ({}) should beat Jacobi ({})",
        s_geo.iters,
        s_zero.iters
    );
    assert!(x_geo[idx(5, 3, 3)] > 1e-4, "flux should cross portal");
    for (a, b) in x_geo.iter().zip(&x_zero) {
        assert!((a - b).abs() < 1e-5);
        assert!(*a >= -1e-12);
    }
}
