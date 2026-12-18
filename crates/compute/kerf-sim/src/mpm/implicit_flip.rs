//! Matrix-free Implicit MPM (`iMPM`, Stomakhin et al. 2013 / Gast et al. 2015) and Narrow-Band
//! FLIP-APIC hybrid velocity transfer for [`MpmSolver`].
//!
//! - **Matrix-Free Implicit MPM ([`MpmIntegrator::ImplicitCg`])**: solves the linearized backward-
//!   Euler velocity increment system `(M + dt^2 K) dv = dt (M g + f_int(F^n))` on active Eulerian
//!   grid nodes (`m_i > 0`) via Jacobi-preconditioned Conjugate Gradient, using a provably
//!   Symmetric Positive Semidefinite (SPD) Kirchhoff stress tangent `A_p[dL]`. Removes the elastic
//!   acoustic wave-speed CFL bottleneck (`sqrt(E / rho)`), allowing stiff Neo-Hookean / Snow
//!   solids to step stably with 5–20x larger timesteps than explicit MLS-MPM.
//! - **Narrow-Band FLIP-APIC Blending (`MpmConfig::flip_ratio`)**: separates pure momentum P2G
//!   velocity `v_prev` from force-updated velocity `v_new`, blending interior/splash particles
//!   via `v_p = (1 - alpha) v_pic + alpha (v_p + v_pic - v_prev_pic)` with smooth boundary taper
//!   near domain walls, preserving high-energy liquid splashes while keeping APIC affine `C_p`.

use super::transfer::{build_impm_geode_graph, Bands, Stencil, PER_THREAD};
use super::{
    add_id_scaled, bspline_weights, det33, kirchhoff_stress, lame_params, mul33, mul33_t,
    reconstruct_svd, svd33, MpmMaterial, MpmParticle, MpmSolver, M3, ZERO3,
};
use rayon::prelude::*;

/// Time integration scheme for [`MpmSolver`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum MpmIntegrator {
    /// Classic explicit MLS-MPM / APIC (default; bounded by elastic acoustic wave-speed CFL).
    #[default]
    ExplicitApic,
    /// Matrix-free Implicit MPM (`iMPM`) solving `(M + dt^2 K) dv = dt (M g + f_int)` via
    /// Jacobi-preconditioned Conjugate Gradient on active grid nodes.
    ImplicitCg {
        /// Maximum CG iterations per substep (typically `16..=48`).
        max_cg_iters: usize,
        /// Relative M-weighted residual tolerance (typically `1e-4`).
        tol: f64,
    },
}

/// Precomputed per-particle stencil & SPD tangent elasticity parameters cached once per substep
/// so inner matrix-free CG iterations perform zero SVDs, logs, or powers.
struct ParticleTangent {
    stencil: Stencil,
    vol0: f64,
    fft: M3,
    mu: f64,
    lambda: f64,
    alpha_psd: f64,
    mode: TangentMode,
}

#[derive(Clone, Copy)]
enum TangentMode {
    NeoHookean,
    SymLinear,
}

/// Evaluate exact SPD-projected Kirchhoff tangent action `A_p[dL]` satisfying
/// `<X, A_p[Y]> == <Y, A_p[X]>` and `<X, A_p[X]> >= 0` for all 3x3 velocity gradients `X, Y`.
#[inline]
fn eval_stress_tangent(pt: &ParticleTangent, dl: M3) -> M3 {
    let tr = dl[0][0] + dl[1][1] + dl[2][2];
    match pt.mode {
        TangentMode::NeoHookean => {
            // `A[dL] = mu * dL * (F F^T) + alpha_psd * dL^T + lambda * tr(dL) * I`
            // with `0 <= alpha_psd <= 0.99 * mu * min(lambda_min(F F^T), 1.0)` guaranteeing SPD.
            let dl_b = mul33(dl, pt.fft);
            let mut out = ZERO3;
            for r in 0..3 {
                for c in 0..3 {
                    out[r][c] = pt.mu * dl_b[r][c] + pt.alpha_psd * dl[c][r];
                }
                out[r][r] += pt.lambda * tr;
            }
            out
        }
        TangentMode::SymLinear => {
            // `A[dL] = 2 * mu * sym(dL) + lambda * tr(dL) * I` (strictly symmetric & PSD).
            let mut out = ZERO3;
            for r in 0..3 {
                for c in 0..3 {
                    out[r][c] = pt.mu * (dl[r][c] + dl[c][r]);
                }
                out[r][r] += pt.lambda * tr;
            }
            out
        }
    }
}

/// Mask normal components of nodal vector `v` on domain wall cells (`ix <= pad`, `ix >= hi_x`,
/// etc.) to keep the constrained subspace projection `Pi` symmetric during CG.
#[inline]
fn project_wall_mask(
    v: &mut [f64; 3],
    idx: usize,
    stride_y: usize,
    stride_z: usize,
    pad: usize,
    hi: [usize; 3],
) {
    let iz = idx / stride_z;
    let rem = idx - iz * stride_z;
    let iy = rem / stride_y;
    let ix = rem - iy * stride_y;
    if ix <= pad || ix >= hi[0] {
        v[0] = 0.0;
    }
    if iy <= pad || iy >= hi[1] {
        v[1] = 0.0;
    }
    if iz <= pad || iz >= hi[2] {
        v[2] = 0.0;
    }
}

/// Borrowed grid geometry & mass layout for matrix-free iMPM operator application.
struct ImpmGrid<'a> {
    tangents: &'a [ParticleTangent],
    bands: &'a Bands,
    active_nodes: &'a [usize],
    grid_mass: &'a [f64],
    dims: [usize; 3],
    dx: f64,
    dt: f64,
    pad: usize,
    hi: [usize; 3],
}

/// Reusable full-grid scratch buffers for matrix-free CG iterations.
struct ImpmScratch {
    u_full: Vec<[f64; 3]>,
    ku_full: Vec<[f64; 3]>,
    stress: Vec<M3>,
}

/// Matrix-free SPD operator application `out = Pi (M + dt^2 K) Pi u` on active grid nodes.
fn apply_impm_operator(
    grid: &ImpmGrid<'_>,
    scratch: &mut ImpmScratch,
    u_active: &[[f64; 3]],
    out_active: &mut [[f64; 3]],
) {
    let [nx, ny, nz] = grid.dims;
    let stride_y = nx;
    let stride_z = nx * ny;
    let d_inv = 4.0 / (grid.dx * grid.dx);
    let dt2 = grid.dt * grid.dt;

    for (&idx, &u) in grid.active_nodes.iter().zip(u_active.iter()) {
        let mut um = u;
        project_wall_mask(&mut um, idx, stride_y, stride_z, grid.pad, grid.hi);
        scratch.u_full[idx] = um;
        scratch.ku_full[idx] = [0.0; 3];
    }

    let ImpmScratch {
        u_full,
        ku_full,
        stress,
    } = scratch;
    let tangents = grid.tangents.par_iter().with_min_len(PER_THREAD);
    tangents
        .map(|pt| {
            let mut dl = ZERO3;
            let layers = 0..nz;
            pt.stencil.each(
                grid.dims,
                grid.dx,
                &layers,
                #[inline(always)]
                |n, w, dp| {
                    let u = u_full[n];
                    let s = w * d_inv;
                    for r in 0..3 {
                        dl[r][0] += s * u[r] * dp[0];
                        dl[r][1] += s * u[r] * dp[1];
                        dl[r][2] += s * u[r] * dp[2];
                    }
                },
            );
            eval_stress_tangent(pt, dl)
        })
        .collect_into_vec(stress);
    let ku_bands = ku_full.par_chunks_mut(grid.bands.nodes());
    grid.bands.fill(ku_bands, |ku, layers, inside| {
        for &i in inside {
            let (pt, a_dl) = (&grid.tangents[i as usize], stress[i as usize]);
            let k_scale = pt.vol0 * d_inv;
            pt.stencil.each(
                grid.dims,
                grid.dx,
                layers,
                #[inline(always)]
                |n, w, dp| {
                    let sw = w * k_scale;
                    let dst = &mut ku[n];
                    dst[0] += sw * (a_dl[0][0] * dp[0] + a_dl[0][1] * dp[1] + a_dl[0][2] * dp[2]);
                    dst[1] += sw * (a_dl[1][0] * dp[0] + a_dl[1][1] * dp[1] + a_dl[1][2] * dp[2]);
                    dst[2] += sw * (a_dl[2][0] * dp[0] + a_dl[2][1] * dp[1] + a_dl[2][2] * dp[2]);
                },
            );
        }
    });

    // 3. Combine `(M + dt^2 K) u` and project onto constrained boundary subspace `Pi`.
    for (slot, (&idx, &u)) in out_active
        .iter_mut()
        .zip(grid.active_nodes.iter().zip(u_active.iter()))
    {
        let m = grid.grid_mass[idx];
        let ku = ku_full[idx];
        let mut um = u;
        project_wall_mask(&mut um, idx, stride_y, stride_z, grid.pad, grid.hi);
        let mut val = [
            m * um[0] + dt2 * ku[0],
            m * um[1] + dt2 * ku[1],
            m * um[2] + dt2 * ku[2],
        ];
        project_wall_mask(&mut val, idx, stride_y, stride_z, grid.pad, grid.hi);
        *slot = val;
    }
}

/// Build per-particle tangent elasticity cache once per implicit substep.
fn build_particle_tangents(solver: &MpmSolver, dt: f64) -> Vec<ParticleTangent> {
    let dx = solver.config.voxel_size;
    let inv_dx = 1.0 / dx;
    let origin = solver.config.origin;
    let material = solver.config.material;

    solver
        .particles
        .par_iter()
        .with_min_len(PER_THREAD)
        .map(|p| {
            let (fft, mu, lambda, alpha_psd, mode) = match material {
                MpmMaterial::NeoHookean {
                    youngs_modulus,
                    poisson_ratio,
                } => {
                    let (mu, lambda) = lame_params(youngs_modulus, poisson_ratio);
                    let j = det33(p.f).max(0.15);
                    let (_, s, _) = svd33(p.f);
                    let s_min = s[0].min(s[1]).min(s[2]).max(0.15);
                    let s_min_sq = s_min * s_min;
                    let alpha_psd =
                        (mu - lambda * j.ln()).clamp(0.0, 0.99 * mu * s_min_sq.min(1.0));
                    (
                        mul33_t(p.f, p.f),
                        mu,
                        lambda,
                        alpha_psd,
                        TangentMode::NeoHookean,
                    )
                }
                MpmMaterial::Snow {
                    youngs_modulus,
                    poisson_ratio,
                    hardening,
                    ..
                } => {
                    let (mu0, lambda0) = lame_params(youngs_modulus, poisson_ratio);
                    let h = (hardening.clamp(0.0, 20.0) * (1.0 - p.jp))
                        .clamp(-10.0, 6.0)
                        .exp();
                    (ZERO3, mu0 * h, lambda0 * h, 0.0, TangentMode::SymLinear)
                }
                MpmMaterial::Liquid {
                    bulk_modulus,
                    gamma,
                    viscosity,
                } => {
                    let j = p.jp.clamp(0.25, 4.0);
                    let k_eff = (gamma * bulk_modulus * j.powf(-gamma)).max(0.0);
                    let mu_eff = (viscosity / dt.max(1e-6)).max(0.0);
                    (ZERO3, mu_eff, k_eff, 0.0, TangentMode::SymLinear)
                }
            };

            ParticleTangent {
                stencil: Stencil::at(p.pos, origin, inv_dx),
                vol0: p.vol0,
                fft,
                mu,
                lambda,
                alpha_psd,
                mode,
            }
        })
        .collect()
}

/// Execute one MPM substep using matrix-free Implicit CG (`iMPM`) and/or Narrow-Band FLIP-APIC
/// velocity transfer, returning `true` when `ImplicitCg` used a GEODE SPD preconditioner.
pub(super) fn substep_implicit_or_flip(
    solver: &mut MpmSolver,
    dt: f64,
    solids: &[crate::coupling::DynamicSolid],
    reactions: &mut [crate::coupling::SolidReaction],
    momentum_residual_out: &mut f64,
    oracle_reg: Option<&kerf_oracle::OracleRegistry>,
) -> bool {
    let mut used_geode = false;
    let [nx, ny, nz] = solver.config.dims;
    let dx = solver.config.voxel_size;
    let inv_dx = 1.0 / dx;
    let origin = solver.config.origin;
    let gravity = solver.config.gravity;
    let material = solver.config.material;
    let pad = solver
        .config
        .boundary_pad
        .min(nx / 3)
        .min(ny / 3)
        .min(nz / 3);
    let hi = [nx - 1 - pad, ny - 1 - pad, nz - 1 - pad];
    let friction = solver.config.boundary_friction.clamp(0.0, 1.0);
    let damp = (-solver.config.linear_damping.max(0.0) * dt).exp();
    let flip_ratio = solver.config.flip_ratio.clamp(0.0, 0.99);
    let stride_y = nx;
    let stride_z = nx * ny;
    let d_inv = 4.0 * inv_dx * inv_dx;
    let n_cells = solver.grid_mass.len();

    // 1. Pure-momentum (`prev`) accumulators next to the mass and stress-impulse (`grid_v`) ones.
    let mut prev_vx = vec![0.0_f64; n_cells];
    let mut prev_vy = vec![0.0_f64; n_cells];
    let mut prev_vz = vec![0.0_f64; n_cells];

    // 2. Separated P2G: scatter pure APIC momentum into `prev_v*` and stress impulse `-dt V0 D^-1 tau`
    //    into `grid_v*` so both Narrow-Band FLIP and Implicit CG have exact pre-force velocities.
    let particles = &solver.particles;
    let stresses: Vec<M3> = particles
        .par_iter()
        .with_min_len(PER_THREAD)
        .map(|p| kirchhoff_stress(p, material))
        .collect();
    let stencil = |p: &MpmParticle| Stencil::at(p.pos, origin, inv_dx);
    let dims = solver.config.dims;
    let bands = Bands::new(dims, particles.iter().map(stencil));
    let nodes = bands.nodes();
    bands.fill(
        solver
            .grid_mass
            .par_chunks_mut(nodes)
            .zip(prev_vx.par_chunks_mut(nodes))
            .zip(prev_vy.par_chunks_mut(nodes))
            .zip(prev_vz.par_chunks_mut(nodes))
            .zip(solver.grid_vx.par_chunks_mut(nodes))
            .zip(solver.grid_vy.par_chunks_mut(nodes))
            .zip(solver.grid_vz.par_chunks_mut(nodes)),
        |((((((mass, px), py), pz), vx), vy), vz), layers, inside| {
            for band in [&mut *mass, &mut *vx, &mut *vy, &mut *vz] {
                band.fill(0.0);
            }
            for &i in inside {
                let (p, tau) = (&particles[i as usize], stresses[i as usize]);
                let (m, affine) = (p.mass, p.c);
                let stress_scale = -dt * p.vol0 * d_inv;
                let mv = p.vel.map(|v| p.mass * v);
                let along = |m: &M3, r: usize, d: [f64; 3]| {
                    m[r][0] * d[0] + m[r][1] * d[1] + m[r][2] * d[2]
                };
                stencil(p).each(
                    dims,
                    dx,
                    layers,
                    #[inline(always)]
                    |n, w, d| {
                        mass[n] += w * m;
                        px[n] += w * (mv[0] + m * along(&affine, 0, d));
                        py[n] += w * (mv[1] + m * along(&affine, 1, d));
                        pz[n] += w * (mv[2] + m * along(&affine, 2, d));
                        vx[n] += w * stress_scale * along(&tau, 0, d);
                        vy[n] += w * stress_scale * along(&tau, 1, d);
                        vz[n] += w * stress_scale * along(&tau, 2, d);
                    },
                );
            }
        },
    );

    // 3. Collect active nodes & normalize pre-force velocity `v_prev`.
    let mut active_nodes = Vec::new();
    for idx in 0..n_cells {
        let m = solver.grid_mass[idx];
        if m > 1e-12 {
            let inv_m = 1.0 / m;
            prev_vx[idx] *= inv_m;
            prev_vy[idx] *= inv_m;
            prev_vz[idx] *= inv_m;
            active_nodes.push(idx);
        } else {
            prev_vx[idx] = 0.0;
            prev_vy[idx] = 0.0;
            prev_vz[idx] = 0.0;
            solver.grid_vx[idx] = 0.0;
            solver.grid_vy[idx] = 0.0;
            solver.grid_vz[idx] = 0.0;
        }
    }

    // 4. Compute grid velocity update via either Matrix-Free Implicit CG or Explicit force update.
    match solver.config.integrator {
        MpmIntegrator::ExplicitApic => {
            for &idx in &active_nodes {
                let inv_m = 1.0 / solver.grid_mass[idx];
                solver.grid_vx[idx] =
                    (prev_vx[idx] + solver.grid_vx[idx] * inv_m + gravity[0] * dt) * damp;
                solver.grid_vy[idx] =
                    (prev_vy[idx] + solver.grid_vy[idx] * inv_m + gravity[1] * dt) * damp;
                solver.grid_vz[idx] =
                    (prev_vz[idx] + solver.grid_vz[idx] * inv_m + gravity[2] * dt) * damp;
            }
        }
        MpmIntegrator::ImplicitCg { max_cg_iters, tol } => {
            let n_act = active_nodes.len();
            let tangents = build_particle_tangents(solver, dt);
            let mut rhs = vec![[0.0; 3]; n_act];
            let mut v_prev_act = vec![[0.0; 3]; n_act];
            for (k, &idx) in active_nodes.iter().enumerate() {
                let m = solver.grid_mass[idx];
                let mut r = [
                    solver.grid_vx[idx] + m * gravity[0] * dt,
                    solver.grid_vy[idx] + m * gravity[1] * dt,
                    solver.grid_vz[idx] + m * gravity[2] * dt,
                ];
                project_wall_mask(&mut r, idx, stride_y, stride_z, pad, hi);
                rhs[k] = r;
                v_prev_act[k] = [prev_vx[idx], prev_vy[idx], prev_vz[idx]];
            }

            // Also include `-dt^2 K v^n`? Notice `(M + dt^2 K) dv = r0 - dt^2 K v^n` corresponds to
            // exact backward Euler `F^{n+1} = (I + dt grad v^{n+1}) F^n`, where `v^{n+1} = v^n + dv`.
            // Computing `b = r0 - dt^2 K (Pi v^n)` directly stabilizes high-velocity impacts too!
            let impm_grid = ImpmGrid {
                tangents: &tangents,
                bands: &bands,
                active_nodes: &active_nodes,
                grid_mass: &solver.grid_mass,
                dims: solver.config.dims,
                dx,
                dt,
                pad,
                hi,
            };
            let mut impm_scratch = ImpmScratch {
                u_full: vec![[0.0; 3]; n_cells],
                ku_full: vec![[0.0; 3]; n_cells],
                stress: Vec::new(),
            };
            let mut av_prev = vec![[0.0; 3]; n_act];
            apply_impm_operator(&impm_grid, &mut impm_scratch, &v_prev_act, &mut av_prev);
            // Since `av_prev = M v^n + dt^2 K v^n`, `dt^2 K v^n = av_prev - M (Pi v^n)`.
            for (k, &idx) in active_nodes.iter().enumerate() {
                let m = solver.grid_mass[idx];
                let mut vm = v_prev_act[k];
                project_wall_mask(&mut vm, idx, stride_y, stride_z, pad, hi);
                for c in 0..3 {
                    let dt2_kv = av_prev[k][c] - m * vm[c];
                    rhs[k][c] -= dt2_kv;
                }
            }

            let geode_op = if n_act >= 8
                && let Some(slot) = oracle_reg
                    .and_then(|r| r.embedded.variational_step.as_deref())
                    .filter(|s| s.descriptor().kind != kerf_oracle::OracleBackendKind::ZeroModel)
            {
                let sum: f64 = tangents
                    .iter()
                    .map(|t| (2.0 * t.mu + t.lambda).max(0.0) * t.vol0)
                    .sum();
                let avg_mod = ((sum / n_act as f64) * (dt * dt / (dx * dx).max(1e-12))) as f32;
                let (graph, g_phys) = build_impm_geode_graph(
                    impm_grid.dims,
                    dx,
                    &active_nodes,
                    &solver.grid_mass,
                    avg_mod.max(1e-4),
                    &rhs,
                );
                slot.build_spd_operator_from_graph(&graph, &g_phys)
                    .and_then(Result::ok)
            } else {
                None
            };
            used_geode = geode_op.is_some();
            let dv = solve_impm_cg(
                &impm_grid,
                &mut impm_scratch,
                rhs,
                max_cg_iters,
                tol,
                geode_op.as_deref(),
            );

            for (k, &idx) in active_nodes.iter().enumerate() {
                solver.grid_vx[idx] = (prev_vx[idx] + dv[k][0]) * damp;
                solver.grid_vy[idx] = (prev_vy[idx] + dv[k][1]) * damp;
                solver.grid_vz[idx] = (prev_vz[idx] + dv[k][2]) * damp;
            }
        }
    }

    // 5. Separating domain wall contact + Coulomb tangential friction.
    for &idx in &active_nodes {
        let iz = idx / stride_z;
        let rem = idx - iz * stride_z;
        let iy = rem / stride_y;
        let ix = rem - iy * stride_y;
        let mut ux = solver.grid_vx[idx];
        let mut uy = solver.grid_vy[idx];
        let mut uz = solver.grid_vz[idx];
        if (ix <= pad && ux < 0.0) || (ix >= hi[0] && ux > 0.0) {
            ux = 0.0;
            uy *= 1.0 - friction;
            uz *= 1.0 - friction;
        }
        if (iy <= pad && uy < 0.0) || (iy >= hi[1] && uy > 0.0) {
            uy = 0.0;
            ux *= 1.0 - friction;
            uz *= 1.0 - friction;
        }
        if (iz <= pad && uz < 0.0) || (iz >= hi[2] && uz > 0.0) {
            uz = 0.0;
            ux *= 1.0 - friction;
            uy *= 1.0 - friction;
        }
        solver.grid_vx[idx] = ux;
        solver.grid_vy[idx] = uy;
        solver.grid_vz[idx] = uz;
    }

    // 5b. Two-way dynamic solid SDF coupling (shared with explicit path).
    apply_solid_boundaries(solver, solids, reactions, momentum_residual_out);

    // 6. Parallel G2P with Narrow-Band FLIP-APIC velocity blending, PIC advection, & F update.
    let grid_vx = &solver.grid_vx;
    let grid_vy = &solver.grid_vy;
    let grid_vz = &solver.grid_vz;
    let min_pos = [
        origin[0] + (pad as f64 + 0.5) * dx,
        origin[1] + (pad as f64 + 0.5) * dx,
        origin[2] + (pad as f64 + 0.5) * dx,
    ];
    let max_pos = [
        origin[0] + (hi[0] as f64 - 0.5) * dx,
        origin[1] + (hi[1] as f64 - 0.5) * dx,
        origin[2] + (hi[2] as f64 - 0.5) * dx,
    ];

    solver.particles.par_iter_mut().for_each(|p| {
        let gx = (p.pos[0] - origin[0]) * inv_dx;
        let gy = (p.pos[1] - origin[1]) * inv_dx;
        let gz = (p.pos[2] - origin[2]) * inv_dx;
        let bx = (gx - 0.5).floor() as isize;
        let by = (gy - 0.5).floor() as isize;
        let bz = (gz - 0.5).floor() as isize;
        let fx = gx - bx as f64;
        let fy = gy - by as f64;
        let fz = gz - bz as f64;
        let wx = bspline_weights(fx);
        let wy = bspline_weights(fy);
        let wz = bspline_weights(fz);

        let mut v_pic = [0.0; 3];
        let mut v_prev_pic = [0.0; 3];
        let mut new_c = ZERO3;

        for (dz, &wzk) in wz.iter().enumerate() {
            let iz = bz + dz as isize;
            if iz < 0 || iz >= nz as isize {
                continue;
            }
            let dpos_z = (dz as f64 - fz) * dx;
            let base_z = iz as usize * stride_z;
            for (dy, &wyj) in wy.iter().enumerate() {
                let iy = by + dy as isize;
                if iy < 0 || iy >= ny as isize {
                    continue;
                }
                let dpos_y = (dy as f64 - fy) * dx;
                let w_yz = wyj * wzk;
                let base_yz = base_z + iy as usize * stride_y;
                for (dx_i, &wxi) in wx.iter().enumerate() {
                    let ix = bx + dx_i as isize;
                    if ix < 0 || ix >= nx as isize {
                        continue;
                    }
                    let w = wxi * w_yz;
                    if w <= 0.0 {
                        continue;
                    }
                    let dpos_x = (dx_i as f64 - fx) * dx;
                    let idx = base_yz + ix as usize;
                    let gv = [grid_vx[idx], grid_vy[idx], grid_vz[idx]];
                    v_pic[0] += w * gv[0];
                    v_pic[1] += w * gv[1];
                    v_pic[2] += w * gv[2];
                    if flip_ratio > 0.0 {
                        v_prev_pic[0] += w * prev_vx[idx];
                        v_prev_pic[1] += w * prev_vy[idx];
                        v_prev_pic[2] += w * prev_vz[idx];
                    }
                    let s = w * d_inv;
                    for r in 0..3 {
                        new_c[r][0] += s * gv[r] * dpos_x;
                        new_c[r][1] += s * gv[r] * dpos_y;
                        new_c[r][2] += s * gv[r] * dpos_z;
                    }
                }
            }
        }

        // Narrow-band FLIP taper near solid domain boundaries prevents wall-jitter while
        // keeping full low-dissipation FLIP momentum in interior & splashing zones.
        let new_vel = if flip_ratio > 0.0 {
            let wall_dist = (0..3)
                .map(|k| (p.pos[k] - min_pos[k]).min(max_pos[k] - p.pos[k]))
                .fold(f64::INFINITY, f64::min);
            let band_factor = (wall_dist / dx).clamp(0.0, 1.0);
            let alpha = flip_ratio * band_factor;
            [
                (1.0 - alpha) * v_pic[0] + alpha * (p.vel[0] + v_pic[0] - v_prev_pic[0]),
                (1.0 - alpha) * v_pic[1] + alpha * (p.vel[1] + v_pic[1] - v_prev_pic[1]),
                (1.0 - alpha) * v_pic[2] + alpha * (p.vel[2] + v_pic[2] - v_prev_pic[2]),
            ]
        } else {
            v_pic
        };

        p.vel = new_vel;
        p.c = new_c;
        for k in 0..3 {
            // Smooth PIC advection prevents particle clumping while FLIP preserves kinetic energy.
            let next_x = p.pos[k] + dt * v_pic[k];
            if next_x < min_pos[k] {
                p.pos[k] = min_pos[k];
                if p.vel[k] < 0.0 {
                    p.vel[k] = 0.0;
                }
            } else if next_x > max_pos[k] {
                p.pos[k] = max_pos[k];
                if p.vel[k] > 0.0 {
                    p.vel[k] = 0.0;
                }
            } else {
                p.pos[k] = next_x;
            }
        }

        match material {
            MpmMaterial::Liquid { .. } => {
                let tr_c = new_c[0][0] + new_c[1][1] + new_c[2][2];
                p.jp = (p.jp * (1.0 + dt * tr_c)).clamp(0.25, 4.0);
            }
            MpmMaterial::NeoHookean { .. } => {
                let inc = add_id_scaled(new_c, dt);
                p.f = mul33(inc, p.f);
                let j = det33(p.f);
                if !j.is_finite() || j < 0.15 {
                    let (u, mut s, v) = svd33(p.f);
                    for sv in &mut s {
                        *sv = sv.clamp(0.55, 2.5);
                    }
                    p.f = reconstruct_svd(u, s, v);
                }
            }
            MpmMaterial::Snow {
                critical_compression,
                critical_stretch,
                ..
            } => {
                let inc = add_id_scaled(new_c, dt);
                let f_trial = mul33(inc, p.f);
                let (u, s, v) = svd33(f_trial);
                let lo = (1.0 - critical_compression.clamp(1e-3, 0.45)).max(0.2);
                let hi = 1.0 + critical_stretch.clamp(1e-3, 0.5);
                let mut clamped = [0.0; 3];
                let mut ratio = 1.0;
                for k in 0..3 {
                    let sk = s[k].max(1e-5);
                    clamped[k] = sk.clamp(lo, hi);
                    ratio *= sk / clamped[k];
                }
                p.f = reconstruct_svd(u, clamped, v);
                p.jp = (p.jp * ratio).clamp(0.1, 20.0);
            }
        }
    });
    used_geode
}

/// Shared AABB-culled two-way dynamic solid SDF boundary projection with exact Newton 3rd-law
/// linear/angular impulse and Robin added-mass accounting.
pub(super) fn apply_solid_boundaries(
    solver: &mut MpmSolver,
    solids: &[crate::coupling::DynamicSolid],
    reactions: &mut [crate::coupling::SolidReaction],
    momentum_residual_out: &mut f64,
) {
    if solids.is_empty() || reactions.len() != solids.len() {
        return;
    }
    let [nx, ny, nz] = solver.config.dims;
    let dx = solver.config.voxel_size;
    let inv_dx = 1.0 / dx;
    let origin = solver.config.origin;
    let stride_y = nx;
    let stride_z = nx * ny;
    let margin = 0.5 * dx;
    let mut sum_dp_mpm = [0.0f64; 3];
    let mut sum_dp_solid = [0.0f64; 3];
    for (si, solid) in solids.iter().enumerate() {
        let (ix0, ix1, iy0, iy1, iz0, iz1) = if let Some((wlo, whi)) = solid.world_aabb(margin + dx)
        {
            let lo_x = ((wlo[0] - origin[0]) * inv_dx).floor() as isize;
            let hi_x_b = ((whi[0] - origin[0]) * inv_dx).ceil() as isize;
            let lo_y = ((wlo[1] - origin[1]) * inv_dx).floor() as isize;
            let hi_y_b = ((whi[1] - origin[1]) * inv_dx).ceil() as isize;
            let lo_z = ((wlo[2] - origin[2]) * inv_dx).floor() as isize;
            let hi_z_b = ((whi[2] - origin[2]) * inv_dx).ceil() as isize;
            if hi_x_b < 0
                || lo_x >= nx as isize
                || hi_y_b < 0
                || lo_y >= ny as isize
                || hi_z_b < 0
                || lo_z >= nz as isize
            {
                continue;
            }
            (
                lo_x.max(0) as usize,
                hi_x_b.min((nx - 1) as isize) as usize,
                lo_y.max(0) as usize,
                hi_y_b.min((ny - 1) as isize) as usize,
                lo_z.max(0) as usize,
                hi_z_b.min((nz - 1) as isize) as usize,
            )
        } else {
            (0, nx - 1, 0, ny - 1, 0, nz - 1)
        };

        for iz in iz0..=iz1 {
            let base_z = iz * stride_z;
            let wz = origin[2] + iz as f64 * dx;
            for iy in iy0..=iy1 {
                let base_yz = base_z + iy * stride_y;
                let wy = origin[1] + iy as f64 * dx;
                for ix in ix0..=ix1 {
                    let idx = base_yz + ix;
                    let m = solver.grid_mass[idx];
                    if m <= 1e-12 {
                        continue;
                    }
                    let xg = [origin[0] + ix as f64 * dx, wy, wz];
                    let sample = solid.query(xg);
                    if sample.phi <= margin {
                        let u = [
                            solver.grid_vx[idx],
                            solver.grid_vy[idx],
                            solver.grid_vz[idx],
                        ];
                        let v_rel = [0, 1, 2].map(|k| u[k] - sample.surface_vel[k]);
                        let v_proj = crate::coupling::project_coulomb_velocity(
                            v_rel,
                            sample.normal,
                            solid.friction,
                        );
                        let u_new = [0, 1, 2].map(|k| sample.surface_vel[k] + v_proj[k]);
                        let mut dp_solid = [0.0; 3];
                        for k in 0..3 {
                            let dp = m * (u_new[k] - u[k]);
                            dp_solid[k] = -dp;
                            sum_dp_mpm[k] += dp;
                            sum_dp_solid[k] -= dp;
                        }
                        reactions[si].add_impulse_with_mass(xg, solid.pose.trans, dp_solid, m);
                        (
                            solver.grid_vx[idx],
                            solver.grid_vy[idx],
                            solver.grid_vz[idx],
                        ) = (u_new[0], u_new[1], u_new[2]);
                    }
                }
            }
        }
    }
    let res = [
        sum_dp_mpm[0] + sum_dp_solid[0],
        sum_dp_mpm[1] + sum_dp_solid[1],
        sum_dp_mpm[2] + sum_dp_solid[2],
    ];
    *momentum_residual_out = (res[0] * res[0] + res[1] * res[1] + res[2] * res[2]).sqrt();
}

/// Matrix-free Preconditioned Conjugate Gradient for `(M + dt^2 K) dv = rhs` on active grid nodes.
///
/// Uses diagonal mass Jacobi (`P = M^{-1}`) when `precond` is `None` (zero extra allocation), or
/// applies the caller-supplied [`kerf_oracle::SpdOperator`] with automatic Jacobi fallback.
fn solve_impm_cg(
    impm_grid: &ImpmGrid<'_>,
    impm_scratch: &mut ImpmScratch,
    rhs: Vec<[f64; 3]>,
    max_cg_iters: usize,
    tol: f64,
    precond: Option<&dyn kerf_oracle::SpdOperator>,
) -> Vec<[f64; 3]> {
    let n_act = impm_grid.active_nodes.len();
    let stride_y = impm_grid.dims[0];
    let stride_z = impm_grid.dims[0] * impm_grid.dims[1];
    let mut dv = vec![[0.0; 3]; n_act];
    let mut r = rhs;
    let mut z = vec![[0.0; 3]; n_act];
    let n_flat = if precond.is_some() { n_act * 3 } else { 0 };
    let (mut r_flat, mut z_flat) = (vec![0.0_f64; n_flat], vec![0.0_f64; n_flat]);
    let mut apply_precond = |r_in: &[[f64; 3]], z_out: &mut [[f64; 3]]| -> f64 {
        if let Some(op) = precond {
            for k in 0..n_act {
                r_flat[k * 3..k * 3 + 3].copy_from_slice(&r_in[k]);
            }
            if op.apply_spd(&r_flat, &mut z_flat).is_ok() && z_flat.iter().all(|v| v.is_finite()) {
                let mut rz_p = 0.0_f64;
                for (k, &idx) in impm_grid.active_nodes.iter().enumerate() {
                    let mut zk = [z_flat[k * 3], z_flat[k * 3 + 1], z_flat[k * 3 + 2]];
                    project_wall_mask(
                        &mut zk,
                        idx,
                        stride_y,
                        stride_z,
                        impm_grid.pad,
                        impm_grid.hi,
                    );
                    z_out[k] = zk;
                    rz_p += r_in[k][0] * zk[0] + r_in[k][1] * zk[1] + r_in[k][2] * zk[2];
                }
                if rz_p.is_finite() && rz_p > 0.0 {
                    return rz_p;
                }
            }
        }
        let mut rz_j = 0.0_f64;
        for (k, &idx) in impm_grid.active_nodes.iter().enumerate() {
            let inv_m = 1.0 / impm_grid.grid_mass[idx];
            for c in 0..3 {
                z_out[k][c] = r_in[k][c] * inv_m;
                rz_j += r_in[k][c] * z_out[k][c];
            }
        }
        rz_j
    };

    let mut rz = apply_precond(&r, &mut z);
    let r0_norm = rz.max(0.0).sqrt();
    let tol_sq = (tol.clamp(1e-10, 1e-1) * r0_norm).powi(2);
    let mut p = z.clone();
    let mut ap = vec![[0.0; 3]; n_act];
    if rz > 1e-24 {
        for _ in 0..max_cg_iters.clamp(1, 128) {
            apply_impm_operator(impm_grid, impm_scratch, &p, &mut ap);
            let mut p_ap = 0.0_f64;
            for k in 0..n_act {
                p_ap += p[k][0] * ap[k][0] + p[k][1] * ap[k][1] + p[k][2] * ap[k][2];
            }
            if p_ap <= 1e-24 || !p_ap.is_finite() {
                break;
            }
            let alpha = rz / p_ap;
            for k in 0..n_act {
                for c in 0..3 {
                    dv[k][c] += alpha * p[k][c];
                    r[k][c] -= alpha * ap[k][c];
                }
            }
            let rz_new = apply_precond(&r, &mut z);
            if rz_new <= tol_sq || !rz_new.is_finite() {
                break;
            }
            let beta = rz_new / rz;
            for k in 0..n_act {
                for c in 0..3 {
                    p[k][c] = z[k][c] + beta * p[k][c];
                }
            }
            rz = rz_new;
        }
    }
    dv
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpm::{MpmConfig, MpmMaterial, MpmSolver};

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

    #[test]
    fn impm_stiffness_operator_is_symmetric_positive_definite() {
        let mut solver = MpmSolver::new(MpmConfig {
            dims: [10, 10, 10],
            voxel_size: 0.1,
            origin: [-0.5, 0.0, -0.5],
            material: MpmMaterial::NeoHookean {
                youngs_modulus: 2e5,
                poisson_ratio: 0.35,
            },
            integrator: MpmIntegrator::ImplicitCg {
                max_cg_iters: 24,
                tol: 1e-5,
            },
            ..MpmConfig::default()
        })
        .unwrap();
        seed_cube(&mut solver, [0.0, 0.45, 0.0], 0.15, 3, [0.0; 3]);
        // Impose nonlinear shear + compression strain on every particle.
        for p in solver.particles_mut() {
            p.f = [[0.85, 0.22, -0.08], [-0.15, 1.18, 0.12], [0.05, -0.1, 0.92]];
        }
        // Populate mass on active grid nodes.
        let [nx, ny, nz] = solver.config.dims;
        let n_cells = nx * ny * nz;
        let mut active = Vec::new();
        for p in &solver.particles {
            let gx = (p.pos[0] - solver.config.origin[0]) / solver.config.voxel_size;
            let gy = (p.pos[1] - solver.config.origin[1]) / solver.config.voxel_size;
            let gz = (p.pos[2] - solver.config.origin[2]) / solver.config.voxel_size;
            let bx = (gx - 0.5).floor() as isize;
            let by = (gy - 0.5).floor() as isize;
            let bz = (gz - 0.5).floor() as isize;
            let wx = bspline_weights(gx - bx as f64);
            let wy = bspline_weights(gy - by as f64);
            let wz = bspline_weights(gz - bz as f64);
            for dz in 0..3 {
                for dy in 0..3 {
                    for dx_i in 0..3 {
                        let idx = (bz + dz) as usize * nx * ny
                            + (by + dy) as usize * nx
                            + (bx + dx_i) as usize;
                        solver.grid_mass[idx] +=
                            wx[dx_i as usize] * wy[dy as usize] * wz[dz as usize] * p.mass;
                    }
                }
            }
        }
        for (i, &m) in solver.grid_mass.iter().enumerate() {
            if m > 1e-12 {
                active.push(i);
            }
        }

        let tangents = build_particle_tangents(&solver, 1.0 / 60.0);
        let u: Vec<[f64; 3]> = (0..active.len())
            .map(|k| {
                [
                    ((k * 17 + 3) as f64).sin(),
                    ((k * 31 + 7) as f64).cos(),
                    ((k * 13 + 11) as f64).sin(),
                ]
            })
            .collect();
        let w: Vec<[f64; 3]> = (0..active.len())
            .map(|k| {
                [
                    ((k * 23 + 5) as f64).cos(),
                    ((k * 19 + 2) as f64).sin(),
                    ((k * 29 + 1) as f64).cos(),
                ]
            })
            .collect();
        let mut scratch = ImpmScratch {
            u_full: vec![[0.0; 3]; n_cells],
            ku_full: vec![[0.0; 3]; n_cells],
            stress: Vec::new(),
        };
        let mut au = vec![[0.0; 3]; active.len()];
        let mut aw = vec![[0.0; 3]; active.len()];
        let pad = solver.config.boundary_pad;
        let hi = [nx - 1 - pad, ny - 1 - pad, nz - 1 - pad];
        let bands = Bands::new(solver.config.dims, tangents.iter().map(|t| t.stencil));
        let grid = ImpmGrid {
            tangents: &tangents,
            bands: &bands,
            active_nodes: &active,
            grid_mass: &solver.grid_mass,
            dims: solver.config.dims,
            dx: solver.config.voxel_size,
            dt: 1.0 / 60.0,
            pad,
            hi,
        };
        apply_impm_operator(&grid, &mut scratch, &u, &mut au);
        apply_impm_operator(&grid, &mut scratch, &w, &mut aw);
        let dot_vec = |a: &[[f64; 3]], b: &[[f64; 3]]| -> f64 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| x[0] * y[0] + x[1] * y[1] + x[2] * y[2])
                .sum()
        };
        let u_aw = dot_vec(&u, &aw);
        let w_au = dot_vec(&w, &au);
        let u_au = dot_vec(&u, &au);
        let rel_sym = (u_aw - w_au).abs() / (u_aw.abs() + w_au.abs() + 1e-12);
        assert!(
            rel_sym < 1e-12,
            "iMPM stiffness operator not symmetric: u^T A w={u_aw}, w^T A u={w_au}, rel={rel_sym}"
        );
        assert!(
            u_au > 0.0,
            "iMPM operator must be strictly SPD: u^T A u={u_au}"
        );

        // Verify optional SpdOperator hook in solve_impm_cg matches Jacobi-PCG to < 1e-5 on a
        // well-posed converged backward-Euler system (dt = 1/300 s, wall-projected RHS).
        let grid_solve = ImpmGrid {
            dt: 1.0 / 300.0,
            ..grid
        };
        let mut rhs_solve = vec![[0.0; 3]; active.len()];
        for (k, &idx) in active.iter().enumerate() {
            let m = solver.grid_mass[idx];
            let mut r = [m * u[k][0], m * u[k][1], m * u[k][2]];
            project_wall_mask(&mut r, idx, nx, nx * ny, pad, hi);
            rhs_solve[k] = r;
        }
        struct WeightedMassSpd {
            inv_m: Vec<f64>,
        }
        impl kerf_oracle::SpdOperator for WeightedMassSpd {
            fn apply_spd(&self, x: &[f64], y: &mut [f64]) -> kerf_oracle::OracleResult<()> {
                for (k, &im) in self.inv_m.iter().enumerate() {
                    let s = im * (0.8 + 0.4 * ((k % 3) as f64) * 0.5);
                    for c in 0..3 {
                        y[k * 3 + c] = x[k * 3 + c] * s;
                    }
                }
                Ok(())
            }
        }
        let spd = WeightedMassSpd {
            inv_m: active
                .iter()
                .map(|&idx| 1.0 / solver.grid_mass[idx])
                .collect(),
        };
        let dv_jac = solve_impm_cg(
            &grid_solve,
            &mut scratch,
            rhs_solve.clone(),
            128,
            1e-9,
            None,
        );
        let dv_spd = solve_impm_cg(&grid_solve, &mut scratch, rhs_solve, 128, 1e-9, Some(&spd));
        let mut diff2 = 0.0;
        let mut norm2 = 0.0;
        for (a, b) in dv_jac.iter().zip(&dv_spd) {
            for c in 0..3 {
                diff2 += (a[c] - b[c]).powi(2);
                norm2 += a[c] * a[c];
            }
        }
        let rel = diff2.sqrt() / norm2.sqrt().max(1e-12);
        assert!(
            rel < 1e-5,
            "solve_impm_cg SPD preconditioner parity mismatch: rel_err={rel}"
        );
    }

    #[test]
    fn mpm_implicit_cg_stiff_neohookean_stable_at_coarse_dt() {
        // Very stiff rubber block (`E = 5e5 Pa`, `c_s = 22.4 m/s`, `dx = 0.06 m`):
        // Explicit CFL at `dt = 1/60 s` requires `>= 16` substeps; iMPM runs stably in 1–2!
        let mut solver = MpmSolver::new(MpmConfig {
            dims: [12, 12, 12],
            voxel_size: 0.06,
            origin: [-0.36, 0.0, -0.36],
            material: MpmMaterial::NeoHookean {
                youngs_modulus: 5e5,
                poisson_ratio: 0.35,
            },
            integrator: MpmIntegrator::ImplicitCg {
                max_cg_iters: 24,
                tol: 1e-4,
            },
            max_substeps: 4,
            ..MpmConfig::default()
        })
        .unwrap();
        seed_cube(&mut solver, [0.0, 0.34, 0.0], 0.09, 4, [0.0, -1.0, 0.0]);

        let mut total_substeps = 0usize;
        for _ in 0..30 {
            let st = solver.step(1.0 / 60.0).unwrap();
            total_substeps += st.substeps;
            assert!(
                st.max_speed.is_finite() && st.max_speed < 25.0,
                "iMPM stiff solid blew up: max_speed={}",
                st.max_speed
            );
            assert!(st.center_of_mass[1].is_finite() && st.center_of_mass[1] > 0.05);
        }
        // Advection-only CFL uses far fewer substeps than explicit wave-speed CFL (16/step = 480).
        assert!(
            total_substeps <= 90,
            "iMPM should bypass elastic wave-speed CFL, got {total_substeps} total substeps over 30 frames"
        );
    }

    #[test]
    fn mpm_flip_blending_preserves_higher_kinetic_energy_than_apic() {
        let make = |flip_ratio: f64| {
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
            // Two opposing liquid jets colliding mid-air (away from walls) to measure interior
            // numerical velocity dissipation cleanly.
            seed_cube(&mut s, [-0.14, 0.56, 0.0], 0.08, 4, [2.5, 0.0, 0.0]);
            seed_cube(&mut s, [0.14, 0.56, 0.0], 0.08, 4, [-2.5, 0.0, 0.0]);
            s
        };
        let ke = |s: &MpmSolver| -> f64 {
            s.particles()
                .iter()
                .map(|p| {
                    0.5 * p.mass * (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2])
                })
                .sum()
        };
        let mut apic = make(0.0);
        let mut flip = make(0.95);
        for _ in 0..18 {
            apic.step(1.0 / 60.0).unwrap();
            flip.step(1.0 / 60.0).unwrap();
        }
        let ke_apic = ke(&apic);
        let ke_flip = ke(&flip);
        assert!(ke_apic.is_finite() && ke_flip.is_finite());
        assert!(
            ke_flip > ke_apic * 1.15,
            "Narrow-Band FLIP should retain noticeably higher splash kinetic energy than APIC: flip={ke_flip:.6}, apic={ke_apic:.6}"
        );
    }

    #[test]
    fn mpm_implicit_cg_step_coupled_with_oracle_activates_geode_preconditioner() {
        use kerf_oracle::{build_geode_capsule, CapsuleGeodeSlot, GeodeHyper, OracleRegistry};
        use std::sync::Arc;

        let mut solver = MpmSolver::new(MpmConfig {
            dims: [12, 12, 12],
            voxel_size: 0.08,
            origin: [-0.48, 0.0, -0.48],
            material: MpmMaterial::NeoHookean {
                youngs_modulus: 2.0e5,
                poisson_ratio: 0.35,
            },
            integrator: MpmIntegrator::ImplicitCg {
                max_cg_iters: 24,
                tol: 1e-4,
            },
            ..MpmConfig::default()
        })
        .unwrap();
        seed_cube(&mut solver, [0.0, 0.34, 0.0], 0.08, 3, [0.0, -0.8, 0.0]);

        let mut reg = OracleRegistry::zero_model();
        let cap = build_geode_capsule("kerf.impm.geode", GeodeHyper::nano(), true, 73).unwrap();
        reg.embedded.variational_step =
            Some(Arc::new(CapsuleGeodeSlot::new(Arc::new(cap)).unwrap()));

        let mut any_geode = false;
        for _ in 0..4 {
            let (_, mom_res, used_geode) = solver
                .step_coupled_with_oracle(1.0 / 60.0, &[], Some(&reg))
                .unwrap();
            any_geode |= used_geode;
            let st = solver.stats(1);
            assert!(mom_res.is_finite());
            assert!(st.max_speed.is_finite() && st.max_speed < 25.0);
            assert!(st.center_of_mass[1].is_finite() && st.center_of_mass[1] > 0.05);
        }
        assert!(
            any_geode,
            "iMPM ImplicitCg must activate GEODE SPD preconditioner"
        );
    }
}
