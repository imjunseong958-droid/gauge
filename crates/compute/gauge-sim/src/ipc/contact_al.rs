//! Linearized unilateral contact AL-SSN bridge for deformable IPC surfaces.

use gauge_geom::bvh::try_unit3;

use super::{
    build_surface_variational_problem, closest_point_on_triangle, dot3, len3, sub3, IpcObstacle,
};
use crate::accel::{
    AmortizedDeflationCache, AxiomMask, DimensionlessOperatorSpec, PhysicsAccelerator,
    SimSolveError, SimSolveResult, VariationalEnergy,
};
use crate::port_hamiltonian::{
    ContactAlSsnConfig, ContactAlSsnSolution, ContactDeflationCtx, MatrixFreeContactAlSsn,
};
use crate::surface::{SurfaceMeshSpec, SurfaceState};

/// Build and solve the linearized active unilateral contact problem ($C \Delta q \ge g$) for a
/// deformable surface against rigid [`IpcObstacle`]s via [`MatrixFreeContactAlSsn::solve_with_deflation`]
/// with contact-patch $V_{\partial\mathcal{A}}$ augmentation and Lanczos–Sturm Ritz deflation.
pub fn solve_surface_contact_al_ssn(
    spec: &SurfaceMeshSpec,
    state: &SurfaceState,
    dt: f64,
    obstacles: &[IpcObstacle],
    d_hat: f64,
    accel: &dyn PhysicsAccelerator,
) -> SimSolveResult<Option<ContactAlSsnSolution>> {
    if obstacles.is_empty() {
        return Ok(None);
    }
    let (vstate, base_energy) = build_surface_variational_problem(spec, state, dt)?;
    let (n, d) = (state.positions.len(), state.positions.len() * 3);
    let q0: Vec<f64> = state.positions.iter().flat_map(|p| *p).collect();
    let (mut c_trip, mut gap) = (Vec::new(), Vec::new());
    for (v, &p) in state.positions.iter().enumerate() {
        if vstate.inv_mass[v * 3] <= 0.0 {
            continue;
        }
        let pt = [
            vstate.q_tilde[v * 3],
            vstate.q_tilde[v * 3 + 1],
            vstate.q_tilde[v * 3 + 2],
        ];
        for obs in obstacles {
            let (d0, dt_pred, n_opt) = match *obs {
                IpcObstacle::Plane { point, normal } => match try_unit3(normal) {
                    Some(nv) => (
                        dot3(sub3(p, point), nv),
                        dot3(sub3(pt, point), nv),
                        Some(nv),
                    ),
                    None => continue,
                },
                IpcObstacle::Sphere { center, radius } => {
                    let df = sub3(p, center);
                    (
                        len3(df) - radius,
                        len3(sub3(pt, center)) - radius,
                        try_unit3(df),
                    )
                }
                IpcObstacle::Triangle { a, b, c } => {
                    let (cl, _) = closest_point_on_triangle(p, a, b, c);
                    let df = sub3(p, cl);
                    let (clt, _) = closest_point_on_triangle(pt, a, b, c);
                    (len3(df), len3(sub3(pt, clt)), try_unit3(df))
                }
            };
            if (d0 < d_hat || dt_pred < d_hat)
                && let Some(nv) = n_opt
            {
                let row = gap.len();
                for (a, &na) in nv.iter().enumerate() {
                    if na.abs() > 1e-12 {
                        c_trip.push((row, v * 3 + a, na));
                    }
                }
                gap.push(-d0);
            }
        }
    }
    if gap.is_empty() {
        return Ok(None);
    }
    let op = spec.operator();
    let (inv_h2, ks, kb) = (
        1.0 / (dt * dt),
        spec.stretch_stiffness.max(0.0),
        spec.bending_stiffness.max(0.0),
    );
    let (mut k_trip, mut mass_floor, mut free_mask) =
        (Vec::with_capacity(d * 4), vec![1.0; d], vec![false; d]);
    let mut diag = vec![1.0; n];
    for i in 0..n {
        let free = vstate.inv_mass[i * 3] > 0.0;
        let mf = if free {
            (1.0 / vstate.inv_mass[i * 3]) * inv_h2
        } else {
            1.0
        };
        diag[i] = mf
            + if free && kb > 0.0 {
                kb * op.diag_bilaplacian_scaled()[i]
            } else {
                0.0
            };
        for a in 0..3 {
            (mass_floor[i * 3 + a], free_mask[i * 3 + a]) = (mf, free);
        }
    }
    if ks > 0.0 {
        let (rp, ci, pw) = (op.row_ptr(), op.col_idx(), op.positive_weights());
        for u in 0..n {
            for idx in rp[u]..rp[u + 1] {
                let (v, w) = (ci[idx], ks * pw[idx]);
                if v > u && v < n && w > 0.0 && free_mask[u * 3] && free_mask[v * 3] {
                    diag[u] += w;
                    diag[v] += w;
                    for a in 0..3 {
                        k_trip.extend([(u * 3 + a, v * 3 + a, -w), (v * 3 + a, u * 3 + a, -w)]);
                    }
                }
            }
        }
    }
    for (i, &di) in diag.iter().enumerate() {
        for a in 0..3 {
            k_trip.push((i * 3 + a, i * 3 + a, di.max(1e-12)));
        }
    }
    let k_mat = gauge_geom::dec::CsrMatrix::from_triplets(d, d, &k_trip)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let c_mat = gauge_geom::dec::CsrMatrix::from_triplets(gap.len(), d, &c_trip)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let g0 = base_energy.evaluate(&q0).residual_grad;
    let f_rhs: Vec<f64> = (0..d)
        .map(|i| if free_mask[i] { -g0[i] } else { 0.0 })
        .collect();
    let node_pos: Vec<[f32; 3]> = state
        .positions
        .iter()
        .flat_map(|p| [[p[0] as f32, p[1] as f32, p[2] as f32]; 3])
        .collect();
    let op_spec = DimensionlessOperatorSpec::from_csr(
        &k_mat,
        node_pos,
        free_mask.clone(),
        0,
        AxiomMask::ELASTICITY,
    )?;
    let v_null = crate::accel::rigid_body_nullspace_3dof(&state.positions, &free_mask);
    let mut cache = AmortizedDeflationCache::default();
    let cfg = ContactAlSsnConfig {
        max_outer_iters: 12,
        pcg_max_iters: 120,
        ..Default::default()
    };
    let sol = if let Some(basis) = cache.get_or_build(&op_spec, accel, &v_null).cloned() {
        let dctx = ContactDeflationCtx {
            base_spec: &op_spec,
            base_basis: &basis,
            local_precond: None,
            spd_floor_diag: Some(&mass_floor),
        };
        MatrixFreeContactAlSsn::solve_with_deflation(&k_mat, &f_rhs, &c_mat, &gap, &dctx, cfg)?
    } else {
        MatrixFreeContactAlSsn::solve_with_floor(
            &k_mat,
            &f_rhs,
            &c_mat,
            &gap,
            None,
            Some(&mass_floor),
            cfg,
        )?
    };
    Ok(Some(sol))
}

/// Advance a deformable DEC surface by one IPC-protected variational tick, executing
/// [`solve_surface_contact_al_ssn`] at most ONCE as a strictly feasible monotone-guarded
/// warm-start and returning `(next_state, outcome, optional_contact_al_solution)`.
pub fn step_surface_ipc_with_contact_al(
    spec: &SurfaceMeshSpec,
    state: &SurfaceState,
    dt: f64,
    obstacles: &[IpcObstacle],
    optimizer: &dyn crate::accel::PhysicsOptimizer,
    (ipc_cfg, opt_cfg, ctx): (
        super::IpcConfig,
        &crate::accel::OptimizeConfig,
        &crate::accel::SolveContext,
    ),
    accel: &dyn PhysicsAccelerator,
) -> SimSolveResult<(
    SurfaceState,
    crate::accel::OptimizeOutcome,
    Option<ContactAlSsnSolution>,
)> {
    let (mut vstate, ipc_energy) =
        super::build_surface_ipc_problem(spec, state, dt, obstacles.to_vec(), ipc_cfg)?;
    let al_sol = if !obstacles.is_empty() {
        solve_surface_contact_al_ssn(spec, state, dt, obstacles, ipc_cfg.d_hat, accel)
            .ok()
            .flatten()
    } else {
        None
    };
    if let Some(ref sol) = al_sol {
        let alpha = ipc_energy.max_feasible_step(&vstate.q, &sol.u_safe);
        if alpha > 0.0 {
            let q_al: Vec<f64> = vstate
                .q
                .iter()
                .zip(&sol.u_safe)
                .map(|(&q, &du)| q + alpha * du)
                .collect();
            if ipc_energy.evaluate(&q_al).energy < ipc_energy.evaluate(&vstate.q).energy {
                vstate.q = q_al;
            }
        }
    }
    let outcome = optimizer.minimize(&vstate, &ipc_energy, opt_cfg, ctx)?;
    let n = state.positions.len();
    let (mut next_positions, mut next_velocities, inv_dt) =
        (Vec::with_capacity(n), Vec::with_capacity(n), 1.0 / dt);
    for i in 0..n {
        let p_new = [outcome.q[i * 3], outcome.q[i * 3 + 1], outcome.q[i * 3 + 2]];
        let v_new = if vstate.inv_mass[i * 3] > 0.0 {
            super::mul3(super::sub3(p_new, state.positions[i]), inv_dt)
        } else {
            [0.0; 3]
        };
        next_positions.push(p_new);
        next_velocities.push(v_new);
    }
    let next_state = SurfaceState {
        step: state.step.saturating_add(1),
        time: gauge_spacetime::Time::from_flicks(
            state.time.flicks().saturating_add(spec.step_flicks),
        ),
        positions: next_positions,
        velocities: next_velocities,
    };
    Ok((next_state, outcome, al_sol))
}
