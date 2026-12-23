//! Dynamic Contact-Saltation (`rollout_and_backprop_contact_amortized`) and Long-Horizon
//! NILSAS (`nilsas_block_deflated_adjoint`) trajectory differentiation for [`super::run_inverse_design`].

use kerf_geom::dec::CsrMatrix;
use kerf_geom::geo::GeoTable;
use kerf_sim::accel::{physics_accelerator, solve_csr_pcg, AxiomMask, VariationalEnergy};
use kerf_sim::port_hamiltonian::{AmortizedSolveCtx, GenericLinearProblem};
use kerf_sim::{
    nilsas_block_deflated_adjoint, rollout_and_backprop_contact_amortized,
    ContactRolloutAdjointConfig, ContactRolloutStep, ContactRolloutSystem, LyapunovAdjointRegime,
    NilsasConfig, NilsasStepOperator, SaltationEvent,
};

use super::{CoupledElasticEquilibrium, InversePhysicsSpec, LandmarkTarget, WrangleInverseEnergy};

pub(super) fn extract_unique_edges(geo: &GeoTable) -> Vec<(usize, usize)> {
    let mut edges = std::collections::BTreeSet::new();
    for &[a, b, c] in &geo.triangulate_point_indices() {
        let tri = [a as usize, b as usize, c as usize];
        for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let pair = if u < v { (u, v) } else { (v, u) };
            edges.insert(pair);
        }
    }
    edges.into_iter().collect()
}

/// Evaluate geometric loss $\mathcal{L}(q)$ and exact gradient $\nabla_q \mathcal{L} \in \mathbb{R}^{3N}$.
pub(super) fn evaluate_position_loss(
    positions: &[[f64; 3]],
    target_centroid: Option<[f64; 3]>,
    target_rms_extent: Option<[f64; 3]>,
    landmarks: &[LandmarkTarget],
) -> (f64, Vec<f64>, [f64; 3], [f64; 3]) {
    let (n, inv_n) = (positions.len(), 1.0 / (positions.len().max(1) as f64));
    let mut centroid = [0.0; 3];
    for p in positions {
        for a in 0..3 {
            centroid[a] += p[a] * inv_n;
        }
    }
    let mut var = [0.0; 3];
    for p in positions {
        for a in 0..3 {
            let d = p[a] - centroid[a];
            var[a] += d * d;
        }
    }
    let rms = std::array::from_fn(|a| (var[a] * inv_n + 1e-12).sqrt());
    let (mut loss, mut dloss_dq) = (0.0, vec![0.0; 3 * n]);
    if let Some(tc) = target_centroid {
        for a in 0..3 {
            let err = centroid[a] - tc[a];
            loss += 0.5 * err * err;
            for i in 0..n {
                dloss_dq[3 * i + a] += err * inv_n;
            }
        }
    }
    if let Some(tr) = target_rms_extent {
        for a in 0..3 {
            let err = rms[a] - tr[a];
            loss += 0.5 * err * err;
            let scale = err * inv_n / rms[a];
            for (i, p) in positions.iter().enumerate() {
                dloss_dq[3 * i + a] += scale * (p[a] - centroid[a]);
            }
        }
    }
    for lm in landmarks {
        if lm.vertex < n && lm.weight > 0.0 {
            for a in 0..3 {
                let err = positions[lm.vertex][a] - lm.target[a];
                loss += 0.5 * lm.weight * err * err;
                dloss_dq[3 * lm.vertex + a] += lm.weight * err;
            }
        }
    }
    (loss, dloss_dq, centroid, rms)
}

#[derive(Default)]
pub(super) struct RolloutTelemetry {
    pub used_contact_saltation: bool,
    pub saltation_events_applied: usize,
    pub used_nilsas: bool,
    pub nilsas_regime_used: Option<LyapunovAdjointRegime>,
}

/// Build implicit step SPD matrix $K_0 = \frac{1}{\Delta t} I + \Delta t K_{\text{el}}$ from $K_{\text{el}}$.
fn build_implicit_step_csr(k_el: &CsrMatrix, dt: f64) -> Option<CsrMatrix> {
    let (n, m_dt) = (k_el.n_rows, 1.0 / dt);
    let mut triplets = Vec::with_capacity(k_el.nnz() + n);
    for r in 0..n {
        let mut saw_diag = false;
        for idx in k_el.row_ptr[r]..k_el.row_ptr[r + 1] {
            let (c, v) = (k_el.col_idx[idx], k_el.vals[idx] * dt);
            if c == r {
                triplets.push((r, c, v + m_dt));
                saw_diag = true;
            } else if v != 0.0 {
                triplets.push((r, c, v));
            }
        }
        if !saw_diag {
            triplets.push((r, r, m_dt));
        }
    }
    CsrMatrix::from_triplets(n, n, &triplets).ok()
}

struct WrangleNilsasModel<'a> {
    pde: GenericLinearProblem,
    states: Vec<Vec<f64>>,
    m_dt: f64,
    db_dtheta: Vec<Vec<f64>>,
    target_centroid: Option<[f64; 3]>,
    target_rms_extent: Option<[f64; 3]>,
    landmarks: &'a [LandmarkTarget],
}

impl NilsasStepOperator for WrangleNilsasModel<'_> {
    fn state_dim(&self) -> usize {
        self.pde.k_mat.n_rows
    }
    fn num_steps(&self) -> usize {
        self.states.len()
    }
    fn param_dim(&self) -> usize {
        self.db_dtheta.len()
    }
    fn implicit_operator(&self, _step: usize) -> &GenericLinearProblem {
        &self.pde
    }
    fn apply_explicit_jacobian_t(&self, _step: usize, z: &[f64], y_out: &mut [f64]) {
        for (y, &zi) in y_out.iter_mut().zip(z) {
            *y = self.m_dt * zi;
        }
    }
    fn objective_state_grad(&self, step: usize, g_out: &mut [f64]) {
        if step == 0 {
            g_out.fill(0.0);
            return;
        }
        let pos: Vec<[f64; 3]> = self.states[step].as_chunks::<3>().0.to_vec();
        let (_, g, _, _) = evaluate_position_loss(
            &pos,
            self.target_centroid,
            self.target_rms_extent,
            self.landmarks,
        );
        g_out.copy_from_slice(&g);
    }
    fn param_sensitivity_dot(
        &self,
        _step: usize,
        z: &[f64],
        _include_direct_obj: bool,
        out_grad: &mut [f64],
    ) {
        for (slot, db) in out_grad.iter_mut().zip(&self.db_dtheta) {
            *slot += z.iter().zip(db).map(|(&a, &b)| a * b).sum::<f64>();
        }
    }
}

pub(super) fn uses_nilsas(phys: &InversePhysicsSpec) -> bool {
    phys.rollout_steps.unwrap_or(0) > 0
        && (phys.lyapunov_regime == LyapunovAdjointRegime::LongHorizonNilsas
            || (phys.lyapunov_regime == LyapunovAdjointRegime::Auto
                && phys.contact_plane_y.is_none()))
}

type RolloutSetup = (CsrMatrix, GenericLinearProblem, Vec<f64>, Vec<f64>, f64);
type ContactRolloutParts = (Vec<ContactRolloutStep>, CsrMatrix, Vec<[f64; 3]>);

fn build_rollout_setup(
    energy: &WrangleInverseEnergy<'_>,
    rest_pos: &[[f64; 3]],
    phys: &InversePhysicsSpec,
) -> std::result::Result<RolloutSetup, String> {
    let (d, dt) = (3 * rest_pos.len(), phys.dt.unwrap_or(0.02).max(1e-4));
    let inner = CoupledElasticEquilibrium::new(rest_pos, energy.edges, energy.dec_op, phys);
    let x_rest: Vec<f64> = rest_pos.iter().flat_map(|p| *p).collect();
    let k_el = inner
        .sparse_hessian(&x_rest)
        .ok_or("missing sparse Hessian")?;
    let k0 = build_implicit_step_csr(&k_el, dt).ok_or("failed to build K0")?;
    let mut kx = vec![0.0; d];
    k_el.apply(&x_rest, &mut kx).map_err(|e| e.to_string())?;
    let b_force: Vec<f64> = (0..d).map(|i| dt * (kx[i] + phys.gravity[i % 3])).collect();
    let node_pos: Vec<[f32; 3]> = energy
        .base_geo
        .positions
        .iter()
        .flat_map(|p| [[p[0] as f32, p[1] as f32, p[2] as f32]; 3])
        .collect();
    let pde = GenericLinearProblem {
        k_mat: k0,
        free_mask: vec![true; d],
        node_pos,
        cochain_grade: 0,
        axiom_mask: AxiomMask::ELASTICITY,
    };
    Ok((k_el, pde, x_rest, b_force, dt))
}

fn build_contact_rollout(
    pde: &GenericLinearProblem,
    x_rest: &[f64],
    b_force: &[f64],
    phys: &InversePhysicsSpec,
    dt: f64,
) -> std::result::Result<ContactRolloutParts, String> {
    let (d, n, t_len) = (
        x_rest.len(),
        x_rest.len() / 3,
        phys.rollout_steps.unwrap_or(1).max(1),
    );
    let (m_dt, rho, restit) = (1.0 / dt, phys.anchor_stiffness.max(10.0) * 20.0, 0.35f64);
    let c_trip: Vec<(usize, usize, f64)> = (0..n).map(|i| (i, 3 * i + 1, 1.0)).collect();
    let c_mat = CsrMatrix::from_triplets(n, d, &c_trip).map_err(|e| e.to_string())?;
    let (mut u_prev, mut u_unbiased, mut carry_jump) =
        (x_rest.to_vec(), x_rest.to_vec(), vec![0.0; d]);
    let mut steps = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let active: Vec<bool> = (0..n)
            .map(|i| {
                phys.contact_plane_y
                    .is_some_and(|yp| u_prev[3 * i + 1] <= yp)
            })
            .collect();
        let mut ctrl = b_force.to_vec();
        for i in 0..d {
            ctrl[i] += carry_jump[i];
        }
        if let Some(yp) = phys.contact_plane_y {
            for (i, &act) in active.iter().enumerate() {
                if act {
                    ctrl[3 * i + 1] += rho * yp;
                }
            }
        }
        let k_act = if active.iter().any(|&a| a) {
            let mut tr = Vec::with_capacity(pde.k_mat.nnz() + n);
            for r in 0..d {
                for idx in pde.k_mat.row_ptr[r]..pde.k_mat.row_ptr[r + 1] {
                    tr.push((r, pde.k_mat.col_idx[idx], pde.k_mat.vals[idx]));
                }
            }
            for (i, &act) in active.iter().enumerate() {
                if act {
                    tr.push((3 * i + 1, 3 * i + 1, rho));
                }
            }
            CsrMatrix::from_triplets(d, d, &tr).map_err(|e| e.to_string())?
        } else {
            pde.k_mat.clone()
        };
        let rhs: Vec<f64> = (0..d).map(|i| m_dt * u_unbiased[i] + ctrl[i]).collect();
        let mut u_minus = vec![0.0; d];
        solve_csr_pcg(&k_act, &rhs, &mut u_minus, None, None, 1e-12, 500)
            .map_err(|e| e.to_string())?;
        let crossed: Vec<usize> = match phys.contact_plane_y {
            Some(yp) if t + 1 < t_len => (0..n)
                .filter(|&i| !active[i] && u_prev[3 * i + 1] > yp && u_minus[3 * i + 1] < yp)
                .collect(),
            _ => Vec::new(),
        };
        let mut saltation = None;
        carry_jump.fill(0.0);
        let mut u_next = u_minus.clone();
        if let Some(yp) = phys.contact_plane_y
            && !crossed.is_empty()
        {
            let pre_flow: Vec<f64> = (0..d).map(|i| (u_minus[i] - u_prev[i]) / dt).collect();
            for &i in &crossed {
                let y = u_minus[3 * i + 1];
                u_next[3 * i + 1] = y - (1.0 + restit) * (y - yp);
                carry_jump[3 * i + 1] = (u_next[3 * i + 1] - y) * m_dt;
            }
            let mut post_flow = pre_flow.clone();
            let mut g_norm = vec![0.0; d];
            for &i in &crossed {
                g_norm[3 * i + 1] = 1.0;
                post_flow[3 * i + 1] = -restit * pre_flow[3 * i + 1];
            }
            saltation = Some(if crossed.len() == 1 {
                SaltationEvent::vector_field_switch(g_norm, pre_flow, post_flow)
            } else {
                let mut dr = vec![0.0; d * d];
                for i in 0..d {
                    dr[i * d + i] = 1.0;
                }
                for &i in &crossed {
                    dr[(3 * i + 1) * d + (3 * i + 1)] = -restit;
                }
                SaltationEvent {
                    guard_normal: g_norm,
                    pre_flow,
                    post_flow,
                    reset_jacobian: Some(dr),
                }
            });
        }
        steps.push(ContactRolloutStep {
            control: ctrl,
            active_contact: active,
            contact_rho: rho,
            saltation,
        });
        u_unbiased = u_minus;
        u_prev = u_next;
    }
    Ok((steps, c_mat, u_prev.as_chunks::<3>().0.to_vec()))
}

pub(super) fn eval_rollout_forward(
    energy: &WrangleInverseEnergy<'_>,
    rest_pos: &[[f64; 3]],
    phys: &InversePhysicsSpec,
) -> std::result::Result<Vec<[f64; 3]>, String> {
    let (_, pde, x_rest, b_force, dt) = build_rollout_setup(energy, rest_pos, phys)?;
    if uses_nilsas(phys) {
        let (d, t_len, m_dt) = (
            x_rest.len(),
            phys.rollout_steps.unwrap_or(1).max(1),
            1.0 / dt,
        );
        let mut u: Vec<f64> = energy.base_geo.positions.iter().flat_map(|p| *p).collect();
        for _ in 0..t_len {
            let rhs: Vec<f64> = (0..d).map(|i| m_dt * u[i] + b_force[i]).collect();
            let mut next = vec![0.0; d];
            solve_csr_pcg(&pde.k_mat, &rhs, &mut next, None, None, 1e-12, 500)
                .map_err(|e| e.to_string())?;
            u = next;
        }
        return Ok(u.as_chunks::<3>().0.to_vec());
    }
    let (_, _, final_pos) = build_contact_rollout(&pde, &x_rest, &b_force, phys, dt)?;
    Ok(final_pos)
}

pub(super) fn eval_rollout_loss_and_grad(
    energy: &WrangleInverseEnergy<'_>,
    rest_pos: &[[f64; 3]],
    jacs: &[Vec<[f32; 4]>],
    phys: &InversePhysicsSpec,
) -> std::result::Result<(f64, Vec<f64>), String> {
    let (k_el, pde, x_rest, b_force, dt) = build_rollout_setup(energy, rest_pos, phys)?;
    let (d, t_len, m_dt) = (
        x_rest.len(),
        phys.rollout_steps.unwrap_or(1).max(1),
        1.0 / dt,
    );
    let j_flats: Vec<Vec<f64>> = jacs
        .iter()
        .map(|jac| {
            jac.iter()
                .flat_map(|j| [j[0] as f64, j[1] as f64, j[2] as f64])
                .collect()
        })
        .collect();
    let db_dtheta: Vec<Vec<f64>> = j_flats
        .iter()
        .map(|jf| {
            let mut kj = vec![0.0; d];
            let _ = k_el.apply(jf, &mut kj);
            kj.into_iter().map(|v| v * dt).collect()
        })
        .collect();
    let accel = physics_accelerator();
    let mut cache = energy
        .deflation_cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut solve_ctx = AmortizedSolveCtx {
        accel: accel.as_ref(),
        cache: &mut cache,
        v_null: &[],
        local_precond: None,
        tol: 1e-11,
        max_iters: 500,
    };
    if uses_nilsas(phys) {
        let mut states = Vec::with_capacity(t_len + 1);
        let mut u: Vec<f64> = energy.base_geo.positions.iter().flat_map(|p| *p).collect();
        states.push(u.clone());
        let mut loss_sum = 0.0;
        for _ in 0..t_len {
            let rhs: Vec<f64> = (0..d).map(|i| m_dt * u[i] + b_force[i]).collect();
            let mut next = vec![0.0; d];
            pde.solve_amortized(&rhs, &mut next, &mut solve_ctx)
                .map_err(|e| e.to_string())?;
            let pos: Vec<[f64; 3]> = next.as_chunks::<3>().0.to_vec();
            loss_sum += evaluate_position_loss(
                &pos,
                energy.target_centroid,
                energy.target_rms_extent,
                energy.landmarks,
            )
            .0;
            states.push(next.clone());
            u = next;
        }
        let model = WrangleNilsasModel {
            pde,
            states,
            m_dt,
            db_dtheta,
            target_centroid: energy.target_centroid,
            target_rms_extent: energy.target_rms_extent,
            landmarks: energy.landmarks,
        };
        let cfg = NilsasConfig {
            num_unstable_modes: 1,
            segment_steps: (t_len / 4).clamp(4, 25),
            dt,
            regime: phys.lyapunov_regime,
            estimated_max_lyapunov: None,
            lyapunov_switch_threshold: 2.5,
            enable_deflation: true,
        };
        let res = nilsas_block_deflated_adjoint(&model, cfg, &mut solve_ctx)
            .map_err(|e| e.to_string())?;
        let mut tel = energy
            .telemetry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tel.used_nilsas = true;
        tel.nilsas_regime_used = Some(res.regime_used);
        Ok((loss_sum / ((t_len + 1) as f64), res.param_grad))
    } else {
        let (steps, c_mat, final_pos) = build_contact_rollout(&pde, &x_rest, &b_force, phys, dt)?;
        let (term_loss, term_grad, _, _) = evaluate_position_loss(
            &final_pos,
            energy.target_centroid,
            energy.target_rms_extent,
            energy.landmarks,
        );
        let mut dloss_du = vec![vec![0.0; d]; t_len];
        dloss_du[t_len - 1] = term_grad;
        let mass_over_dt = vec![m_dt; d];
        let sys = ContactRolloutSystem {
            pde: &pde,
            mass_over_dt: &mass_over_dt,
            c_mat: &c_mat,
        };
        let res = rollout_and_backprop_contact_amortized(
            &sys,
            &x_rest,
            &steps,
            &dloss_du,
            &mut solve_ctx,
            ContactRolloutAdjointConfig::default(),
        )
        .map_err(|e| e.to_string())?;
        let mut tel = energy
            .telemetry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tel.used_contact_saltation = true;
        tel.saltation_events_applied = tel
            .saltation_events_applied
            .max(res.saltation_events_applied);
        let g: Vec<f64> = j_flats
            .iter()
            .zip(&db_dtheta)
            .map(|(jf, db)| {
                let du0: f64 = res.dloss_du0.iter().zip(jf).map(|(&a, &b)| a * b).sum();
                let dc: f64 = res
                    .dloss_d_control
                    .iter()
                    .map(|lam| lam.iter().zip(db).map(|(&a, &b)| a * b).sum::<f64>())
                    .sum();
                du0 + dc
            })
            .collect();
        Ok((term_loss, g))
    }
}
