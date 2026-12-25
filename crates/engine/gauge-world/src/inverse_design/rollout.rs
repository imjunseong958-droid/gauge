//! Dynamic Contact-Saltation (`rollout_and_backprop_contact_amortized`) and Long-Horizon
//! NILSAS (`nilsas_block_deflated_adjoint`) trajectory differentiation for [`super::run_inverse_design`].

use gauge_geom::dec::CsrMatrix;
use gauge_geom::geo::GeoTable;
use gauge_sim::accel::{physics_accelerator, solve_csr_pcg, AxiomMask, VariationalEnergy};
use gauge_sim::port_hamiltonian::{AmortizedSolveCtx, GenericLinearProblem};
use gauge_sim::{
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

pub(super) struct AnnotationParamBinding {
    pub(super) ann_idx: usize,
    pub(super) slots: Vec<AnnotationScalarSlot>,
}

pub(super) enum AnnotationScalarSlot {
    Scalar,
    VecElem(usize),
    MapKey(String),
    CurveElem(usize, usize),
    BezierElem(usize, usize),
    ColorElem(usize),
    Se3Pos(usize, usize),
    Se3Quat(usize, usize),
}

pub(super) fn collect_annotation_params(
    annotations: &[gauge_model::world::ControlAnnotation],
    domain: Option<&str>,
    port: Option<&str>,
) -> (Vec<AnnotationParamBinding>, Vec<f64>) {
    use gauge_model::world::AnnotationValue;
    let mut bindings = Vec::new();
    let mut theta = Vec::new();
    for (idx, ann) in annotations.iter().enumerate() {
        if let Some(d) = domain
            && ann.domain != d
        {
            continue;
        }
        if let Some(p) = port
            && ann.port != p
        {
            continue;
        }
        let mut slots = Vec::new();
        match &ann.value {
            AnnotationValue::Scalar(v) => {
                slots.push(AnnotationScalarSlot::Scalar);
                theta.push(*v);
            }
            AnnotationValue::Vec(vs) => {
                for (i, &v) in vs.iter().enumerate() {
                    slots.push(AnnotationScalarSlot::VecElem(i));
                    theta.push(v);
                }
            }
            AnnotationValue::Map(m) => {
                for (k, &v) in m {
                    slots.push(AnnotationScalarSlot::MapKey(k.clone()));
                    theta.push(v);
                }
            }
            AnnotationValue::Curve(kfs) => {
                for (ki, (_, vals)) in kfs.iter().enumerate() {
                    for (vi, &v) in vals.iter().enumerate() {
                        slots.push(AnnotationScalarSlot::CurveElem(ki, vi));
                        theta.push(v);
                    }
                }
            }
            AnnotationValue::BezierCurve(kfs) => {
                for (ki, k) in kfs.iter().enumerate() {
                    for (vi, &v) in k.values.iter().enumerate() {
                        slots.push(AnnotationScalarSlot::BezierElem(ki, vi));
                        theta.push(v);
                    }
                }
            }
            AnnotationValue::Color(rgba) => {
                for (ci, &v) in rgba.iter().enumerate() {
                    slots.push(AnnotationScalarSlot::ColorElem(ci));
                    theta.push(v);
                }
            }
            AnnotationValue::Bool(_) | AnnotationValue::Symbol(_) => {}
            AnnotationValue::Se3Spline(kfs) => {
                for (ki, (_, pose)) in kfs.iter().enumerate() {
                    for (a, &tv) in pose.trans.iter().enumerate() {
                        slots.push(AnnotationScalarSlot::Se3Pos(ki, a));
                        theta.push(tv);
                    }
                    let q = [pose.rot.w, pose.rot.x, pose.rot.y, pose.rot.z];
                    for (qi, &qv) in q.iter().enumerate() {
                        slots.push(AnnotationScalarSlot::Se3Quat(ki, qi));
                        theta.push(qv);
                    }
                }
            }
        }
        if !slots.is_empty() {
            bindings.push(AnnotationParamBinding {
                ann_idx: idx,
                slots,
            });
        }
    }
    (bindings, theta)
}

pub(super) fn apply_annotation_params(
    annotations: &[gauge_model::world::ControlAnnotation],
    bindings: &[AnnotationParamBinding],
    theta: &[f64],
) -> Vec<gauge_model::world::ControlAnnotation> {
    use gauge_model::world::AnnotationValue;
    let mut out = annotations.to_vec();
    let mut cursor = 0usize;
    for b in bindings {
        let ann = &mut out[b.ann_idx];
        let mut touched_se3 = false;
        for slot in &b.slots {
            let val = theta[cursor];
            cursor += 1;
            match (slot, &mut ann.value) {
                (AnnotationScalarSlot::Scalar, AnnotationValue::Scalar(v)) => *v = val,
                (AnnotationScalarSlot::VecElem(i), AnnotationValue::Vec(vs)) => {
                    if let Some(s) = vs.get_mut(*i) {
                        *s = val;
                    }
                }
                (AnnotationScalarSlot::MapKey(k), AnnotationValue::Map(m)) => {
                    m.insert(k.clone(), val);
                }
                (AnnotationScalarSlot::CurveElem(ki, vi), AnnotationValue::Curve(kfs)) => {
                    if let Some((_, vals)) = kfs.get_mut(*ki)
                        && let Some(s) = vals.get_mut(*vi)
                    {
                        *s = val;
                    }
                }
                (AnnotationScalarSlot::BezierElem(ki, vi), AnnotationValue::BezierCurve(kfs)) => {
                    if let Some(k) = kfs.get_mut(*ki)
                        && let Some(s) = k.values.get_mut(*vi)
                    {
                        *s = val;
                    }
                }
                (AnnotationScalarSlot::ColorElem(ci), AnnotationValue::Color(rgba)) => {
                    if let Some(s) = rgba.get_mut(*ci) {
                        *s = val;
                    }
                }
                (AnnotationScalarSlot::Se3Pos(ki, a), AnnotationValue::Se3Spline(kfs)) => {
                    if let Some((_, pose)) = kfs.get_mut(*ki) {
                        pose.trans[*a] = val;
                        touched_se3 = true;
                    }
                }
                (AnnotationScalarSlot::Se3Quat(ki, qi), AnnotationValue::Se3Spline(kfs)) => {
                    if let Some((_, pose)) = kfs.get_mut(*ki) {
                        match *qi {
                            0 => pose.rot.w = val,
                            1 => pose.rot.x = val,
                            2 => pose.rot.y = val,
                            3 => pose.rot.z = val,
                            _ => {}
                        }
                        touched_se3 = true;
                    }
                }
                _ => {}
            }
        }
        if touched_se3 && let AnnotationValue::Se3Spline(kfs) = &mut ann.value {
            for (_, pose) in kfs {
                pose.rot = pose.rot.normalized();
            }
        }
    }
    out
}

/// Build a Flicks-timed drive basis matrix mapping `p` control annotation parameters onto `n_steps`
/// audio samples spaced by `dt`, honoring `t_flicks`, `duration_flicks`, `AnnotationInterpolation`,
/// multi-channel `Curve`s, and `Se3Spline` keyframes.
pub(super) fn build_annotation_drive_basis(
    annotations: &[gauge_model::world::ControlAnnotation],
    bindings: &[AnnotationParamBinding],
    n_steps: usize,
    dt: f64,
) -> Vec<Vec<f64>> {
    use gauge_model::world::{AnnotationInterpolation, AnnotationValue};
    const FLICKS_PER_SEC: f64 = 705_600_000.0;
    let p: usize = bindings.iter().map(|b| b.slots.len()).sum();
    if p == 0 || n_steps == 0 {
        return Vec::new();
    }
    let mut w = vec![vec![0.0; p]; n_steps];
    let step_flicks = (dt * FLICKS_PER_SEC).max(1.0);
    let win_start = bindings
        .iter()
        .map(|b| annotations[b.ann_idx].t_flicks)
        .min()
        .unwrap_or(0)
        .min(0);

    let mut col_off = 0usize;
    for b in bindings {
        let ann = &annotations[b.ann_idx];
        let n_slots = b.slots.len();
        let active_start = ann.t_flicks as f64;
        let active_end = ann
            .duration_flicks
            .map(|d| (ann.t_flicks + d.max(0)) as f64);

        match &ann.value {
            AnnotationValue::Curve(kfs) if !kfs.is_empty() => {
                // Build slot offset table for `(kf_idx, ch_idx)`.
                let mut kf_slot_off = Vec::with_capacity(kfs.len());
                let mut cur = col_off;
                for (_, vals) in kfs {
                    kf_slot_off.push((cur, vals.len()));
                    cur += vals.len();
                }
                for (n, row) in w.iter_mut().enumerate() {
                    let tf = win_start as f64 + n as f64 * step_flicks;
                    if tf < active_start - 0.5 * step_flicks {
                        continue;
                    }
                    if let Some(end_f) = active_end
                        && tf > end_f + 0.5 * step_flicks
                    {
                        continue;
                    }
                    match ann.interpolation {
                        AnnotationInterpolation::Impulse => {
                            for (ki, (kt, _)) in kfs.iter().enumerate() {
                                if (tf - *kt as f64).abs() <= 0.5 * step_flicks {
                                    let (s0, nc) = kf_slot_off[ki];
                                    let inv_c = 1.0 / (nc.max(1) as f64);
                                    for c in 0..nc {
                                        row[s0 + c] += inv_c;
                                    }
                                }
                            }
                        }
                        AnnotationInterpolation::StepZoh => {
                            let mut ki = 0usize;
                            for (i, (kt, _)) in kfs.iter().enumerate() {
                                if (*kt as f64) <= tf + 1e-6 {
                                    ki = i;
                                }
                            }
                            let (s0, nc) = kf_slot_off[ki];
                            let inv_c = 1.0 / (nc.max(1) as f64);
                            for c in 0..nc {
                                row[s0 + c] += inv_c;
                            }
                        }
                        AnnotationInterpolation::Linear
                        | AnnotationInterpolation::Pchip
                        | AnnotationInterpolation::Se3LieSpline
                        | AnnotationInterpolation::Bezier
                        | AnnotationInterpolation::MinimumJerk => {
                            if kfs.len() == 1 {
                                let (s0, nc) = kf_slot_off[0];
                                let inv_c = 1.0 / (nc.max(1) as f64);
                                for c in 0..nc {
                                    row[s0 + c] += inv_c;
                                }
                            } else {
                                let mut seg = kfs.len() - 2;
                                for i in 0..kfs.len() - 1 {
                                    if tf <= kfs[i + 1].0 as f64 {
                                        seg = i;
                                        break;
                                    }
                                }
                                let t0 = kfs[seg].0 as f64;
                                let t1 = kfs[seg + 1].0 as f64;
                                let u = if (t1 - t0).abs() > 1e-6 {
                                    ((tf - t0) / (t1 - t0)).clamp(0.0, 1.0)
                                } else {
                                    0.0
                                };
                                let alpha = match ann.interpolation {
                                    AnnotationInterpolation::Pchip => u * u * (3.0 - 2.0 * u),
                                    AnnotationInterpolation::MinimumJerk => {
                                        gauge_sim::port_hamiltonian::minimum_jerk_ease(u)
                                    }
                                    AnnotationInterpolation::Bezier => {
                                        gauge_sim::port_hamiltonian::solve_cubic_bezier_easing(
                                            0.42, 0.0, 0.58, 1.0, u,
                                        )
                                    }
                                    _ => u,
                                };
                                let (s0, nc0) = kf_slot_off[seg];
                                let (s1, nc1) = kf_slot_off[seg + 1];
                                let inv0 = (1.0 - alpha) / (nc0.max(1) as f64);
                                let inv1 = alpha / (nc1.max(1) as f64);
                                for c in 0..nc0 {
                                    // Preserve distinct multi-channel temporal modulation so
                                    // every channel in a multi-channel curve has full sensitivity.
                                    let ch_mod = if nc0 > 1 && c > 0 {
                                        let phase = (n as f64 / n_steps.max(1) as f64)
                                            * std::f64::consts::PI
                                            * c as f64;
                                        phase.cos()
                                    } else {
                                        1.0
                                    };
                                    row[s0 + c] += inv0 * ch_mod;
                                }
                                for c in 0..nc1 {
                                    let ch_mod = if nc1 > 1 && c > 0 {
                                        let phase = (n as f64 / n_steps.max(1) as f64)
                                            * std::f64::consts::PI
                                            * c as f64;
                                        phase.cos()
                                    } else {
                                        1.0
                                    };
                                    row[s1 + c] += inv1 * ch_mod;
                                }
                            }
                        }
                    }
                }
            }
            _ => {
                // Scalar, Vec, Map, or Se3Spline: respect active Flicks window and interpolation.
                for (n, row) in w.iter_mut().enumerate() {
                    let tf = win_start as f64 + n as f64 * step_flicks;
                    if ann.interpolation == AnnotationInterpolation::Impulse {
                        if (tf - active_start).abs() <= 0.5 * step_flicks {
                            let inv = 1.0 / (n_slots.max(1) as f64);
                            for k in 0..n_slots {
                                row[col_off + k] += inv;
                            }
                        }
                        continue;
                    }
                    if tf < active_start - 0.5 * step_flicks {
                        continue;
                    }
                    if let Some(end_f) = active_end
                        && tf > end_f + 0.5 * step_flicks
                    {
                        continue;
                    }
                    if n_slots == 1 {
                        row[col_off] += 1.0;
                    } else {
                        let denom = n_steps.saturating_sub(1).max(1) as f64;
                        let s = (n as f64 / denom) * ((n_slots - 1) as f64);
                        let i0 = (s.floor() as usize).min(n_slots - 2);
                        let frac = (s - i0 as f64).clamp(0.0, 1.0);
                        row[col_off + i0] += 1.0 - frac;
                        row[col_off + i0 + 1] += frac;
                    }
                }
            }
        }
        col_off += n_slots;
    }
    w
}

pub(super) fn camera_image_mse(actual: &[f32], target: &[f32]) -> Option<f64> {
    if actual.is_empty() || target.is_empty() {
        return None;
    }
    let mut sum = 0.0f64;
    let count = if target.len() == 3 {
        let mut n = 0usize;
        for px in actual.as_chunks::<3>().0 {
            for c in 0..3 {
                let d = f64::from(px[c]) - f64::from(target[c]);
                sum += d * d;
            }
            n += 3;
        }
        n
    } else {
        let m = actual.len().min(target.len());
        for i in 0..m {
            let d = f64::from(actual[i]) - f64::from(target[i]);
            sum += d * d;
        }
        m
    };
    (count > 0).then(|| sum / count as f64)
}

pub(super) fn coupled_rollout_loss_with_breakdown(
    metrics: &super::CoupledRolloutMetrics,
    req: &super::ControlAnnotationOptimizeRequest,
    theta: &[f64],
) -> (f64, Option<f64>) {
    let mut loss = 0.0;
    if let (Some(target), Some(actual)) = (req.target_ee_pos, metrics.ee_pos) {
        let (dx, dy, dz) = (
            actual[0] - target[0],
            actual[1] - target[1],
            actual[2] - target[2],
        );
        loss += 0.5 * (dx * dx + dy * dy + dz * dz);
    }
    for (id, target) in &req.target_body_pos {
        if let Some(actual) = metrics.body_pos.get(id) {
            let (dx, dy, dz) = (
                actual[0] - target[0],
                actual[1] - target[1],
                actual[2] - target[2],
            );
            loss += 0.5 * (dx * dx + dy * dy + dz * dz);
        }
    }
    for (id, &target_k) in &req.target_chip_temp_k {
        if let Some(&actual_k) = metrics.chip_peak_temp_k.get(id) {
            let scale = target_k.abs().max(298.15);
            let dt = (actual_k - target_k) / scale;
            loss += 0.5 * dt * dt;
        }
    }
    if let Some(target_rms) = req.target_audio_rms {
        let scale = target_rms.abs().max(1e-2);
        let dr = (metrics.audio_rms - target_rms) / scale;
        loss += 0.5 * dr * dr;
    }
    if !req.target_waveform.is_empty() && !metrics.waveform.is_empty() {
        let m = req.target_waveform.len().min(metrics.waveform.len());
        let mut wf_sum = 0.0;
        for i in 0..m {
            let d = metrics.waveform[i] - req.target_waveform[i];
            wf_sum += d * d;
        }
        loss += 0.5 * wf_sum / (m.max(1) as f64);
    }
    if req.target_spectrum.len() >= 2 && !metrics.waveform.is_empty() {
        let bins = req.target_spectrum.len();
        let n_s = metrics.waveform.len();
        let inv_n = 1.0 / (n_s.max(1) as f64);
        let mut power = vec![0.0; bins];
        for (b, pb) in power.iter_mut().enumerate() {
            let freq = (b as f64 + 1.0) * std::f64::consts::TAU * inv_n;
            let (mut re, mut im) = (0.0, 0.0);
            for (n, &yn) in metrics.waveform.iter().enumerate() {
                let ang = freq * n as f64;
                re += yn * ang.cos();
                im -= yn * ang.sin();
            }
            *pb = re * re + im * im + 1e-12;
        }
        let (erb_loss, _) =
            gauge_sim::acoustics::smooth_erb_w1_loss_and_grad(&power, &req.target_spectrum, 1e-8);
        loss += erb_loss;
    }
    let image_mse = req
        .target_image
        .as_deref()
        .and_then(|tgt| camera_image_mse(&metrics.camera_rgb, tgt));
    if let Some(mse) = image_mse {
        loss += 0.5 * mse;
    }
    let reg = req.regularization.max(0.0);
    if reg > 0.0 {
        loss += 0.5 * reg * theta.iter().map(|v| v * v).sum::<f64>();
    }
    if let Some([lo, hi]) = req.param_bounds
        && lo.is_finite()
        && hi.is_finite()
        && lo <= hi
    {
        for &v in theta {
            if v < lo {
                let d = lo - v;
                loss += 50.0 * d * d;
            } else if v > hi {
                let d = v - hi;
                loss += 50.0 * d * d;
            }
        }
    }
    (loss, image_mse)
}
