//! Bi-Level Differentiable 4D Inverse Asset Design (`gauge scene`, `op: "inverse_design"`).
//!
//! Combines three mathematical pillars across Gauge's engine layers:
//! 1. **Exact Forward-Mode Dual-Number AD (`gauge-kernel::wrangle::wrangle_param_jacobian`)**:
//!    Computes the exact point-position Jacobian $J_k = \partial X(\theta) / \partial \theta_k \in \mathbb{R}^{3N}$
//!    for any Houdini-style Geometry Wrangle program over parameters `p0..p7` with zero
//!    finite-difference truncation error.
//! 2. **Optional Inner Variational Equilibrium + Implicit Function Theorem Adjoint
//!    (`gauge-sim::accel::solve_implicit_adjoint_preconditioned`)**:
//!    When `gravity_load` / `anchor_stiffness` is configured, each candidate rest shape $X(\theta)$
//!    settles under an elastic spring-gravity equilibrium $q^*(\theta) = \arg\min_q E(q; X(\theta))$
//!    and exact outer gradients flow through the equilibrium via
//!    $$\frac{d\mathcal{L}}{d\theta_k} = -w^\top \frac{\partial \nabla_q E}{\partial \theta_k}, \qquad H(q^*)\,w = \nabla_q \mathcal{L}.$$
//! 3. **Quasi-Newton L-BFGS Outer Optimizer (`gauge-sim::accel::LbfgsPhysicsOptimizer`)**:
//!    Minimizes smooth geometric/physical objectives (target centroid, target RMS extent/scale,
//!    and target per-vertex landmarks) to recover procedural Wrangle parameters $\theta^*$ in a
//!    handful of iterations, optionally baking the optimized `.usda` asset.

mod rollout;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use gauge_geom::dec::{CotangentOperator, CsrMatrix};
use gauge_geom::geo::GeoTable;
use gauge_interchange::usd::{write_usda, UsdMaterial, UsdMesh, UsdPrim, UsdStage};
use gauge_kernel::program::{CompiledProgram, ProgramUniforms, StageParams};
use gauge_kernel::wrangle::{wrangle_param_jacobian, WrangleTarget};
use gauge_media::error::{EngineError, Result};
use gauge_sim::accel::{
    default_physics_optimizer, physics_accelerator, solve_implicit_adjoint_preconditioned,
    AdjointConfig, AmortizedDeflationCache, AxiomMask, DimensionlessOperatorSpec, EnergyEvaluation,
    GraphTopologyOwned, GraphTopologyRef, OptimizeConfig, OwnedBnnDeflatedOperator, SolveContext,
    SpdOperator, VariationalEnergy, VariationalState,
};
use gauge_sim::LyapunovAdjointRegime;
use serde::{Deserialize, Serialize};

use crate::geo_graph::{eval_geo_graph, GeoGraphSpec};

fn default_name() -> String {
    "inverse_design".to_owned()
}
fn default_max_iters() -> usize {
    40
}
fn default_grad_tol() -> f64 {
    1e-6
}
fn default_weight() -> f64 {
    1.0
}
fn default_spring_stiffness() -> f64 {
    50.0
}

/// Per-vertex target landmark constraint $\frac{w}{2}\|q_i - x^{\text{target}}_i\|_2^2$.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct LandmarkTarget {
    pub vertex: usize,
    pub target: [f64; 3],
    #[serde(default = "default_weight")]
    pub weight: f64,
}

/// Optional inner physics stage (static IFT equilibrium, finite-horizon Contact Saltation rollout,
/// or long-horizon NILSAS shadowing adjoint) solved at every design evaluation.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct InversePhysicsSpec {
    /// Gravity acceleration `[gx, gy, gz]` (m/s^2).
    #[serde(default)]
    pub gravity: [f64; 3],
    /// Rest-shape anchor spring stiffness $k > 0$.
    #[serde(default = "default_spring_stiffness")]
    pub anchor_stiffness: f64,
    /// Optional edge-cohesion spring stiffness $k_{\text{edge}} \ge 0$ coupling neighboring vertices.
    #[serde(default)]
    pub edge_stiffness: f64,
    /// Optional DEC cotangent-Laplacian membrane stretch stiffness $k_{\text{stretch}} \ge 0$.
    #[serde(default)]
    pub stretch_stiffness: f64,
    /// Optional DEC scale-invariant bi-Laplacian shell bending stiffness $k_{\text{bend}} \ge 0$.
    #[serde(default)]
    pub bending_stiffness: f64,
    /// Optional dynamic rollout horizon $T > 0$ (`None`/`Some(0)` runs static equilibrium IFT).
    #[serde(default)]
    pub rollout_steps: Option<usize>,
    /// Timestep size $\Delta t > 0$ for dynamic rollout (defaults to `0.02`).
    #[serde(default)]
    pub dt: Option<f64>,
    /// Optional unilateral contact floor $y \ge y_{\text{plane}}$ activating Contact Saltation rollout.
    #[serde(default)]
    pub contact_plane_y: Option<f64>,
    /// Adjoint regime (`Auto`, `FiniteHorizonIft`, or `LongHorizonNilsas`).
    #[serde(default)]
    pub lyapunov_regime: LyapunovAdjointRegime,
}

/// Declarative Bi-Level Differentiable 4D Inverse Design request (`gauge scene`, `op: "inverse_design"`).
#[derive(Clone, Debug, Deserialize)]
pub struct InverseDesignRequest {
    #[serde(default = "default_name")]
    pub name: String,
    pub graph: GeoGraphSpec,
    pub wrangle: String,
    #[serde(default)]
    pub init_params: [f32; 8],
    #[serde(default)]
    pub optimize_params: Vec<usize>,
    #[serde(default)]
    pub target_centroid: Option<[f64; 3]>,
    #[serde(default)]
    pub target_rms_extent: Option<[f64; 3]>,
    #[serde(default)]
    pub landmarks: Vec<LandmarkTarget>,
    #[serde(default)]
    pub physics: Option<InversePhysicsSpec>,
    #[serde(default)]
    pub regularization: f64,
    #[serde(default = "default_max_iters")]
    pub max_iters: usize,
    #[serde(default = "default_grad_tol")]
    pub grad_tol: f64,
    #[serde(default)]
    pub usd_out: Option<PathBuf>,
}

/// JSON report returned by `gauge scene` (`op: "inverse_design"`).
#[derive(Clone, Debug, Serialize)]
pub struct InverseDesignReport {
    pub name: String,
    pub point_count: usize,
    pub optimized_param_indices: Vec<usize>,
    pub optimized_params: [f64; 8],
    pub initial_loss: f64,
    pub final_loss: f64,
    pub grad_norm: f64,
    pub iterations: usize,
    pub converged: bool,
    pub used_implicit_adjoint: bool,
    pub used_contact_saltation: bool,
    pub saltation_events_applied: usize,
    pub used_nilsas: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nilsas_regime_used: Option<LyapunovAdjointRegime>,
    pub final_centroid: [f64; 3],
    pub final_rms_extent: [f64; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usd_out: Option<PathBuf>,
    pub usd_bytes: usize,
}

/// Inner coupled elastic + DEC continuum shell equilibrium energy $E(q; X)$ for bi-level IFT
/// adjoint differentiation.
struct CoupledElasticEquilibrium<'a> {
    rest: &'a [[f64; 3]],
    edges: &'a [(usize, usize)],
    dec_op: Option<&'a CotangentOperator>,
    gravity: [f64; 3],
    k_anchor: f64,
    k_edge: f64,
    k_stretch: f64,
    k_bend: f64,
    topology: GraphTopologyOwned,
}

impl<'a> CoupledElasticEquilibrium<'a> {
    fn new(
        rest: &'a [[f64; 3]],
        edges: &'a [(usize, usize)],
        dec_op: Option<&'a CotangentOperator>,
        phys: &InversePhysicsSpec,
    ) -> Self {
        let (k_anchor, k_edge, k_stretch, k_bend) = (
            phys.anchor_stiffness.max(1e-6),
            phys.edge_stiffness.max(0.0),
            phys.stretch_stiffness.max(0.0),
            phys.bending_stiffness.max(0.0),
        );
        let topology = if let Some(op) = dec_op
            && k_stretch > 0.0
            && k_edge <= 0.0
        {
            GraphTopologyOwned::from_csr_weights(
                op.row_ptr(),
                op.col_idx(),
                op.positive_weights(),
                rest,
                k_stretch,
            )
        } else {
            let n = rest.len();
            let mut adj: Vec<std::collections::BTreeMap<u32, f64>> = vec![Default::default(); n];
            if k_edge > 0.0 {
                for &(u, v) in edges {
                    if u < n && v < n && u != v {
                        *adj[u].entry(v as u32).or_insert(0.0) += k_edge;
                        *adj[v].entry(u as u32).or_insert(0.0) += k_edge;
                    }
                }
            }
            if let Some(op) = dec_op
                && k_stretch > 0.0
            {
                let (rp, ci, pw) = (op.row_ptr(), op.col_idx(), op.positive_weights());
                for i in 0..n.min(rp.len().saturating_sub(1)) {
                    for idx in rp[i]..rp[i + 1] {
                        let (j, w) = (ci[idx], k_stretch * pw[idx]);
                        if j < n && j != i && w > 0.0 && w.is_finite() {
                            *adj[i].entry(j as u32).or_insert(0.0) += w;
                        }
                    }
                }
            }
            let (mut row_ptr, mut col_idx, mut edge_rest_len, mut edge_stiffness) =
                (vec![0u32], Vec::new(), Vec::new(), Vec::new());
            for (i, nbrs) in adj.into_iter().enumerate() {
                let pi = rest[i];
                for (j, w) in nbrs {
                    let pj = rest[j as usize];
                    let d = [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]];
                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() as f32;
                    col_idx.push(j);
                    edge_rest_len.push(len.max(1e-6));
                    edge_stiffness.push(w as f32);
                }
                row_ptr.push(col_idx.len() as u32);
            }
            GraphTopologyOwned {
                row_ptr,
                col_idx,
                edge_rest_len,
                edge_stiffness,
                edge_kind: Vec::new(),
                transverse_stiffness_ratio: 1.0,
            }
        };
        Self {
            rest,
            edges,
            dec_op,
            gravity: phys.gravity,
            k_anchor,
            k_edge,
            k_stretch,
            k_bend,
            topology,
        }
    }

    fn add_dec_linear_action(&self, vec_in: &[f64], out: &mut [f64], sign: f64) {
        let Some(op) = self.dec_op else { return };
        if self.k_stretch <= 0.0 && self.k_bend <= 0.0 {
            return;
        }
        let n = self.rest.len();
        let (mut axis_in, mut tmp, mut scratch) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for a in 0..3 {
            for i in 0..n {
                axis_in[i] = vec_in[3 * i + a];
            }
            if self.k_stretch > 0.0 && op.apply_positive(&axis_in, &mut tmp).is_ok() {
                for (i, &t) in tmp.iter().enumerate() {
                    out[3 * i + a] += sign * self.k_stretch * t;
                }
            }
            if self.k_bend > 0.0
                && op
                    .apply_bilaplacian_scaled(&axis_in, &mut scratch, &mut tmp)
                    .is_ok()
            {
                for (i, &t) in tmp.iter().enumerate() {
                    out[3 * i + a] += sign * self.k_bend * t;
                }
            }
        }
    }
}

impl VariationalEnergy for CoupledElasticEquilibrium<'_> {
    fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
        let n = self.rest.len();
        let (mut energy, mut grad) = (0.0, vec![0.0; 3 * n]);
        for (i, ri) in self.rest.iter().enumerate() {
            for a in 0..3 {
                let (qi, d) = (q[3 * i + a], q[3 * i + a] - ri[a]);
                energy += 0.5 * self.k_anchor * d * d - self.gravity[a] * qi;
                grad[3 * i + a] += self.k_anchor * d - self.gravity[a];
            }
        }
        if self.k_edge > 0.0 {
            for &(u, v) in self.edges {
                for a in 0..3 {
                    let diff = (q[3 * u + a] - q[3 * v + a]) - (self.rest[u][a] - self.rest[v][a]);
                    energy += 0.5 * self.k_edge * diff * diff;
                    let f = self.k_edge * diff;
                    grad[3 * u + a] += f;
                    grad[3 * v + a] -= f;
                }
            }
        }
        if let Some(op) = self.dec_op
            && (self.k_stretch > 0.0 || self.k_bend > 0.0)
        {
            let (mut disp, mut tmp, mut scratch) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            for a in 0..3 {
                for i in 0..n {
                    disp[i] = q[3 * i + a] - self.rest[i][a];
                }
                if self.k_stretch > 0.0 {
                    energy += self.k_stretch * op.dirichlet_energy_positive(&disp).unwrap_or(0.0);
                    if op.apply_positive(&disp, &mut tmp).is_ok() {
                        for (i, &t) in tmp.iter().enumerate() {
                            grad[3 * i + a] += self.k_stretch * t;
                        }
                    }
                }
                if self.k_bend > 0.0 {
                    energy += self.k_bend * op.energy_bilaplacian_scaled(&disp).unwrap_or(0.0);
                    if op
                        .apply_bilaplacian_scaled(&disp, &mut scratch, &mut tmp)
                        .is_ok()
                    {
                        for (i, &t) in tmp.iter().enumerate() {
                            grad[3 * i + a] += self.k_bend * t;
                        }
                    }
                }
            }
        }
        EnergyEvaluation {
            energy,
            residual_grad: grad,
        }
    }

    fn hessian_vec(&self, _q: &[f64], v: &[f64]) -> Vec<f64> {
        let mut hv: Vec<f64> = v.iter().map(|&x| self.k_anchor * x).collect();
        if self.k_edge > 0.0 {
            for &(u, vtx) in self.edges {
                for a in 0..3 {
                    let f = self.k_edge * (v[3 * u + a] - v[3 * vtx + a]);
                    hv[3 * u + a] += f;
                    hv[3 * vtx + a] -= f;
                }
            }
        }
        self.add_dec_linear_action(v, &mut hv, 1.0);
        hv
    }

    fn graph_topology(&self) -> Option<GraphTopologyRef<'_>> {
        Some(self.topology.as_ref())
    }

    fn diagonal_hessian(&self, _q: &[f64]) -> Option<Vec<f64>> {
        let n = self.rest.len();
        let mut diag = vec![self.k_anchor; n];
        if self.k_edge > 0.0 {
            for &(u, v) in self.edges {
                if u < n && v < n {
                    diag[u] += self.k_edge;
                    diag[v] += self.k_edge;
                }
            }
        }
        if let Some(op) = self.dec_op {
            if self.k_stretch > 0.0 {
                for (d, &l) in diag.iter_mut().zip(op.diag_positive()) {
                    *d += self.k_stretch * l;
                }
            }
            if self.k_bend > 0.0 {
                for (d, qd) in diag.iter_mut().zip(op.diag_bilaplacian_scaled()) {
                    *d += self.k_bend * qd;
                }
            }
        }
        Some(diag.into_iter().flat_map(|d| [d, d, d]).collect())
    }

    fn sparse_hessian(&self, _q: &[f64]) -> Option<CsrMatrix> {
        let (n, d) = (self.rest.len(), 3 * self.rest.len());
        if n == 0 {
            return None;
        }
        let mut diag = vec![self.k_anchor.max(1e-8); n];
        let mut triplets = Vec::with_capacity(d + self.edges.len() * 6);
        let mut add_edge = |u: usize, v: usize, w: f64| {
            if u < n && v < n && u != v && w.is_finite() && w > 0.0 {
                diag[u] += w;
                diag[v] += w;
                for a in 0..3 {
                    triplets.extend([(3 * u + a, 3 * v + a, -w), (3 * v + a, 3 * u + a, -w)]);
                }
            }
        };
        if self.k_edge > 0.0 {
            for &(u, v) in self.edges {
                add_edge(u, v, self.k_edge);
            }
        }
        if let Some(op) = self.dec_op {
            if self.k_stretch > 0.0 {
                let (rp, ci, pw) = (op.row_ptr(), op.col_idx(), op.positive_weights());
                for u in 0..n {
                    for idx in rp[u]..rp[u + 1] {
                        let v = ci[idx];
                        if v > u {
                            add_edge(u, v, self.k_stretch * pw[idx]);
                        }
                    }
                }
            }
            if self.k_bend > 0.0 {
                for (di, qd) in diag.iter_mut().zip(op.diag_bilaplacian_scaled()) {
                    *di += self.k_bend * qd;
                }
            }
        }
        for (i, &di) in diag.iter().enumerate() {
            for a in 0..3 {
                triplets.push((3 * i + a, 3 * i + a, di.max(1e-8)));
            }
        }
        CsrMatrix::from_triplets(d, d, &triplets).ok()
    }
}

use rollout::{
    eval_rollout_forward, eval_rollout_loss_and_grad, evaluate_position_loss, extract_unique_edges,
    RolloutTelemetry,
};

/// Outer variational energy over the active Wrangle parameters $\theta \in \mathbb{R}^K$.
struct WrangleInverseEnergy<'a> {
    pub(super) base_geo: &'a GeoTable,
    pub(super) edges: &'a [(usize, usize)],
    pub(super) dec_op: Option<&'a CotangentOperator>,
    program: &'a CompiledProgram,
    init_params: [f32; 8],
    active_indices: &'a [usize],
    pub(super) target_centroid: Option<[f64; 3]>,
    pub(super) target_rms_extent: Option<[f64; 3]>,
    pub(super) landmarks: &'a [LandmarkTarget],
    physics: Option<&'a InversePhysicsSpec>,
    regularization: f64,
    pub(super) deflation_cache: Mutex<AmortizedDeflationCache>,
    pub(super) telemetry: Mutex<RolloutTelemetry>,
}

impl WrangleInverseEnergy<'_> {
    fn uniforms_from_theta(&self, theta: &[f64]) -> ProgramUniforms {
        let mut p = self.init_params;
        for (&idx, &val) in self.active_indices.iter().zip(theta.iter()) {
            p[idx] = val as f32;
        }
        ProgramUniforms {
            mix: 1.0,
            stages: vec![StageParams {
                p,
                c0: [1.0; 4],
                c1: [1.0; 4],
            }],
            ..ProgramUniforms::default()
        }
    }

    fn eval_forward_positions(
        &self,
        theta: &[f64],
    ) -> std::result::Result<(GeoTable, Vec<[f64; 3]>), String> {
        let uniforms = self.uniforms_from_theta(theta);
        let deformed = crate::geo_graph::apply_wrangle_accelerated(
            self.base_geo,
            self.program,
            &uniforms,
            &WrangleTarget::Position,
            None,
            false,
        )
        .map_err(|e| e.to_string())?;
        let Some(phys) = self.physics else {
            let pos = deformed.positions.clone();
            return Ok((deformed, pos));
        };
        if phys.rollout_steps.unwrap_or(0) > 0 {
            let pos = eval_rollout_forward(self, &deformed.positions, phys)?;
            return Ok((deformed, pos));
        }
        let n = deformed.positions.len();
        let q0: Vec<f64> = deformed.positions.iter().flat_map(|p| *p).collect();
        let inner =
            CoupledElasticEquilibrium::new(&deformed.positions, self.edges, self.dec_op, phys);
        let state = VariationalState {
            q: q0.clone(),
            q_tilde: q0,
            inv_mass: vec![1.0 / phys.anchor_stiffness.max(1e-6); 3 * n],
            dt: 1.0,
        };
        let out = default_physics_optimizer(None)
            .minimize(
                &state,
                &inner,
                &OptimizeConfig {
                    max_iters: 120,
                    grad_tol: 1e-10,
                    require_monotone_descent: true,
                },
                &SolveContext::default(),
            )
            .map_err(|e| e.to_string())?;
        Ok((deformed, out.q.as_chunks::<3>().0.to_vec()))
    }
}

impl VariationalEnergy for WrangleInverseEnergy<'_> {
    fn evaluate(&self, theta: &[f64]) -> EnergyEvaluation {
        let k = self.active_indices.len();
        let fail = || EnergyEvaluation {
            energy: f64::INFINITY,
            residual_grad: vec![0.0; k],
        };
        let uniforms = self.uniforms_from_theta(theta);
        let mut jacs: Vec<Vec<[f32; 4]>> = Vec::with_capacity(k);
        for &pidx in self.active_indices {
            match wrangle_param_jacobian(self.base_geo, self.program, &uniforms, pidx) {
                Ok(j) => jacs.push(j),
                Err(_) => return fail(),
            }
        }
        if let Some(phys) = self.physics
            && phys.rollout_steps.unwrap_or(0) > 0
        {
            let Ok(rest_geo) = crate::geo_graph::apply_wrangle_accelerated(
                self.base_geo,
                self.program,
                &uniforms,
                &WrangleTarget::Position,
                None,
                false,
            ) else {
                return fail();
            };
            let Ok((mut loss, mut grad)) =
                eval_rollout_loss_and_grad(self, &rest_geo.positions, &jacs, phys)
            else {
                return fail();
            };
            if self.regularization > 0.0 {
                for (slot, (&pidx, &val)) in
                    self.active_indices.iter().zip(theta.iter()).enumerate()
                {
                    let df = val - self.init_params[pidx] as f64;
                    loss += 0.5 * self.regularization * df * df;
                    grad[slot] += self.regularization * df;
                }
            }
            return EnergyEvaluation {
                energy: loss,
                residual_grad: grad,
            };
        }

        let Ok((rest_geo, active_positions)) = self.eval_forward_positions(theta) else {
            return fail();
        };
        let (mut loss, dloss_dq, _, _) = evaluate_position_loss(
            &active_positions,
            self.target_centroid,
            self.target_rms_extent,
            self.landmarks,
        );
        let n = rest_geo.positions.len();
        let mut grad = if let Some(phys) = self.physics {
            let (k_anchor, k_edge) = (
                phys.anchor_stiffness.max(1e-6),
                phys.edge_stiffness.max(0.0),
            );
            let inner_energy =
                CoupledElasticEquilibrium::new(&rest_geo.positions, self.edges, self.dec_op, phys);
            let q_star: Vec<f64> = active_positions.iter().flat_map(|p| *p).collect();
            let dgrad_dtheta: Vec<Vec<f64>> = jacs
                .iter()
                .map(|jac| {
                    let j_flat: Vec<f64> = jac
                        .iter()
                        .flat_map(|j| [j[0] as f64, j[1] as f64, j[2] as f64])
                        .collect();
                    let mut col: Vec<f64> = j_flat.iter().map(|&v| -k_anchor * v).collect();
                    if k_edge > 0.0 {
                        for &(u, v) in self.edges {
                            for a in 0..3 {
                                let dj = j_flat[3 * u + a] - j_flat[3 * v + a];
                                col[3 * u + a] -= k_edge * dj;
                                col[3 * v + a] += k_edge * dj;
                            }
                        }
                    }
                    inner_energy.add_dec_linear_action(&j_flat, &mut col, -1.0);
                    col
                })
                .collect();
            let inv_mass = vec![1.0 / k_anchor; 3 * n];
            let accel = physics_accelerator();
            let precond_op: Option<Box<dyn SpdOperator>> = accel
                .is_active()
                .then(|| {
                    let h_csr = inner_energy.sparse_hessian(&q_star)?;
                    let node_pos: Vec<[f32; 3]> = active_positions
                        .iter()
                        .flat_map(|p| [[p[0] as f32, p[1] as f32, p[2] as f32]; 3])
                        .collect();
                    let spec = DimensionlessOperatorSpec::from_csr(
                        &h_csr,
                        node_pos,
                        vec![true; 3 * n],
                        0,
                        AxiomMask::ELASTICITY,
                    )
                    .ok()?;
                    let mut cache = self
                        .deflation_cache
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let basis = cache.get_or_build(&spec, accel.as_ref(), &[])?.clone();
                    Some(
                        Box::new(OwnedBnnDeflatedOperator::new(spec, basis, None, true))
                            as Box<dyn SpdOperator>,
                    )
                })
                .flatten();
            solve_implicit_adjoint_preconditioned(
                &inv_mass,
                &inner_energy,
                &q_star,
                &dloss_dq,
                &dgrad_dtheta,
                &AdjointConfig::default(),
                precond_op.as_deref(),
            )
            .map_or_else(|_| vec![0.0; k], |adj| adj.param_grad)
        } else {
            jacs.iter()
                .map(|jac| {
                    jac.iter()
                        .enumerate()
                        .map(|(i, j_i)| {
                            dloss_dq[3 * i] * j_i[0] as f64
                                + dloss_dq[3 * i + 1] * j_i[1] as f64
                                + dloss_dq[3 * i + 2] * j_i[2] as f64
                        })
                        .sum()
                })
                .collect()
        };
        if self.regularization > 0.0 {
            for (slot, (&pidx, &val)) in self.active_indices.iter().zip(theta.iter()).enumerate() {
                let df = val - self.init_params[pidx] as f64;
                loss += 0.5 * self.regularization * df * df;
                grad[slot] += self.regularization * df;
            }
        }
        EnergyEvaluation {
            energy: loss,
            residual_grad: grad,
        }
    }
}

/// Run a Bi-Level Differentiable 4D Inverse Asset Design solve (`gauge scene`, `op: "inverse_design"`).
pub fn run_inverse_design(
    req: &InverseDesignRequest,
    base_dir: &Path,
) -> Result<InverseDesignReport> {
    let base_geo = eval_geo_graph(&req.graph)?.geo;
    if base_geo.point_count() == 0 {
        return Err(EngineError::msg(
            "inverse_design requires input geometry with at least one point",
        ));
    }
    let program = CompiledProgram::compile_geometry(&req.wrangle)
        .map_err(|e| EngineError::msg(format!("compiling geometry wrangle: {e}")))?;
    let mut active_indices = if req.optimize_params.is_empty() {
        vec![0, 1, 2]
    } else {
        req.optimize_params.clone()
    };
    active_indices.sort_unstable();
    active_indices.dedup();
    if active_indices.iter().any(|&i| i >= 8) {
        return Err(EngineError::msg(
            "optimize_params indices must all lie in 0..8",
        ));
    }
    let edges = req
        .physics
        .as_ref()
        .map_or_else(Vec::new, |_| extract_unique_edges(&base_geo));
    let dec_op = match &req.physics {
        Some(phys) if phys.stretch_stiffness > 0.0 || phys.bending_stiffness > 0.0 => {
            let tris = base_geo.triangulate_point_indices();
            (!tris.is_empty())
                .then(|| {
                    CotangentOperator::build(&base_geo.positions, &tris)
                        .map_err(|e| EngineError::msg(format!("building DEC operator: {e}")))
                })
                .transpose()?
        }
        _ => None,
    };
    let outer_energy = WrangleInverseEnergy {
        base_geo: &base_geo,
        edges: &edges,
        dec_op: dec_op.as_ref(),
        program: &program,
        init_params: req.init_params,
        active_indices: &active_indices,
        target_centroid: req.target_centroid,
        target_rms_extent: req.target_rms_extent,
        landmarks: &req.landmarks,
        physics: req.physics.as_ref(),
        regularization: req.regularization.max(0.0),
        deflation_cache: Mutex::new(AmortizedDeflationCache::default()),
        telemetry: Mutex::new(RolloutTelemetry::default()),
    };
    let init_theta: Vec<f64> = active_indices
        .iter()
        .map(|&i| req.init_params[i] as f64)
        .collect();
    let state = VariationalState {
        q: init_theta.clone(),
        q_tilde: init_theta,
        inv_mass: vec![1.0; active_indices.len()],
        dt: 0.5,
    };
    let outcome = default_physics_optimizer(None)
        .minimize(
            &state,
            &outer_energy,
            &OptimizeConfig {
                max_iters: req.max_iters.max(1),
                grad_tol: req.grad_tol.max(1e-12),
                require_monotone_descent: true,
            },
            &SolveContext::default(),
        )
        .map_err(|e| EngineError::msg(format!("inverse_design L-BFGS failed: {e}")))?;
    let mut optimized_params = std::array::from_fn(|i| req.init_params[i] as f64);
    for (&pidx, &val) in active_indices.iter().zip(outcome.q.iter()) {
        optimized_params[pidx] = val;
    }
    let (mut final_geo, final_positions) = outer_energy
        .eval_forward_positions(&outcome.q)
        .map_err(EngineError::msg)?;
    final_geo.positions = final_positions.clone();
    if final_geo.polygon_count() > 0 {
        final_geo
            .compute_normals()
            .map_err(|e| EngineError::msg(format!("recomputing optimized normals: {e}")))?;
    }
    let (_, _, final_centroid, final_rms_extent) = evaluate_position_loss(
        &final_positions,
        req.target_centroid,
        req.target_rms_extent,
        &req.landmarks,
    );
    let (usd_out, usd_bytes) = if let Some(rel) = &req.usd_out {
        let mut stage = UsdStage::new("World");
        stage.doc = Some("Gauge Bi-Level Differentiable 4D Inverse Design output".to_owned());
        let mat_name = format!("{}_mat", req.name);
        stage.materials.push(UsdMaterial {
            name: mat_name.clone(),
            ..UsdMaterial::default()
        });
        let mut mesh = UsdMesh::from_geo(&req.name, final_geo);
        mesh.material_binding = Some(stage.material_path(&mat_name));
        stage.children.push(UsdPrim::Mesh(mesh));
        let path = base_dir.join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| EngineError::msg(format!("making {}: {e}", parent.display())))?;
        }
        let text = write_usda(&stage);
        let len = text.len();
        std::fs::write(&path, text)
            .map_err(|e| EngineError::msg(format!("writing {}: {e}", path.display())))?;
        (Some(path), len)
    } else {
        (None, 0)
    };
    let tel = outer_energy
        .telemetry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Ok(InverseDesignReport {
        name: req.name.clone(),
        point_count: base_geo.point_count(),
        optimized_param_indices: active_indices,
        optimized_params,
        initial_loss: outcome.initial_energy,
        final_loss: outcome.final_energy,
        grad_norm: outcome.grad_norm,
        iterations: outcome.iterations,
        converged: outcome.converged,
        used_implicit_adjoint: req.physics.is_some(),
        used_contact_saltation: tel.used_contact_saltation,
        saltation_events_applied: tel.saltation_events_applied,
        used_nilsas: tel.used_nilsas,
        nilsas_regime_used: tel.nilsas_regime_used,
        final_centroid,
        final_rms_extent,
        usd_out,
        usd_bytes,
    })
}

/// Request for unified `ControlAnnotation` optimization — either exact discrete symplectic modal
/// adjoint (`SymplecticModalAdjoint`) for acoustic waveform/spectrum targets, or full coupled
/// multi-domain `SimEnv` rollout optimization across robots, rigids, chips, and acoustics/circuits.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ControlAnnotationOptimizeRequest {
    #[serde(default = "default_name")]
    pub name: String,
    /// Optional domain ID filter; `None` optimizes all matching annotations.
    #[serde(default)]
    pub domain: Option<String>,
    /// Optional port name filter (e.g. `"bow_contact"`, `"hammer"`, `"v_in"`, `"joint_torque"`, `"vdd_pulse"`).
    #[serde(default)]
    pub port: Option<String>,
    /// Modal angular frequencies $\omega_k$ (rad/s); defaults to a 3-mode resonant plate.
    #[serde(default)]
    pub modal_omega: Vec<f64>,
    /// Modal damping $\sigma_k$ (1/s).
    #[serde(default)]
    pub modal_sigma: Vec<f64>,
    /// Optional target waveform samples $y^*(n)$ for time-domain tracking loss.
    #[serde(default)]
    pub target_waveform: Vec<f64>,
    /// Optional target 1D ERB-like spectral power envelope for `smooth_erb_w1_loss_and_grad`.
    #[serde(default)]
    pub target_spectrum: Vec<f64>,
    /// Optional target articulation end-effector world position `[x, y, z]` (meters).
    #[serde(default)]
    pub target_ee_pos: Option<[f64; 3]>,
    /// Optional map of `rigid_body_id -> target [x, y, z]` final position (meters).
    #[serde(default)]
    pub target_body_pos: std::collections::BTreeMap<String, [f64; 3]>,
    /// Optional map of `chip_id -> target_peak_temp_k` (Kelvin) for `ChipCochainField` thermal design.
    #[serde(default)]
    pub target_chip_temp_k: std::collections::BTreeMap<String, f64>,
    /// Optional target RMS amplitude for physical `AcousticBody`/`AnalogCircuit` radiation.
    #[serde(default)]
    pub target_audio_rms: Option<f64>,
    /// Optional target camera linear RGB buffer (HWC `3*W*H` floats or `[r, g, b]` constant color)
    /// evaluated against live `SimEnv::render_multiview_aovs()` pixels.
    #[serde(default, alias = "target_rgb")]
    pub target_image: Option<Vec<f32>>,
    /// Optional camera name selector when `target_image` is set (defaults to the first camera).
    #[serde(default)]
    pub target_camera: Option<String>,
    /// Jointly optimize physical material parameters (modal `(omega, sigma, airy_sqrt_c, tanh_i_sat,
    /// readout)` in adjoint mode, or Layer-1 body/chip material scalars in coupled rollout mode)
    /// alongside `ControlAnnotation` curves.
    #[serde(default)]
    pub optimize_materials: bool,
    /// Optional `[min, max]` parameter bounds enforced smoothly during optimization.
    #[serde(default)]
    pub param_bounds: Option<[f64; 2]>,
    /// Number of coupled `SimEnv` rollout ticks when multi-domain rollout targets are active.
    #[serde(default)]
    pub rollout_steps: Option<usize>,
    /// Deterministic rollout seed for coupled `SimEnv` evaluation.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Explicitly request coupled `SimEnv` rollout evaluation across all active Layer-P domains.
    #[serde(default)]
    pub coupled_rollout: bool,
    /// Sample rate (Hz) for modal adjoint integration (defaults to 48_000 Hz).
    #[serde(default)]
    pub sample_rate_hz: Option<f64>,
    /// Number of time steps to simulate when `target_waveform` is empty (defaults to 64).
    #[serde(default)]
    pub steps: Option<usize>,
    #[serde(default)]
    pub regularization: f64,
    #[serde(default = "default_max_iters")]
    pub max_iters: usize,
    #[serde(default = "default_grad_tol")]
    pub grad_tol: f64,
}

impl ControlAnnotationOptimizeRequest {
    /// Whether this request targets coupled multi-domain `SimEnv` rollout observables.
    pub fn needs_coupled_rollout(&self) -> bool {
        self.coupled_rollout
            || self.target_ee_pos.is_some()
            || !self.target_body_pos.is_empty()
            || !self.target_chip_temp_k.is_empty()
            || self.target_audio_rms.is_some()
            || self.target_image.is_some()
    }
}

/// Multi-domain physical observables extracted at the end of a coupled `SimEnv` rollout.
#[derive(Clone, Debug, Default)]
pub struct CoupledRolloutMetrics {
    pub ee_pos: Option<[f64; 3]>,
    pub body_pos: std::collections::BTreeMap<String, [f64; 3]>,
    pub chip_peak_temp_k: std::collections::BTreeMap<String, f64>,
    pub audio_rms: f64,
    pub camera_rgb: Vec<f32>,
    pub waveform: Vec<f64>,
}

/// Report returned by [`run_control_annotation_optimize`] and [`run_coupled_control_annotation_optimize`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ControlAnnotationOptimizeReport {
    pub name: String,
    pub optimized_annotation_ids: Vec<String>,
    pub optimized_annotations: Vec<serde_json::Value>,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub grad_norm: f64,
    pub iterations: usize,
    pub converged: bool,
    pub used_acoustic_adjoint: bool,
    #[serde(default)]
    pub used_coupled_multiphysics_rollout: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub achieved_ee_pos: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub achieved_body_pos: std::collections::BTreeMap<String, [f64; 3]>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub achieved_chip_temps_k: std::collections::BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub achieved_audio_rms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub achieved_image_mse: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimized_materials: Option<serde_json::Value>,
    pub parameter_count: usize,
}

use rollout::{
    apply_annotation_params, build_annotation_drive_basis, collect_annotation_params,
    coupled_rollout_loss_with_breakdown, AnnotationParamBinding,
};

struct ControlAnnotationAdjointEnergy<'a> {
    solver: &'a gauge_sim::acoustics::SymplecticModalAdjoint,
    base_params: &'a gauge_sim::acoustics::SymplecticAdjointParams,
    basis: &'a [Vec<f64>],
    n_ann_params: usize,
    optimize_materials: bool,
    target_waveform: &'a [f64],
    target_spectrum: &'a [f64],
    param_bounds: Option<[f64; 2]>,
    dt: f64,
    regularization: f64,
}

impl ControlAnnotationAdjointEnergy<'_> {
    fn unpack_params(&self, q: &[f64]) -> gauge_sim::acoustics::SymplecticAdjointParams {
        if !self.optimize_materials {
            return self.base_params.clone();
        }
        let k = self.base_params.omega.len();
        let r = self.base_params.airy_sqrt_c.len();
        let mut c = self.n_ann_params;
        let omega: Vec<f64> = (0..k)
            .map(|i| {
                let v = q.get(c + i).copied().unwrap_or(self.base_params.omega[i]);
                v.max(10.0)
            })
            .collect();
        c += k;
        let sigma: Vec<f64> = (0..k)
            .map(|i| {
                let v = q.get(c + i).copied().unwrap_or(self.base_params.sigma[i]);
                v.max(0.1)
            })
            .collect();
        c += k;
        let airy_sqrt_c: Vec<f64> = (0..r)
            .map(|i| {
                q.get(c + i)
                    .copied()
                    .unwrap_or(self.base_params.airy_sqrt_c[i])
                    .max(0.0)
            })
            .collect();
        c += r;
        let tanh_i_sat = q
            .get(c)
            .copied()
            .unwrap_or(self.base_params.tanh_i_sat)
            .max(1e-3);
        c += 1;
        let readout: Vec<f64> = (0..k)
            .map(|i| q.get(c + i).copied().unwrap_or(self.base_params.readout[i]))
            .collect();
        gauge_sim::acoustics::SymplecticAdjointParams {
            omega,
            sigma,
            airy_sqrt_c,
            tanh_i_sat,
            tanh_v_t: self.base_params.tanh_v_t,
            readout,
        }
    }
}

impl VariationalEnergy for ControlAnnotationAdjointEnergy<'_> {
    fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
        let n_steps = self.basis.len();
        let p_ann = self.n_ann_params;
        if q.iter().any(|v| !v.is_finite()) {
            return EnergyEvaluation {
                energy: 1.0e18,
                residual_grad: vec![0.0; q.len()],
            };
        }
        let mut u_drive = vec![0.0; n_steps];
        for (n, row) in self.basis.iter().enumerate() {
            let mut acc = 0.0;
            for k in 0..p_ann {
                acc += row[k] * q[k];
            }
            u_drive[n] = acc;
        }
        let params = self.unpack_params(q);
        let (y, traj) = self.solver.forward(&params, &u_drive, self.dt, true);
        let mut loss = 0.0;
        let mut d_loss_dy = vec![0.0; n_steps];

        if !self.target_waveform.is_empty() {
            let m = n_steps.min(self.target_waveform.len());
            for n in 0..m {
                let diff = y[n] - self.target_waveform[n];
                loss += 0.5 * diff * diff;
                d_loss_dy[n] += diff;
            }
        }
        if self.target_spectrum.len() >= 2 {
            // Differentiable real-DFT power bins feeding `smooth_erb_w1_loss_and_grad`.
            let bins = self.target_spectrum.len();
            let mut power = vec![0.0; bins];
            let mut re = vec![0.0; bins];
            let mut im = vec![0.0; bins];
            let inv_n = 1.0 / (n_steps.max(1) as f64);
            for b in 0..bins {
                let freq = (b as f64 + 1.0) * std::f64::consts::TAU * inv_n;
                let (mut r, mut i) = (0.0, 0.0);
                for (n, &yn) in y.iter().enumerate() {
                    let ang = freq * n as f64;
                    r += yn * ang.cos();
                    i -= yn * ang.sin();
                }
                re[b] = r;
                im[b] = i;
                power[b] = r * r + i * i + 1e-12;
            }
            let (erb_loss, d_erb_dp) = gauge_sim::acoustics::smooth_erb_w1_loss_and_grad(
                &power,
                self.target_spectrum,
                1e-8,
            );
            loss += erb_loss;
            for b in 0..bins {
                let dp = d_erb_dp[b];
                if dp == 0.0 {
                    continue;
                }
                let freq = (b as f64 + 1.0) * std::f64::consts::TAU * inv_n;
                for (n, dy) in d_loss_dy.iter_mut().enumerate() {
                    let ang = freq * n as f64;
                    *dy += 2.0 * dp * (re[b] * ang.cos() - im[b] * ang.sin());
                }
            }
        }

        let adj = self.solver.backward(&params, &traj, &d_loss_dy, self.dt);
        let mut grad = vec![0.0; q.len()];
        for (n, row) in self.basis.iter().enumerate() {
            let du = adj.d_u_drive[n];
            for k in 0..p_ann {
                grad[k] += row[k] * du;
            }
        }
        if self.optimize_materials {
            let k = params.omega.len();
            let r = params.airy_sqrt_c.len();
            let mut c = p_ann;
            for i in 0..k {
                if c + i < grad.len() {
                    grad[c + i] += adj.d_omega.get(i).copied().unwrap_or(0.0);
                }
            }
            c += k;
            for i in 0..k {
                if c + i < grad.len() {
                    grad[c + i] += adj.d_sigma.get(i).copied().unwrap_or(0.0);
                }
            }
            c += k;
            for i in 0..r {
                if c + i < grad.len() {
                    grad[c + i] += adj.d_airy_sqrt_c.get(i).copied().unwrap_or(0.0);
                }
            }
            c += r;
            if c < grad.len() {
                grad[c] += adj.d_tanh_i_sat;
            }
            c += 1;
            for i in 0..k {
                if c + i < grad.len() {
                    grad[c + i] += adj.d_readout.get(i).copied().unwrap_or(0.0);
                }
            }
        }
        if self.regularization > 0.0 {
            for k in 0..p_ann {
                loss += 0.5 * self.regularization * q[k] * q[k];
                grad[k] += self.regularization * q[k];
            }
        }
        if let Some([lo, hi]) = self.param_bounds
            && lo.is_finite()
            && hi.is_finite()
            && lo <= hi
        {
            for k in 0..p_ann {
                if q[k] < lo {
                    let d = lo - q[k];
                    loss += 50.0 * d * d;
                    grad[k] -= 100.0 * d;
                } else if q[k] > hi {
                    let d = q[k] - hi;
                    loss += 50.0 * d * d;
                    grad[k] += 100.0 * d;
                }
            }
        }
        if !loss.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return EnergyEvaluation {
                energy: 1.0e18,
                residual_grad: vec![0.0; q.len()],
            };
        }
        EnergyEvaluation {
            energy: loss,
            residual_grad: grad,
        }
    }
}

/// Optimize `ControlAnnotation` curves against the actual target `AcousticBody` or
/// `AcousticCavity` declared in `phys` (extracting its real compiled modal spectrum when
/// `req.modal_omega` is not explicitly overridden).
pub fn run_control_annotation_optimize_for_physics(
    phys: Option<&gauge_model::world::PhysicsSystem>,
    req: &ControlAnnotationOptimizeRequest,
) -> Result<ControlAnnotationOptimizeReport> {
    let mut resolved = req.clone();
    if resolved.modal_omega.is_empty()
        && let Some(p) = phys
    {
        let target_dom = resolved.domain.as_deref();
        for dom in &p.domains {
            match dom {
                gauge_model::world::PhysicsDomainSpec::AcousticBody {
                    id,
                    material,
                    graph_json,
                    ..
                } if target_dom.is_none_or(|d| d == id) => {
                    let parsed_spec: Option<gauge_sim::acoustics::AtomicGraphSpec> =
                        serde_json::from_str(graph_json.trim()).ok();
                    if let Ok(box_body) = gauge_sim::port_hamiltonian::AtomicAcousticBox::from_spec(
                        id,
                        gauge_geom::lie::Se3::IDENTITY,
                        material,
                        parsed_spec.as_ref(),
                    ) {
                        for m in &box_body.graph.net.modals {
                            for (&w, &s) in m.omega.iter().zip(&m.sigma).take(8) {
                                if w.is_finite() && w > 10.0 {
                                    resolved.modal_omega.push(w);
                                    resolved.modal_sigma.push(s.max(0.5));
                                }
                            }
                        }
                    }
                    if !resolved.modal_omega.is_empty() {
                        break;
                    }
                }
                gauge_model::world::PhysicsDomainSpec::AcousticCavity {
                    id,
                    dims,
                    voxel_size,
                    origin,
                    speed_of_sound,
                    air_density,
                    absorption,
                    material,
                } if target_dom.is_none_or(|d| d == id) => {
                    let mat = gauge_sim::acoustics::CoupledAcousticCavity::resolve_material(
                        material.as_deref(),
                        *absorption,
                    );
                    if let Ok(cav) = gauge_sim::acoustics::CoupledAcousticCavity::new_with_material(
                        *dims,
                        *voxel_size,
                        *origin,
                        *speed_of_sound,
                        *air_density,
                        mat,
                        &[],
                    ) {
                        for (mi, &hz) in cav.modal_data.freqs_hz.iter().take(8).enumerate() {
                            if hz.is_finite() && hz > 10.0 {
                                resolved.modal_omega.push(2.0 * std::f64::consts::PI * hz);
                                let sig = cav
                                    .modal_data
                                    .sigma
                                    .get(mi)
                                    .copied()
                                    .unwrap_or(4.0 + 2.0 * mi as f64);
                                resolved.modal_sigma.push(sig.max(0.5));
                            }
                        }
                    }
                    if !resolved.modal_omega.is_empty() {
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    let annotations = phys.map(|p| p.annotations.as_slice()).unwrap_or(&[]);
    run_control_annotation_optimize(annotations, &resolved)
}

/// Optimize `World` `ControlAnnotation` curves (and optionally modal material parameters) using
/// exact discrete symplectic IFT adjoints (`gauge_sim::acoustics::SymplecticModalAdjoint`) + L-BFGS.
pub fn run_control_annotation_optimize(
    annotations: &[gauge_model::world::ControlAnnotation],
    req: &ControlAnnotationOptimizeRequest,
) -> Result<ControlAnnotationOptimizeReport> {
    let (bindings, ann_theta) =
        collect_annotation_params(annotations, req.domain.as_deref(), req.port.as_deref());
    if ann_theta.is_empty() && !req.optimize_materials {
        return Err(EngineError::msg(
            "no numeric ControlAnnotation parameters matched domain/port filter",
        ));
    }
    let omega = if req.modal_omega.is_empty() {
        vec![1200.0, 2450.0, 3900.0]
    } else {
        req.modal_omega.clone()
    };
    let k = omega.len();
    let sigma = if req.modal_sigma.len() == k {
        req.modal_sigma.clone()
    } else {
        (0..k).map(|i| 4.0 + 2.5 * i as f64).collect()
    };
    let mut b0 = vec![0.0; k * k];
    for i in 0..k {
        b0[i * k + i] = 0.25 + 0.05 * i as f64;
        if i + 1 < k {
            b0[i * k + (i + 1)] = 0.08;
            b0[(i + 1) * k + i] = 0.08;
        }
    }
    let phi_port: Vec<f64> = (0..k)
        .map(|i| if i % 2 == 0 { 1.0 } else { -0.6 })
        .collect();
    let readout: Vec<f64> = (0..k).map(|i| 1.0 / (1.0 + 0.25 * i as f64)).collect();
    let solver = gauge_sim::acoustics::SymplecticModalAdjoint::new(vec![b0], phi_port);
    let params = gauge_sim::acoustics::SymplecticAdjointParams {
        omega,
        sigma,
        airy_sqrt_c: vec![0.25],
        tanh_i_sat: 0.45,
        tanh_v_t: 0.3,
        readout,
    };
    let sr = req.sample_rate_hz.unwrap_or(48_000.0).max(1000.0);
    let dt = 1.0 / sr;
    let n_steps = if !req.target_waveform.is_empty() {
        req.target_waveform.len()
    } else {
        req.steps.unwrap_or(48).clamp(8, 2048)
    };
    let basis = if ann_theta.is_empty() {
        vec![Vec::new(); n_steps]
    } else {
        build_annotation_drive_basis(annotations, &bindings, n_steps, dt)
    };
    let mut init_theta = ann_theta.clone();
    if req.optimize_materials {
        init_theta.extend_from_slice(&params.omega);
        init_theta.extend_from_slice(&params.sigma);
        init_theta.extend_from_slice(&params.airy_sqrt_c);
        init_theta.push(params.tanh_i_sat);
        init_theta.extend_from_slice(&params.readout);
    }
    let n_ann_params = ann_theta.len();
    let energy = ControlAnnotationAdjointEnergy {
        solver: &solver,
        base_params: &params,
        basis: &basis,
        n_ann_params,
        optimize_materials: req.optimize_materials,
        target_waveform: &req.target_waveform,
        target_spectrum: &req.target_spectrum,
        param_bounds: req.param_bounds,
        dt,
        regularization: req.regularization.max(0.0),
    };
    let init_eval = energy.evaluate(&init_theta);
    let init_grad_norm = init_eval
        .residual_grad
        .iter()
        .map(|g| g * g)
        .sum::<f64>()
        .sqrt();
    let eff_grad_tol = if init_grad_norm > 0.0 {
        req.grad_tol.min(init_grad_norm * 1e-4).max(1e-15)
    } else {
        req.grad_tol.max(1e-15)
    };
    let state = VariationalState {
        q: init_theta.clone(),
        q_tilde: init_theta,
        inv_mass: vec![
            1.0;
            energy.n_ann_params
                + if req.optimize_materials {
                    3 * k + params.airy_sqrt_c.len() + 1
                } else {
                    0
                }
        ],
        dt: 0.5,
    };
    let outcome = default_physics_optimizer(None)
        .minimize(
            &state,
            &energy,
            &OptimizeConfig {
                max_iters: req.max_iters.max(1),
                grad_tol: eff_grad_tol,
                require_monotone_descent: true,
            },
            &SolveContext::default(),
        )
        .map_err(|e| EngineError::msg(format!("control annotation adjoint L-BFGS failed: {e}")))?;

    let mut opt_ann_q = outcome.q[..n_ann_params].to_vec();
    if let Some([lo, hi]) = req.param_bounds
        && lo <= hi
    {
        for v in &mut opt_ann_q {
            *v = v.clamp(lo, hi);
        }
    }
    let optimized_materials = req.optimize_materials.then(|| {
        let p = energy.unpack_params(&outcome.q);
        serde_json::json!({
            "modal_omega": p.omega,
            "modal_sigma": p.sigma,
            "airy_sqrt_c": p.airy_sqrt_c,
            "tanh_i_sat": p.tanh_i_sat,
            "readout": p.readout,
        })
    });
    let optimized_annotations = apply_annotation_params(annotations, &bindings, &opt_ann_q)
        .into_iter()
        .map(|a| {
            serde_json::from_str(&a.to_json())
                .map_err(|e| EngineError::msg(format!("serializing optimized annotation: {e}")))
        })
        .collect::<Result<Vec<serde_json::Value>>>()?;
    let optimized_annotation_ids = bindings
        .iter()
        .map(|b| annotations[b.ann_idx].id.clone())
        .collect();
    Ok(ControlAnnotationOptimizeReport {
        name: req.name.clone(),
        optimized_annotation_ids,
        optimized_annotations,
        initial_loss: outcome.initial_energy,
        final_loss: outcome.final_energy,
        grad_norm: outcome.grad_norm,
        iterations: outcome.iterations,
        converged: outcome.converged,
        used_acoustic_adjoint: true,
        used_coupled_multiphysics_rollout: false,
        achieved_ee_pos: None,
        achieved_body_pos: std::collections::BTreeMap::new(),
        achieved_chip_temps_k: std::collections::BTreeMap::new(),
        achieved_audio_rms: None,
        achieved_image_mse: None,
        optimized_materials,
        parameter_count: outcome.q.len(),
    })
}

struct CoupledControlRolloutEnergy<'a, F> {
    annotations: &'a [gauge_model::world::ControlAnnotation],
    bindings: &'a [AnnotationParamBinding],
    n_ann_params: usize,
    req: &'a ControlAnnotationOptimizeRequest,
    eval_rollout: &'a F,
}

impl<F> VariationalEnergy for CoupledControlRolloutEnergy<'_, F>
where
    F: Fn(&[gauge_model::world::ControlAnnotation], &[f64]) -> Result<CoupledRolloutMetrics> + Sync,
{
    fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
        use rayon::prelude::*;

        if q.iter().any(|v| !v.is_finite()) {
            return EnergyEvaluation {
                energy: 1.0e18,
                residual_grad: vec![0.0; q.len()],
            };
        }
        let eval_point = |cand: &[f64]| -> Option<f64> {
            let anns = apply_annotation_params(
                self.annotations,
                self.bindings,
                &cand[..self.n_ann_params],
            );
            let mat_q = &cand[self.n_ann_params..];
            let m = (self.eval_rollout)(&anns, mat_q).ok()?;
            let (l, _) = coupled_rollout_loss_with_breakdown(&m, self.req, cand);
            l.is_finite().then_some(l)
        };
        let Some(base_loss) = eval_point(q) else {
            return EnergyEvaluation {
                energy: 1.0e18,
                residual_grad: vec![0.0; q.len()],
            };
        };
        let grad: Vec<f64> = (0..q.len())
            .into_par_iter()
            .map(|k| {
                let eps = 1e-4 * q[k].abs().max(1e-3);
                let mut qp = q.to_vec();
                qp[k] += eps;
                let mut qm = q.to_vec();
                qm[k] -= eps;
                let g = match (eval_point(&qp), eval_point(&qm)) {
                    (Some(lp), Some(lm)) => (lp - lm) / (2.0 * eps),
                    (Some(lp), None) => (lp - base_loss) / eps,
                    (None, Some(lm)) => (base_loss - lm) / eps,
                    (None, None) => 0.0,
                };
                if g.is_finite() {
                    g
                } else {
                    0.0
                }
            })
            .collect();
        EnergyEvaluation {
            energy: base_loss,
            residual_grad: grad,
        }
    }
}

/// Optimize `World` `ControlAnnotation` curves across arbitrary coupled Layer-P domains
/// (`Articulation`, `RigidBody`, `ChipCochainField`, `AcousticBody`, `AnalogCircuit`, cameras)
/// using deterministic Rayon-parallel central-difference sensitivities over the live coupled
/// `SimEnv` rollout and Gauge's L-BFGS optimizer (`default_physics_optimizer`).
pub fn run_coupled_control_annotation_optimize<F>(
    annotations: &[gauge_model::world::ControlAnnotation],
    req: &ControlAnnotationOptimizeRequest,
    eval_rollout: F,
) -> Result<ControlAnnotationOptimizeReport>
where
    F: Fn(&[gauge_model::world::ControlAnnotation]) -> Result<CoupledRolloutMetrics> + Sync,
{
    run_coupled_control_and_material_optimize(annotations, &[], req, |anns, _| eval_rollout(anns))
        .map(|(rep, _)| rep)
}

/// Jointly optimize `ControlAnnotation` parameters and optional physical material scalars over a
/// live coupled `SimEnv` rollout (including real camera pixel losses via `render_multiview_aovs`).
pub fn run_coupled_control_and_material_optimize<F>(
    annotations: &[gauge_model::world::ControlAnnotation],
    init_material_params: &[f64],
    req: &ControlAnnotationOptimizeRequest,
    eval_rollout: F,
) -> Result<(ControlAnnotationOptimizeReport, Vec<f64>)>
where
    F: Fn(&[gauge_model::world::ControlAnnotation], &[f64]) -> Result<CoupledRolloutMetrics> + Sync,
{
    let (bindings, ann_theta) =
        collect_annotation_params(annotations, req.domain.as_deref(), req.port.as_deref());
    let n_ann_params = ann_theta.len();
    let mut init_theta = ann_theta;
    init_theta.extend_from_slice(init_material_params);
    if init_theta.is_empty() {
        return Err(EngineError::msg(
            "no numeric ControlAnnotation or material parameters matched optimization filter",
        ));
    }
    let energy = CoupledControlRolloutEnergy {
        annotations,
        bindings: &bindings,
        n_ann_params,
        req,
        eval_rollout: &eval_rollout,
    };
    let init_eval = energy.evaluate(&init_theta);
    let init_grad_norm = init_eval
        .residual_grad
        .iter()
        .map(|g| g * g)
        .sum::<f64>()
        .sqrt();
    let eff_grad_tol = if init_grad_norm > 0.0 {
        req.grad_tol.min(init_grad_norm * 1e-4).max(1e-12)
    } else {
        req.grad_tol.max(1e-12)
    };
    let inv_mass: Vec<f64> = init_eval
        .residual_grad
        .iter()
        .zip(&init_theta)
        .map(|(&g, &x)| {
            let scale = x.abs().max(1e-2);
            if g.abs() > 1e-12 {
                (scale / g.abs()).clamp(1e-4, 100.0)
            } else {
                1.0
            }
        })
        .collect();
    let state = VariationalState {
        q: init_theta.clone(),
        q_tilde: init_theta,
        inv_mass,
        dt: 0.5,
    };
    let outcome = default_physics_optimizer(None)
        .minimize(
            &state,
            &energy,
            &OptimizeConfig {
                max_iters: req.max_iters.max(1),
                grad_tol: eff_grad_tol,
                require_monotone_descent: true,
            },
            &SolveContext::default(),
        )
        .map_err(|e| EngineError::msg(format!("coupled control rollout L-BFGS failed: {e}")))?;

    let mut opt_q = outcome.q.clone();
    if let Some([lo, hi]) = req.param_bounds
        && lo <= hi
    {
        for v in &mut opt_q[..n_ann_params] {
            *v = v.clamp(lo, hi);
        }
    }
    let opt_anns = apply_annotation_params(annotations, &bindings, &opt_q[..n_ann_params]);
    let opt_mats = opt_q[n_ann_params..].to_vec();
    let final_metrics = eval_rollout(&opt_anns, &opt_mats).unwrap_or_default();
    let (_, achieved_image_mse) = coupled_rollout_loss_with_breakdown(&final_metrics, req, &opt_q);
    let optimized_annotations = opt_anns
        .into_iter()
        .map(|a| {
            serde_json::from_str(&a.to_json())
                .map_err(|e| EngineError::msg(format!("serializing optimized annotation: {e}")))
        })
        .collect::<Result<Vec<serde_json::Value>>>()?;
    let optimized_annotation_ids = bindings
        .iter()
        .map(|b| annotations[b.ann_idx].id.clone())
        .collect();
    let report = ControlAnnotationOptimizeReport {
        name: req.name.clone(),
        optimized_annotation_ids,
        optimized_annotations,
        initial_loss: outcome.initial_energy,
        final_loss: outcome.final_energy,
        grad_norm: outcome.grad_norm,
        iterations: outcome.iterations,
        converged: outcome.converged,
        used_acoustic_adjoint: false,
        used_coupled_multiphysics_rollout: true,
        achieved_ee_pos: final_metrics.ee_pos,
        achieved_body_pos: final_metrics.body_pos,
        achieved_chip_temps_k: final_metrics.chip_peak_temp_k,
        achieved_audio_rms: if req.target_audio_rms.is_some() {
            Some(final_metrics.audio_rms)
        } else {
            None
        },
        achieved_image_mse,
        optimized_materials: None,
        parameter_count: opt_q.len(),
    };
    Ok((report, opt_mats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dec_continuum_shell_ift_adjoint_matches_finite_differences_and_converges() {
        let graph: GeoGraphSpec = serde_json::from_value(json!({
            "nodes": [
                {"id": "grid", "op": "seed_grid", "width": 1.0, "depth": 1.0, "rows": 3, "cols": 3}
            ],
            "output": "grid"
        }))
        .unwrap();
        let eval = eval_geo_graph(&graph).unwrap();
        let base_geo = eval.geo;
        let tris = base_geo.triangulate_point_indices();
        let dec_op = CotangentOperator::build(&base_geo.positions, &tris).unwrap();
        let edges = extract_unique_edges(&base_geo);
        let program = CompiledProgram::compile_geometry(
            "vec4(P.x * p0, P.y + p1 + p2 * P.x * P.x, P.z, 1.0)",
        )
        .unwrap();

        let phys = InversePhysicsSpec {
            gravity: [0.0, -9.81, 0.0],
            anchor_stiffness: 40.0,
            edge_stiffness: 0.0,
            stretch_stiffness: 8.0,
            bending_stiffness: 1.5,
            ..InversePhysicsSpec::default()
        };
        let v4 = base_geo.positions[4];
        let active = [0usize, 1, 2];
        let landmarks = [LandmarkTarget {
            vertex: 4,
            target: [v4[0] * 1.2, 0.45, v4[2]],
            weight: 2.0,
        }];
        let outer = WrangleInverseEnergy {
            base_geo: &base_geo,
            edges: &edges,
            dec_op: Some(&dec_op),
            program: &program,
            init_params: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            active_indices: &active,
            target_centroid: Some([0.0, 0.25, 0.0]),
            target_rms_extent: None,
            landmarks: &landmarks,
            physics: Some(&phys),
            regularization: 0.0,
            deflation_cache: Mutex::new(AmortizedDeflationCache::default()),
            telemetry: Mutex::new(RolloutTelemetry::default()),
        };

        let theta = [1.1, 0.2, 0.3];
        let ev = outer.evaluate(&theta);
        let eps = 1e-4;
        for j in 0..3 {
            let mut tp = theta;
            let mut tm = theta;
            tp[j] += eps;
            tm[j] -= eps;
            let fd = (outer.evaluate(&tp).energy - outer.evaluate(&tm).energy) / (2.0 * eps);
            assert!(
                (ev.residual_grad[j] - fd).abs() < 2e-3,
                "DEC IFT adjoint grad[{j}]={} vs FD={fd}",
                ev.residual_grad[j]
            );
        }

        let tmp = tempfile::tempdir().unwrap();
        let req = InverseDesignRequest {
            name: "dec_shell_inv".to_owned(),
            graph,
            wrangle: "vec4(P.x * p0, P.y + p1 + p2 * P.x * P.x, P.z, 1.0)".to_owned(),
            init_params: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            optimize_params: vec![0, 1, 2],
            target_centroid: Some([0.0, 0.25, 0.0]),
            target_rms_extent: None,
            landmarks: landmarks.to_vec(),
            physics: Some(phys),
            regularization: 0.0,
            max_iters: 40,
            grad_tol: 1e-6,
            usd_out: None,
        };
        let rep = run_inverse_design(&req, tmp.path()).unwrap();
        assert!(rep.used_implicit_adjoint);
        assert!(rep.converged);
        assert!(rep.final_loss < rep.initial_loss * 1e-4);
        assert!(
            rep.final_loss < 1e-6,
            "DEC inverse design loss too high: {}",
            rep.final_loss
        );
    }

    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "swaps the process's physics accelerator for an adversarial proposer and restores it to test monotone-descent guarding"
    )]
    fn inverse_design_routes_through_physics_accelerator_with_monotone_guard() {
        use gauge_sim::accel::{
            register_physics_accelerator, DeflationBasis, DimensionlessOperatorSpec,
            PhysicsAccelerator, SimSolveResult, SolverBackendKind, SolverDescriptor,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct AdversarialAccelerator {
            calls: Arc<AtomicUsize>,
        }

        impl PhysicsAccelerator for AdversarialAccelerator {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: "test.adversarial_accelerator".to_owned(),
                    name: "Adversarial Accelerator".to_owned(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0006".to_owned(),
                }
            }

            fn build_deflation_basis(
                &self,
                op: &DimensionlessOperatorSpec,
                _v_null: &[Vec<f64>],
            ) -> Option<SimSolveResult<DeflationBasis>> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Some(Ok(DeflationBasis {
                    n: op.n,
                    rank: 1,
                    v_smoothed: vec![f64::NAN; op.n],
                    k_v_smoothed: vec![f64::NAN; op.n],
                    e_mat: vec![f64::NAN],
                    e_chol: vec![f64::NAN],
                    operator_hash: op.material_hash,
                }))
            }
        }

        let prev = physics_accelerator();
        let calls = Arc::new(AtomicUsize::new(0));
        register_physics_accelerator(Arc::new(AdversarialAccelerator {
            calls: Arc::clone(&calls),
        }));

        let graph: GeoGraphSpec = serde_json::from_value(json!({
            "nodes": [
                {"id": "grid", "op": "seed_grid", "width": 1.0, "depth": 1.0, "rows": 2, "cols": 2}
            ],
            "output": "grid"
        }))
        .unwrap();
        let req = InverseDesignRequest {
            name: "guarded_inv".to_owned(),
            graph,
            wrangle: "vec4(P.x + p0, P.y + p1, P.z, 1.0)".to_owned(),
            init_params: [0.0; 8],
            optimize_params: vec![0, 1],
            target_centroid: Some([0.5, -0.25, 0.0]),
            target_rms_extent: None,
            landmarks: Vec::new(),
            physics: Some(InversePhysicsSpec {
                gravity: [0.0, -0.5, 0.0],
                anchor_stiffness: 20.0,
                edge_stiffness: 5.0,
                stretch_stiffness: 0.0,
                bending_stiffness: 0.0,
                ..InversePhysicsSpec::default()
            }),
            regularization: 0.0,
            max_iters: 30,
            grad_tol: 1e-7,
            usd_out: None,
        };
        let tmp = tempfile::tempdir().unwrap();
        let rep = run_inverse_design(&req, tmp.path());
        register_physics_accelerator(prev);

        let rep = rep.expect("guarded inverse_design must survive adversarial accelerator");
        assert!(
            calls.load(Ordering::SeqCst) >= 1,
            "live inverse_design must invoke registered GEODE 0006 physics_accelerator()"
        );
        assert!(
            rep.converged && rep.final_loss < 1e-6,
            "PreconditionedVariationalDriver + IFT fallback must still converge: loss={}",
            rep.final_loss
        );
    }

    #[test]
    fn inverse_design_contact_saltation_matches_finite_differences_and_converges() {
        let graph: GeoGraphSpec = serde_json::from_value(json!({
            "nodes": [
                {"id": "grid", "op": "seed_grid", "width": 0.6, "depth": 0.6, "rows": 2, "cols": 2}
            ],
            "output": "grid"
        }))
        .unwrap();
        let base_geo = eval_geo_graph(&graph).unwrap().geo;
        let edges = extract_unique_edges(&base_geo);
        let wrangle = "vec4(P.x + p0, P.y + p1, P.z, 1.0)";
        let program = CompiledProgram::compile_geometry(wrangle).unwrap();
        // Start slightly above contact plane y = 0.0; downward gravity drives a guard crossing
        // triggering SaltationEvent bounce + amortized V_theta + V_{dA} checkpoint adjoint.
        let phys = InversePhysicsSpec {
            gravity: [0.0, -18.0, 0.0],
            anchor_stiffness: 12.0,
            edge_stiffness: 2.0,
            stretch_stiffness: 0.0,
            bending_stiffness: 0.0,
            rollout_steps: Some(6),
            dt: Some(0.05),
            contact_plane_y: Some(0.0),
            lyapunov_regime: LyapunovAdjointRegime::FiniteHorizonIft,
        };
        let active = [0usize, 1];
        let outer = WrangleInverseEnergy {
            base_geo: &base_geo,
            edges: &edges,
            dec_op: None,
            program: &program,
            init_params: [0.0, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            active_indices: &active,
            target_centroid: Some([0.35, 0.05, 0.0]),
            target_rms_extent: None,
            landmarks: &[],
            physics: Some(&phys),
            regularization: 0.0,
            deflation_cache: Mutex::new(AmortizedDeflationCache::default()),
            telemetry: Mutex::new(RolloutTelemetry::default()),
        };

        let theta = [0.1, 0.12];
        let ev = outer.evaluate(&theta);
        {
            let tel = outer.telemetry.lock().unwrap();
            assert!(tel.used_contact_saltation);
            assert!(
                tel.saltation_events_applied >= 1,
                "expected at least one Saltation guard crossing, got {}",
                tel.saltation_events_applied
            );
        }
        let eps = 1e-4;
        for j in 0..2 {
            let mut tp = theta;
            let mut tm = theta;
            tp[j] += eps;
            tm[j] -= eps;
            let fd = (outer.evaluate(&tp).energy - outer.evaluate(&tm).energy) / (2.0 * eps);
            assert!(
                (ev.residual_grad[j] - fd).abs() < 2e-3 * fd.abs().max(1.0),
                "Contact Saltation adjoint grad[{j}]={} vs FD={fd}",
                ev.residual_grad[j]
            );
        }

        let tmp = tempfile::tempdir().unwrap();
        let req = InverseDesignRequest {
            name: "saltation_inv".to_owned(),
            graph,
            wrangle: wrangle.to_owned(),
            init_params: [0.0, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            optimize_params: vec![0, 1],
            target_centroid: Some([0.35, 0.05, 0.0]),
            target_rms_extent: None,
            landmarks: Vec::new(),
            physics: Some(phys),
            regularization: 0.0,
            max_iters: 30,
            grad_tol: 1e-5,
            usd_out: None,
        };
        let rep = run_inverse_design(&req, tmp.path()).unwrap();
        assert!(rep.used_contact_saltation);
        assert!(rep.saltation_events_applied >= 1);
        assert!(
            rep.final_loss < rep.initial_loss * 1e-2,
            "Contact Saltation inverse design did not reduce loss: init={} final={}",
            rep.initial_loss,
            rep.final_loss
        );
    }

    #[test]
    fn inverse_design_nilsas_matches_finite_differences_and_converges() {
        let graph: GeoGraphSpec = serde_json::from_value(json!({
            "nodes": [
                {"id": "grid", "op": "seed_grid", "width": 0.6, "depth": 0.6, "rows": 2, "cols": 2}
            ],
            "output": "grid"
        }))
        .unwrap();
        let base_geo = eval_geo_graph(&graph).unwrap().geo;
        let edges = extract_unique_edges(&base_geo);
        let wrangle = "vec4(P.x + p0, P.y + p1, P.z, 1.0)";
        let program = CompiledProgram::compile_geometry(wrangle).unwrap();
        // Long-horizon ergodic rollout routed explicitly through LongHorizonNilsas shadowing.
        let phys = InversePhysicsSpec {
            gravity: [0.0, -2.0, 0.0],
            anchor_stiffness: 50.0,
            edge_stiffness: 4.0,
            stretch_stiffness: 0.0,
            bending_stiffness: 0.0,
            rollout_steps: Some(48),
            dt: Some(0.5),
            contact_plane_y: None,
            lyapunov_regime: LyapunovAdjointRegime::LongHorizonNilsas,
        };
        let active = [0usize, 1];
        let outer = WrangleInverseEnergy {
            base_geo: &base_geo,
            edges: &edges,
            dec_op: None,
            program: &program,
            init_params: [0.0; 8],
            active_indices: &active,
            target_centroid: Some([0.4, 0.25, 0.0]),
            target_rms_extent: None,
            landmarks: &[],
            physics: Some(&phys),
            regularization: 0.0,
            deflation_cache: Mutex::new(AmortizedDeflationCache::default()),
            telemetry: Mutex::new(RolloutTelemetry::default()),
        };

        let theta = [0.15, -0.1];
        let ev = outer.evaluate(&theta);
        {
            let tel = outer.telemetry.lock().unwrap();
            assert!(tel.used_nilsas);
            assert_eq!(
                tel.nilsas_regime_used,
                Some(LyapunovAdjointRegime::LongHorizonNilsas)
            );
        }
        let eps = 1e-4;
        for j in 0..2 {
            let mut tp = theta;
            let mut tm = theta;
            tp[j] += eps;
            tm[j] -= eps;
            let fd = (outer.evaluate(&tp).energy - outer.evaluate(&tm).energy) / (2.0 * eps);
            assert!(
                (ev.residual_grad[j] - fd).abs() < 3e-2 * fd.abs().max(1.0),
                "NILSAS shadowing grad[{j}]={} vs ergodic FD={fd}",
                ev.residual_grad[j]
            );
        }

        let tmp = tempfile::tempdir().unwrap();
        let req = InverseDesignRequest {
            name: "nilsas_inv".to_owned(),
            graph,
            wrangle: wrangle.to_owned(),
            init_params: [0.0; 8],
            optimize_params: vec![0, 1],
            target_centroid: Some([0.4, 0.25, 0.0]),
            target_rms_extent: None,
            landmarks: Vec::new(),
            physics: Some(phys),
            regularization: 0.0,
            max_iters: 30,
            grad_tol: 1e-4,
            usd_out: None,
        };
        let rep = run_inverse_design(&req, tmp.path()).unwrap();
        assert!(rep.used_nilsas);
        assert_eq!(
            rep.nilsas_regime_used,
            Some(LyapunovAdjointRegime::LongHorizonNilsas)
        );
        assert!(
            rep.final_loss < rep.initial_loss * 1e-3,
            "NILSAS inverse design did not converge: init={} final={}",
            rep.initial_loss,
            rep.final_loss
        );
    }

    #[test]
    fn control_annotation_symplectic_adjoint_matches_fd_and_converges() {
        use gauge_model::world::{
            AnnotationInterpolation, AnnotationOrigin, AnnotationValue, ControlAnnotation,
        };
        use std::collections::BTreeMap;

        let ann = ControlAnnotation {
            id: "bow_opt".to_owned(),
            domain: "cello".to_owned(),
            port: "bow_contact".to_owned(),
            t_flicks: 0,
            duration_flicks: Some(705_600_000),
            value: AnnotationValue::Curve(vec![
                (0, vec![0.05, 0.05]),
                (705_600_000, vec![0.05, 0.05]),
            ]),
            interpolation: AnnotationInterpolation::Linear,
            origin: AnnotationOrigin::UserControl,
            tags: BTreeMap::new(),
        };
        let n_steps = 32usize;
        let dt = 1.0 / 48_000.0;
        let (bindings, _) = collect_annotation_params(
            std::slice::from_ref(&ann),
            Some("cello"),
            Some("bow_contact"),
        );
        let basis =
            build_annotation_drive_basis(std::slice::from_ref(&ann), &bindings, n_steps, dt);
        let true_theta = [0.45, -0.30, 0.60, 0.15];
        let omega = vec![1200.0, 2450.0, 3900.0];
        let sigma = vec![4.0, 6.5, 9.0];
        let mut b0 = vec![0.0; 9];
        for i in 0..3 {
            b0[i * 3 + i] = 0.25 + 0.05 * i as f64;
            if i + 1 < 3 {
                b0[i * 3 + (i + 1)] = 0.08;
                b0[(i + 1) * 3 + i] = 0.08;
            }
        }
        let solver =
            gauge_sim::acoustics::SymplecticModalAdjoint::new(vec![b0], vec![1.0, -0.6, 1.0]);
        let params = gauge_sim::acoustics::SymplecticAdjointParams {
            omega: omega.clone(),
            sigma: sigma.clone(),
            airy_sqrt_c: vec![0.25],
            tanh_i_sat: 0.45,
            tanh_v_t: 0.3,
            readout: vec![1.0, 0.8, 1.0 / 1.5],
        };
        let true_drive: Vec<f64> = basis
            .iter()
            .map(|row| row.iter().zip(true_theta.iter()).map(|(w, t)| w * t).sum())
            .collect();
        let (target_waveform, _) = solver.forward(&params, &true_drive, dt, false);
        let target_spectrum = vec![0.4, 0.3, 0.2, 0.1];

        // 1. Finite-difference gradient check (< 1e-5) on combined waveform + ERB-W1 objective
        //    covering BOTH control parameters AND material parameters (`optimize_materials = true`).
        let energy = ControlAnnotationAdjointEnergy {
            solver: &solver,
            base_params: &params,
            basis: &basis,
            n_ann_params: true_theta.len(),
            optimize_materials: true,
            target_waveform: &target_waveform,
            target_spectrum: &target_spectrum,
            param_bounds: None,
            dt,
            regularization: 1e-4,
        };
        let mut q0 = vec![0.1, 0.05, -0.1, 0.02];
        q0.extend_from_slice(&params.omega);
        q0.extend_from_slice(&params.sigma);
        q0.extend_from_slice(&params.airy_sqrt_c);
        q0.push(params.tanh_i_sat);
        q0.extend_from_slice(&params.readout);
        let eval0 = energy.evaluate(&q0);
        let mut max_rel = 0.0f64;
        for k in 0..q0.len() {
            let eps = 1e-6 * q0[k].abs().max(1.0);
            let mut qp = q0.clone();
            let mut qm = q0.clone();
            qp[k] += eps;
            qm[k] -= eps;
            let fd = (energy.evaluate(&qp).energy - energy.evaluate(&qm).energy) / (2.0 * eps);
            let rel = (eval0.residual_grad[k] - fd).abs() / fd.abs().max(1e-9);
            max_rel = max_rel.max(rel);
        }
        assert!(
            max_rel < 1e-5,
            "control + material adjoint vs FD mismatch: max_rel = {max_rel:.3e}"
        );

        // 2. Full L-BFGS convergence recovering target waveform via ControlAnnotation curve.
        let req = ControlAnnotationOptimizeRequest {
            name: "cello_opt".to_owned(),
            domain: Some("cello".to_owned()),
            port: Some("bow_contact".to_owned()),
            modal_omega: omega,
            modal_sigma: sigma,
            target_waveform,
            target_spectrum: Vec::new(),
            target_ee_pos: None,
            target_body_pos: BTreeMap::new(),
            target_chip_temp_k: BTreeMap::new(),
            target_audio_rms: None,
            target_image: None,
            target_camera: None,
            optimize_materials: false,
            param_bounds: None,
            rollout_steps: None,
            seed: None,
            coupled_rollout: false,
            sample_rate_hz: Some(48_000.0),
            steps: Some(n_steps),
            regularization: 0.0,
            max_iters: 40,
            grad_tol: 1e-8,
        };
        let rep = run_control_annotation_optimize(&[ann], &req).unwrap();
        assert!(rep.used_acoustic_adjoint);
        assert_eq!(rep.parameter_count, 4);
        assert_eq!(rep.optimized_annotation_ids, vec!["bow_opt"]);
        assert!(
            rep.final_loss < rep.initial_loss * 1e-4,
            "ControlAnnotation L-BFGS did not converge: init={} final={}",
            rep.initial_loss,
            rep.final_loss
        );
    }
}
