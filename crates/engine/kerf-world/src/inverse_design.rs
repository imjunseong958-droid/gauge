//! Bi-Level Differentiable 4D Inverse Asset Design (`kerf scene`, `op: "inverse_design"`).
//!
//! Combines three mathematical pillars across Kerf's engine layers:
//! 1. **Exact Forward-Mode Dual-Number AD (`kerf-kernel::wrangle::wrangle_param_jacobian`)**:
//!    Computes the exact point-position Jacobian $J_k = \partial X(\theta) / \partial \theta_k \in \mathbb{R}^{3N}$
//!    for any Houdini-style Geometry Wrangle program over parameters `p0..p7` with zero
//!    finite-difference truncation error.
//! 2. **Optional Inner Variational Equilibrium + Implicit Function Theorem Adjoint
//!    (`kerf-sim::accel::solve_implicit_adjoint_preconditioned`)**:
//!    When `gravity_load` / `anchor_stiffness` is configured, each candidate rest shape $X(\theta)$
//!    settles under an elastic spring-gravity equilibrium $q^*(\theta) = \arg\min_q E(q; X(\theta))$
//!    and exact outer gradients flow through the equilibrium via
//!    $$\frac{d\mathcal{L}}{d\theta_k} = -w^\top \frac{\partial \nabla_q E}{\partial \theta_k}, \qquad H(q^*)\,w = \nabla_q \mathcal{L}.$$
//! 3. **Quasi-Newton L-BFGS Outer Optimizer (`kerf-sim::accel::LbfgsPhysicsOptimizer`)**:
//!    Minimizes smooth geometric/physical objectives (target centroid, target RMS extent/scale,
//!    and target per-vertex landmarks) to recover procedural Wrangle parameters $\theta^*$ in a
//!    handful of iterations, optionally baking the optimized `.usda` asset.

use std::path::{Path, PathBuf};

use kerf_geom::dec::CotangentOperator;
use kerf_geom::geo::GeoTable;
use kerf_interchange::usd::{write_usda, UsdMaterial, UsdMesh, UsdPrim, UsdStage};
use kerf_kernel::program::{CompiledProgram, ProgramUniforms, StageParams};
use kerf_kernel::wrangle::{wrangle_param_jacobian, WrangleTarget};
use kerf_media::error::{EngineError, Result};
use kerf_sim::accel::{
    default_physics_optimizer, physics_accelerator, solve_implicit_adjoint_preconditioned,
    AdjointConfig, EnergyEvaluation, GraphTopologyOwned, GraphTopologyRef, MeshStepProblem,
    OptimizeConfig, SolveContext, VariationalEnergy, VariationalState, VariationalStepMemory,
};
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

/// Optional inner elastic equilibrium stage solved at every design evaluation and differentiated
/// via the Implicit Function Theorem ([`solve_implicit_adjoint`]).
///
/// Models a gravity-loaded elastic body attached to its procedural rest shape $X(\theta)$ with
/// optional Discrete Exterior Calculus (DEC) continuum membrane stretch ($\frac{k_s}{2}\Delta q^\top L_+ \Delta q$)
/// and Kirchhoff–Love bi-Laplacian shell bending ($\frac{k_b}{2}\Delta q^\top L_+ M_{\text{scaled}}^{-1} L_+ \Delta q$):
/// $$E(q; X(\theta)) = \frac{k}{2} \sum_{i} \|q_i - X_i(\theta)\|_2^2 + \frac{k_{\text{edge}}}{2} \sum_{(i,j)\in\mathcal{E}} \|(q_i - q_j) - (X_i(\theta) - X_j(\theta))\|_2^2 + E_{\text{DEC}}(\Delta q) - \sum_{i} m_i \mathbf{g}\cdot q_i.$$
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct InversePhysicsSpec {
    /// Gravity acceleration `[gx, gy, gz]` (m/s^2).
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
}

/// Declarative Bi-Level Differentiable 4D Inverse Design request (`kerf scene`, `op: "inverse_design"`).
#[derive(Clone, Debug, Deserialize)]
pub struct InverseDesignRequest {
    #[serde(default = "default_name")]
    pub name: String,
    /// Base procedural SOP geometry DAG before applying the parameterized Wrangle.
    pub graph: GeoGraphSpec,
    /// Geometry Wrangle expression (e.g. `"vec4(P.x * p0 + p1, P.y * p2 + p3, P.z * p4 + p5, 1.0)"`).
    pub wrangle: String,
    /// Initial 8-element parameter vector `[p0, p1, ..., p7]`.
    #[serde(default)]
    pub init_params: [f32; 8],
    /// Subset of parameter indices in `0..8` to optimize (defaults to `[0, 1, 2]` if empty).
    #[serde(default)]
    pub optimize_params: Vec<usize>,
    /// Optional target center-of-mass `[cx, cy, cz]` of the resulting mesh.
    #[serde(default)]
    pub target_centroid: Option<[f64; 3]>,
    /// Optional target per-axis RMS radius `[rx, ry, rz]` around centroid (smooth differentiable scale).
    #[serde(default)]
    pub target_rms_extent: Option<[f64; 3]>,
    /// Optional per-vertex position landmark targets.
    #[serde(default)]
    pub landmarks: Vec<LandmarkTarget>,
    /// Optional inner physics equilibrium coupled via IFT adjoint differentiation.
    #[serde(default)]
    pub physics: Option<InversePhysicsSpec>,
    /// Optional L2 regularization pulling parameters toward `init_params`.
    #[serde(default)]
    pub regularization: f64,
    #[serde(default = "default_max_iters")]
    pub max_iters: usize,
    #[serde(default = "default_grad_tol")]
    pub grad_tol: f64,
    /// Optional OpenUSD (`.usda`) output path for the optimized asset.
    #[serde(default)]
    pub usd_out: Option<PathBuf>,
}

/// JSON report returned by `kerf scene` (`op: "inverse_design"`).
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
        let k_anchor = phys.anchor_stiffness.max(1e-6);
        let k_edge = phys.edge_stiffness.max(0.0);
        let k_stretch = phys.stretch_stiffness.max(0.0);
        let k_bend = phys.bending_stiffness.max(0.0);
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
            let mut adj: Vec<std::collections::BTreeMap<u32, f64>> =
                vec![std::collections::BTreeMap::new(); n];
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
                        let j = ci[idx];
                        let w = k_stretch * pw[idx];
                        if j < n && j != i && w > 0.0 && w.is_finite() {
                            *adj[i].entry(j as u32).or_insert(0.0) += w;
                        }
                    }
                }
            }
            let mut row_ptr = Vec::with_capacity(n + 1);
            let mut col_idx = Vec::new();
            let mut edge_rest_len = Vec::new();
            let mut edge_stiffness = Vec::new();
            row_ptr.push(0);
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
                // Quadratic edge springs and DEC cotangent stretching are isotropic in R^3.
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
}

impl CoupledElasticEquilibrium<'_> {
    fn add_dec_linear_action(&self, vec_in: &[f64], out: &mut [f64], sign: f64) {
        let Some(op) = self.dec_op else {
            return;
        };
        if self.k_stretch <= 0.0 && self.k_bend <= 0.0 {
            return;
        }
        let n = self.rest.len();
        let mut axis_in = vec![0.0f64; n];
        let mut tmp = vec![0.0f64; n];
        let mut scratch = vec![0.0f64; n];
        for a in 0..3 {
            for i in 0..n {
                axis_in[i] = vec_in[3 * i + a];
            }
            if self.k_stretch > 0.0 && op.apply_positive(&axis_in, &mut tmp).is_ok() {
                let s = sign * self.k_stretch;
                for i in 0..n {
                    out[3 * i + a] += s * tmp[i];
                }
            }
            if self.k_bend > 0.0
                && op
                    .apply_bilaplacian_scaled(&axis_in, &mut scratch, &mut tmp)
                    .is_ok()
            {
                let s = sign * self.k_bend;
                for i in 0..n {
                    out[3 * i + a] += s * tmp[i];
                }
            }
        }
    }
}

impl VariationalEnergy for CoupledElasticEquilibrium<'_> {
    fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
        let n = self.rest.len();
        let mut energy = 0.0;
        let mut grad = vec![0.0; 3 * n];

        for i in 0..n {
            let qi = [q[3 * i], q[3 * i + 1], q[3 * i + 2]];
            let ri = self.rest[i];
            for a in 0..3 {
                let d = qi[a] - ri[a];
                energy += 0.5 * self.k_anchor * d * d - self.gravity[a] * qi[a];
                grad[3 * i + a] += self.k_anchor * d - self.gravity[a];
            }
        }
        if self.k_edge > 0.0 {
            for &(u, v) in self.edges {
                for a in 0..3 {
                    let dq = q[3 * u + a] - q[3 * v + a];
                    let dr = self.rest[u][a] - self.rest[v][a];
                    let diff = dq - dr;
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
            let mut disp = vec![0.0f64; n];
            let mut tmp = vec![0.0f64; n];
            let mut scratch = vec![0.0f64; n];
            for a in 0..3 {
                for i in 0..n {
                    disp[i] = q[3 * i + a] - self.rest[i][a];
                }
                if self.k_stretch > 0.0 {
                    if let Ok(e_s) = op.dirichlet_energy_positive(&disp) {
                        energy += self.k_stretch * e_s;
                    }
                    if op.apply_positive(&disp, &mut tmp).is_ok() {
                        for i in 0..n {
                            grad[3 * i + a] += self.k_stretch * tmp[i];
                        }
                    }
                }
                if self.k_bend > 0.0 {
                    if let Ok(e_b) = op.energy_bilaplacian_scaled(&disp) {
                        energy += self.k_bend * e_b;
                    }
                    if op
                        .apply_bilaplacian_scaled(&disp, &mut scratch, &mut tmp)
                        .is_ok()
                    {
                        for i in 0..n {
                            grad[3 * i + a] += self.k_bend * tmp[i];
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
        let n = self.rest.len();
        let mut hv = vec![0.0; 3 * n];
        for i in 0..(3 * n) {
            hv[i] = self.k_anchor * v[i];
        }
        if self.k_edge > 0.0 {
            for &(u, vtx) in self.edges {
                for a in 0..3 {
                    let diff = v[3 * u + a] - v[3 * vtx + a];
                    let f = self.k_edge * diff;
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
        let mut out = Vec::with_capacity(3 * n);
        for d in diag {
            out.extend_from_slice(&[d, d, d]);
        }
        Some(out)
    }
}

fn extract_unique_edges(geo: &GeoTable) -> Vec<(usize, usize)> {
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
fn evaluate_position_loss(
    positions: &[[f64; 3]],
    target_centroid: Option<[f64; 3]>,
    target_rms_extent: Option<[f64; 3]>,
    landmarks: &[LandmarkTarget],
) -> (f64, Vec<f64>, [f64; 3], [f64; 3]) {
    let n = positions.len();
    let inv_n = 1.0 / (n.max(1) as f64);
    let mut centroid = [0.0; 3];
    for p in positions {
        centroid[0] += p[0];
        centroid[1] += p[1];
        centroid[2] += p[2];
    }
    centroid[0] *= inv_n;
    centroid[1] *= inv_n;
    centroid[2] *= inv_n;

    let mut var = [0.0; 3];
    for p in positions {
        for a in 0..3 {
            let d = p[a] - centroid[a];
            var[a] += d * d;
        }
    }
    let rms = [
        (var[0] * inv_n + 1e-12).sqrt(),
        (var[1] * inv_n + 1e-12).sqrt(),
        (var[2] * inv_n + 1e-12).sqrt(),
    ];

    let mut loss = 0.0;
    let mut dloss_dq = vec![0.0; 3 * n];

    if let Some(tc) = target_centroid {
        for a in 0..3 {
            let err = centroid[a] - tc[a];
            loss += 0.5 * err * err;
            let coeff = err * inv_n;
            for i in 0..n {
                dloss_dq[3 * i + a] += coeff;
            }
        }
    }

    if let Some(tr) = target_rms_extent {
        for a in 0..3 {
            let err = rms[a] - tr[a];
            loss += 0.5 * err * err;
            // d(rms_a)/d(p_{i,a}) = (p_{i,a} - c_a) / (N * rms_a).
            let scale = err * inv_n / rms[a];
            for (i, p) in positions.iter().enumerate() {
                dloss_dq[3 * i + a] += scale * (p[a] - centroid[a]);
            }
        }
    }

    for lm in landmarks {
        if lm.vertex < n && lm.weight > 0.0 {
            let p = positions[lm.vertex];
            for a in 0..3 {
                let err = p[a] - lm.target[a];
                loss += 0.5 * lm.weight * err * err;
                dloss_dq[3 * lm.vertex + a] += lm.weight * err;
            }
        }
    }

    (loss, dloss_dq, centroid, rms)
}

/// Outer variational energy over the active Wrangle parameters $\theta \in \mathbb{R}^K$.
struct WrangleInverseEnergy<'a> {
    base_geo: &'a GeoTable,
    edges: &'a [(usize, usize)],
    dec_op: Option<&'a CotangentOperator>,
    program: &'a CompiledProgram,
    init_params: [f32; 8],
    active_indices: &'a [usize],
    target_centroid: Option<[f64; 3]>,
    target_rms_extent: Option<[f64; 3]>,
    landmarks: &'a [LandmarkTarget],
    physics: Option<&'a InversePhysicsSpec>,
    regularization: f64,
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

        if let Some(phys) = self.physics {
            let n = deformed.positions.len();
            let mut q0 = Vec::with_capacity(3 * n);
            for p in &deformed.positions {
                q0.extend_from_slice(p);
            }
            let inner_energy =
                CoupledElasticEquilibrium::new(&deformed.positions, self.edges, self.dec_op, phys);
            let inv_k_anchor = 1.0 / phys.anchor_stiffness.max(1e-6);
            let state = VariationalState {
                q: q0.clone(),
                q_tilde: q0,
                inv_mass: vec![inv_k_anchor; 3 * n],
                dt: 1.0,
            };
            let opt = default_physics_optimizer(None);
            let out = opt
                .minimize(
                    &state,
                    &inner_energy,
                    &OptimizeConfig {
                        max_iters: 120,
                        grad_tol: 1e-10,
                        require_monotone_descent: true,
                    },
                    &SolveContext::default(),
                )
                .map_err(|e| e.to_string())?;
            let eq_pos: Vec<[f64; 3]> = out
                .q
                .as_chunks::<3>()
                .0
                .iter()
                .map(|c| [c[0], c[1], c[2]])
                .collect();
            Ok((deformed, eq_pos))
        } else {
            let pos = deformed.positions.clone();
            Ok((deformed, pos))
        }
    }
}

impl VariationalEnergy for WrangleInverseEnergy<'_> {
    fn evaluate(&self, theta: &[f64]) -> EnergyEvaluation {
        let k = self.active_indices.len();
        let Ok((rest_geo, active_positions)) = self.eval_forward_positions(theta) else {
            return EnergyEvaluation {
                energy: f64::INFINITY,
                residual_grad: vec![0.0; k],
            };
        };

        let (mut loss, dloss_dq, _, _) = evaluate_position_loss(
            &active_positions,
            self.target_centroid,
            self.target_rms_extent,
            self.landmarks,
        );

        let uniforms = self.uniforms_from_theta(theta);
        let n = rest_geo.positions.len();

        // Compute exact Forward-Mode Dual-Number Wrangle Jacobian dX / dtheta_j for each active param.
        let mut jacs: Vec<Vec<[f32; 4]>> = Vec::with_capacity(k);
        for &pidx in self.active_indices {
            match wrangle_param_jacobian(self.base_geo, self.program, &uniforms, pidx) {
                Ok(j) => jacs.push(j),
                Err(_) => {
                    return EnergyEvaluation {
                        energy: f64::INFINITY,
                        residual_grad: vec![0.0; k],
                    };
                }
            }
        }

        let mut grad = if let Some(phys) = self.physics {
            // Bi-level Implicit Function Theorem Adjoint:
            //   d(grad_q E)/d(theta_j) = -(k_anchor * I + k_edge * L_edge + k_stretch * L_+ + k_bend * Q) * J_j
            let k_anchor = phys.anchor_stiffness.max(1e-6);
            let k_edge = phys.edge_stiffness.max(0.0);
            let inner_energy =
                CoupledElasticEquilibrium::new(&rest_geo.positions, self.edges, self.dec_op, phys);
            let mut q_star = Vec::with_capacity(3 * n);
            for p in &active_positions {
                q_star.extend_from_slice(p);
            }
            let dgrad_dtheta: Vec<Vec<f64>> = jacs
                .iter()
                .map(|jac| {
                    let mut j_flat = vec![0.0; 3 * n];
                    let mut col = vec![0.0; 3 * n];
                    for (i, j_i) in jac.iter().enumerate() {
                        j_flat[3 * i] = j_i[0] as f64;
                        j_flat[3 * i + 1] = j_i[1] as f64;
                        j_flat[3 * i + 2] = j_i[2] as f64;
                        col[3 * i] = -k_anchor * j_flat[3 * i];
                        col[3 * i + 1] = -k_anchor * j_flat[3 * i + 1];
                        col[3 * i + 2] = -k_anchor * j_flat[3 * i + 2];
                    }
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
            let precond_op = accel
                .is_active()
                .then(|| {
                    let q_f32: Vec<f32> = q_star.iter().map(|&v| v as f32).collect();
                    let im_f32: Vec<f32> = inv_mass.iter().map(|&v| v as f32).collect();
                    let g_f32: Vec<f32> = dloss_dq.iter().map(|&v| v as f32).collect();
                    let h_f32: Option<Vec<f32>> = inner_energy
                        .diagonal_hessian(&q_star)
                        .map(|h| h.into_iter().map(|v| v as f32).collect());
                    let prob = MeshStepProblem {
                        q: &q_f32,
                        q_tilde: &q_f32,
                        inv_mass: &im_f32,
                        grad: &g_f32,
                        dt: 1.0,
                        iteration: 0,
                        topology: inner_energy.graph_topology(),
                        grad_history: &[],
                        delta_history: &[],
                        proposed_delta_history: &[],
                        diag_hessian: h_f32.as_deref(),
                        node_kind: inner_energy.node_kinds(),
                    };
                    let mut mem = VariationalStepMemory::default();
                    accel
                        .build_mesh_preconditioner(&prob, &mut mem)
                        .and_then(std::result::Result::ok)
                })
                .flatten();
            match solve_implicit_adjoint_preconditioned(
                &inv_mass,
                &inner_energy,
                &q_star,
                &dloss_dq,
                &dgrad_dtheta,
                &AdjointConfig::default(),
                precond_op.as_deref(),
            ) {
                Ok(adj) => adj.param_grad,
                Err(_) => vec![0.0; k],
            }
        } else {
            // Direct chain rule: dL/dtheta_j = sum_i (dL/dX_i) . (dX_i/dtheta_j).
            jacs.iter()
                .map(|jac| {
                    let mut g = 0.0;
                    for (i, j_i) in jac.iter().enumerate() {
                        g += dloss_dq[3 * i] * j_i[0] as f64
                            + dloss_dq[3 * i + 1] * j_i[1] as f64
                            + dloss_dq[3 * i + 2] * j_i[2] as f64;
                    }
                    g
                })
                .collect()
        };

        if self.regularization > 0.0 {
            for (slot, (&pidx, &val)) in self.active_indices.iter().zip(theta.iter()).enumerate() {
                let d = val - self.init_params[pidx] as f64;
                loss += 0.5 * self.regularization * d * d;
                grad[slot] += self.regularization * d;
            }
        }

        EnergyEvaluation {
            energy: loss,
            residual_grad: grad,
        }
    }
}

/// Run a Bi-Level Differentiable 4D Inverse Asset Design solve (`kerf scene`, `op: "inverse_design"`).
pub fn run_inverse_design(
    req: &InverseDesignRequest,
    base_dir: &Path,
) -> Result<InverseDesignReport> {
    let eval = eval_geo_graph(&req.graph)?;
    let base_geo = eval.geo;
    if base_geo.point_count() == 0 {
        return Err(EngineError::msg(
            "inverse_design requires input geometry with at least one point",
        ));
    }
    let program = CompiledProgram::compile_geometry(&req.wrangle)
        .map_err(|e| EngineError::msg(format!("compiling geometry wrangle: {e}")))?;

    let mut active_indices: Vec<usize> = if req.optimize_params.is_empty() {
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

    let edges = if req.physics.is_some() {
        extract_unique_edges(&base_geo)
    } else {
        Vec::new()
    };
    let dec_op = if let Some(phys) = &req.physics
        && (phys.stretch_stiffness > 0.0 || phys.bending_stiffness > 0.0)
    {
        let tris = base_geo.triangulate_point_indices();
        if tris.is_empty() {
            None
        } else {
            Some(
                CotangentOperator::build(&base_geo.positions, &tris)
                    .map_err(|e| EngineError::msg(format!("building DEC operator: {e}")))?,
            )
        }
    } else {
        None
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

    let opt = default_physics_optimizer(None);
    let outcome = opt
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

    let mut optimized_params = [0.0f64; 8];
    for i in 0..8 {
        optimized_params[i] = req.init_params[i] as f64;
    }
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
        stage.doc = Some("Kerf Bi-Level Differentiable 4D Inverse Design output".to_owned());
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
        final_centroid,
        final_rms_extent,
        usd_out,
        usd_bytes,
    })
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
        use kerf_sim::accel::{
            register_physics_accelerator, PhysicsAccelerator, SimSolveResult, SolverBackendKind,
            SolverDescriptor, SpdOperator,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct SabotagedSpd;
        impl SpdOperator for SabotagedSpd {
            fn apply_spd(&self, r: &[f64], z: &mut [f64]) -> SimSolveResult<()> {
                // Return NaN / non-SPD output: PreconditionedVariationalDriver MUST reject and fall back.
                for (zi, &ri) in z.iter_mut().zip(r) {
                    *zi = f64::NAN * ri;
                }
                Ok(())
            }
        }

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
                    version: "0.0.1".to_owned(),
                }
            }

            fn build_mesh_preconditioner(
                &self,
                _problem: &MeshStepProblem<'_>,
                _memory: &mut VariationalStepMemory,
            ) -> Option<SimSolveResult<Box<dyn SpdOperator>>> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Some(Ok(Box::new(SabotagedSpd)))
            }

            fn propose_mesh_delta(
                &self,
                _problem: &MeshStepProblem<'_>,
                _memory: &mut VariationalStepMemory,
                dq_out: &mut [f32],
            ) -> Option<SimSolveResult<()>> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                dq_out.fill(f32::NAN);
                Some(Ok(()))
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
            physics: None,
            regularization: 0.0,
            max_iters: 30,
            grad_tol: 1e-8,
            usd_out: None,
        };
        let tmp = tempfile::tempdir().unwrap();
        let rep = run_inverse_design(&req, tmp.path());
        register_physics_accelerator(prev);

        let rep = rep.expect("guarded inverse_design must survive adversarial accelerator");
        assert!(
            calls.load(Ordering::SeqCst) >= 1,
            "live inverse_design must invoke registered physics_accelerator()"
        );
        assert!(
            rep.converged && rep.final_loss < 1e-8,
            "PreconditionedVariationalDriver fallback must still converge: loss={}",
            rep.final_loss
        );
    }
}
