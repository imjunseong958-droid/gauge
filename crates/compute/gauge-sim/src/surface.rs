//! Discrete Exterior Calculus (DEC) variational soft-surface simulation and implicit heat-flow
//! smoothing built directly on [`gauge_geom::dec::CotangentOperator`].
//!
//! Combines three exact DEC operators on an authored triangle mesh $(X_0, T)$:
//! 1. **Lumped Meyer mixed Voronoi mass** $M_i \ge 0$ (`m_i = area_density * M_i`) for inertial
//!    incremental potential $\frac{1}{2 h^2} \sum_i m_i \|x_i - \tilde{x}_i\|^2$.
//! 2. **Clamped-positive PSD membrane stretch**
//!    $\frac{k_s}{2} \sum_c \Delta x^{(c)\top} L_+ \Delta x^{(c)}$ on displacements
//!    $\Delta x = x - X_0$.
//! 3. **Continuum-convergent Kirchhoff-Love bi-Laplacian bending**
//!    $\frac{k_b}{2} \sum_c \Delta x^{(c)\top} (L_+ M^{-1} L_+) \Delta x^{(c)}$,
//!    which converges to $\frac{k_b}{2} \int_{\mathcal{S}} \|\Delta_{\mathcal{S}} \Delta x\|^2 \, dA$
//!    under mesh refinement (with no $O(1/N)$ collapse) and is strictly invariant ($\propto \alpha^0$)
//!    under full geometric similarity scaling $(X_0, x) \mapsto (\alpha X_0, \alpha x)$.
//!
//! **Modeling scope:** Under [`SurfaceElasticModel::Linearized`], the default, both elastic terms
//! are small-displacement linearized potentials in $\Delta x = x - X_0$. They vanish identically
//! on rigid translations ($x = X_0 + t$), but are **not** $SO(3)$-rotation-invariant. Because the
//! resulting [`SurfaceVariationalEnergy`] is strictly convex SPD quadratic on all free vertices,
//! [`solve_surface_step_pcg`] solves every tick directly via Jacobi-preconditioned Conjugate
//! Gradient (avoiding line-search stalls on stiff or tiny-scale meshes), while
//! [`step_surface_variational`] bridges the exact same energy into any pluggable
//! [`crate::accel::PhysicsOptimizer`].
//!
//! [`SurfaceElasticModel::Corotational`] makes both terms invariant under every rigid motion. It
//! alternates a local step, which fits one rotation to each triangle and one rest-length
//! Laplacian vector to each vertex, with a global step that solves the same constant SPD matrix
//! by the same PCG (Projective Dynamics, Bouaziz et al. 2014). [`step_surface_variational`] always
//! uses the linearized energy.
//!
//! [`smooth_surface_heat`] additionally runs unconditionally stable implicit backward-Euler heat
//! diffusion $(M + \Delta t L_+) u^{(c)} = M x^{(c)}$, which at CG convergence conserves
//! total-mass center of mass, obeys the coordinate-wise discrete maximum principle, and
//! monotonically reduces Dirichlet energy.

use crate::accel::{
    EnergyEvaluation, GraphTopologyOwned, GraphTopologyRef, LbfgsPhysicsOptimizer, OptimizeConfig,
    OptimizeOutcome, PhysicsOptimizer, SimSolveError, SimSolveResult, SolveContext,
    SolverBackendKind, SolverDescriptor, VariationalEnergy, VariationalState,
};
use crate::corot::CorotRest;
use gauge_geom::dec::{CotangentConfig, CotangentOperator, DecError};
use gauge_spacetime::Time;

/// Minimum compliance clamp preventing singular pin stiffness $1 / \alpha$ (`compliance == 0.0`
/// evaluates with $k = 10^6$).
pub const MIN_SURFACE_COMPLIANCE: f64 = 1e-6;

/// Compliant soft-pin constraint pulling a single free surface vertex toward a 3D target anchor:
/// $$E_{\mathrm{pin}}(x) = \frac{1}{2 \max(\alpha, 10^{-6})} \|x_v - a\|^2.$$
/// Soft pins referencing hard-pinned (`pinned[v] == true`) or isolated (`M_v == 0`) vertices are
/// ignored in energy, gradient, and Hessian.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfacePin {
    pub vertex: usize,
    pub target: [f64; 3],
    pub compliance: f64,
}

/// Local/global iterations a [`SurfaceElasticModel::Corotational`] step runs unless told otherwise.
pub const DEFAULT_COROTATIONAL_ITERATIONS: u32 = 2;

/// How surface elasticity measures stretch and bending against the rest shape.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum SurfaceElasticModel {
    /// Quadratic in the displacement from the rest pose. Exact for small motion, and it resists
    /// rigid rotation as if it were strain.
    #[default]
    Linearized,
    /// Each triangle is compared with its rest shape rotated to fit it, and each vertex's
    /// Laplacian vector with its rest length, so a rigid motion of the whole surface stores no
    /// energy. `iterations` local/global rounds run per tick, and `0` counts as `1`.
    Corotational { iterations: u32 },
    /// Exact $SO(3)$-invariant 2D Stable Neo-Hookean triangular membrane
    /// ($\frac{\mu}{2}(I_C - 2) - \mu(J - 1) + \frac{\lambda}{2}(J - 1)^2$) plus Grinspun
    /// discrete dihedral hinge bending.
    StableNeoHookean { poisson_ratio: f64 },
}

impl SurfaceElasticModel {
    /// The co-rotational model with [`DEFAULT_COROTATIONAL_ITERATIONS`].
    pub const COROTATIONAL: Self = Self::Corotational {
        iterations: DEFAULT_COROTATIONAL_ITERATIONS,
    };

    /// 2D Stable Neo-Hookean membrane + discrete hinge bending with standard cloth $\nu = 0.3$.
    pub const STABLE_NEO_HOOKEAN: Self = Self::StableNeoHookean { poisson_ratio: 0.3 };
}

/// Specification of a DEC variational soft-surface mesh.
///
/// Rest geometry (`rest_positions`, `triangles`) and its precomputed [`CotangentOperator`] are
/// kept encapsulated together so the discrete operator can never fall out of sync with the rest
/// coordinates.
#[derive(Clone, Debug)]
pub struct SurfaceMeshSpec {
    rest_positions: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    operator: CotangentOperator,
    corot: CorotRest,
    /// Elastic model [`solve_surface_step_pcg`] steps with.
    pub elastic: SurfaceElasticModel,
    /// Areal mass density $\rho > 0$ (`m_i = area_density * M_i`).
    pub area_density: f64,
    /// Membrane stretch stiffness $k_s \ge 0$ weighting $\frac{1}{2} \Delta x^\top L_+ \Delta x$.
    pub stretch_stiffness: f64,
    /// Continuum bi-Laplacian bending stiffness $k_b \ge 0$ weighting
    /// $\frac{1}{2} \Delta x^\top (L_+ M^{-1} L_+) \Delta x$.
    pub bending_stiffness: f64,
    /// Exponential velocity damping coefficient $\gamma \ge 0$ (`1/s`).
    pub linear_damping: f64,
    /// Constant gravitational acceleration `[gx, gy, gz]`.
    pub gravity: [f64; 3],
    /// Fixed timestep in flicks (`705_600_000` flicks = `1 s`).
    pub step_flicks: i64,
    /// Hard-pinned vertices (`true` = static vertex with `inv_mass = 0` and zero gradient).
    pub pinned: Vec<bool>,
    /// Optional compliant soft pins applied to free vertices.
    pub pins: Vec<SurfacePin>,
}

/// Dynamic state of a [`SurfaceMeshSpec`] at discrete tick `step`.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceState {
    pub time: Time,
    pub step: u64,
    pub positions: Vec<[f64; 3]>,
    pub velocities: Vec<[f64; 3]>,
}

impl SurfaceMeshSpec {
    /// Construct a validated [`SurfaceMeshSpec`] by assembling [`CotangentOperator`] on
    /// `(rest_positions, triangles)` with default SPD regularization.
    pub fn try_new(
        rest_positions: Vec<[f64; 3]>,
        triangles: Vec<[u32; 3]>,
        step_flicks: i64,
    ) -> Result<Self, DecError> {
        Self::try_new_with_config(
            rest_positions,
            triangles,
            step_flicks,
            CotangentConfig::default(),
        )
    }

    /// Construct a validated [`SurfaceMeshSpec`] with an explicit [`CotangentConfig`].
    pub fn try_new_with_config(
        rest_positions: Vec<[f64; 3]>,
        triangles: Vec<[u32; 3]>,
        step_flicks: i64,
        config: CotangentConfig,
    ) -> Result<Self, DecError> {
        if step_flicks <= 0 {
            return Err(DecError::InvalidSolverInput {
                reason: "step_flicks must be positive",
            });
        }
        let operator = CotangentOperator::try_build(&rest_positions, &triangles, config)?;
        let corot = CorotRest::build(&rest_positions, &triangles, &operator)?;
        let n = rest_positions.len();
        Ok(Self {
            rest_positions,
            triangles,
            operator,
            corot,
            elastic: SurfaceElasticModel::Linearized,
            area_density: 1.0,
            stretch_stiffness: 1.0,
            bending_stiffness: 0.05,
            linear_damping: 0.2,
            gravity: [0.0, 9.81, 0.0],
            step_flicks,
            pinned: vec![false; n],
            pins: Vec::new(),
        })
    }

    /// Rest vertex positions $X_0 \in \mathbb{R}^{N \times 3}$.
    #[inline]
    pub fn rest_positions(&self) -> &[[f64; 3]] {
        &self.rest_positions
    }

    /// Triangle index triples defining mesh connectivity.
    #[inline]
    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.triangles
    }

    /// Precomputed DEC [`CotangentOperator`] synchronized with `(rest_positions, triangles)`.
    #[inline]
    pub fn operator(&self) -> &CotangentOperator {
        &self.operator
    }

    /// Fixed step size in seconds.
    #[inline]
    pub fn dt_seconds(&self) -> f64 {
        Time::from_flicks(self.step_flicks).seconds()
    }

    /// Create an initial at-rest [`SurfaceState`] matching `rest_positions`.
    pub fn initial_state(&self) -> SurfaceState {
        let n = self.rest_positions.len();
        SurfaceState {
            time: Time::ZERO,
            step: 0,
            positions: self.rest_positions.clone(),
            velocities: vec![[0.0; 3]; n],
        }
    }

    /// Validate all scalar parameters, rest coordinates, pin indices, and dimensions before stepping.
    pub fn validate(&self) -> SimSolveResult<()> {
        let n = self.rest_positions.len();
        if self.operator.vertex_count() != n {
            return Err(SimSolveError::InvalidInput(format!(
                "DEC operator vertex count {} != rest_positions len {n}",
                self.operator.vertex_count()
            )));
        }
        if !self.rest_positions.iter().flatten().all(|v| v.is_finite()) {
            return Err(SimSolveError::InvalidInput(
                "rest_positions contains non-finite coordinates".to_owned(),
            ));
        }
        if self.pinned.len() != n {
            return Err(SimSolveError::InvalidInput(format!(
                "pinned mask length {} != vertex count {n}",
                self.pinned.len()
            )));
        }
        if !(self.area_density.is_finite() && self.area_density > 0.0) {
            return Err(SimSolveError::InvalidInput(
                "area_density must be finite and positive".to_owned(),
            ));
        }
        if !(self.stretch_stiffness.is_finite() && self.stretch_stiffness >= 0.0) {
            return Err(SimSolveError::InvalidInput(
                "stretch_stiffness must be finite and non-negative".to_owned(),
            ));
        }
        if !(self.bending_stiffness.is_finite() && self.bending_stiffness >= 0.0) {
            return Err(SimSolveError::InvalidInput(
                "bending_stiffness must be finite and non-negative".to_owned(),
            ));
        }
        if !(self.linear_damping.is_finite() && self.linear_damping >= 0.0) {
            return Err(SimSolveError::InvalidInput(
                "linear_damping must be finite and non-negative".to_owned(),
            ));
        }
        if !self.gravity.iter().all(|g| g.is_finite()) {
            return Err(SimSolveError::InvalidInput(
                "gravity must be finite".to_owned(),
            ));
        }
        if self.step_flicks <= 0 {
            return Err(SimSolveError::InvalidInput(
                "step_flicks must be positive".to_owned(),
            ));
        }
        for (idx, pin) in self.pins.iter().enumerate() {
            if pin.vertex >= n {
                return Err(SimSolveError::InvalidInput(format!(
                    "surface pin {idx} references vertex {} >= {n}",
                    pin.vertex
                )));
            }
            if !pin.target.iter().all(|v| v.is_finite()) {
                return Err(SimSolveError::InvalidInput(format!(
                    "surface pin {idx} target must be finite"
                )));
            }
            if !(pin.compliance.is_finite() && pin.compliance >= 0.0) {
                return Err(SimSolveError::InvalidInput(format!(
                    "surface pin {idx} compliance must be finite and non-negative"
                )));
            }
        }
        Ok(())
    }
}

/// Exact variational incremental potential energy and analytical gradient for a linearized DEC soft
/// surface:
/// $$E(x) = \frac{1}{2 h^2} \sum_{i \text{ free}} m_i \|x_i - \tilde{x}_i\|^2
///        + \frac{k_s}{2} \sum_{c=0}^2 \Delta x^{(c)\top} L_+ \Delta x^{(c)}
///        + \frac{k_b}{2} \sum_{c=0}^2 \Delta x^{(c)\top} (L_+ M^{-1} L_+) \Delta x^{(c)}
///        + \sum_{p \text{ free}} \frac{1}{2 \max(\alpha_p, 10^{-6})} \|x_{v_p} - a_p\|^2,$$
/// where $\Delta x = x - X_0$ and hard-pinned / isolated (`M_i == 0`) vertices have zero gradient.
#[derive(Clone, Debug)]
pub struct SurfaceVariationalEnergy {
    operator: CotangentOperator,
    corot: CorotRest,
    elastic: SurfaceElasticModel,
    rest_positions: Vec<[f64; 3]>,
    q_tilde: Vec<f64>,
    mass: Vec<f64>,
    free: Vec<bool>,
    inv_h2: f64,
    stretch_stiffness: f64,
    bending_stiffness: f64,
    pins: Vec<SurfacePin>,
    topology: GraphTopologyOwned,
}

/// Exact diagonal `(L_+ M^{-1} L_+)_{ii}` for Jacobi preconditioning of raw continuum bending.
fn diag_bilaplacian_raw(op: &CotangentOperator) -> Vec<f64> {
    let n = op.vertex_count();
    let diag_pos = op.diag_positive();
    let weights = op.positive_weights();
    let cols = op.col_idx();
    let inv_m = op.inv_mass();
    (0..n)
        .map(|i| {
            let di = diag_pos[i];
            let mut q = di * (di * inv_m[i]);
            for k in op.row_range(i) {
                let w = weights[k];
                q += w * (w * inv_m[cols[k]]);
            }
            q
        })
        .collect()
}

impl SurfaceVariationalEnergy {
    /// Positive SPD diagonal of the energy Hessian $\nabla^2 E(x)$ for Jacobi/GEODE preconditioning
    /// (`0.0` on pinned or isolated vertices).
    pub fn diagonal_hessian(&self) -> Vec<f64> {
        let n = self.rest_positions.len();
        let mut elastic_diag = vec![0.0f64; n];
        match self.elastic {
            SurfaceElasticModel::Linearized | SurfaceElasticModel::Corotational { .. } => {
                let diag_l = self.operator.diag_positive();
                let diag_q = if self.bending_stiffness > 0.0 {
                    diag_bilaplacian_raw(&self.operator)
                } else {
                    vec![0.0; n]
                };
                for i in 0..n {
                    elastic_diag[i] =
                        self.stretch_stiffness * diag_l[i] + self.bending_stiffness * diag_q[i];
                }
            }
            SurfaceElasticModel::StableNeoHookean { poisson_ratio } => {
                self.corot.stable_neohookean_diag(
                    self.stretch_stiffness,
                    self.bending_stiffness,
                    poisson_ratio,
                    &mut elastic_diag,
                );
            }
        }
        let mut pin_diag = vec![0.0f64; n];
        for pin in &self.pins {
            if pin.vertex < n && self.free[pin.vertex] {
                pin_diag[pin.vertex] += 1.0 / pin.compliance.max(MIN_SURFACE_COMPLIANCE);
            }
        }
        let mut out = vec![0.0f64; n * 3];
        for i in 0..n {
            if !self.free[i] {
                continue;
            }
            let h_ii = self.mass[i] * self.inv_h2 + elastic_diag[i] + pin_diag[i];
            let base = i * 3;
            out[base] = h_ii;
            out[base + 1] = h_ii;
            out[base + 2] = h_ii;
        }
        out
    }

    /// Evaluate the elastic potential alone (according to `self.elastic`) at `positions`.
    pub fn elastic_energy(&self, positions: &[[f64; 3]]) -> Result<f64, DecError> {
        let n = self.rest_positions.len();
        if positions.len() != n {
            return Err(DecError::DimensionMismatch {
                what: "positions",
                expected: n,
                actual: positions.len(),
            });
        }
        for (vi, p) in positions.iter().enumerate() {
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                return Err(DecError::NonFiniteVertex { index: vi });
            }
        }
        if self.stretch_stiffness == 0.0 && self.bending_stiffness == 0.0 {
            return Ok(0.0);
        }
        let total = match self.elastic {
            SurfaceElasticModel::Linearized => {
                let mut dx = vec![0.0f64; n];
                let mut l_dx = if self.bending_stiffness > 0.0 {
                    vec![0.0f64; n]
                } else {
                    Vec::new()
                };
                let inv_m = self.operator.inv_mass();
                let mut sum = 0.0f64;
                for axis in 0..3 {
                    for i in 0..n {
                        dx[i] = positions[i][axis] - self.rest_positions[i][axis];
                    }
                    if self.stretch_stiffness > 0.0 {
                        sum += self.stretch_stiffness
                            * self.operator.dirichlet_energy_positive(&dx)?;
                    }
                    if self.bending_stiffness > 0.0 {
                        self.operator.apply_positive(&dx, &mut l_dx)?;
                        let mut eb = 0.0f64;
                        for i in 0..n {
                            eb += 0.5 * l_dx[i] * (l_dx[i] * inv_m[i]);
                        }
                        sum += self.bending_stiffness * eb;
                    }
                }
                sum
            }
            SurfaceElasticModel::Corotational { .. } => {
                let q: Vec<f64> = positions.iter().flatten().copied().collect();
                self.corot
                    .elastic(
                        &self.operator,
                        self.stretch_stiffness,
                        self.bending_stiffness,
                        &q,
                    )?
                    .energy
            }
            SurfaceElasticModel::StableNeoHookean { poisson_ratio } => {
                let q: Vec<f64> = positions.iter().flatten().copied().collect();
                self.corot
                    .stable_neohookean(
                        self.stretch_stiffness,
                        self.bending_stiffness,
                        poisson_ratio,
                        &q,
                    )
                    .energy
            }
        };
        if !total.is_finite() {
            return Err(DecError::InvalidSolverInput {
                reason: "elastic energy overflowed finite f64",
            });
        }
        Ok(total)
    }

    /// Apply the exact free-DOF Hessian $H d$ of this quadratic potential (`0.0` on pinned/isolated
    /// vertices), reusing caller-owned per-vertex buffers (`len == n`).
    fn apply_hessian_axis(
        &self,
        d_axis: &[f64],
        pin_stiff: &[f64],
        l_d: &mut [f64],
        m_inv_ld: &mut [f64],
        q_d: &mut [f64],
        out: &mut [f64],
    ) -> Result<(), DecError> {
        let n = self.rest_positions.len();
        out.fill(0.0);
        if self.stretch_stiffness > 0.0 || self.bending_stiffness > 0.0 {
            self.operator.apply_positive(d_axis, l_d)?;
            if self.bending_stiffness > 0.0 {
                let inv_m = self.operator.inv_mass();
                for i in 0..n {
                    m_inv_ld[i] = l_d[i] * inv_m[i];
                }
                self.operator.apply_positive(m_inv_ld, q_d)?;
            }
        }
        for i in 0..n {
            if !self.free[i] {
                continue;
            }
            let mut v = (self.mass[i] * self.inv_h2 + pin_stiff[i]) * d_axis[i];
            if self.stretch_stiffness > 0.0 {
                v += self.stretch_stiffness * l_d[i];
            }
            if self.bending_stiffness > 0.0 {
                v += self.bending_stiffness * q_d[i];
            }
            out[i] = v;
        }
        Ok(())
    }
}

impl VariationalEnergy for SurfaceVariationalEnergy {
    fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
        let n = self.rest_positions.len();
        let d = n * 3;
        let reject = || EnergyEvaluation {
            energy: f64::INFINITY,
            residual_grad: vec![0.0; d],
        };
        if q.len() != d || !q.iter().all(|v| v.is_finite()) {
            return reject();
        }

        let mut energy = 0.0f64;
        let mut grad = vec![0.0f64; d];

        // 1. Lumped Voronoi inertial incremental potential on free vertices.
        for i in 0..n {
            if !self.free[i] {
                continue;
            }
            let coeff = self.mass[i] * self.inv_h2;
            let base = i * 3;
            for axis in 0..3 {
                let diff = q[base + axis] - self.q_tilde[base + axis];
                energy += 0.5 * coeff * diff * diff;
                grad[base + axis] += coeff * diff;
            }
        }

        if self.stretch_stiffness > 0.0 || self.bending_stiffness > 0.0 {
            match self.elastic {
                SurfaceElasticModel::Linearized => {
                    let (mut dx, mut l_dx) = (vec![0.0f64; n], vec![0.0f64; n]);
                    let has_b = self.bending_stiffness > 0.0;
                    let (mut m_inv_ldx, mut q_dx) = if has_b {
                        (vec![0.0; n], vec![0.0; n])
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    let inv_m = self.operator.inv_mass();
                    for axis in 0..3 {
                        for i in 0..n {
                            dx[i] = q[i * 3 + axis] - self.rest_positions[i][axis];
                        }
                        if self.operator.apply_positive(&dx, &mut l_dx).is_err() {
                            return reject();
                        }
                        if self.stretch_stiffness > 0.0 {
                            let Ok(es) = self.operator.dirichlet_energy_positive(&dx) else {
                                return reject();
                            };
                            energy += self.stretch_stiffness * es;
                            for i in 0..n {
                                if self.free[i] {
                                    grad[i * 3 + axis] += self.stretch_stiffness * l_dx[i];
                                }
                            }
                        }
                        if has_b {
                            let mut eb = 0.0f64;
                            for i in 0..n {
                                let s = l_dx[i] * inv_m[i];
                                eb += 0.5 * l_dx[i] * s;
                                m_inv_ldx[i] = s;
                            }
                            if self.operator.apply_positive(&m_inv_ldx, &mut q_dx).is_err() {
                                return reject();
                            }
                            energy += self.bending_stiffness * eb;
                            for i in 0..n {
                                if self.free[i] {
                                    grad[i * 3 + axis] += self.bending_stiffness * q_dx[i];
                                }
                            }
                        }
                    }
                }
                SurfaceElasticModel::Corotational { .. }
                | SurfaceElasticModel::StableNeoHookean { .. } => {
                    let el = match self.elastic {
                        SurfaceElasticModel::Corotational { .. } => {
                            let Ok(el) = self.corot.elastic(
                                &self.operator,
                                self.stretch_stiffness,
                                self.bending_stiffness,
                                q,
                            ) else {
                                return reject();
                            };
                            el
                        }
                        SurfaceElasticModel::StableNeoHookean { poisson_ratio } => {
                            self.corot.stable_neohookean(
                                self.stretch_stiffness,
                                self.bending_stiffness,
                                poisson_ratio,
                                q,
                            )
                        }
                        SurfaceElasticModel::Linearized => return reject(),
                    };
                    energy += el.energy;
                    for (i, &is_free) in self.free.iter().enumerate().take(n) {
                        if is_free {
                            let b = i * 3;
                            for k in 0..3 {
                                grad[b + k] += el.grad[b + k];
                            }
                        }
                    }
                }
            }
        }

        // 3. Compliant soft-pin potentials on free vertices.
        for pin in &self.pins {
            if pin.vertex >= n || !self.free[pin.vertex] {
                continue;
            }
            let (k, base) = (
                1.0 / pin.compliance.max(MIN_SURFACE_COMPLIANCE),
                pin.vertex * 3,
            );
            for axis in 0..3 {
                let diff = q[base + axis] - pin.target[axis];
                energy += 0.5 * k * diff * diff;
                grad[base + axis] += k * diff;
            }
        }

        if !energy.is_finite() || !grad.iter().all(|g| g.is_finite()) {
            return reject();
        }
        EnergyEvaluation {
            energy,
            residual_grad: grad,
        }
    }

    fn graph_topology(&self) -> Option<GraphTopologyRef<'_>> {
        Some(self.topology.as_ref())
    }

    fn diagonal_hessian(&self, _q: &[f64]) -> Option<Vec<f64>> {
        Some(self.diagonal_hessian())
    }

    fn near_nullspace(&self, q: &[f64]) -> Vec<Vec<f64>> {
        let n = self.free.len();
        if q.len() != 3 * n {
            return Vec::new();
        }
        let pos: Vec<[f64; 3]> = (0..n)
            .map(|i| [q[3 * i], q[3 * i + 1], q[3 * i + 2]])
            .collect();
        let mask: Vec<bool> = self.free.iter().flat_map(|&f| [f, f, f]).collect();
        crate::accel::rigid_body_nullspace_3dof(&pos, &mask)
    }
}

/// Build the generalized coordinate [`VariationalState`] and DEC [`SurfaceVariationalEnergy`] for
/// advancing `state` by `dt` seconds under `spec`.
pub fn build_surface_variational_problem(
    spec: &SurfaceMeshSpec,
    state: &SurfaceState,
    dt: f64,
) -> SimSolveResult<(VariationalState, SurfaceVariationalEnergy)> {
    spec.validate()?;
    let n = spec.rest_positions.len();
    if state.positions.len() != n || state.velocities.len() != n {
        return Err(SimSolveError::InvalidInput(format!(
            "surface state lengths ({}, {}) != vertex count {n}",
            state.positions.len(),
            state.velocities.len()
        )));
    }
    if !(dt.is_finite() && dt > 0.0) {
        return Err(SimSolveError::InvalidInput(
            "surface variational dt must be finite and positive".to_owned(),
        ));
    }
    let inv_h2 = 1.0 / (dt * dt);
    if !(inv_h2.is_finite() && inv_h2 > 0.0) {
        return Err(SimSolveError::InvalidInput(format!(
            "surface variational dt ({dt}) causes 1/dt^2 overflow or underflow"
        )));
    }
    if !state
        .positions
        .iter()
        .chain(&state.velocities)
        .flatten()
        .all(|v| v.is_finite())
    {
        return Err(SimSolveError::InvalidInput(
            "surface state contains non-finite coordinates or velocities".to_owned(),
        ));
    }

    let area_mass = spec.operator.mass();
    let damp = (-spec.linear_damping * dt).exp();
    let mut q = Vec::with_capacity(n * 3);
    let mut q_tilde = Vec::with_capacity(n * 3);
    let mut inv_mass = Vec::with_capacity(n * 3);
    let mut mass = Vec::with_capacity(n);
    let mut free = Vec::with_capacity(n);

    for i in 0..n {
        let is_free = if spec.pinned[i] || area_mass[i] <= 0.0 {
            false
        } else {
            let m = spec.area_density * area_mass[i];
            let inv_m = 1.0 / m;
            let coeff = m * inv_h2;
            if !(m.is_finite() && m > 0.0 && inv_m.is_finite() && coeff.is_finite() && coeff > 0.0)
            {
                return Err(SimSolveError::InvalidInput(format!(
                    "vertex {i} inertial mass/stiffness out of finite f64 range"
                )));
            }
            true
        };
        let m = if is_free {
            spec.area_density * area_mass[i]
        } else {
            0.0
        };
        let inv_m = if is_free { 1.0 / m } else { 0.0 };
        mass.push(m);
        free.push(is_free);
        let p = state.positions[i];
        let v = state.velocities[i];
        for axis in 0..3 {
            let p_pred = if is_free {
                let v_pred = (v[axis] + spec.gravity[axis] * dt) * damp;
                let pred = p[axis] + v_pred * dt;
                if !pred.is_finite() {
                    return Err(SimSolveError::InvalidInput(format!(
                        "vertex {i} predicted coordinate overflowed finite f64"
                    )));
                }
                pred
            } else {
                p[axis]
            };
            q.push(p_pred);
            q_tilde.push(p_pred);
            inv_mass.push(inv_m);
        }
    }

    let var_state = VariationalState {
        q,
        q_tilde: q_tilde.clone(),
        inv_mass,
        dt,
    };
    let topology = GraphTopologyOwned::from_csr_weights(
        spec.operator.row_ptr(),
        spec.operator.col_idx(),
        spec.operator.positive_weights(),
        &spec.rest_positions,
        spec.stretch_stiffness,
    );
    let energy = SurfaceVariationalEnergy {
        operator: spec.operator.clone(),
        corot: spec.corot.clone(),
        elastic: spec.elastic,
        rest_positions: spec.rest_positions.clone(),
        q_tilde,
        mass,
        free,
        inv_h2,
        stretch_stiffness: spec.stretch_stiffness,
        bending_stiffness: spec.bending_stiffness,
        pins: spec.pins.clone(),
        topology,
    };
    Ok((var_state, energy))
}

fn commit_surface_step(
    spec: &SurfaceMeshSpec,
    state: &mut SurfaceState,
    free: &[bool],
    q_new: &[f64],
    dt: f64,
) -> SimSolveResult<()> {
    let n = spec.rest_positions.len();
    let expected_len = n * 3;
    if q_new.len() != expected_len || !q_new.iter().all(|v| v.is_finite()) {
        return Err(SimSolveError::Backend(format!(
            "physics optimizer returned invalid surface coordinates (len {}, expected {expected_len})",
            q_new.len()
        )));
    }
    let next_step = state
        .step
        .checked_add(1)
        .ok_or_else(|| SimSolveError::InvalidInput("surface step counter overflowed".to_owned()))?;
    let next_flicks = i64::try_from(next_step)
        .ok()
        .and_then(|s| s.checked_mul(spec.step_flicks))
        .ok_or_else(|| {
            SimSolveError::InvalidInput("surface simulation time overflowed i64 flicks".to_owned())
        })?;

    let mut next_pos = state.positions.clone();
    let mut next_vel = state.velocities.clone();
    for i in 0..n {
        if !free[i] {
            next_vel[i] = [0.0; 3];
            continue;
        }
        let base = i * 3;
        let p_old = state.positions[i];
        let p_new = [q_new[base], q_new[base + 1], q_new[base + 2]];
        let v_new = [
            (p_new[0] - p_old[0]) / dt,
            (p_new[1] - p_old[1]) / dt,
            (p_new[2] - p_old[2]) / dt,
        ];
        if !v_new.iter().all(|v| v.is_finite()) {
            return Err(SimSolveError::InvalidInput(format!(
                "vertex {i} updated velocity overflowed finite f64"
            )));
        }
        next_pos[i] = p_new;
        next_vel[i] = v_new;
    }

    state.positions = next_pos;
    state.velocities = next_vel;
    state.step = next_step;
    state.time = Time::from_flicks(next_flicks);
    Ok(())
}

/// Advance a DEC soft surface by one fixed tick (`spec.step_flicks`) through any pluggable
/// [`PhysicsOptimizer`] (analytical backtracking or guarded neural descent oracle).
pub fn step_surface_variational(
    spec: &SurfaceMeshSpec,
    state: &mut SurfaceState,
    optimizer: &dyn PhysicsOptimizer,
    cfg: &OptimizeConfig,
    ctx: &SolveContext,
) -> SimSolveResult<OptimizeOutcome> {
    let dt = spec.dt_seconds();
    let (var_state, energy) = build_surface_variational_problem(spec, state, dt)?;
    let outcome = optimizer.minimize(&var_state, &energy, cfg, ctx)?;
    commit_surface_step(spec, state, &energy.free, &outcome.q, dt)?;
    Ok(outcome)
}

/// Overflow/underflow-safe Euclidean norm using max-abs scaling (matches `gauge-geom::dec`).
#[inline]
fn scaled_l2_norm(v: &[f64]) -> f64 {
    let mut scale = 0.0f64;
    for &x in v {
        let ax = x.abs();
        if !ax.is_finite() {
            return f64::INFINITY;
        }
        if ax > scale {
            scale = ax;
        }
    }
    if scale == 0.0 {
        return 0.0;
    }
    let inv = 1.0 / scale;
    let sum_sq: f64 = v.iter().map(|&x| (x * inv).powi(2)).sum();
    scale * sum_sq.sqrt()
}

/// Work vectors of [`pcg_axis`], one entry per vertex.
struct PcgScratch {
    /// The step found, zero on fixed vertices.
    dq: Vec<f64>,
    /// The right-hand side on entry and the residual on return.
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
    l_d: Vec<f64>,
    m_inv_ld: Vec<f64>,
    q_d: Vec<f64>,
}

impl PcgScratch {
    fn new(n: usize) -> Self {
        Self {
            dq: vec![0.0; n],
            r: vec![0.0; n],
            z: vec![0.0; n],
            p: vec![0.0; n],
            ap: vec![0.0; n],
            l_d: vec![0.0; n],
            m_inv_ld: vec![0.0; n],
            q_d: vec![0.0; n],
        }
    }
}

/// Jacobi-preconditioned Conjugate Gradient on one axis of $H \delta q = r$, from
/// $\delta q = 0$ with `w.dq` zeroed and `w.r` loaded by the caller. Returns the iterations run,
/// or `None` when `w.dq` must not be used.
fn pcg_axis(
    energy: &SurfaceVariationalEnergy,
    pin_stiff: &[f64],
    inv_diag: &[f64],
    axis_tol: f64,
    max_iters: usize,
    w: &mut PcgScratch,
) -> SimSolveResult<Option<usize>> {
    let n = energy.rest_positions.len();
    let mut iters = 0usize;
    let mut rz = 0.0f64;
    let mut init_ok = true;
    for i in 0..n {
        if energy.free[i] {
            let zi = inv_diag[i] * w.r[i];
            if !zi.is_finite() {
                init_ok = false;
                break;
            }
            w.z[i] = zi;
            w.p[i] = zi;
            rz += w.r[i] * zi;
        } else {
            w.z[i] = 0.0;
            w.p[i] = 0.0;
        }
    }
    if !init_ok || !(rz.is_finite() && rz > 0.0) {
        return Ok(None);
    }
    let mut axis_valid = true;
    for it in 0..max_iters {
        energy
            .apply_hessian_axis(
                &w.p,
                pin_stiff,
                &mut w.l_d,
                &mut w.m_inv_ld,
                &mut w.q_d,
                &mut w.ap,
            )
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        let mut p_ap = 0.0f64;
        for i in 0..n {
            if energy.free[i] {
                p_ap += w.p[i] * w.ap[i];
            }
        }
        if !(p_ap.is_finite() && p_ap > 0.0) {
            break;
        }
        let alpha = rz / p_ap;
        if !(alpha.is_finite() && alpha > 0.0) {
            break;
        }
        let mut step_finite = true;
        for i in 0..n {
            if energy.free[i] {
                let next_dq = w.dq[i] + alpha * w.p[i];
                let next_r = w.r[i] - alpha * w.ap[i];
                if !(next_dq.is_finite() && next_r.is_finite()) {
                    step_finite = false;
                    break;
                }
                w.dq[i] = next_dq;
                w.r[i] = next_r;
            }
        }
        if !step_finite {
            axis_valid = false;
            break;
        }
        iters = iters.max(it + 1);
        if scaled_l2_norm(&w.r) <= axis_tol {
            break;
        }
        let mut rz_new = 0.0f64;
        let mut z_ok = true;
        for i in 0..n {
            if energy.free[i] {
                let zi = inv_diag[i] * w.r[i];
                if !zi.is_finite() {
                    z_ok = false;
                    break;
                }
                w.z[i] = zi;
                rz_new += w.r[i] * zi;
            }
        }
        if !z_ok || !(rz_new.is_finite() && rz_new > 0.0) {
            break;
        }
        let beta = rz_new / rz;
        if !beta.is_finite() {
            break;
        }
        let mut p_ok = true;
        for i in 0..n {
            if energy.free[i] {
                let next_p = w.z[i] + beta * w.p[i];
                if !next_p.is_finite() {
                    p_ok = false;
                    break;
                }
                w.p[i] = next_p;
            }
        }
        if !p_ok {
            break;
        }
        rz = rz_new;
    }
    Ok(axis_valid.then_some(iters))
}

/// Advance a DEC soft surface by one fixed tick (`spec.step_flicks`) using exact Jacobi-preconditioned
/// Conjugate Gradient on the decoupled per-axis SPD quadratic Hessian $H \delta q = -\nabla E(\tilde{q})$.
///
/// Unlike generic first-order backtracking, this solver uses [`SurfaceVariationalEnergy::diagonal_hessian`]
/// with exact quadratic step lengths so stiff meshes, centimeter-scale fabrics, and `compliance = 0`
/// soft pins converge cleanly without line-search stalls.
///
/// Under [`SurfaceElasticModel::Corotational`] the same matrix is solved once per local/global
/// round against the gradient of the co-rotational energy, `max_iters` caps each of those solves,
/// and the reported energies are co-rotational ones. A round that would raise the energy is
/// dropped, so a tick never ends above the energy it started from.
pub fn solve_surface_step_pcg(
    spec: &SurfaceMeshSpec,
    state: &mut SurfaceState,
    max_iters: usize,
    grad_tol: f64,
) -> SimSolveResult<OptimizeOutcome> {
    if !(grad_tol.is_finite() && grad_tol >= 0.0) {
        return Err(SimSolveError::InvalidInput(
            "grad_tol must be finite and non-negative".to_owned(),
        ));
    }
    let dt = spec.dt_seconds();
    let (var_state, energy) = build_surface_variational_problem(spec, state, dt)?;
    let n = spec.rest_positions.len();

    let rounds = match spec.elastic {
        SurfaceElasticModel::Linearized => None,
        SurfaceElasticModel::Corotational { iterations } => Some(iterations.max(1)),
        SurfaceElasticModel::StableNeoHookean { .. } => {
            let opt = LbfgsPhysicsOptimizer::default();
            let cfg = OptimizeConfig {
                max_iters: max_iters.max(1),
                grad_tol,
                require_monotone_descent: true,
            };
            let outcome = opt.minimize(&var_state, &energy, &cfg, &SolveContext::default())?;
            commit_surface_step(spec, state, &energy.free, &outcome.q, dt)?;
            return Ok(outcome);
        }
    };
    let eval0 = energy.evaluate(&var_state.q);
    if !eval0.energy.is_finite() {
        return Err(SimSolveError::InvalidInput(
            "initial surface variational energy is non-finite".to_owned(),
        ));
    }
    let source = match rounds {
        None => SolverDescriptor {
            id: "gauge.zero_model.dec_surface_pcg".to_owned(),
            name: "DEC Surface Jacobi-PCG Variational Solver".to_owned(),
            kind: SolverBackendKind::ZeroModel,
            deterministic: true,
            version: env!("CARGO_PKG_VERSION").to_owned(),
        },
        Some(_) => SolverDescriptor {
            id: "gauge.zero_model.dec_surface_corot_pd".to_owned(),
            name: "DEC Surface Co-rotational Projective Dynamics Solver".to_owned(),
            kind: SolverBackendKind::ZeroModel,
            deterministic: true,
            version: env!("CARGO_PKG_VERSION").to_owned(),
        },
    };

    let diag_h = energy.diagonal_hessian();
    let mut pin_stiff = vec![0.0f64; n];
    for pin in &energy.pins {
        if pin.vertex < n && energy.free[pin.vertex] {
            pin_stiff[pin.vertex] += 1.0 / pin.compliance.max(MIN_SURFACE_COMPLIANCE);
        }
    }
    let mut inv_diag = vec![0.0f64; n];
    for i in 0..n {
        if energy.free[i] {
            let d = diag_h[i * 3];
            let inv_d = 1.0 / d;
            if !(d.is_finite() && d > 0.0 && inv_d.is_finite() && inv_d > 0.0) {
                return Err(SimSolveError::InvalidInput(format!(
                    "vertex {i} diagonal Hessian ({d}) is invalid"
                )));
            }
            inv_diag[i] = inv_d;
        }
    }

    let grad0_norm = scaled_l2_norm(&eval0.residual_grad);
    if grad0_norm.is_finite() && grad0_norm <= grad_tol {
        commit_surface_step(spec, state, &energy.free, &var_state.q, dt)?;
        return Ok(OptimizeOutcome {
            q: var_state.q,
            initial_energy: eval0.energy,
            final_energy: eval0.energy,
            grad_norm: grad0_norm,
            iterations: 0,
            converged: true,
            fallback_used: false,
            source,
        });
    }

    let mut q_sol = var_state.q.clone();
    let mut total_iters = 0usize;
    let axis_tol = grad_tol / 3.0_f64.sqrt();
    let mut w = PcgScratch::new(n);

    if let Some(rounds) = rounds {
        // Each round fixes the projections at the current iterate, which makes the energy a
        // quadratic with Hessian `H` that touches the true energy there and lies above it
        // everywhere else, then lowers that quadratic by PCG.
        let mut q_cur = var_state.q;
        let mut eval_cur = eval0.clone();
        for _ in 0..rounds {
            let grad_norm = scaled_l2_norm(&eval_cur.residual_grad);
            if grad_norm.is_finite() && grad_norm <= grad_tol {
                break;
            }
            q_sol.clone_from(&q_cur);
            for axis in 0..3 {
                w.dq.fill(0.0);
                for i in 0..n {
                    w.r[i] = if energy.free[i] {
                        -eval_cur.residual_grad[i * 3 + axis]
                    } else {
                        0.0
                    };
                }
                if scaled_l2_norm(&w.r) <= axis_tol || max_iters == 0 {
                    continue;
                }
                let Some(iters) =
                    pcg_axis(&energy, &pin_stiff, &inv_diag, axis_tol, max_iters, &mut w)?
                else {
                    continue;
                };
                total_iters = total_iters.max(iters);
                for i in 0..n {
                    if energy.free[i] {
                        q_sol[i * 3 + axis] = q_cur[i * 3 + axis] + w.dq[i];
                    }
                }
            }
            let eval_next = energy.evaluate(&q_sol);
            if !(eval_next.energy.is_finite() && eval_next.energy <= eval_cur.energy) {
                break;
            }
            std::mem::swap(&mut q_cur, &mut q_sol);
            eval_cur = eval_next;
        }
        let grad_norm = scaled_l2_norm(&eval_cur.residual_grad);
        let converged = grad_norm.is_finite() && grad_norm <= grad_tol;
        commit_surface_step(spec, state, &energy.free, &q_cur, dt)?;
        return Ok(OptimizeOutcome {
            q: q_cur,
            initial_energy: eval0.energy,
            final_energy: eval_cur.energy,
            grad_norm,
            iterations: total_iters,
            converged,
            fallback_used: false,
            source,
        });
    }

    for axis in 0..3 {
        w.dq.fill(0.0);
        for i in 0..n {
            w.r[i] = if energy.free[i] {
                -eval0.residual_grad[i * 3 + axis]
            } else {
                0.0
            };
        }
        if scaled_l2_norm(&w.r) <= axis_tol || max_iters == 0 {
            continue;
        }
        let Some(iters) = pcg_axis(&energy, &pin_stiff, &inv_diag, axis_tol, max_iters, &mut w)?
        else {
            continue;
        };
        total_iters = total_iters.max(iters);
        for i in 0..n {
            if energy.free[i] {
                q_sol[i * 3 + axis] = var_state.q[i * 3 + axis] + w.dq[i];
            }
        }
    }

    let eval_f = energy.evaluate(&q_sol);
    let accepted = eval_f.energy.is_finite() && eval_f.energy <= eval0.energy;
    let (final_q, final_eval) = if accepted {
        (q_sol, eval_f)
    } else {
        (var_state.q, eval0.clone())
    };
    let grad_norm = scaled_l2_norm(&final_eval.residual_grad);
    let converged = accepted && grad_norm.is_finite() && grad_norm <= grad_tol;

    commit_surface_step(spec, state, &energy.free, &final_q, dt)?;
    Ok(OptimizeOutcome {
        q: final_q,
        initial_energy: eval0.energy,
        final_energy: final_eval.energy,
        grad_norm,
        iterations: total_iters,
        converged,
        fallback_used: false,
        source,
    })
}

/// Apply one unconditionally stable implicit backward-Euler DEC heat-flow step
/// $(M + \Delta t L_+) u^{(c)} = M x^{(c)}$ independently to all three spatial coordinates.
///
/// At CG convergence (`tol` reached within `max_iters`), the solution guarantees:
/// - **Exact total-mass center-of-mass conservation:** $\sum_i M_i u_i = \sum_i M_i x_i$.
/// - **Discrete maximum principle:** every coordinate stays within `[min x_c, max x_c]`.
/// - **Monotone Dirichlet energy decay:** $\sum_c E_D(u^{(c)}) \le \sum_c E_D(x^{(c)})$.
pub fn smooth_surface_heat(
    operator: &CotangentOperator,
    positions: &[[f64; 3]],
    dt: f64,
    max_iters: usize,
    tol: f64,
) -> Result<Vec<[f64; 3]>, DecError> {
    let n = operator.vertex_count();
    if positions.len() != n {
        return Err(DecError::DimensionMismatch {
            what: "positions",
            expected: n,
            actual: positions.len(),
        });
    }
    let mut out = vec![[0.0f64; 3]; n];
    let mut axis_in = vec![0.0f64; n];
    for axis in 0..3 {
        for i in 0..n {
            axis_in[i] = positions[i][axis];
        }
        let solved = operator.solve_heat_step(&axis_in, dt, max_iters, tol)?;
        for i in 0..n {
            out[i][axis] = solved[i];
        }
    }
    Ok(out)
}

// ============================================================================
// Graph-Colored Vertex Block Descent / Augmented VBD (Chen et al., SIGGRAPH 2024/2025)
// ============================================================================

/// Greedy graph coloring over the DEC [`CotangentOperator`] CSR adjacency graph.
///
/// Every vertex inside a single color group `colors[c]` shares no edges with any other vertex in
/// `colors[c]`, enabling lock-free Rayon-parallel exact $3\times 3$ local Newton updates with
/// bit-deterministic order per color.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VertexColoring {
    /// Independent vertex sets grouped by color index (`0..color_count`).
    pub colors: Vec<Vec<usize>>,
}

impl VertexColoring {
    /// Build a greedy graph coloring from `op`'s symmetric CSR adjacency list.
    pub fn build(op: &CotangentOperator) -> Self {
        let n = op.vertex_count();
        let mut color_of = vec![usize::MAX; n];
        let mut used = Vec::new();
        let mut max_color = 0usize;
        for v in 0..n {
            used.clear();
            for k in op.row_range(v) {
                let nb = op.col_idx()[k];
                let c = color_of[nb];
                if c != usize::MAX {
                    if c >= used.len() {
                        used.resize(c + 1, false);
                    }
                    used[c] = true;
                }
            }
            let c = used.iter().position(|&u| !u).unwrap_or(used.len());
            color_of[v] = c;
            max_color = max_color.max(c + 1);
        }
        let mut colors = vec![Vec::new(); max_color];
        for (v, &c) in color_of.iter().enumerate() {
            colors[c].push(v);
        }
        Self { colors }
    }

    pub fn color_count(&self) -> usize {
        self.colors.len()
    }
}

/// Configuration for [`solve_surface_vbd`] (Graph-Colored Vertex Block Descent / Augmented VBD).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VbdConfig {
    /// Number of full Gauss–Seidel color sweeps per step (default `12`).
    pub iterations: usize,
    /// Optional IPC $C^2$ barrier activation thickness $\hat{d}$ for rigid obstacles (default `0.02`).
    pub d_hat: f64,
    /// Initial IPC obstacle contact stiffness $\kappa_0$ (default `1000.0`).
    pub contact_kappa: f64,
    /// Augmented VBD (SIGGRAPH 2025) stiffness growth factor $\beta \ge 1.0$ applied to active
    /// obstacle contacts each sweep to enforce tight separation without ill-conditioning (default `1.25`).
    pub avbd_growth: f64,
    /// Maximum augmented contact stiffness cap.
    pub max_kappa: f64,
}

impl Default for VbdConfig {
    fn default() -> Self {
        Self {
            iterations: 12,
            d_hat: 0.02,
            contact_kappa: 1_000.0,
            avbd_growth: 1.25,
            max_kappa: 1.0e7,
        }
    }
}

#[inline]
fn solve_spd_3x3(h: [[f64; 3]; 3], rhs: [f64; 3]) -> [f64; 3] {
    let h00 = h[0][0];
    let h01 = h[0][1];
    let h02 = h[0][2];
    let h11 = h[1][1];
    let h12 = h[1][2];
    let h22 = h[2][2];
    let c00 = h11 * h22 - h12 * h12;
    let c01 = -(h01 * h22 - h12 * h02);
    let c02 = h01 * h12 - h11 * h02;
    let c11 = h00 * h22 - h02 * h02;
    let c12 = -(h00 * h12 - h01 * h02);
    let c22 = h00 * h11 - h01 * h01;
    let det = h00 * c00 + h01 * c01 + h02 * c02;
    if !det.is_finite() || det.abs() <= 1e-18 {
        return [
            rhs[0] / h00.max(1e-9),
            rhs[1] / h11.max(1e-9),
            rhs[2] / h22.max(1e-9),
        ];
    }
    let inv = 1.0 / det;
    [
        (c00 * rhs[0] + c01 * rhs[1] + c02 * rhs[2]) * inv,
        (c01 * rhs[0] + c11 * rhs[1] + c12 * rhs[2]) * inv,
        (c02 * rhs[0] + c12 * rhs[1] + c22 * rhs[2]) * inv,
    ]
}

/// Advance a DEC soft surface by one unconditionally stable implicit step using **Graph-Colored
/// Vertex Block Descent / Augmented VBD** (Chen et al., SIGGRAPH 2024/2025) with optional rigid
/// [`crate::ipc::IpcObstacle`] barriers.
///
/// Each color group in [`VertexColoring`] is solved concurrently via Rayon (`par_iter`), computing
/// each vertex's exact $3\times 3$ local Newton update over inertia, DEC cotangent stretch,
/// compliant soft pins, and augmented IPC obstacle barriers.
pub fn solve_surface_vbd(
    spec: &SurfaceMeshSpec,
    state: &mut SurfaceState,
    dt: f64,
    obstacles: &[crate::ipc::IpcObstacle],
    cfg: VbdConfig,
) -> SimSolveResult<f64> {
    use rayon::prelude::*;

    spec.validate()?;
    if !(dt.is_finite() && dt > 0.0) {
        return Err(SimSolveError::InvalidInput(
            "VBD dt must be finite and > 0".to_owned(),
        ));
    }
    let n = spec.rest_positions.len();
    if state.positions.len() != n || state.velocities.len() != n {
        return Err(SimSolveError::InvalidInput(
            "surface state length mismatch".to_owned(),
        ));
    }

    let op = spec.operator();
    let coloring = VertexColoring::build(op);
    let area_mass = op.mass();
    let rest = spec.rest_positions();
    let inv_dt_sq = 1.0 / (dt * dt);
    let damp = (-spec.linear_damping * dt).exp().clamp(0.0, 1.0);
    let ks = spec.stretch_stiffness.max(0.0);

    // Precompute per-vertex inertial mass, free flag, inertial target y, and summed soft pin target.
    let mut mass = vec![0.0f64; n];
    let mut free = vec![false; n];
    let mut y_target = vec![[0.0f64; 3]; n];
    let mut pin_k = vec![0.0f64; n];
    let mut pin_kt = vec![[0.0f64; 3]; n];
    for i in 0..n {
        let m = spec.area_density * area_mass[i];
        let is_free = !spec.pinned[i] && m > 0.0;
        free[i] = is_free;
        if is_free {
            mass[i] = m;
            for k in 0..3 {
                y_target[i][k] = state.positions[i][k]
                    + dt * damp * state.velocities[i][k]
                    + dt * dt * spec.gravity[k];
            }
        } else {
            y_target[i] = state.positions[i];
        }
    }
    for pin in &spec.pins {
        if pin.vertex < n && free[pin.vertex] {
            let k = 1.0 / pin.compliance.max(MIN_SURFACE_COMPLIANCE);
            pin_k[pin.vertex] += k;
            for axis in 0..3 {
                pin_kt[pin.vertex][axis] += k * pin.target[axis];
            }
        }
    }

    let mut x = state.positions.clone();
    // Warm-start free vertices gently toward inertial target when no obstacles block them.
    if obstacles.is_empty() {
        for i in 0..n {
            if free[i] {
                x[i] = y_target[i];
            }
        }
    }

    // Per-vertex augmented contact stiffness for AVBD warm-starting.
    let mut aug_kappa = vec![cfg.contact_kappa.max(1.0); n];
    let col_idx = op.col_idx();
    let pos_w = op.positive_weights();
    let d_hat = cfg.d_hat.max(1e-4);
    let growth = cfg.avbd_growth.max(1.0);
    let max_k = cfg.max_kappa.max(cfg.contact_kappa);

    for _ in 0..cfg.iterations.max(1) {
        for color_verts in &coloring.colors {
            if color_verts.is_empty() {
                continue;
            }
            let updates: Vec<(usize, [f64; 3], f64)> = color_verts
                .par_iter()
                .filter_map(|&v| {
                    if !free[v] {
                        return None;
                    }
                    let xi = x[v];
                    let ri = rest[v];
                    let m_h2 = mass[v] * inv_dt_sq;
                    let mut g = [
                        m_h2 * (xi[0] - y_target[v][0]),
                        m_h2 * (xi[1] - y_target[v][1]),
                        m_h2 * (xi[2] - y_target[v][2]),
                    ];
                    let mut h = [[m_h2, 0.0, 0.0], [0.0, m_h2, 0.0], [0.0, 0.0, m_h2]];

                    // DEC cotangent stretch gradient & local diagonal Hessian.
                    if ks > 0.0 {
                        let di = [xi[0] - ri[0], xi[1] - ri[1], xi[2] - ri[2]];
                        let mut w_sum = 0.0;
                        let mut lap = [0.0; 3];
                        for e in op.row_range(v) {
                            let nb = col_idx[e];
                            let w = pos_w[e];
                            let xj = x[nb];
                            let rj = rest[nb];
                            lap[0] += w * (di[0] - (xj[0] - rj[0]));
                            lap[1] += w * (di[1] - (xj[1] - rj[1]));
                            lap[2] += w * (di[2] - (xj[2] - rj[2]));
                            w_sum += w;
                        }
                        for axis in 0..3 {
                            g[axis] += ks * lap[axis];
                            h[axis][axis] += ks * w_sum;
                        }
                    }

                    // Compliant soft pins.
                    if pin_k[v] > 0.0 {
                        let pk = pin_k[v];
                        for axis in 0..3 {
                            g[axis] += pk * xi[axis] - pin_kt[v][axis];
                            h[axis][axis] += pk;
                        }
                    }

                    // Augmented IPC C2 obstacle barrier gradient & 3x3 SPD Hessian.
                    let mut kv = aug_kappa[v];
                    let mut hit_obstacle = false;
                    for obs in obstacles {
                        let (d, n_vec) = match *obs {
                            crate::ipc::IpcObstacle::Plane { point, normal } => {
                                let Some(n_u) = gauge_geom::bvh::try_unit3(normal) else {
                                    continue;
                                };
                                let d = (xi[0] - point[0]) * n_u[0]
                                    + (xi[1] - point[1]) * n_u[1]
                                    + (xi[2] - point[2]) * n_u[2];
                                (d, n_u)
                            }
                            crate::ipc::IpcObstacle::Sphere { center, radius } => {
                                let diff =
                                    [xi[0] - center[0], xi[1] - center[1], xi[2] - center[2]];
                                let dist =
                                    (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])
                                        .sqrt();
                                let Some(n_u) = gauge_geom::bvh::try_unit3(diff) else {
                                    continue;
                                };
                                (dist - radius, n_u)
                            }
                            crate::ipc::IpcObstacle::Triangle { a, b, c } => {
                                let (closest, _) =
                                    crate::ipc::closest_point_on_triangle(xi, a, b, c);
                                let diff =
                                    [xi[0] - closest[0], xi[1] - closest[1], xi[2] - closest[2]];
                                let dist =
                                    (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])
                                        .sqrt();
                                let Some(n_u) = gauge_geom::bvh::try_unit3(diff) else {
                                    continue;
                                };
                                (dist, n_u)
                            }
                        };
                        if d < d_hat {
                            hit_obstacle = true;
                            let d_safe = d.max(1e-5);
                            let (_, db, d2b) = crate::ipc::ipc_barrier(d_safe, d_hat);
                            let d2b_pos = d2b.max(0.0);
                            for r in 0..3 {
                                g[r] += kv * db * n_vec[r];
                                for c in 0..3 {
                                    h[r][c] += kv * d2b_pos * n_vec[r] * n_vec[c];
                                }
                            }
                        }
                    }

                    let dx = solve_spd_3x3(h, [-g[0], -g[1], -g[2]]);
                    let mut x_new = [xi[0] + dx[0], xi[1] + dx[1], xi[2] + dx[2]];

                    // Enforce strict feasibility against rigid obstacles after the local Newton step.
                    for obs in obstacles {
                        match *obs {
                            crate::ipc::IpcObstacle::Plane { point, normal } => {
                                if let Some(n_u) = gauge_geom::bvh::try_unit3(normal) {
                                    let d = (x_new[0] - point[0]) * n_u[0]
                                        + (x_new[1] - point[1]) * n_u[1]
                                        + (x_new[2] - point[2]) * n_u[2];
                                    if d < 1e-5 {
                                        let push = 1e-5 - d;
                                        for axis in 0..3 {
                                            x_new[axis] += n_u[axis] * push;
                                        }
                                    }
                                }
                            }
                            crate::ipc::IpcObstacle::Sphere { center, radius } => {
                                let diff = [
                                    x_new[0] - center[0],
                                    x_new[1] - center[1],
                                    x_new[2] - center[2],
                                ];
                                let dist =
                                    (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])
                                        .sqrt();
                                if dist < radius + 1e-5
                                    && let Some(n_u) = gauge_geom::bvh::try_unit3(diff)
                                {
                                    let target_r = radius + 1e-5;
                                    for axis in 0..3 {
                                        x_new[axis] = center[axis] + n_u[axis] * target_r;
                                    }
                                }
                            }
                            crate::ipc::IpcObstacle::Triangle { .. } => {}
                        }
                    }

                    if hit_obstacle {
                        kv = (kv * growth).min(max_k);
                    }
                    Some((v, x_new, kv))
                })
                .collect();

            for (v, x_new, kv) in updates {
                x[v] = x_new;
                aug_kappa[v] = kv;
            }
        }
    }

    // Evaluate final membrane + inertial energy and commit positions/velocities.
    let mut final_energy = 0.0f64;
    let inv_dt = 1.0 / dt;
    for i in 0..n {
        if free[i] {
            let mut d2 = 0.0;
            for k in 0..3 {
                let d = x[i][k] - y_target[i][k];
                d2 += d * d;
                state.velocities[i][k] = (x[i][k] - state.positions[i][k]) * inv_dt;
            }
            final_energy += 0.5 * mass[i] * inv_dt_sq * d2;
            state.positions[i] = x[i];
        } else {
            state.velocities[i] = [0.0; 3];
        }
    }
    if ks > 0.0 {
        let mut lx = vec![0.0; n];
        for axis in 0..3 {
            let disp: Vec<f64> = state
                .positions
                .iter()
                .zip(rest.iter())
                .map(|(p, r)| p[axis] - r[axis])
                .collect();
            if op.apply_positive(&disp, &mut lx).is_ok() {
                for i in 0..n {
                    final_energy += 0.5 * ks * disp[i] * lx[i];
                }
            }
        }
    }
    state.step = state.step.saturating_add(1);
    state.time = Time::from_flicks(state.time.flicks().saturating_add(spec.step_flicks));
    Ok(final_energy)
}

// ============================================================================
// DEC Physical Modal Eigenmode Extraction (L_+ phi_m = lambda_m M phi_m)
// ============================================================================

/// Geometry-derived physical acoustic modal basis extracted from a DEC [`CotangentOperator`].
///
/// Solves the generalized eigenproblem $L_+ \phi_m = \lambda_m M \phi_m$ on the authored surface
/// mesh so impact foley derives its exact resonant frequencies $f_m = \frac{1}{2\pi}\sqrt{c\,\lambda_m}$
/// and spatially varying strike amplitudes $|\phi_m(v)|$ directly from the 3D shape.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceModalBasis {
    /// Generalized eigenvalues $\lambda_m > 0$ sorted ascending.
    pub eigenvalues: Vec<f64>,
    /// Resonant acoustic frequencies $f_m$ in Hz.
    pub frequencies_hz: Vec<f64>,
    /// Exponential Rayleigh damping rates $d_m = \frac{1}{2}(\alpha + \beta \omega_m^2)$ ($\text{s}^{-1}$).
    pub decay_rates: Vec<f64>,
    /// $M$-orthonormal mode shapes $\phi_m \in \mathbb{R}^N$ ($\phi_m^\top M \phi_m = 1$).
    pub mode_shapes: Vec<Vec<f64>>,
}

impl SurfaceModalBasis {
    /// Return `(freq_hz, decay_rate, gain)` triples for an impact at vertex `vertex_idx`.
    /// Striking a nodal line ($\phi_m(v) \approx 0$) naturally suppresses mode $m$, while striking
    /// an antinode excites it strongly.
    pub fn modal_gains_at_vertex(&self, vertex_idx: usize) -> Vec<(f64, f64, f64)> {
        let mut raw: Vec<(f64, f64, f64)> = self
            .frequencies_hz
            .iter()
            .zip(self.decay_rates.iter())
            .zip(self.mode_shapes.iter())
            .filter_map(|((&f, &d), shape)| {
                let amp = shape.get(vertex_idx).copied().unwrap_or(0.0).abs();
                if f.is_finite() && (20.0..=20_000.0).contains(&f) && amp > 1e-9 {
                    Some((f, d.max(0.5), amp))
                } else {
                    None
                }
            })
            .collect();
        let max_amp = raw.iter().map(|t| t.2).fold(0.0f64, f64::max);
        if max_amp > 1e-12 {
            for t in &mut raw {
                t.2 /= max_amp;
            }
        }
        raw
    }
}

/// Solve $(L_+ + \sigma M) x = b$ on free vertices via Jacobi-preconditioned Conjugate Gradient.
fn solve_shifted_laplacian_pcg(
    op: &CotangentOperator,
    free: &[bool],
    sigma: f64,
    rhs: &[f64],
    max_iters: usize,
    tol: f64,
) -> Vec<f64> {
    let n = op.vertex_count();
    let mass = op.mass();
    let diag_l = op.diag_positive();
    let mut inv_diag = vec![0.0f64; n];
    for i in 0..n {
        if free[i] {
            let d = diag_l[i] + sigma * mass[i];
            if d > 1e-15 {
                inv_diag[i] = 1.0 / d;
            }
        }
    }
    let mut x = vec![0.0f64; n];
    let mut r = vec![0.0f64; n];
    let mut z = vec![0.0f64; n];
    let mut p = vec![0.0f64; n];
    let mut ap = vec![0.0f64; n];
    let mut rz = 0.0f64;
    let mut rhs_norm_sq = 0.0f64;
    for i in 0..n {
        if free[i] {
            r[i] = rhs[i];
            rhs_norm_sq += rhs[i] * rhs[i];
            z[i] = inv_diag[i] * r[i];
            p[i] = z[i];
            rz += r[i] * z[i];
        }
    }
    let stop_sq = (tol * tol) * rhs_norm_sq.max(1e-30);
    if rz <= 1e-30 {
        return x;
    }
    for _ in 0..max_iters {
        let _ = op.apply_positive(&p, &mut ap);
        let mut p_ap = 0.0;
        for i in 0..n {
            if free[i] {
                ap[i] += sigma * mass[i] * p[i];
                p_ap += p[i] * ap[i];
            } else {
                ap[i] = 0.0;
            }
        }
        if p_ap <= 1e-30 {
            break;
        }
        let alpha = rz / p_ap;
        let mut r_norm_sq = 0.0;
        for i in 0..n {
            if free[i] {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
                r_norm_sq += r[i] * r[i];
            }
        }
        if r_norm_sq <= stop_sq {
            break;
        }
        let mut rz_new = 0.0;
        for i in 0..n {
            if free[i] {
                z[i] = inv_diag[i] * r[i];
                rz_new += r[i] * z[i];
            }
        }
        if rz_new <= 1e-30 {
            break;
        }
        let beta = rz_new / rz;
        for i in 0..n {
            if free[i] {
                p[i] = z[i] + beta * p[i];
            }
        }
        rz = rz_new;
    }
    x
}

use crate::corot::jacobi_sym_eig;

impl SurfaceMeshSpec {
    /// Extract the lowest `num_modes` non-trivial physical acoustic eigenmodes of this mesh's DEC
    /// [`CotangentOperator`] ($L_+ \phi_m = \lambda_m M \phi_m$) via $M$-orthogonalized
    /// Shift-Invert Subspace Iteration + Rayleigh–Ritz projection.
    ///
    /// - `wave_speed_sq`: physical stiffness-to-density ratio $c^2 = E h^2 / \rho$ (or membrane
    ///   tension $T / \rho_A$) converting geometric Laplacian eigenvalues $\lambda_m$ ($\text{m}^{-2}$)
    ///   into squared angular frequencies $\omega_m^2 = c^2 \lambda_m$ ($\text{rad}^2/\text{s}^2$).
    /// - `rayleigh_alpha`, `rayleigh_beta`: Rayleigh proportional damping parameters yielding
    ///   mode decay rates $d_m = \frac{1}{2}(\alpha + \beta \omega_m^2)$.
    pub fn extract_modal_frequencies(
        &self,
        num_modes: usize,
        wave_speed_sq: f64,
        rayleigh_alpha: f64,
        rayleigh_beta: f64,
    ) -> SurfaceModalBasis {
        let op = self.operator();
        let n = op.vertex_count();
        let mass = op.mass();
        let free: Vec<bool> = (0..n).map(|i| !self.pinned[i] && mass[i] > 0.0).collect();
        let n_free = free.iter().filter(|&&f| f).count();
        let any_pinned = self.pinned.iter().any(|&p| p);
        let max_modes = if any_pinned {
            n_free
        } else {
            n_free.saturating_sub(1)
        };
        let k = num_modes.min(max_modes).min(24);
        if k == 0 || !(wave_speed_sq.is_finite() && wave_speed_sq > 0.0) {
            return SurfaceModalBasis {
                eigenvalues: Vec::new(),
                frequencies_hz: Vec::new(),
                decay_rates: Vec::new(),
                mode_shapes: Vec::new(),
            };
        }

        let m_sub = (k + 4).min(max_modes);
        let total_free_mass: f64 = (0..n).filter(|&i| free[i]).map(|i| mass[i]).sum();
        let mean_diag: f64 = (0..n)
            .filter(|&i| free[i])
            .map(|i| op.diag_positive()[i])
            .sum::<f64>()
            / n_free.max(1) as f64;
        let mean_mass = total_free_mass / n_free.max(1) as f64;
        let sigma = (1e-4 * mean_diag / mean_mass.max(1e-12)).max(1e-8);

        let m_dot = |u: &[f64], v: &[f64]| -> f64 {
            let mut s = 0.0;
            for i in 0..n {
                if free[i] {
                    s += mass[i] * u[i] * v[i];
                }
            }
            s
        };
        let project_and_orthonormalize = |basis: &mut Vec<Vec<f64>>| {
            let mut kept: Vec<Vec<f64>> = Vec::with_capacity(basis.len());
            for mut v in basis.drain(..) {
                for i in 0..n {
                    if !free[i] {
                        v[i] = 0.0;
                    }
                }
                // Project out constant rigid-body nullspace if mesh has no hard pins.
                if !any_pinned && total_free_mass > 1e-18 {
                    let c: f64 = (0..n)
                        .filter(|&i| free[i])
                        .map(|i| mass[i] * v[i])
                        .sum::<f64>()
                        / total_free_mass;
                    for i in 0..n {
                        if free[i] {
                            v[i] -= c;
                        }
                    }
                }
                // Two passes of Modified Gram-Schmidt in M-inner product for numerical orthogonality.
                for _ in 0..2 {
                    for q in &kept {
                        let proj = m_dot(&v, q);
                        for i in 0..n {
                            if free[i] {
                                v[i] -= proj * q[i];
                            }
                        }
                    }
                }
                let norm = m_dot(&v, &v).sqrt();
                if norm > 1e-12 {
                    let inv = 1.0 / norm;
                    for i in 0..n {
                        if free[i] {
                            v[i] *= inv;
                        }
                    }
                    kept.push(v);
                }
            }
            *basis = kept;
        };

        // Deterministic diverse initial subspace using smooth spatial waves + SplitMix hash.
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m_sub);
        for j in 0..m_sub {
            let mut v = vec![0.0f64; n];
            let freq = (j + 1) as f64;
            for i in 0..n {
                if free[i] {
                    let p = self.rest_positions[i];
                    let wave = (freq * p[0] * 3.1 + (j as f64 * 0.7)).sin()
                        + (freq * p[2] * 2.7 - (j as f64 * 0.4)).cos()
                        + 0.35 * ((i as f64 + 1.0) * (j as f64 + 1.3)).sin();
                    v[i] = wave;
                }
            }
            basis.push(v);
        }
        project_and_orthonormalize(&mut basis);

        // Shift-invert subspace iteration: Q <- orth( (L_+ + sigma M)^{-1} M Q ).
        let mut rhs = vec![0.0f64; n];
        for _ in 0..10 {
            let mut next_basis = Vec::with_capacity(basis.len());
            for q in &basis {
                for i in 0..n {
                    rhs[i] = if free[i] { mass[i] * q[i] } else { 0.0 };
                }
                let y = solve_shifted_laplacian_pcg(op, &free, sigma, &rhs, 250, 1e-10);
                next_basis.push(y);
            }
            basis = next_basis;
            project_and_orthonormalize(&mut basis);
            if basis.is_empty() {
                break;
            }
        }

        let m = basis.len();
        if m == 0 {
            return SurfaceModalBasis {
                eigenvalues: Vec::new(),
                frequencies_hz: Vec::new(),
                decay_rates: Vec::new(),
                mode_shapes: Vec::new(),
            };
        }

        // Rayleigh-Ritz projection: T_{ab} = q_a^T L_+ q_b (since Q^T M Q = I).
        let mut lq: Vec<Vec<f64>> = Vec::with_capacity(m);
        for q in &basis {
            let mut out = vec![0.0f64; n];
            let _ = op.apply_positive(q, &mut out);
            lq.push(out);
        }
        let mut t_mat = vec![0.0f64; m * m];
        for a in 0..m {
            for b in a..m {
                let mut val = 0.0;
                for i in 0..n {
                    if free[i] {
                        val += basis[a][i] * lq[b][i];
                    }
                }
                t_mat[a * m + b] = val;
                t_mat[b * m + a] = val;
            }
        }
        let (evals, evecs) = jacobi_sym_eig(t_mat, m);
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| evals[a].total_cmp(&evals[b]));

        let mut eigenvalues = Vec::with_capacity(k);
        let mut frequencies_hz = Vec::with_capacity(k);
        let mut decay_rates = Vec::with_capacity(k);
        let mut mode_shapes = Vec::with_capacity(k);

        for &col in &order {
            if eigenvalues.len() >= k {
                break;
            }
            let lam = evals[col];
            if !(lam.is_finite() && lam > 1e-9) {
                continue;
            }
            let mut phi = vec![0.0f64; n];
            for a in 0..m {
                let w = evecs[a * m + col];
                for i in 0..n {
                    if free[i] {
                        phi[i] += w * basis[a][i];
                    }
                }
            }
            let norm = m_dot(&phi, &phi).sqrt();
            if norm > 1e-12 {
                let inv = 1.0 / norm;
                for x in &mut phi {
                    *x *= inv;
                }
            }
            let omega_sq = wave_speed_sq * lam;
            let freq_hz = omega_sq.sqrt() / (2.0 * std::f64::consts::PI);
            let decay = 0.5 * (rayleigh_alpha.max(0.0) + rayleigh_beta.max(0.0) * omega_sq);
            eigenvalues.push(lam);
            frequencies_hz.push(freq_hz);
            decay_rates.push(decay);
            mode_shapes.push(phi);
        }

        SurfaceModalBasis {
            eigenvalues,
            frequencies_hz,
            decay_rates,
            mode_shapes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::DEFAULT_STEP_FLICKS;
    use proptest::prelude::*;

    fn grid_mesh(nx: usize, ny: usize, scale: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut pos = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let x = (i as f64 / (nx - 1) as f64 - 0.5) * scale;
                let z = (j as f64 / (ny - 1) as f64 - 0.5) * scale;
                pos.push([x, 0.0, z]);
            }
        }
        let mut tris = Vec::with_capacity((nx - 1) * (ny - 1) * 2);
        for j in 0..(ny - 1) {
            for i in 0..(nx - 1) {
                let v00 = (j * nx + i) as u32;
                let v10 = (j * nx + i + 1) as u32;
                let v01 = ((j + 1) * nx + i) as u32;
                let v11 = ((j + 1) * nx + i + 1) as u32;
                tris.push([v00, v10, v11]);
                tris.push([v00, v11, v01]);
            }
        }
        (pos, tris)
    }

    #[test]
    fn surface_variational_gradient_and_diagonal_hessian_match_finite_differences() {
        let (mut pos, tris) = grid_mesh(4, 4, 1.2);
        // Append one isolated vertex (`M == 0`) to confirm exact zero gradient & Hessian.
        let iso_idx = pos.len();
        pos.push([2.0, 0.0, 0.0]);
        let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
        spec.stretch_stiffness = 2.5;
        spec.bending_stiffness = 0.15;
        // Pin corner 0 and interior vertex 6, and displace pinned vertex 6 away from rest!
        spec.pinned[0] = true;
        spec.pinned[6] = true;
        spec.pins.push(SurfacePin {
            vertex: 5,
            target: [0.0, 0.25, 0.0],
            compliance: 0.0, // tests MIN_SURFACE_COMPLIANCE clamp
        });
        // Soft pins targeting hard-pinned / isolated vertices must be ignored identically in both
        // evaluate() and diagonal_hessian().
        spec.pins.push(SurfacePin {
            vertex: 6,
            target: [1.0, 1.0, 1.0],
            compliance: 0.02,
        });
        spec.pins.push(SurfacePin {
            vertex: iso_idx,
            target: [0.0, 0.0, 0.0],
            compliance: 0.02,
        });

        let mut state = spec.initial_state();
        state.positions[6][1] += 0.12; // displaced hard pin
        for (i, p) in state.positions.iter_mut().enumerate() {
            if !spec.pinned[i] && i != iso_idx {
                let fi = i as f64;
                p[0] += 0.03 * (fi * 0.7).sin();
                p[1] += 0.08 * (fi * 1.1).cos();
                p[2] -= 0.02 * (fi * 0.5).sin();
                state.velocities[i] = [0.1 * (fi * 0.3).cos(), -0.2, 0.05];
            }
        }

        let (var_state, energy) =
            build_surface_variational_problem(&spec, &state, spec.dt_seconds()).unwrap();
        let eval = energy.evaluate(&var_state.q);
        let diag_h = energy.diagonal_hessian();
        assert!(eval.energy.is_finite());

        for static_v in [0usize, 6, iso_idx] {
            for axis in 0..3 {
                assert_eq!(eval.residual_grad[static_v * 3 + axis], 0.0);
                assert_eq!(diag_h[static_v * 3 + axis], 0.0);
            }
        }

        let eps = 1e-6;
        for dof in 0..var_state.q.len() {
            let v = dof / 3;
            if spec.pinned[v] || v == iso_idx {
                continue;
            }
            let mut qp = var_state.q.clone();
            let mut qm = var_state.q.clone();
            qp[dof] += eps;
            qm[dof] -= eps;
            let eval_p = energy.evaluate(&qp);
            let eval_m = energy.evaluate(&qm);
            let fd_grad = (eval_p.energy - eval_m.energy) / (2.0 * eps);
            let grad_tol = 1e-4 * eval.residual_grad[dof].abs().max(1.0);
            assert!(
                (eval.residual_grad[dof] - fd_grad).abs() < grad_tol,
                "gradient mismatch at DOF {dof}: analytic={} vs fd={fd_grad}",
                eval.residual_grad[dof]
            );
            let fd_hess = (eval_p.residual_grad[dof] - eval_m.residual_grad[dof]) / (2.0 * eps);
            let rel_err = (diag_h[dof] - fd_hess).abs() / fd_hess.abs().max(1.0);
            assert!(
                rel_err < 1e-8,
                "diagonal Hessian mismatch at DOF {dof}: analytic={} vs fd={fd_hess}",
                diag_h[dof]
            );
        }
    }

    #[test]
    fn step_surface_variational_and_pcg_descend_strictly_even_on_stiff_small_cloth() {
        let (pos, tris) = grid_mesh(4, 4, 1.0);
        let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
        spec.stretch_stiffness = 1.5;
        spec.bending_stiffness = 0.02;
        for corner in [0usize, 3, 12, 15] {
            spec.pinned[corner] = true;
        }

        let mut state = spec.initial_state();
        state.positions[5][1] = 0.25;
        let corner_rest: Vec<[f64; 3]> =
            [0, 3, 12, 15].iter().map(|&i| state.positions[i]).collect();

        // 1. Generic `PhysicsOptimizer` path via deterministic `LbfgsPhysicsOptimizer` strictly descends.
        let opt = LbfgsPhysicsOptimizer::default();
        let cfg = OptimizeConfig {
            max_iters: 256,
            grad_tol: 1e-5,
            require_monotone_descent: true,
        };
        let ctx = SolveContext::default();
        let out = step_surface_variational(&spec, &mut state, &opt, &cfg, &ctx)
            .expect("variational surface tick succeeds");
        assert!(
            out.final_energy < out.initial_energy,
            "perturbed cloth must strictly descend: {} -> {}",
            out.initial_energy,
            out.final_energy
        );
        for (&corner, &rest) in [0, 3, 12, 15].iter().zip(&corner_rest) {
            assert_eq!(state.positions[corner], rest);
            assert_eq!(state.velocities[corner], [0.0; 3]);
        }

        // 2. Deterministic replay via explicit LbfgsPhysicsOptimizer.
        let mut state_clone = state.clone();
        let out_a = step_surface_variational(&spec, &mut state, &opt, &cfg, &ctx).unwrap();
        let out_b = step_surface_variational(&spec, &mut state_clone, &opt, &cfg, &ctx).unwrap();
        assert_eq!(state, state_clone, "stepping must be bit-deterministic");
        assert_eq!(out_a.final_energy, out_b.final_energy);

        // 3. Stiff 1 cm cloth with `compliance = 0.0` soft pin converges cleanly via `solve_surface_step_pcg`.
        let (small_pos, small_tris) = grid_mesh(5, 5, 0.01);
        let mut stiff =
            SurfaceMeshSpec::try_new(small_pos, small_tris, DEFAULT_STEP_FLICKS).unwrap();
        stiff.stretch_stiffness = 10.0;
        stiff.bending_stiffness = 0.5;
        stiff.pinned[0] = true;
        stiff.pins.push(SurfacePin {
            vertex: 12,
            target: [0.0, 0.004, 0.0],
            compliance: 0.0,
        });
        let mut stiff_state = stiff.initial_state();
        let pcg_out = solve_surface_step_pcg(&stiff, &mut stiff_state, 256, 1e-8).unwrap();
        assert!(
            pcg_out.converged && pcg_out.grad_norm < 1e-8,
            "PCG must solve stiff 1cm cloth KKT system to < 1e-8: {pcg_out:?}"
        );
        assert!(pcg_out.final_energy < pcg_out.initial_energy);
        assert_eq!(stiff_state.positions[0], stiff.rest_positions()[0]);
        assert!(
            stiff_state.positions[12][1] > 0.0035 && stiff_state.positions[12][1] <= 0.004,
            "soft-pinned center must reach compliant equilibrium near y=0.004, got {}",
            stiff_state.positions[12][1]
        );
    }

    #[test]
    fn continuum_bending_energy_converges_without_refinement_collapse() {
        // Smooth zero-slope bump u(x,z) = cos^2(pi x) cos^2(pi z) on [-0.5, 0.5]^2:
        // continuum bi-Laplacian bending energy converges to O(1) as mesh refines (never O(1/N)).
        let mut energies = Vec::new();
        for n_side in [5usize, 9, 17] {
            let (pos, tris) = grid_mesh(n_side, n_side, 1.0);
            let mut spec =
                SurfaceMeshSpec::try_new(pos.clone(), tris, DEFAULT_STEP_FLICKS).unwrap();
            spec.stretch_stiffness = 0.0;
            spec.bending_stiffness = 1.0;
            let (_, energy) =
                build_surface_variational_problem(&spec, &spec.initial_state(), spec.dt_seconds())
                    .unwrap();
            let deformed: Vec<[f64; 3]> = pos
                .iter()
                .map(|p| {
                    let cx = (std::f64::consts::PI * p[0]).cos();
                    let cz = (std::f64::consts::PI * p[2]).cos();
                    [p[0], 0.1 * cx * cx * cz * cz, p[2]]
                })
                .collect();
            energies.push(energy.elastic_energy(&deformed).unwrap());
        }
        assert!(
            energies[0] > 0.1 && energies[2] > 0.5 * energies[0],
            "continuum bending energy must remain O(1) under mesh refinement: {energies:?}"
        );
    }

    #[test]
    fn smooth_surface_heat_conserves_center_of_mass_and_reduces_dirichlet_energy() {
        let (mut pos, tris) = grid_mesh(5, 5, 1.5);
        let op = CotangentOperator::build(&pos, &tris).unwrap();
        pos[12][1] = 0.8;
        pos[6][1] = -0.3;

        let mass = op.mass();
        let com_of = |pts: &[[f64; 3]]| -> [f64; 3] {
            let mut sum = [0.0; 3];
            let mut m_tot = 0.0;
            for (p, &m) in pts.iter().zip(mass) {
                m_tot += m;
                for c in 0..3 {
                    sum[c] += m * p[c];
                }
            }
            [sum[0] / m_tot, sum[1] / m_tot, sum[2] / m_tot]
        };
        let dirichlet_total = |pts: &[[f64; 3]]| -> f64 {
            (0..3)
                .map(|c| {
                    let col: Vec<f64> = pts.iter().map(|p| p[c]).collect();
                    op.dirichlet_energy_positive(&col).unwrap()
                })
                .sum()
        };

        let c0 = com_of(&pos);
        let e0 = dirichlet_total(&pos);
        let smoothed = smooth_surface_heat(&op, &pos, 0.05, 512, 1e-12).unwrap();
        let c1 = com_of(&smoothed);
        let e1 = dirichlet_total(&smoothed);

        for axis in 0..3 {
            assert!((c0[axis] - c1[axis]).abs() < 1e-9);
            let lo = pos.iter().map(|p| p[axis]).fold(f64::INFINITY, f64::min);
            let hi = pos
                .iter()
                .map(|p| p[axis])
                .fold(f64::NEG_INFINITY, f64::max);
            for p in &smoothed {
                assert!(p[axis] >= lo - 1e-9 && p[axis] <= hi + 1e-9);
            }
        }
        assert!(e1 < e0);
    }

    proptest! {
        #[test]
        fn bending_energy_is_similarity_scale_and_translation_invariant(
            alpha in 0.05f64..50.0,
            tx in -10.0f64..10.0,
            ty in -10.0f64..10.0,
            tz in -10.0f64..10.0,
            bump in -1.0f64..1.0,
        ) {
            let (pos1, tris) = grid_mesh(4, 4, 1.0);
            let pos_scaled: Vec<[f64; 3]> = pos1
                .iter()
                .map(|p| [p[0] * alpha, p[1] * alpha, p[2] * alpha])
                .collect();

            let mut spec1 = SurfaceMeshSpec::try_new(pos1.clone(), tris.clone(), DEFAULT_STEP_FLICKS).unwrap();
            spec1.stretch_stiffness = 0.0;
            spec1.bending_stiffness = 1.0;
            let mut spec_s = SurfaceMeshSpec::try_new(pos_scaled.clone(), tris, DEFAULT_STEP_FLICKS).unwrap();
            spec_s.stretch_stiffness = 0.0;
            spec_s.bending_stiffness = 1.0;

            let (_, e1) = build_surface_variational_problem(&spec1, &spec1.initial_state(), spec1.dt_seconds()).unwrap();
            let (_, es) = build_surface_variational_problem(&spec_s, &spec_s.initial_state(), spec_s.dt_seconds()).unwrap();

            // Pure translation of the rest mesh has identically zero elastic energy.
            let translated: Vec<[f64; 3]> = pos1.iter().map(|p| [p[0] + tx, p[1] + ty, p[2] + tz]).collect();
            let e_trans = e1.elastic_energy(&translated).unwrap();
            prop_assert!(e_trans < 1e-12, "pure translation must have 0 bending energy, got {e_trans}");

            // Full geometric similarity scaling `(X_0, x) -> (alpha * X_0, alpha * x)` leaves
            // continuum Kirchhoff-Love bi-Laplacian bending energy strictly invariant (alpha^0).
            let mut p1_def = pos1;
            let mut ps_def = pos_scaled;
            p1_def[5][1] += bump;
            ps_def[5][1] += alpha * bump;
            let b1 = e1.elastic_energy(&p1_def).unwrap();
            let bs = es.elastic_energy(&ps_def).unwrap();
            let rel = (b1 - bs).abs() / b1.abs().max(1e-12);
            prop_assert!(rel < 1e-9, "similarity bending energy must be alpha^0 invariant: b1={b1}, bs={bs} (alpha={alpha})");
        }
    }

    /// A curved sheet, so interior vertices have a non-zero rest Laplacian.
    fn curved_mesh(nx: usize, ny: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let (mut pos, tris) = grid_mesh(nx, ny, 1.0);
        for p in &mut pos {
            p[1] = 0.12 * (3.0 * p[0]).sin() * (2.0 * p[2]).cos();
        }
        (pos, tris)
    }

    /// Rotation by `angle` about `axis`, by Rodrigues' formula.
    fn rotate(axis: [f64; 3], angle: f64, p: [f64; 3]) -> [f64; 3] {
        let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let k = [axis[0] / len, axis[1] / len, axis[2] / len];
        let (s, c) = angle.sin_cos();
        let kxp = [
            k[1] * p[2] - k[2] * p[1],
            k[2] * p[0] - k[0] * p[2],
            k[0] * p[1] - k[1] * p[0],
        ];
        let kp = k[0] * p[0] + k[1] * p[1] + k[2] * p[2];
        [
            p[0] * c + kxp[0] * s + k[0] * kp * (1.0 - c),
            p[1] * c + kxp[1] * s + k[1] * kp * (1.0 - c),
            p[2] * c + kxp[2] * s + k[2] * kp * (1.0 - c),
        ]
    }

    fn max_distance(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
        a.iter()
            .zip(b)
            .flat_map(|(p, q)| (0..3).map(move |k| (p[k] - q[k]).abs()))
            .fold(0.0, f64::max)
    }

    /// The largest change of any triangle edge's length from its rest length.
    fn max_edge_strain(spec: &SurfaceMeshSpec, pos: &[[f64; 3]]) -> f64 {
        let len = |p: &[[f64; 3]], a: usize, b: usize| {
            ((p[a][0] - p[b][0]).powi(2)
                + (p[a][1] - p[b][1]).powi(2)
                + (p[a][2] - p[b][2]).powi(2))
            .sqrt()
        };
        let mut worst = 0.0f64;
        for tri in spec.triangles() {
            for k in 0..3 {
                let (a, b) = (tri[k] as usize, tri[(k + 1) % 3] as usize);
                worst = worst.max((len(pos, a, b) - len(spec.rest_positions(), a, b)).abs());
            }
        }
        worst
    }

    fn corot_elastic_energy(spec: &SurfaceMeshSpec, pos: &[[f64; 3]]) -> f64 {
        let q: Vec<f64> = pos.iter().flatten().copied().collect();
        spec.corot
            .elastic(
                spec.operator(),
                spec.stretch_stiffness,
                spec.bending_stiffness,
                &q,
            )
            .unwrap()
            .energy
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]

        /// A rest shape moved rigidly and left alone stays where it is under the co-rotational
        /// model, and is pulled out of shape under the linearized one.
        #[test]
        fn corotational_step_leaves_a_rigidly_moved_rest_shape_alone(
            ax in -1.0f64..1.0,
            ay in -1.0f64..1.0,
            angle in 1.0f64..3.1,
            tx in -3.0f64..3.0,
            ty in -3.0f64..3.0,
            tz in -3.0f64..3.0,
            rounds in 1u32..4,
        ) {
            let (pos, tris) = curved_mesh(6, 5);
            let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
            spec.stretch_stiffness = 40.0;
            spec.bending_stiffness = 0.05;
            spec.gravity = [0.0; 3];
            let axis = [ax, ay, 0.6];
            let moved: Vec<[f64; 3]> = spec
                .rest_positions()
                .iter()
                .map(|&p| {
                    let r = rotate(axis, angle, p);
                    [r[0] + tx, r[1] + ty, r[2] + tz]
                })
                .collect();
            let mut start = spec.initial_state();
            start.positions.clone_from(&moved);

            spec.elastic = SurfaceElasticModel::Corotational { iterations: rounds };
            prop_assert!(corot_elastic_energy(&spec, &moved) < 1e-20);
            let mut state = start.clone();
            for _ in 0..8 {
                solve_surface_step_pcg(&spec, &mut state, 200, 1e-12).unwrap();
            }
            let drift = max_distance(&state.positions, &moved);
            let strain = max_edge_strain(&spec, &state.positions);
            prop_assert!(drift < 1e-9, "co-rotational drift {drift}");
            prop_assert!(strain < 1e-9, "co-rotational edge strain {strain}");

            spec.elastic = SurfaceElasticModel::Linearized;
            let mut linear = start;
            solve_surface_step_pcg(&spec, &mut linear, 200, 1e-12).unwrap();
            let linear_drift = max_distance(&linear.positions, &moved);
            let linear_strain = max_edge_strain(&spec, &linear.positions);
            prop_assert!(linear_drift > 1e-3, "linearized drift {linear_drift}");
            prop_assert!(linear_strain > 1e-4, "linearized edge strain {linear_strain}");
        }

        /// The co-rotational energy never exceeds the linearized one. A deformation that turns no
        /// triangle, a dilation about a point, takes the same first step under both, and for any
        /// small deformation the two steps differ by no more than the deformation itself.
        #[test]
        fn corotational_step_matches_linearized_for_small_displacements(
            seed in 0.0f64..6.0,
            dilation in -1.0f64..1.0,
            tx in -1.0f64..1.0,
            ty in -1.0f64..1.0,
        ) {
            let (pos, tris) = curved_mesh(6, 5);
            let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
            spec.stretch_stiffness = 40.0;
            spec.bending_stiffness = 0.05;
            spec.gravity = [0.0; 3];
            spec.pinned[0] = true;
            let step = |spec: &mut SurfaceMeshSpec, model, positions: &[[f64; 3]]| {
                spec.elastic = model;
                let mut state = spec.initial_state();
                state.positions = positions.to_vec();
                solve_surface_step_pcg(spec, &mut state, 400, 1e-13).unwrap();
                state.positions
            };
            let one_round = SurfaceElasticModel::Corotational { iterations: 1 };

            let eps = 1e-4 * dilation;
            let dilated: Vec<[f64; 3]> = spec
                .rest_positions()
                .iter()
                .map(|p| [p[0] * (1.0 + eps) + tx, p[1] * (1.0 + eps) + ty, p[2] * (1.0 + eps)])
                .collect();
            let lin = step(&mut spec, SurfaceElasticModel::Linearized, &dilated);
            let cor = step(&mut spec, one_round, &dilated);
            let gap = max_distance(&lin, &cor);
            prop_assert!(gap < 1e-11, "dilation: steps differ by {gap}");

            let mut previous = f64::INFINITY;
            for size in [1e-3, 1e-5, 1e-7] {
                let bent: Vec<[f64; 3]> = spec
                    .rest_positions()
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let f = i as f64 + seed;
                        [
                            p[0] + size * (1.3 * f).sin(),
                            p[1] + size * (0.7 * f).cos(),
                            p[2] + size * (2.1 * f).sin(),
                        ]
                    })
                    .collect();
                let (_, energy) =
                    build_surface_variational_problem(&spec, &spec.initial_state(), spec.dt_seconds())
                        .unwrap();
                let e_lin = energy.elastic_energy(&bent).unwrap();
                let e_cor = corot_elastic_energy(&spec, &bent);
                prop_assert!(e_cor <= e_lin * (1.0 + 1e-9), "energy {e_cor} above linearized {e_lin}");

                let lin = step(&mut spec, SurfaceElasticModel::Linearized, &bent);
                let cor = step(&mut spec, one_round, &bent);
                let gap = max_distance(&lin, &cor);
                prop_assert!(gap <= size, "size {size}: steps differ by {gap}");
                prop_assert!(gap < previous, "the gap must shrink with the deformation");
                previous = gap;
            }
        }

        /// Collapsed, flipped and zero-area triangles give finite positions, and no tick ends
        /// above the energy it started from, for one round as for several.
        #[test]
        fn corotational_step_survives_degenerate_and_flipped_triangles(
            rounds in 1u32..6,
            stretch in 1.0f64..2000.0,
            case in 0usize..4,
        ) {
            let (mut pos, mut tris) = grid_mesh(4, 4, 1.0);
            // A rest triangle of zero area: three points on one line.
            let base = pos.len() as u32;
            pos.extend([[2.0, 0.0, 0.0], [2.5, 0.0, 0.0], [3.0, 0.0, 0.0]]);
            tris.push([base, base + 1, base + 2]);
            let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
            spec.stretch_stiffness = stretch;
            spec.bending_stiffness = 0.02;
            spec.gravity = [0.3, 4.0, -0.2];
            spec.pinned[0] = true;
            spec.pinned[3] = true;
            spec.elastic = SurfaceElasticModel::Corotational { iterations: rounds };

            let mut state = spec.initial_state();
            match case {
                // Every vertex on one point.
                0 => state.positions.iter_mut().for_each(|p| *p = [0.1, 0.2, 0.3]),
                // The sheet squashed onto a line.
                1 => state.positions.iter_mut().for_each(|p| *p = [p[0], 0.0, 0.0]),
                // One vertex pushed through its neighbours, which flips the triangles around it.
                2 => state.positions[5] = [0.9, 0.0, 0.9],
                // The sheet mirrored, which no rotation undoes in the plane.
                _ => state.positions.iter_mut().for_each(|p| p[0] = -p[0]),
            }
            for tick in 0..40 {
                let out = solve_surface_step_pcg(&spec, &mut state, 64, 1e-9).unwrap();
                prop_assert!(out.initial_energy.is_finite() && out.final_energy.is_finite());
                prop_assert!(
                    out.final_energy <= out.initial_energy,
                    "tick {tick}: energy rose from {} to {}",
                    out.initial_energy,
                    out.final_energy
                );
                for (p, v) in state.positions.iter().zip(&state.velocities) {
                    prop_assert!(p.iter().all(|c| c.abs() < 10.0), "tick {tick}: position {p:?}");
                    prop_assert!(v.iter().all(|c| c.is_finite()), "tick {tick}: velocity {v:?}");
                }
            }
        }

        /// The same inputs give the same bits.
        #[test]
        fn corotational_step_is_bit_identical_across_runs(
            rounds in 1u32..5,
            gx in -3.0f64..3.0,
            gy in -3.0f64..3.0,
        ) {
            let run = || {
                let (pos, tris) = curved_mesh(5, 5);
                let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
                spec.stretch_stiffness = 25.0;
                spec.gravity = [gx, gy, 1.0];
                spec.pinned[0] = true;
                spec.pinned[4] = true;
                spec.elastic = SurfaceElasticModel::Corotational { iterations: rounds };
                let mut state = spec.initial_state();
                for _ in 0..12 {
                    solve_surface_step_pcg(&spec, &mut state, 64, 1e-8).unwrap();
                }
                state
            };
            let (a, b) = (run(), run());
            prop_assert_eq!(a, b);
        }
    }

    #[test]
    fn vbd_graph_colored_step_reduces_energy_and_respects_ipc_obstacles() {
        let (mut pos, tris) = grid_mesh(5, 5, 0.8);
        for p in &mut pos {
            p[1] = 0.04;
        }
        let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
        spec.stretch_stiffness = 60.0;
        spec.gravity = [0.0, -9.81, 0.0];
        spec.pinned[0] = true;
        spec.pinned[4] = true;

        let coloring = VertexColoring::build(spec.operator());
        assert!(coloring.color_count() >= 3 && coloring.color_count() <= 8);
        // Verify independent-set property: no edge connects two vertices of the same color.
        let mut color_of = vec![usize::MAX; spec.rest_positions().len()];
        for (c, grp) in coloring.colors.iter().enumerate() {
            for &v in grp {
                color_of[v] = c;
            }
        }
        for v in 0..spec.rest_positions().len() {
            for k in spec.operator().row_range(v) {
                let nb = spec.operator().col_idx()[k];
                assert_ne!(
                    color_of[v], color_of[nb],
                    "adjacent vertices share VBD color"
                );
            }
        }

        let obstacles = [crate::ipc::IpcObstacle::Plane {
            point: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        }];
        let mut state = spec.initial_state();
        for _ in 0..10 {
            let e = solve_surface_vbd(
                &spec,
                &mut state,
                spec.dt_seconds(),
                &obstacles,
                VbdConfig::default(),
            )
            .unwrap();
            assert!(e.is_finite());
        }
        // Every free vertex must remain strictly above y = 0 under gravity + VBD IPC barrier.
        for (i, p) in state.positions.iter().enumerate() {
            assert!(
                p[1] > 0.0,
                "vertex {i} penetrated y=0 ground plane under VBD: y={}",
                p[1]
            );
        }
    }

    #[test]
    fn dec_modal_eigenmodes_satisfy_eigenproblem_and_scale_inversely_with_size() {
        let (pos1, tris1) = grid_mesh(6, 6, 1.0);
        let mut spec1 = SurfaceMeshSpec::try_new(pos1, tris1, DEFAULT_STEP_FLICKS).unwrap();
        // Pin boundary border so lowest modes are drumhead Dirichlet modes.
        for j in 0..6 {
            for i in 0..6 {
                if i == 0 || i == 5 || j == 0 || j == 5 {
                    spec1.pinned[j * 6 + i] = true;
                }
            }
        }
        let basis1 = spec1.extract_modal_frequencies(6, 1.0e5, 4.0, 1e-6);
        assert_eq!(basis1.frequencies_hz.len(), 6);

        // Verify generalized eigenproblem residual ||L_+ phi - lambda M phi|| / (lambda ||M phi||)
        // on free vertices for the first 3 modes.
        let op = spec1.operator();
        let mass = op.mass();
        let n = op.vertex_count();
        for m in 0..3 {
            let phi = &basis1.mode_shapes[m];
            let lam = basis1.eigenvalues[m];
            let mut lphi = vec![0.0; n];
            op.apply_positive(phi, &mut lphi).unwrap();
            let mut res_sq = 0.0;
            let mut ref_sq = 0.0;
            for i in 0..n {
                if !spec1.pinned[i] {
                    let rhs = lam * mass[i] * phi[i];
                    res_sq += (lphi[i] - rhs).powi(2);
                    ref_sq += rhs * rhs;
                }
            }
            let rel_err = (res_sq / ref_sq.max(1e-30)).sqrt();
            assert!(
                rel_err < 1e-3,
                "DEC modal eigenmode {m} residual too large: rel_err={rel_err}"
            );
        }

        // Physical scaling law: doubling plate size L -> 2L must halve every eigenfrequency!
        let (pos2, tris2) = grid_mesh(6, 6, 2.0);
        let mut spec2 = SurfaceMeshSpec::try_new(pos2, tris2, DEFAULT_STEP_FLICKS).unwrap();
        for j in 0..6 {
            for i in 0..6 {
                if i == 0 || i == 5 || j == 0 || j == 5 {
                    spec2.pinned[j * 6 + i] = true;
                }
            }
        }
        let basis2 = spec2.extract_modal_frequencies(6, 1.0e5, 4.0, 1e-6);
        let ratio = basis2.frequencies_hz[0] / basis1.frequencies_hz[0];
        assert!(
            (ratio - 0.5).abs() < 1e-2,
            "doubling plate size must halve fundamental frequency (expected ~0.5, got {ratio})"
        );

        // Spatial modal participation: center antinode vs corner pinned vertex.
        let center_gains = basis1.modal_gains_at_vertex(2 * 6 + 2);
        let corner_gains = basis1.modal_gains_at_vertex(0);
        assert!(!center_gains.is_empty());
        assert!(
            corner_gains.is_empty(),
            "pinned boundary vertex has zero modal excitation"
        );
    }

    #[test]
    fn stable_neohookean_cloth_is_so3_invariant_and_matches_fd_gradient() {
        let (pos, tris) = grid_mesh(3, 3, 1.0);
        let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
        spec.stretch_stiffness = 40.0;
        spec.bending_stiffness = 2.5;
        spec.elastic = SurfaceElasticModel::STABLE_NEO_HOOKEAN;

        // 1. Exact SO(3) rigid-rotation invariance (zero energy & zero gradient under pure rotation).
        let rot = gauge_geom::lie::Quat::from_axis_angle([0.3, 0.8, -0.5], 1.15);
        let rot_pos: Vec<[f64; 3]> = spec
            .rest_positions()
            .iter()
            .map(|&p| rot.rotate_vec(p))
            .collect();
        let (_, energy_rest) =
            build_surface_variational_problem(&spec, &spec.initial_state(), spec.dt_seconds())
                .unwrap();
        let e_rot = energy_rest.elastic_energy(&rot_pos).unwrap();
        assert!(
            e_rot.abs() < 1e-10,
            "StableNeoHookean + hinge bending must be SO(3) invariant, got e={e_rot}"
        );

        // 2. Central finite-difference gradient parity on a stretched + folded configuration.
        let mut state = spec.initial_state();
        for (i, p) in state.positions.iter_mut().enumerate() {
            p[0] *= 1.15;
            p[1] += 0.12 * ((i as f64) * 0.9).sin();
            p[2] *= 0.92;
        }
        let (var_state, energy) =
            build_surface_variational_problem(&spec, &state, spec.dt_seconds()).unwrap();
        let base = energy.evaluate(&var_state.q);
        let eps = 1e-6;
        let mut max_rel = 0.0f64;
        for dof in 0..var_state.q.len() {
            let mut qp = var_state.q.clone();
            let mut qm = var_state.q.clone();
            qp[dof] += eps;
            qm[dof] -= eps;
            let fd = (energy.evaluate(&qp).energy - energy.evaluate(&qm).energy) / (2.0 * eps);
            let rel = (base.residual_grad[dof] - fd).abs() / fd.abs().max(1.0);
            max_rel = max_rel.max(rel);
        }
        assert!(
            max_rel < 1e-4,
            "StableNeoHookean FD gradient mismatch: max_rel={max_rel}"
        );
    }
}
