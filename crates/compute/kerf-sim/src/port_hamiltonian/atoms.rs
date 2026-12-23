//! The 5 Universal Exterior-GENERIC Physical Atoms for Industrial Kerf's 4D Spacetime Engine:
//!
//! 1. [`AtomStorage`]: Reversible energy storage $E(x)$ and thermal entropy storage $S(T)$
//!    (mass/inertia, elastic strain energy, permittivity $\star_1^\varepsilon$, permeability
//!    $\star_2^{\mu^{-1}}$, heat capacity $C_{\text{th}}$).
//! 2. [`AtomWaveLine`]: Hyperbolic wave/transport/advection propagation (TensorAxiom **T, W**).
//! 3. [`AtomCochainField`]: Distributed $k$-cochain field $C^k$ ($k \in \{0,1,2,3\}$) bound to a
//!    Layer-0 [`CellComplex`] and [`HodgeStar`] (TensorAxiom **P, D, E, S, M**).
//! 4. [`AtomPortLaw`]: Irreversible convex dissipation $\Psi^*$ (viscosity, Joule resistance,
//!    reaction **R**) and unilateral inequality constraints $C u \ge g$, with an optional
//!    Contact-Thermodynamic thermal entropy port ($\dot{S} = \mathcal{D}/T \ge 0$).
//! 5. [`AtomDiracPort`]: Topological coboundary $d_k$ ($d_{k+1} d_k \equiv 0$) and skew-symmetric
//!    power-conserving interconnections $\begin{pmatrix}0 & B^\top \\ -B & 0\end{pmatrix}$
//!    (including Mayer–Vietoris interface restriction and multi-physics power/heat bridges).

use kerf_geom::dec::{CochainField, CochainGrade, CsrMatrix};

/// Atom 1: Reversible Hamiltonian energy or thermal capacity storage.
#[derive(Clone, Debug, PartialEq)]
pub enum AtomStorage {
    /// Lumped quadratic storage $E(x) = \frac{1}{2} c x^2$ (mass, capacitance, inductance).
    Lumped { capacity: f64, state: f64 },
    /// Distributed $k$-cochain Hodge metric storage $E(x) = \frac{1}{2} \sum_i w_i x_i^2$.
    Distributed {
        grade: CochainGrade,
        weights: Vec<f64>,
        state: Vec<f64>,
    },
    /// Thermal reservoir with heat capacity $C_{\text{th}} > 0$ and absolute temperature $T > 0$ (K),
    /// receiving entropy flow $\dot{S} = \dot{Q} / T \ge 0$ from Contact-Thermodynamic ports.
    ThermalReservoir {
        heat_capacity: Vec<f64>,
        temperature_k: Vec<f64>,
        ambient_k: f64,
    },
}

impl AtomStorage {
    /// Total reversible stored energy $E$.
    pub fn energy(&self) -> f64 {
        match self {
            Self::Lumped { capacity, state } => 0.5 * capacity.max(0.0) * state * state,
            Self::Distributed { weights, state, .. } => {
                0.5 * weights
                    .iter()
                    .zip(state)
                    .map(|(&w, &x)| w.max(0.0) * x * x)
                    .sum::<f64>()
            }
            Self::ThermalReservoir {
                heat_capacity,
                temperature_k,
                ambient_k,
            } => heat_capacity
                .iter()
                .zip(temperature_k)
                .map(|(&c, &t)| c.max(0.0) * (t - *ambient_k))
                .sum(),
        }
    }

    /// Total discrete thermodynamic entropy $S = \sum_i C_i \ln(T_i / T_{\text{amb}})$ for thermal
    /// reservoirs (`0.0` for purely mechanical/electromagnetic reversible storage).
    pub fn entropy(&self) -> f64 {
        match self {
            Self::ThermalReservoir {
                heat_capacity,
                temperature_k,
                ambient_k,
            } => {
                let t0 = ambient_k.max(1e-6);
                heat_capacity
                    .iter()
                    .zip(temperature_k)
                    .map(|(&c, &t)| c.max(0.0) * (t.max(1e-6) / t0).ln())
                    .sum()
            }
            _ => 0.0,
        }
    }
}

/// Atom 2: Hyperbolic 1D transport / waveguide / advection propagator (TensorAxiom **T, W**).
#[derive(Clone, Debug, PartialEq)]
pub struct AtomWaveLine {
    pub impedance: f64,
    pub wave_speed: f64,
    /// Passive per-step attenuation factor in `[0, 1]`.
    pub passivity_gain: f64,
    pub forward_wave: Vec<f64>,
    pub backward_wave: Vec<f64>,
}

impl AtomWaveLine {
    pub fn new(cells: usize, impedance: f64, wave_speed: f64, passivity_gain: f64) -> Self {
        let n = cells.max(1);
        Self {
            impedance: impedance.max(1e-9),
            wave_speed: wave_speed.max(0.0),
            passivity_gain: passivity_gain.clamp(0.0, 1.0),
            forward_wave: vec![0.0; n],
            backward_wave: vec![0.0; n],
        }
    }

    /// Passive wave energy $\frac{1}{2 Z_0} \sum (a_i^2 + b_i^2)$.
    pub fn energy(&self) -> f64 {
        let inv = 0.5 / self.impedance;
        inv * (self.forward_wave.iter().map(|v| v * v).sum::<f64>()
            + self.backward_wave.iter().map(|v| v * v).sum::<f64>())
    }

    /// Advance one passive scattering step with boundary incident waves `(a_left, b_right)`,
    /// returning outgoing waves `(b_left, a_right)`.
    pub fn step(&mut self, a_left: f64, b_right: f64) -> (f64, f64) {
        let n = self.forward_wave.len();
        let a_right = self.passivity_gain * self.forward_wave[n - 1];
        let b_left = self.passivity_gain * self.backward_wave[0];
        for i in (1..n).rev() {
            self.forward_wave[i] = self.passivity_gain * self.forward_wave[i - 1];
        }
        self.forward_wave[0] = a_left;
        for i in 0..(n - 1) {
            self.backward_wave[i] = self.passivity_gain * self.backward_wave[i + 1];
        }
        self.backward_wave[n - 1] = b_right;
        (b_left, a_right)
    }
}

/// Atom 3: Distributed $k$-cochain field living on a [`kerf_geom::dec::CellComplex`]
/// (TensorAxiom **P, D, E, S, M**).
#[derive(Clone, Debug, PartialEq)]
pub struct AtomCochainField {
    pub name: String,
    pub field: CochainField,
    pub hodge_weights: Vec<f64>,
}

impl AtomCochainField {
    pub fn zeros(name: impl Into<String>, grade: CochainGrade, hodge_weights: Vec<f64>) -> Self {
        let len = hodge_weights.len();
        Self {
            name: name.into(),
            field: CochainField::zeros(grade, len),
            hodge_weights,
        }
    }

    /// Discrete Hodge quadratic energy $\frac{1}{2} \langle u, u \rangle_\star$.
    pub fn hodge_energy(&self) -> f64 {
        0.5 * self
            .field
            .inner_product(&self.field, &self.hodge_weights)
            .unwrap_or(0.0)
    }
}

/// Atom 4 kind: Constitutive irreversible dissipation or unilateral inequality constraint.
#[derive(Clone, Debug, PartialEq)]
pub enum AtomPortLawKind {
    /// Linear Ohmic / viscous conductance $f = g \cdot e$ with dissipation $\mathcal{D} = g e^2 \ge 0$.
    LinearConductance { conductance: Vec<f64> },
    /// Convex power-law dissipation $\Psi^*(e) = \frac{c}{p} |e|^p$ ($p > 1$, $c \ge 0$).
    ConvexDissipation { coeff: f64, exponent: f64 },
    /// Unilateral inequality constraint cone $C u \ge g$ (contact / non-penetration).
    UnilateralCone { c_mat: CsrMatrix, gap: Vec<f64> },
}

/// Atom 4: Irreversible dissipation or unilateral constraint with an optional Contact-Thermodynamic
/// entropy port (`thermal_target`) routing dissipated work $\mathcal{D} = \langle e, f \rangle \ge 0$
/// into thermal storage ($\dot{S} = \mathcal{D} / T \ge 0$).
#[derive(Clone, Debug, PartialEq)]
pub struct AtomPortLaw {
    pub kind: AtomPortLawKind,
    /// Optional index of a [`AtomStorage::ThermalReservoir`] receiving dissipated heat $\mathcal{D} \ge 0$.
    pub thermal_target: Option<usize>,
}

impl AtomPortLaw {
    /// Evaluate constitutive flow `f` and guaranteed non-negative dissipation $\mathcal{D} = \langle e, f \rangle \ge 0$
    /// for a given effort vector `e`.
    pub fn eval_dissipation(&self, effort: &[f64]) -> (Vec<f64>, f64) {
        match &self.kind {
            AtomPortLawKind::LinearConductance { conductance } => {
                let mut flow = Vec::with_capacity(effort.len());
                let mut diss = 0.0;
                for (&e, &g) in effort.iter().zip(conductance) {
                    let g_pos = g.max(0.0);
                    let f = g_pos * e;
                    flow.push(f);
                    diss += e * f;
                }
                (flow, diss.max(0.0))
            }
            AtomPortLawKind::ConvexDissipation { coeff, exponent } => {
                let c = coeff.max(0.0);
                let p = exponent.max(1.01);
                let mut flow = Vec::with_capacity(effort.len());
                let mut diss = 0.0;
                for &e in effort {
                    let f = c * e.abs().powf(p - 1.0).copysign(e);
                    flow.push(f);
                    diss += e * f;
                }
                (flow, diss.max(0.0))
            }
            AtomPortLawKind::UnilateralCone { .. } => (vec![0.0; effort.len()], 0.0),
        }
    }

    /// Contact-Thermodynamic entropy production rate $\dot{S} = \sum_i \mathcal{D}_i / T_i \ge 0$.
    pub fn entropy_production(local_diss: &[f64], temperature_k: &[f64]) -> f64 {
        local_diss
            .iter()
            .zip(temperature_k)
            .map(|(&d, &t)| d.max(0.0) / t.max(1e-6))
            .sum()
    }
}

/// Atom 5: Topological coboundary or skew-symmetric power-conserving Dirac interconnection
/// $\begin{pmatrix}0 & B^\top \\ -B & 0\end{pmatrix}$ connecting arbitrary physical domains
/// (including Mayer–Vietoris boundary restrictions $(i_1^*, -i_2^*)$).
#[derive(Clone, Debug, PartialEq)]
pub struct AtomDiracPort {
    pub name: String,
    pub subsystem_a: usize,
    pub subsystem_b: usize,
    /// Coupling matrix $B$ (`dim_b x dim_a`): $f_b = -B e_a$, $f_a = +B^\top e_b$.
    pub coupling_b: CsrMatrix,
}

impl AtomDiracPort {
    /// Apply the skew-symmetric Dirac interconnection $(e_a, e_b) \mapsto (f_a, f_b) = (B^\top e_b, -B e_a)$
    /// and return the exact power balance residual $|\langle e_a, f_a \rangle + \langle e_b, f_b \rangle|$
    /// (identically zero up to FP64 rounding).
    pub fn apply_power_conserving(
        &self,
        e_a: &[f64],
        e_b: &[f64],
        f_a_out: &mut [f64],
        f_b_out: &mut [f64],
    ) -> Result<f64, kerf_geom::dec::DecError> {
        self.coupling_b.apply_transpose(e_b, f_a_out)?;
        self.coupling_b.apply(e_a, f_b_out)?;
        for fb in f_b_out.iter_mut() {
            *fb = -*fb;
        }
        let pa: f64 = e_a.iter().zip(f_a_out.iter()).map(|(&e, &f)| e * f).sum();
        let pb: f64 = e_b.iter().zip(f_b_out.iter()).map(|(&e, &f)| e * f).sum();
        Ok((pa + pb).abs())
    }

    /// Extract the top-`rank` singular triplets `(U_I, Sigma_I, W_I)` of `self.coupling_b`
    /// matrix-free in $O((\text{rank} + \text{oversample}) \cdot \operatorname{nnz}(B))$.
    pub fn extract_interface_svd(
        &self,
        rank: usize,
        oversample: usize,
    ) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>) {
        crate::accel::extract_interface_svd_matrix_free(&self.coupling_b, rank, oversample)
    }

    /// Zero-shot compose an SPD Dirac–Schur [`crate::accel::DeflationBasis`] for a coupled
    /// operator from `self.coupling_b` ($n_B \times n_A$) and standalone subsystem bases
    /// `(sub_a, sub_b)` without coupled retraining.
    pub fn compose_dirac_schur_spd(
        &self,
        op_coupled: &crate::accel::DimensionlessOperatorSpec,
        sub_a: crate::accel::SubsystemDeflation<'_>,
        sub_b: crate::accel::SubsystemDeflation<'_>,
        config: crate::accel::DiracSchurConfig,
    ) -> crate::accel::SimSolveResult<crate::accel::DeflationBasis> {
        crate::accel::DeflationBasis::compose_dirac_schur_from_coupling(
            op_coupled,
            sub_a,
            sub_b,
            &self.coupling_b,
            config,
        )
    }

    /// Zero-shot build a right-deflated [`crate::accel::SkewDiracDeflatedGmres`] solver for the
    /// skew-Dirac system $\begin{pmatrix} A & B^\top \\ -B & C \end{pmatrix}$ using
    /// `self.coupling_b` and standalone subsystem bases `(sub_a, sub_b)`.
    pub fn build_skew_dirac_solver(
        &self,
        k_a: &CsrMatrix,
        sub_a: crate::accel::SubsystemDeflation<'_>,
        k_b: &CsrMatrix,
        sub_b: crate::accel::SubsystemDeflation<'_>,
        config: crate::accel::DiracSchurConfig,
    ) -> crate::accel::SimSolveResult<crate::accel::SkewDiracDeflatedGmres> {
        crate::accel::SkewDiracDeflatedGmres::new(
            k_a.clone(),
            sub_a,
            k_b.clone(),
            sub_b,
            self.coupling_b.clone(),
            config,
        )
    }
}

/// Derive a diagonal SPD spectral lower bound $F \preceq K$ via Gershgorin row margins
/// $s_i = K_{ii} - \sum_{j \ne i} |K_{ij}|$ (exact whenever $\min_i s_i > 0$).
pub(super) fn gershgorin_spd_floor(k_mat: &CsrMatrix, diag_k: &[f64]) -> (Vec<f64>, bool) {
    let n = k_mat.n_rows;
    let mut floor = vec![0.0f64; n];
    let mut min_margin = f64::INFINITY;
    for r in 0..n {
        let mut off_abs = 0.0f64;
        for idx in k_mat.row_ptr[r]..k_mat.row_ptr[r + 1] {
            if k_mat.col_idx[idx] != r {
                off_abs += k_mat.vals[idx].abs();
            }
        }
        let margin = diag_k[r] - off_abs;
        floor[r] = margin;
        min_margin = min_margin.min(margin);
    }
    if min_margin.is_finite() && min_margin > 1e-15 {
        return (floor, true);
    }
    let min_diag = diag_k
        .iter()
        .copied()
        .filter(|d| d.is_finite() && *d > 1e-15)
        .fold(f64::INFINITY, f64::min);
    let fallback = if min_diag.is_finite() {
        (0.1 * min_diag).max(1e-12)
    } else {
        1e-12
    };
    (vec![fallback; n], false)
}

/// Energy-metric alternating half-space projection of `u` onto the unilateral cone $\{v : C v \ge g\}$,
/// shifting only violated active DOFs (safe on `gap[i] == 0` and `gap[i] > 0` without zero-collapse).
pub(super) fn project_feasible_contact(
    c_mat: &CsrMatrix,
    gap: &[f64],
    diag_k: &[f64],
    u: &[f64],
) -> crate::accel::SimSolveResult<Vec<f64>> {
    let m = c_mat.n_rows;
    let mut v = u.to_vec();
    let mut cu = vec![0.0f64; m];
    c_mat
        .apply(&v, &mut cu)
        .map_err(|e| crate::accel::SimSolveError::Backend(e.to_string()))?;
    if cu.iter().zip(gap).all(|(&cui, &gi)| cui >= gi) {
        return Ok(v);
    }
    for _ in 0..32 {
        let mut max_viol = 0.0f64;
        for r in 0..m {
            let (start, end) = (c_mat.row_ptr[r], c_mat.row_ptr[r + 1]);
            let (mut dot, mut denom) = (0.0f64, 0.0f64);
            for idx in start..end {
                let (c, val) = (c_mat.col_idx[idx], c_mat.vals[idx]);
                dot += val * v[c];
                denom += (val * val) / diag_k[c].max(1e-18);
            }
            let viol = gap[r] - dot;
            if viol > 0.0 && denom > 1e-30 {
                max_viol = max_viol.max(viol);
                let step = viol / denom;
                for idx in start..end {
                    let c = c_mat.col_idx[idx];
                    v[c] += step * (c_mat.vals[idx] / diag_k[c].max(1e-18));
                }
            }
        }
        if max_viol <= 1e-13 {
            break;
        }
    }
    c_mat
        .apply(&v, &mut cu)
        .map_err(|e| crate::accel::SimSolveError::Backend(e.to_string()))?;
    let proj_pen = cu
        .iter()
        .zip(gap)
        .map(|(&cui, &gi)| (gi - cui).max(0.0))
        .fold(0.0, f64::max);
    if proj_pen > 1e-10 && gap.iter().all(|&g| g < -1e-12) {
        c_mat
            .apply(u, &mut cu)
            .map_err(|e| crate::accel::SimSolveError::Backend(e.to_string()))?;
        let mut scale = 1.0f64;
        for i in 0..m {
            if cu[i] < gap[i] && cu[i] < -1e-18 {
                scale = scale.min((gap[i] / cu[i]).clamp(0.0, 1.0));
            }
        }
        return Ok(u.iter().map(|&x| x * scale).collect());
    }
    Ok(v)
}

/// Assemble 2D plane-stress CST linear thermo-elasticity (`2 * nx * ny` DOFs `[u_x, u_y]`)
/// with heterogeneous Copper/Silicon `(E, nu, cte)` and thermal eigenstrain load `f_th`.
pub(super) fn assemble_plane_stress_cst_2d(
    dims: (usize, usize),
    spacing: (f64, f64, f64),
    is_copper: &dyn Fn(usize) -> bool,
    delta_t: &[f64],
    mech_free: &[bool],
) -> crate::accel::SimSolveResult<(CsrMatrix, Vec<f64>)> {
    let ((nx, ny), (hx, hy, hz)) = (dims, spacing);
    let n_dof = 2 * nx * ny;
    let area = 0.5 * hx * hy;
    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity((nx - 1) * (ny - 1) * 72);
    let mut f_th = vec![0.0f64; n_dof];
    let tris_spec = [
        (
            [0usize, 1, 3],
            [-1.0 / hx, 1.0 / hx, 0.0],
            [0.0, -1.0 / hy, 1.0 / hy],
        ),
        (
            [0usize, 3, 2],
            [0.0, 1.0 / hx, -1.0 / hx],
            [-1.0 / hy, 0.0, 1.0 / hy],
        ),
    ];
    for j in 0..(ny - 1) {
        for i in 0..(nx - 1) {
            let q = [
                j * nx + i,
                j * nx + i + 1,
                (j + 1) * nx + i,
                (j + 1) * nx + i + 1,
            ];
            for &(loc, gx, gy) in &tris_spec {
                let nodes = [q[loc[0]], q[loc[1]], q[loc[2]]];
                let cu_frac = nodes.iter().filter(|&&v| is_copper(v)).count() as f64 / 3.0;
                let e_mod = 1.6e11 * (1.0 - cu_frac) + 1.2e11 * cu_frac;
                let nu = 0.22 * (1.0 - cu_frac) + 0.34 * cu_frac;
                let cte = 2.6e-6 * (1.0 - cu_frac) + 16.5e-6 * cu_frac;
                let dt_avg = (delta_t[nodes[0]] + delta_t[nodes[1]] + delta_t[nodes[2]]) / 3.0;
                let c = e_mod / (1.0 - nu * nu);
                let g_shear = 0.5 * c * (1.0 - nu);
                let th_stress = hz * area * (e_mod * cte * dt_avg / (1.0 - nu));
                let mut dofs = [0usize; 6];
                let mut b = [[0.0f64; 3]; 6];
                for a in 0..3 {
                    dofs[2 * a] = 2 * nodes[a];
                    dofs[2 * a + 1] = 2 * nodes[a] + 1;
                    b[2 * a] = [gx[a], 0.0, gy[a]];
                    b[2 * a + 1] = [0.0, gy[a], gx[a]];
                    if mech_free[dofs[2 * a]] {
                        f_th[dofs[2 * a]] += th_stress * gx[a];
                    }
                    if mech_free[dofs[2 * a + 1]] {
                        f_th[dofs[2 * a + 1]] += th_stress * gy[a];
                    }
                }
                for p in 0..6 {
                    let db = [
                        c * (b[p][0] + nu * b[p][1]),
                        c * (nu * b[p][0] + b[p][1]),
                        g_shear * b[p][2],
                    ];
                    for qq in 0..6 {
                        let kpq =
                            hz * area * (b[qq][0] * db[0] + b[qq][1] * db[1] + b[qq][2] * db[2]);
                        if kpq != 0.0 {
                            triplets.push((dofs[p], dofs[qq], kpq));
                        }
                    }
                }
            }
        }
    }
    for (d, &free) in mech_free.iter().enumerate() {
        if !free {
            triplets.push((d, d, 1.0));
        }
    }
    let k_mech = CsrMatrix::from_triplets(n_dof, n_dof, &triplets)
        .map_err(|e| crate::accel::SimSolveError::Backend(e.to_string()))?;
    Ok((k_mech, f_th))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{
        assemble_spd_port_hamiltonian, solve_csr_pcg_certified, AxiomMask, BnnDeflatedOperator,
        DeflationBasis, DimensionlessOperatorSpec, DiracSchurConfig, SubsystemDeflation,
    };
    use kerf_geom::dec::{CellComplex, HodgeStar};

    #[test]
    fn atom_dirac_port_composes_spd_and_skew_dirac_solvers_zero_shot() {
        let nx = 8usize;
        let ny = 8usize;
        let c = CellComplex::from_grid_2d(nx, ny, 1.0, 1.0).expect("grid");
        let n = c.n0;
        let hs = HodgeStar::unit(&c);
        let mut free_a = vec![true; n];
        let mut pin_a = vec![0.0; n];
        let mut free_b = vec![true; n];
        let mut pin_b = vec![0.0; n];
        for j in 0..ny {
            free_a[j * nx] = false;
            pin_a[j * nx] = 1.0;
            free_b[j * nx + (nx - 1)] = false;
            pin_b[j * nx + (nx - 1)] = 1.0;
        }
        let k_a = c.assemble_laplacian_0(&hs.star1, Some(&pin_a)).expect("Ka");
        let k_b = c.assemble_laplacian_0(&hs.star1, Some(&pin_b)).expect("Kb");
        let pos: Vec<[f32; 3]> = c
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let op_a = DimensionlessOperatorSpec::from_csr(
            &k_a,
            pos.clone(),
            free_a.clone(),
            0,
            AxiomMask::POISSON,
        )
        .expect("op_a");
        let op_b = DimensionlessOperatorSpec::from_csr(
            &k_b,
            pos.clone(),
            free_b.clone(),
            0,
            AxiomMask::DIFFUSION,
        )
        .expect("op_b");
        let basis_a = DeflationBasis::from_raw_columns(&op_a, &[], &[vec![1.0; n]], 2, 2.0 / 3.0)
            .expect("ba");
        let basis_b = DeflationBasis::from_raw_columns(&op_b, &[], &[vec![1.0; n]], 2, 2.0 / 3.0)
            .expect("bb");

        let mut b_trip = Vec::new();
        let mut ba_trip = Vec::new();
        let mut bb_trip = Vec::new();
        for j in 0..ny {
            b_trip.push((j * nx, j * nx + (nx - 1), 25.0));
            ba_trip.push((j, j * nx + (nx - 1), 1.0));
            bb_trip.push((j, j * nx, 1.0));
        }
        let port = AtomDiracPort {
            name: "interface_bridge".to_owned(),
            subsystem_a: 0,
            subsystem_b: 1,
            coupling_b: CsrMatrix::from_triplets(n, n, &b_trip).expect("B"),
        };

        let (_, sigmas, _) = port.extract_interface_svd(ny, 2);
        assert_eq!(sigmas.len(), ny);

        let k_sym = assemble_spd_port_hamiltonian(
            &k_a,
            &k_b,
            &CsrMatrix::from_triplets(ny, n, &ba_trip).expect("ba"),
            &CsrMatrix::from_triplets(ny, n, &bb_trip).expect("bb"),
            500.0,
        )
        .expect("K_sym");
        let mut free_all = free_a.clone();
        free_all.extend_from_slice(&free_b);
        let mut pos_all = pos.clone();
        pos_all.extend_from_slice(&pos);
        let op_sym = DimensionlessOperatorSpec::from_csr(
            &k_sym,
            pos_all,
            free_all.clone(),
            0,
            AxiomMask::CHIP_PDE,
        )
        .expect("op_sym");

        let sub_a = SubsystemDeflation {
            op: &op_a,
            basis: &basis_a,
        };
        let sub_b = SubsystemDeflation {
            op: &op_b,
            basis: &basis_b,
        };
        let cfg = DiracSchurConfig {
            interface_rank: ny,
            smoother_sweeps: 8,
            oversample: 2,
            ortho_tol: 1e-10,
        };
        let ds_basis = port
            .compose_dirac_schur_spd(&op_sym, sub_a, sub_b, cfg)
            .expect("compose_spd");
        assert!(ds_basis.rank > basis_a.rank + basis_b.rank);

        let bnn = BnnDeflatedOperator::new(&op_sym, &ds_basis, None, true);
        let rhs_sym: Vec<f64> = (0..(2 * n))
            .map(|i| if free_all[i] { 1.0 } else { 0.0 })
            .collect();
        let mut x_sym = vec![0.0; 2 * n];
        let (_, res_sym, _) = solve_csr_pcg_certified(
            &k_sym,
            &rhs_sym,
            &mut x_sym,
            Some(&bnn),
            Some(&free_all),
            1e-9,
            200,
        )
        .expect("pcg");
        assert!(res_sym < 1e-8);

        let skew = port
            .build_skew_dirac_solver(&k_a, sub_a, &k_b, sub_b, cfg)
            .expect("skew solver");
        assert!(skew.is_nonsingular());
        let rhs_a: Vec<f64> = free_a.iter().map(|&f| if f { 1.0 } else { 0.0 }).collect();
        let rhs_b: Vec<f64> = free_b.iter().map(|&f| if f { -0.5 } else { 0.0 }).collect();
        let mut xa = vec![0.0; n];
        let mut xb = vec![0.0; n];
        let sres = skew
            .solve(&rhs_a, &rhs_b, &mut xa, &mut xb, 1e-9, 120)
            .expect("skew solve");
        assert!(sres.converged && sres.rel_res < 1e-8);
    }
}
