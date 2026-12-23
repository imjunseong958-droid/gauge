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

/// Atom 2: Unified 1D hyperbolic scattering transmission line (TensorAxiom **T, W**) with
/// multi-section tapered impedance, fractional delay, Burgers nonlinear wave steepening, and
/// power-normalized scattering ($\tilde{f} = \sqrt{S}\,f$) promoted from `kerf-sim::acoustics`.
pub type AtomWaveLine = crate::acoustics::WaveLine;

/// R1 Flicks-exact multirate symplectic Dirac coupler types (`240 Hz ↔ 48 kHz`, `N_sub = 200`).
pub use crate::acoustics::multirate::{MultirateClock, MultirateDiracPort, MultirateEnergyAudit};

/// Atom 3: Distributed $k$-cochain field living on a [`kerf_geom::dec::CellComplex`]
/// (TensorAxiom **P, D, E, S, M**), with Galerkin eigenbasis reduction to [`crate::acoustics::ModalField`].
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

    /// Build a 0-cochain field over an unstructured 2D triangle mesh using Layer-0
    /// [`kerf_geom::dec::CellComplex::from_triangle_mesh`] and [`kerf_geom::dec::HodgeStar::from_triangle_mesh`].
    pub fn from_triangle_mesh(
        name: impl Into<String>,
        positions: &[[f64; 3]],
        triangles: &[[u32; 3]],
    ) -> Result<
        (Self, kerf_geom::dec::CellComplex, kerf_geom::dec::HodgeStar),
        kerf_geom::dec::DecError,
    > {
        let complex = kerf_geom::dec::CellComplex::from_triangle_mesh(positions, triangles)?;
        let hodge = kerf_geom::dec::HodgeStar::from_triangle_mesh(&complex, positions, triangles)?;
        let field = Self::zeros(name, CochainGrade::Zero, hodge.star0.clone());
        Ok((field, complex, hodge))
    }

    /// Build a 0-cochain field over a 3D tetrahedral mesh using Layer-0
    /// [`kerf_geom::dec::CellComplex::from_tet_mesh`] and [`kerf_geom::dec::HodgeStar::from_tet_mesh`].
    pub fn from_tet_mesh(
        name: impl Into<String>,
        positions: &[[f64; 3]],
        tets: &[[u32; 4]],
    ) -> Result<
        (Self, kerf_geom::dec::CellComplex, kerf_geom::dec::HodgeStar),
        kerf_geom::dec::DecError,
    > {
        let complex = kerf_geom::dec::CellComplex::from_tet_mesh(positions, tets)?;
        let hodge = kerf_geom::dec::HodgeStar::from_tet_mesh(&complex, positions, tets)?;
        let field = Self::zeros(name, CochainGrade::Zero, hodge.star0.clone());
        Ok((field, complex, hodge))
    }

    /// Reduce this 0-cochain field on `(complex, hodge)` into its Galerkin eigenbasis
    /// [`crate::acoustics::ModalField`] attached to acoustic/mechanical port bindings `(Port, vertex_idx)`.
    pub fn to_modal_field(
        &self,
        complex: &kerf_geom::dec::CellComplex,
        hodge: &kerf_geom::dec::HodgeStar,
        pinned: &[bool],
        port_vertices: &[(crate::acoustics::Port, usize)],
        freq_scale_hz: f64,
        num_modes: usize,
    ) -> Result<crate::acoustics::ModalField, String> {
        let data = crate::acoustics::compile_cochain_to_modal(
            complex,
            hodge,
            pinned,
            freq_scale_hz,
            4.0,
            1.5,
            num_modes,
        )?;
        let k = data.omega.len();
        let ports = port_vertices
            .iter()
            .map(|&(p, v)| {
                let phi = (0..k)
                    .map(|m| data.mode_shapes[m].get(v).copied().unwrap_or(0.0))
                    .collect();
                (p, phi)
            })
            .collect();
        Ok(crate::acoustics::ModalField::new(
            data.omega,
            data.sigma,
            data.airy,
            ports,
            vec![1.0; k],
        ))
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

/// R1 Characteristic Port Impedance $Z_0 = \operatorname{diag}(z_i) \succ 0$ for symplectic
/// unit-free normalization across heterogeneous domains (mechanics `1e3 N`, acoustics `1e-2 Pa`,
/// EM `1e-3 A`, thermal `K`):
/// $$\tilde{e} = Z_0^{-1/2} e, \qquad \tilde{f} = Z_0^{+1/2} f
///   \implies \langle \tilde{e}, \tilde{f} \rangle \equiv \langle e, f \rangle\;\text{[W]}.$$
#[derive(Clone, Debug, PartialEq)]
pub struct PortImpedance {
    pub z0_a: Vec<f64>,
    pub z0_b: Vec<f64>,
}

impl PortImpedance {
    /// Construct from positive diagonal impedance vectors for subsystems A and B.
    pub fn new(z0_a: Vec<f64>, z0_b: Vec<f64>) -> Result<Self, kerf_geom::dec::DecError> {
        if z0_a.is_empty()
            || z0_b.is_empty()
            || !z0_a.iter().all(|&z| z.is_finite() && z > 0.0)
            || !z0_b.iter().all(|&z| z.is_finite() && z > 0.0)
        {
            return Err(kerf_geom::dec::DecError::InvalidSolverInput {
                reason: "PortImpedance requires non-empty strictly positive finite z0_a, z0_b",
            });
        }
        Ok(Self { z0_a, z0_b })
    }

    /// Construct from uniform scalar characteristic impedances `(z0_a, z0_b)` over `(n_a, n_b)` DOFs.
    pub fn uniform(
        n_a: usize,
        z0_a: f64,
        n_b: usize,
        z0_b: f64,
    ) -> Result<Self, kerf_geom::dec::DecError> {
        Self::new(vec![z0_a; n_a], vec![z0_b; n_b])
    }

    /// Derive characteristic impedances directly from diagonal entries of subsystem operators
    /// `(K_a, K_b)`, aligning algebraically with [`crate::accel::DimensionlessOperatorSpec`] whitening.
    pub fn from_operator_diagonals(
        k_a: &CsrMatrix,
        k_b: &CsrMatrix,
    ) -> Result<Self, kerf_geom::dec::DecError> {
        let za: Vec<f64> = k_a
            .diagonal()
            .into_iter()
            .map(|d| if d.is_finite() && d > 1e-18 { d } else { 1.0 })
            .collect();
        let zb: Vec<f64> = k_b
            .diagonal()
            .into_iter()
            .map(|d| if d.is_finite() && d > 1e-18 { d } else { 1.0 })
            .collect();
        Self::new(za, zb)
    }

    /// Symplectic coordinate map $(\tilde{e}, \tilde{f}) = (Z_0^{-1/2} e, Z_0^{+1/2} f)$.
    #[inline]
    pub fn scale_effort(z0: &[f64], e: &[f64]) -> Vec<f64> {
        e.iter().zip(z0).map(|(&ei, &zi)| ei / zi.sqrt()).collect()
    }

    #[inline]
    pub fn scale_flow(z0: &[f64], f: &[f64]) -> Vec<f64> {
        f.iter().zip(z0).map(|(&fi, &zi)| fi * zi.sqrt()).collect()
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

    /// Compute the $Z_0$-whitened dimensionless coupling matrix
    /// $\tilde{B} = Z_{0,b}^{-1/2} B Z_{0,a}^{-1/2}$ (preserving skew symmetry
    /// $\tilde{J}^\top = -\tilde{J}$ and aligning with `DimensionlessOperatorSpec` whitening).
    pub fn scaled_coupling_b(
        &self,
        imp: &PortImpedance,
    ) -> Result<CsrMatrix, kerf_geom::dec::DecError> {
        let nb = self.coupling_b.n_rows;
        let na = self.coupling_b.n_cols;
        if imp.z0_a.len() != na || imp.z0_b.len() != nb {
            return Err(kerf_geom::dec::DecError::InvalidSolverInput {
                reason: "PortImpedance dimensions do not match coupling_b",
            });
        }
        let inv_sqrt_a: Vec<f64> = imp.z0_a.iter().map(|&z| 1.0 / z.sqrt()).collect();
        let inv_sqrt_b: Vec<f64> = imp.z0_b.iter().map(|&z| 1.0 / z.sqrt()).collect();
        let mut vals = Vec::with_capacity(self.coupling_b.vals.len());
        for r in 0..nb {
            let sb = inv_sqrt_b[r];
            for idx in self.coupling_b.row_ptr[r]..self.coupling_b.row_ptr[r + 1] {
                let c = self.coupling_b.col_idx[idx];
                vals.push(sb * self.coupling_b.vals[idx] * inv_sqrt_a[c]);
            }
        }
        Ok(CsrMatrix {
            n_rows: nb,
            n_cols: na,
            row_ptr: self.coupling_b.row_ptr.clone(),
            col_idx: self.coupling_b.col_idx.clone(),
            vals,
        })
    }

    /// Evaluate the $Z_0$-scaled symplectic Dirac port in dimensionless impedance coordinates
    /// $(\tilde{e}_a, \tilde{e}_b) = (Z_{0,a}^{-1/2} e_a, Z_{0,b}^{-1/2} e_b)$ and
    /// $(\tilde{f}_a, \tilde{f}_b) = (Z_{0,a}^{+1/2} f_a, Z_{0,b}^{+1/2} f_b)$ for an impedance-form
    /// interconnection ($e_a = B^\top f_b, e_b = -B f_a \iff \tilde{e}_a = \tilde{B}^\top \tilde{f}_b,
    /// \tilde{e}_b = -\tilde{B} \tilde{f}_a$), returning `(power_residual, physical_vs_scaled_power_err)`.
    pub fn apply_power_conserving_z0(
        &self,
        imp: &PortImpedance,
        f_a: &[f64],
        f_b: &[f64],
        e_a_out: &mut [f64],
        e_b_out: &mut [f64],
    ) -> Result<(f64, f64), kerf_geom::dec::DecError> {
        let b_tilde = self.scaled_coupling_b(imp)?;
        let fa_tilde = PortImpedance::scale_flow(&imp.z0_a, f_a);
        let fb_tilde = PortImpedance::scale_flow(&imp.z0_b, f_b);
        let mut ea_tilde = vec![0.0; self.coupling_b.n_cols];
        let mut eb_tilde = vec![0.0; self.coupling_b.n_rows];
        b_tilde.apply_transpose(&fb_tilde, &mut ea_tilde)?;
        b_tilde.apply(&fa_tilde, &mut eb_tilde)?;
        for eb in &mut eb_tilde {
            *eb = -*eb;
        }
        for i in 0..ea_tilde.len() {
            e_a_out[i] = ea_tilde[i] * imp.z0_a[i].sqrt();
        }
        for j in 0..eb_tilde.len() {
            e_b_out[j] = eb_tilde[j] * imp.z0_b[j].sqrt();
        }
        let p_a_tilde: f64 = ea_tilde.iter().zip(&fa_tilde).map(|(&e, &f)| e * f).sum();
        let p_b_tilde: f64 = eb_tilde.iter().zip(&fb_tilde).map(|(&e, &f)| e * f).sum();
        let p_a_phys: f64 = e_a_out.iter().zip(f_a).map(|(&e, &f)| e * f).sum();
        let p_b_phys: f64 = e_b_out.iter().zip(f_b).map(|(&e, &f)| e * f).sum();
        let power_residual = (p_a_tilde + p_b_tilde).abs();
        let invariance_err = (p_a_tilde - p_a_phys).abs() + (p_b_tilde - p_b_phys).abs();
        Ok((power_residual, invariance_err))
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
    /// `(sub_a, sub_b)` without coupled retraining, automatically applying R1 $Z_0$ symplectic
    /// port impedance normalization ($\tilde{B} = Z_{0,b}^{-1/2} B Z_{0,a}^{-1/2}$) derived from
    /// the subsystem operator diagonals so cross-domain interface SVD is unit-scale invariant.
    pub fn compose_dirac_schur_spd(
        &self,
        op_coupled: &crate::accel::DimensionlessOperatorSpec,
        sub_a: crate::accel::SubsystemDeflation<'_>,
        sub_b: crate::accel::SubsystemDeflation<'_>,
        config: crate::accel::DiracSchurConfig,
    ) -> crate::accel::SimSolveResult<crate::accel::DeflationBasis> {
        let b_eff = if sub_a.op.d_diag.len() == self.coupling_b.n_cols
            && sub_b.op.d_diag.len() == self.coupling_b.n_rows
        {
            let za: Vec<f64> = sub_a
                .op
                .d_diag
                .iter()
                .map(|&d| if d.is_finite() && d > 1e-18 { d } else { 1.0 })
                .collect();
            let zb: Vec<f64> = sub_b
                .op
                .d_diag
                .iter()
                .map(|&d| if d.is_finite() && d > 1e-18 { d } else { 1.0 })
                .collect();
            PortImpedance::new(za, zb)
                .and_then(|imp| self.scaled_coupling_b(&imp))
                .unwrap_or_else(|_| self.coupling_b.clone())
        } else {
            self.coupling_b.clone()
        };
        crate::accel::DeflationBasis::compose_dirac_schur_from_coupling(
            op_coupled, sub_a, sub_b, &b_eff, config,
        )
    }

    /// Zero-shot build a right-deflated [`crate::accel::SkewDiracDeflatedGmres`] solver for the
    /// skew-Dirac system $\begin{pmatrix} A & B^\top \\ -B & C \end{pmatrix}$ using
    /// `self.coupling_b`, standalone subsystem bases `(sub_a, sub_b)`, and R1 [`PortImpedance`]
    /// validation (`from_operator_diagonals` + `scaled_coupling_b`).
    pub fn build_skew_dirac_solver(
        &self,
        k_a: &CsrMatrix,
        sub_a: crate::accel::SubsystemDeflation<'_>,
        k_b: &CsrMatrix,
        sub_b: crate::accel::SubsystemDeflation<'_>,
        config: crate::accel::DiracSchurConfig,
    ) -> crate::accel::SimSolveResult<crate::accel::SkewDiracDeflatedGmres> {
        if k_a.n_rows == self.coupling_b.n_cols && k_b.n_rows == self.coupling_b.n_rows {
            let imp = PortImpedance::from_operator_diagonals(k_a, k_b)
                .map_err(|e| crate::accel::SimSolveError::InvalidInput(e.to_string()))?;
            let b_z0 = self
                .scaled_coupling_b(&imp)
                .map_err(|e| crate::accel::SimSolveError::InvalidInput(e.to_string()))?;
            if !b_z0.vals.iter().all(|v| v.is_finite()) {
                return Err(crate::accel::SimSolveError::InvalidInput(
                    "Z0-scaled skew-Dirac coupling contains non-finite entries".to_owned(),
                ));
            }
        }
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

    #[test]
    fn z0_symplectic_port_scaling_preserves_power_and_slashes_condition_number() {
        // Cross-domain coupled system: mechanics (Z0 ~ 1e3) <-> acoustics/EM (Z0 ~ 1e-3).
        // Raw coupled block diag([1e3, 1e3, 1e-3, 1e-3]) has condition number >= 1e6;
        // Z0-whitened block diag(I) + skew(B_tilde) drops condition number to O(1)!
        let b_mat =
            CsrMatrix::from_triplets(2, 2, &[(0, 0, 0.25), (0, 1, -0.1), (1, 1, 0.3)]).expect("B");
        let port = AtomDiracPort {
            name: "mech_acoust_em".to_owned(),
            subsystem_a: 0,
            subsystem_b: 1,
            coupling_b: b_mat,
        };
        let imp = PortImpedance::new(vec![1.0e3, 2.0e3], vec![1.0e-3, 1.0e-2]).expect("Z0");

        let f_a = [0.42, -0.31];
        let f_b = [1.75, -0.88];
        let mut e_a = [0.0; 2];
        let mut e_b = [0.0; 2];
        let (power_res, inv_err) = port
            .apply_power_conserving_z0(&imp, &f_a, &f_b, &mut e_a, &mut e_b)
            .expect("z0 port");
        assert!(
            power_res < 1e-13,
            "skew power residual must vanish: {power_res}"
        );
        assert!(
            inv_err < 1e-13,
            "symplectic power invariance violated: {inv_err}"
        );

        // Compare condition numbers of symmetric block matrix K_raw vs K_tilde = D^{-1/2} K D^{-1/2}.
        let b_tilde = port.scaled_coupling_b(&imp).expect("B_tilde");
        let diag_raw = [1.0e3f64, 2.0e3, 1.0e-3, 1.0e-2];
        let mut k_raw = [0.0f64; 16];
        let mut k_tilde = [0.0f64; 16];
        for i in 0..4 {
            k_raw[i * 4 + i] = diag_raw[i];
            k_tilde[i * 4 + i] = 1.0;
        }
        // Symmetric SPD coupling perturbation (e.g. K_sym = diag + eps * [0 B^T; B 0]).
        let eps = 0.2;
        for r in 0..2 {
            for idx in port.coupling_b.row_ptr[r]..port.coupling_b.row_ptr[r + 1] {
                let c = port.coupling_b.col_idx[idx];
                let v = eps * port.coupling_b.vals[idx];
                k_raw[(2 + r) * 4 + c] = v;
                k_raw[c * 4 + (2 + r)] = v;
            }
            for idx in b_tilde.row_ptr[r]..b_tilde.row_ptr[r + 1] {
                let c = b_tilde.col_idx[idx];
                let v = eps * b_tilde.vals[idx];
                k_tilde[(2 + r) * 4 + c] = v;
                k_tilde[c * 4 + (2 + r)] = v;
            }
        }
        let (ev_raw, _) = kerf_geom::linalg::symmetric_eigen(&k_raw, 4);
        let (ev_tilde, _) = kerf_geom::linalg::symmetric_eigen(&k_tilde, 4);
        let cond_raw = ev_raw[3] / ev_raw[0].abs().max(1e-15);
        let cond_tilde = ev_tilde[3] / ev_tilde[0].abs().max(1e-15);
        assert!(
            cond_raw > 1.0e5 && cond_tilde < 5.0,
            "Z0 whitening must slash condition number: raw={cond_raw:.3e} vs tilde={cond_tilde:.3e}"
        );
    }

    #[test]
    fn atom_cochain_field_tet_modal_reduction_and_promoted_waveline() {
        let pos = [
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.0, 0.4, 0.0],
            [0.0, 0.0, 0.4],
            [0.4, 0.4, 0.4],
        ];
        let tets = [[0, 1, 2, 3], [1, 2, 3, 4]];
        let (cochain, complex, hodge) =
            AtomCochainField::from_tet_mesh("tet_body", &pos, &tets).expect("tet cochain");
        let pinned = [true, false, false, false, false];
        let modal = cochain
            .to_modal_field(
                &complex,
                &hodge,
                &pinned,
                &[(crate::acoustics::Port::grounded(1), 4)],
                300.0,
                4,
            )
            .expect("tet modal reduction");
        assert!(!modal.omega.is_empty());
        assert!(modal.omega.iter().all(|&w| w.is_finite() && w > 0.0));

        // Promoted AtomWaveLine supports multi-section taper + Burgers steepening.
        let mut wl = AtomWaveLine::tapered(
            crate::acoustics::Port::grounded(1),
            crate::acoustics::Port::grounded(2),
            crate::acoustics::TaperedSpec {
                z_base: 1.0,
                areas: vec![1.0, 1.5, 2.2, 3.0],
                total_delay_samples: 32.0,
                loss_gain: 0.995,
                lp_alpha: 0.1,
                burgers: 0.08,
            },
        );
        wl.prepare();
        wl.commit(0.5, 0.0);
        assert!(wl.z_left() > wl.z_right());
    }
}
