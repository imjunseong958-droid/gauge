//! The 5 Universal Exterior-GENERIC Physical Atoms for GAUGE's 4D Spacetime Engine:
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

use gauge_geom::dec::{CochainField, CochainGrade, CsrMatrix};

/// 0D Kirchhoff lumped specializations unified under the 5 universal Exterior-GENERIC atoms.
pub use crate::acoustics::{
    Junction, Port, PortLaw, PortLawKind, Storage, StorageKind, TaperedSpec,
};

/// Atom 1: Reversible Hamiltonian energy or thermal capacity storage.
#[derive(Clone, Debug, PartialEq)]
pub enum AtomStorage {
    /// Lumped quadratic storage $E(x) = \frac{1}{2} c x^2$ (mass, capacitance, inductance).
    Lumped { capacity: f64, state: f64 },
    /// 0D Kirchhoff port-bound lumped capacitive/inductive storage integrated via Implicit Midpoint.
    Kirchhoff(Storage),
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

impl From<Storage> for AtomStorage {
    fn from(s: Storage) -> Self {
        Self::Kirchhoff(s)
    }
}

impl AtomStorage {
    /// Total reversible stored energy $E$.
    pub fn energy(&self) -> f64 {
        match self {
            Self::Lumped { capacity, state } => 0.5 * capacity.max(0.0) * state * state,
            Self::Kirchhoff(s) => s.energy().max(0.0),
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
/// power-normalized scattering ($\tilde{f} = \sqrt{S}\,f$) promoted from `gauge-sim::acoustics`.
pub type AtomWaveLine = crate::acoustics::WaveLine;

/// R1 Flicks-exact multirate symplectic Dirac coupler types (`240 Hz ↔ 48 kHz`, `N_sub = 200`).
pub use crate::acoustics::multirate::{MultirateClock, MultirateDiracPort, MultirateEnergyAudit};

/// Atom 3: Distributed $k$-cochain field living on a [`gauge_geom::dec::CellComplex`]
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
    /// [`gauge_geom::dec::CellComplex::from_triangle_mesh`] and [`gauge_geom::dec::HodgeStar::from_triangle_mesh`].
    pub fn from_triangle_mesh(
        name: impl Into<String>,
        positions: &[[f64; 3]],
        triangles: &[[u32; 3]],
    ) -> Result<
        (
            Self,
            gauge_geom::dec::CellComplex,
            gauge_geom::dec::HodgeStar,
        ),
        gauge_geom::dec::DecError,
    > {
        let complex = gauge_geom::dec::CellComplex::from_triangle_mesh(positions, triangles)?;
        let hodge = gauge_geom::dec::HodgeStar::from_triangle_mesh(&complex, positions, triangles)?;
        let field = Self::zeros(name, CochainGrade::Zero, hodge.star0.clone());
        Ok((field, complex, hodge))
    }

    /// Build a 0-cochain field over a 3D tetrahedral mesh using Layer-0
    /// [`gauge_geom::dec::CellComplex::from_tet_mesh`] and [`gauge_geom::dec::HodgeStar::from_tet_mesh`].
    pub fn from_tet_mesh(
        name: impl Into<String>,
        positions: &[[f64; 3]],
        tets: &[[u32; 4]],
    ) -> Result<
        (
            Self,
            gauge_geom::dec::CellComplex,
            gauge_geom::dec::HodgeStar,
        ),
        gauge_geom::dec::DecError,
    > {
        let complex = gauge_geom::dec::CellComplex::from_tet_mesh(positions, tets)?;
        let hodge = gauge_geom::dec::HodgeStar::from_tet_mesh(&complex, positions, tets)?;
        let field = Self::zeros(name, CochainGrade::Zero, hodge.star0.clone());
        Ok((field, complex, hodge))
    }

    /// Reduce this 0-cochain field on `(complex, hodge)` into its Galerkin eigenbasis
    /// [`crate::acoustics::ModalField`] attached to acoustic/mechanical port bindings `(Port, vertex_idx)`.
    pub fn to_modal_field(
        &self,
        complex: &gauge_geom::dec::CellComplex,
        hodge: &gauge_geom::dec::HodgeStar,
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
    /// 0D Kirchhoff nonlinear/passive constitutive port law (BJT, JFET, Stribeck, Hertz, magnetic, triode, opto).
    Kirchhoff(Box<PortLaw>),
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

impl From<PortLaw> for AtomPortLaw {
    fn from(law: PortLaw) -> Self {
        Self {
            kind: AtomPortLawKind::Kirchhoff(Box::new(law)),
            thermal_target: None,
        }
    }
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
            AtomPortLawKind::Kirchhoff(law) => {
                let dt = 1.0 / (crate::acoustics::AUDIO_RATE as f64);
                let mut flow = Vec::with_capacity(effort.len());
                let mut diss = 0.0;
                for &e in effort {
                    let (f, _) = law.eval_nl(e, dt);
                    flow.push(f);
                    diss += e * f;
                }
                (flow, diss.max(0.0))
            }
        }
    }

    /// Reversible potential energy held in a constitutive contact/magnetic port law (`0.0` for pure dissipation).
    pub fn potential_energy(&self) -> f64 {
        match &self.kind {
            AtomPortLawKind::Kirchhoff(law) => law.potential_energy().max(0.0),
            _ => 0.0,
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
    pub fn new(z0_a: Vec<f64>, z0_b: Vec<f64>) -> Result<Self, gauge_geom::dec::DecError> {
        if z0_a.is_empty()
            || z0_b.is_empty()
            || !z0_a.iter().all(|&z| z.is_finite() && z > 0.0)
            || !z0_b.iter().all(|&z| z.is_finite() && z > 0.0)
        {
            return Err(gauge_geom::dec::DecError::InvalidSolverInput {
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
    ) -> Result<Self, gauge_geom::dec::DecError> {
        Self::new(vec![z0_a; n_a], vec![z0_b; n_b])
    }

    /// Derive characteristic impedances directly from diagonal entries of subsystem operators
    /// `(K_a, K_b)`, aligning algebraically with [`crate::accel::DimensionlessOperatorSpec`] whitening.
    pub fn from_operator_diagonals(
        k_a: &CsrMatrix,
        k_b: &CsrMatrix,
    ) -> Result<Self, gauge_geom::dec::DecError> {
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
    /// Lift a lossless 0D Kirchhoff [`Junction`] (`Transformer`, `Gyrator`, or `OrthogonalScatter`)
    /// into a skew-symmetric power-conserving [`AtomDiracPort`] over `num_nodes` free Kirchhoff nodes.
    pub fn from_kirchhoff_junction(
        name: impl Into<String>,
        num_nodes: usize,
        junction: &Junction,
    ) -> Result<Self, gauge_geom::dec::DecError> {
        let n = num_nodes.max(1);
        let mut triplets: Vec<(usize, usize, f64)> = Vec::new();
        let (n_rows, n_cols) = match junction {
            Junction::Transformer { a, b, ratio } => {
                if a.pos > 0 && a.pos <= n {
                    triplets.push((0, a.pos - 1, 1.0));
                }
                if a.neg > 0 && a.neg <= n {
                    triplets.push((0, a.neg - 1, -1.0));
                }
                if b.pos > 0 && b.pos <= n {
                    triplets.push((0, b.pos - 1, -*ratio));
                }
                if b.neg > 0 && b.neg <= n {
                    triplets.push((0, b.neg - 1, *ratio));
                }
                (1, n)
            }
            Junction::Gyrator { a, b, g } => {
                let inc = |p: Port| -> [(Option<usize>, f64); 2] {
                    [
                        (p.pos.checked_sub(1).filter(|&i| i < n), 1.0),
                        (p.neg.checked_sub(1).filter(|&i| i < n), -1.0),
                    ]
                };
                for (rb, sb) in inc(*b) {
                    for (ca, sa) in inc(*a) {
                        if let (Some(r), Some(c)) = (rb, ca) {
                            triplets.push((r, c, *g * sb * sa));
                        }
                    }
                }
                (n, n)
            }
            Junction::OrthogonalScatter { endpoints } => {
                let k = endpoints.len().max(1);
                for i in 0..k {
                    triplets.push((i, i, 1.0));
                }
                (k, k)
            }
        };
        let coupling_b = CsrMatrix::from_triplets(n_rows, n_cols, &triplets)?;
        Ok(Self {
            name: name.into(),
            subsystem_a: 0,
            subsystem_b: 1,
            coupling_b,
        })
    }

    /// Apply the skew-symmetric Dirac interconnection $(e_a, e_b) \mapsto (f_a, f_b) = (B^\top e_b, -B e_a)$
    /// and return the exact power balance residual $|\langle e_a, f_a \rangle + \langle e_b, f_b \rangle|$
    /// (identically zero up to FP64 rounding).
    pub fn apply_power_conserving(
        &self,
        e_a: &[f64],
        e_b: &[f64],
        f_a_out: &mut [f64],
        f_b_out: &mut [f64],
    ) -> Result<f64, gauge_geom::dec::DecError> {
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
    ) -> Result<CsrMatrix, gauge_geom::dec::DecError> {
        let nb = self.coupling_b.n_rows;
        let na = self.coupling_b.n_cols;
        if imp.z0_a.len() != na || imp.z0_b.len() != nb {
            return Err(gauge_geom::dec::DecError::InvalidSolverInput {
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
    ) -> Result<(f64, f64), gauge_geom::dec::DecError> {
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

/// Output produced by stepping an [`ExergeticPortBox`] over an exact integer `dt_flicks` interval.
#[derive(Clone, Debug, Default)]
pub struct PortBoxStepOutput {
    /// Outgoing power-normalized scattering waves $b = \frac{1}{\sqrt{2}}(\tilde{e} - \tilde{f})$ per port.
    pub outgoing_waves: Vec<f64>,
    /// Radiated 48 kHz interleaved stereo audio samples produced during `dt_flicks`.
    pub stereo_audio: Vec<f32>,
    /// External boundary work $W_{\text{ext}} = \int \langle y, u \rangle\,dt$ injected over `dt_flicks`.
    pub external_work: f64,
    /// Non-negative Contact-Thermodynamic entropy production $\Delta S = \mathcal{D}/T_{\text{amb}} \ge 0$.
    pub entropy_produced: f64,
}

/// Evaluated Flicks-indexed [`gauge_spacetime::physics::ControlAnnotation`] value at a simulation step.
#[derive(Clone, Debug, PartialEq)]
pub enum EvaluatedAnnotation {
    Scalar(f64),
    Vec(Vec<f64>),
    Map(std::collections::BTreeMap<String, f64>),
    /// Evaluated $SE(3)$ pose together with body twist $\mathcal{V} = (\omega, v) \in \mathfrak{se}(3)$.
    Se3 {
        pose: gauge_geom::lie::Se3,
        body_twist: [f64; 6],
    },
}

impl EvaluatedAnnotation {
    /// First scalar channel (or `0.0` if empty/non-numeric).
    pub fn as_scalar(&self) -> f64 {
        match self {
            Self::Scalar(v) => *v,
            Self::Vec(vs) => vs.first().copied().unwrap_or(0.0),
            Self::Map(m) => m.values().next().copied().unwrap_or(0.0),
            Self::Se3 { .. } => 0.0,
        }
    }

    /// Vector view (allocates for `Scalar` / `Map` values).
    pub fn to_vec(&self) -> Vec<f64> {
        match self {
            Self::Scalar(v) => vec![*v],
            Self::Vec(vs) => vs.clone(),
            Self::Map(m) => m.values().copied().collect(),
            Self::Se3 { pose, .. } => vec![
                pose.trans[0],
                pose.trans[1],
                pose.trans[2],
                pose.rot.w,
                pose.rot.x,
                pose.rot.y,
                pose.rot.z,
            ],
        }
    }

    /// Named parameter lookup (falling back to positional index `idx` on `Vec`/`Scalar`).
    pub fn get_field(&self, key: &str, idx: usize) -> Option<f64> {
        match self {
            Self::Map(m) => m.get(key).copied(),
            Self::Vec(vs) => vs.get(idx).copied(),
            Self::Scalar(v) if idx == 0 => Some(*v),
            _ => None,
        }
    }
}

/// Typed boundary excitation delivered to an [`ExergeticPortBox`] port.
#[derive(Clone, Debug)]
pub struct PortExcitation<'a> {
    pub port: &'a str,
    pub eval: EvaluatedAnnotation,
    /// True when `eval` originated from an `AnnotationInterpolation::Impulse` annotation
    /// (already divided by `dt_sec` by `evaluate_annotation_at_flicks`).
    pub is_impulse: bool,
}

/// Universal Exterior-GENERIC Port-Hamiltonian Operad Box (`ExergeticPortBox`) unifying physical
/// domains (instruments, nonlinear circuits, cavities, chips, continua) under bidirectional
/// power-normalized Cayley–Redheffer scattering ports and Flicks-indexed boundary excitations.
pub trait ExergeticPortBox {
    fn id(&self) -> &str;
    /// Instantaneous reversible stored Hamiltonian energy $H \ge 0$.
    fn energy(&self) -> f64;
    /// Accumulated non-decreasing thermodynamic entropy $S \ge 0$.
    fn entropy(&self) -> f64;
    /// Advance this box by `dt_flicks` with incoming scattering waves `a` and typed port excitations.
    fn step_ports(
        &mut self,
        dt_flicks: i64,
        incoming_waves: &[f64],
        excitations: &[PortExcitation<'_>],
    ) -> PortBoxStepOutput;
}

/// Evaluate a Flicks-indexed [`gauge_spacetime::physics::ControlAnnotation`] over the step interval
/// `[t_flicks, t_flicks + dt_flicks)` using exact `Impulse` ($\bar{u}=I_k/\Delta t$), `StepZoh`,
/// `Linear`, Fritsch–Carlson `Pchip`, or Kim–Kim–Shin (1995) `Se3LieSpline` interpolation.
pub fn evaluate_annotation_at_flicks(
    ann: &gauge_spacetime::physics::ControlAnnotation,
    t_flicks: i64,
    dt_flicks: i64,
) -> Option<EvaluatedAnnotation> {
    use gauge_spacetime::physics::{AnnotationInterpolation as Interp, AnnotationValue as Val};
    use gauge_spacetime::time::FLICKS_PER_SECOND;

    let dt_f = dt_flicks.max(1);
    let dt_sec = (dt_f as f64) / (FLICKS_PER_SECOND as f64);

    if ann.interpolation == Interp::Impulse {
        let t_end = t_flicks.saturating_add(dt_f);
        match &ann.value {
            Val::Scalar(v) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end)
                    .then_some(EvaluatedAnnotation::Scalar(*v / dt_sec));
            }
            Val::Vec(vs) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end)
                    .then(|| EvaluatedAnnotation::Vec(vs.iter().map(|&v| v / dt_sec).collect()));
            }
            Val::Map(m) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end).then(|| {
                    EvaluatedAnnotation::Map(
                        m.iter().map(|(k, &v)| (k.clone(), v / dt_sec)).collect(),
                    )
                });
            }
            Val::Curve(pts) => {
                let mut acc: Vec<f64> = Vec::new();
                let mut hit = false;
                for (kt, kv) in pts {
                    if *kt >= t_flicks && *kt < t_end {
                        hit = true;
                        if acc.len() < kv.len() {
                            acc.resize(kv.len(), 0.0);
                        }
                        for (dst, &v) in acc.iter_mut().zip(kv) {
                            *dst += v / dt_sec;
                        }
                    }
                }
                return hit.then_some(EvaluatedAnnotation::Vec(acc));
            }
            Val::Se3Spline(pts) => {
                for (kt, p) in pts {
                    if *kt >= t_flicks && *kt < t_end {
                        return Some(EvaluatedAnnotation::Se3 {
                            pose: *p,
                            body_twist: [0.0; 6],
                        });
                    }
                }
                return None;
            }
        }
    }

    // Active window check for continuous / ZOH annotations.
    if t_flicks < ann.t_flicks {
        return None;
    }
    if let Some(dur) = ann.duration_flicks
        && t_flicks > ann.t_flicks.saturating_add(dur)
    {
        return None;
    }

    match &ann.value {
        Val::Scalar(v) => Some(EvaluatedAnnotation::Scalar(*v)),
        Val::Vec(vs) => Some(EvaluatedAnnotation::Vec(vs.clone())),
        Val::Map(m) => Some(EvaluatedAnnotation::Map(m.clone())),
        Val::Curve(pts) => {
            if pts.is_empty() {
                return None;
            }
            let vals = eval_curve_at(pts, t_flicks, ann.interpolation);
            Some(EvaluatedAnnotation::Vec(vals))
        }
        Val::Se3Spline(pts) => {
            if pts.is_empty() {
                return None;
            }
            let (pose, body_twist) = eval_se3_spline_at(pts, t_flicks, dt_f, ann.interpolation);
            Some(EvaluatedAnnotation::Se3 { pose, body_twist })
        }
    }
}

fn eval_curve_at(
    pts: &[(i64, Vec<f64>)],
    t_flicks: i64,
    interp: gauge_spacetime::physics::AnnotationInterpolation,
) -> Vec<f64> {
    use gauge_spacetime::physics::AnnotationInterpolation as Interp;

    if pts.len() == 1 || t_flicks <= pts[0].0 {
        return pts[0].1.clone();
    }
    let last = pts.len() - 1;
    if t_flicks >= pts[last].0 {
        return pts[last].1.clone();
    }
    let idx = pts
        .partition_point(|(kt, _)| *kt <= t_flicks)
        .saturating_sub(1);
    let k = idx.min(last - 1);
    if interp == Interp::StepZoh || pts[k + 1].0 <= pts[k].0 {
        return pts[k].1.clone();
    }
    let t0 = pts[k].0 as f64;
    let t1 = pts[k + 1].0 as f64;
    let h = t1 - t0;
    let s = ((t_flicks as f64 - t0) / h).clamp(0.0, 1.0);
    let dim = pts[k].1.len().max(pts[k + 1].1.len());
    let get = |i: usize, c: usize| pts[i].1.get(c).copied().unwrap_or(0.0);

    if interp != Interp::Pchip || pts.len() < 2 {
        return (0..dim)
            .map(|c| {
                let y0 = get(k, c);
                let y1 = get(k + 1, c);
                y0 + (y1 - y0) * s
            })
            .collect();
    }

    // Fritsch–Carlson (1980) monotonicity-preserving C^1 PCHIP cubic Hermite interpolation.
    let h00 = (2.0 * s - 3.0) * s * s + 1.0;
    let h10 = ((s - 2.0) * s + 1.0) * s;
    let h01 = (-2.0 * s + 3.0) * s * s;
    let h11 = (s - 1.0) * s * s;

    let sec = |a: usize, b: usize, c: usize| -> (f64, f64) {
        let dt_raw = pts[b].0 - pts[a].0;
        if dt_raw <= 0 {
            return (0.0, 0.0);
        }
        let dt = dt_raw as f64;
        (dt, (get(b, c) - get(a, c)) / dt)
    };

    let slope_at = |i: usize, c: usize| -> f64 {
        if i == 0 {
            let (h0, d0) = sec(0, 1, c);
            if h0 <= 0.0 || pts.len() == 2 {
                return d0;
            }
            let (h1, d1) = sec(1, 2, c);
            if h1 <= 0.0 {
                return d0;
            }
            let m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
            return clamp_pchip_endpoint(m, d0, d1);
        }
        if i == last {
            let (hm1, dm1) = sec(last - 1, last, c);
            if hm1 <= 0.0 || pts.len() == 2 {
                return dm1;
            }
            let (hm2, dm2) = sec(last - 2, last - 1, c);
            if hm2 <= 0.0 {
                return dm1;
            }
            let m = ((2.0 * hm1 + hm2) * dm1 - hm1 * dm2) / (hm1 + hm2);
            return clamp_pchip_endpoint(m, dm1, dm2);
        }
        let (hl, dl) = sec(i - 1, i, c);
        let (hr, dr) = sec(i, i + 1, c);
        if hl <= 0.0 || hr <= 0.0 || dl == 0.0 || dr == 0.0 || dl.signum() != dr.signum() {
            return 0.0;
        }
        let w1 = 2.0 * hr + hl;
        let w2 = hr + 2.0 * hl;
        (w1 + w2) / (w1 / dl + w2 / dr)
    };

    (0..dim)
        .map(|c| {
            let y0 = get(k, c);
            let y1 = get(k + 1, c);
            let m0 = slope_at(k, c);
            let m1 = slope_at(k + 1, c);
            h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1
        })
        .collect()
}

fn clamp_pchip_endpoint(m: f64, d_end: f64, d_adj: f64) -> f64 {
    if d_end == 0.0 || m.signum() != d_end.signum() {
        0.0
    } else if d_end.signum() != d_adj.signum() && m.abs() > 3.0 * d_end.abs() {
        3.0 * d_end
    } else {
        m
    }
}

/// Interpolating $C^1$ Kim–Kim–Shin (1995) cumulative cubic Bézier spline on $SE(3)$ with
/// non-uniform knot-weighted $\mathfrak{se}(3)$ Catmull–Rom tangents and exact body twist
/// $\mathcal{V} = T^{-1}\dot{T}$.
fn eval_se3_spline_at(
    pts: &[(i64, gauge_geom::lie::Se3)],
    t_flicks: i64,
    dt_flicks: i64,
    interp: gauge_spacetime::physics::AnnotationInterpolation,
) -> (gauge_geom::lie::Se3, [f64; 6]) {
    use gauge_geom::lie::{Se3, Twist};
    use gauge_spacetime::physics::AnnotationInterpolation as Interp;
    use gauge_spacetime::time::FLICKS_PER_SECOND;

    let scale_tw = |t: Twist, s: f64| Twist::new(t.omega.map(|x| x * s), t.v.map(|x| x * s));
    let add_tw = |a: Twist, b: Twist| {
        Twist::new(
            [
                a.omega[0] + b.omega[0],
                a.omega[1] + b.omega[1],
                a.omega[2] + b.omega[2],
            ],
            [a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2]],
        )
    };
    let last = pts.len() - 1;
    let seg_vel = |a: usize, b: usize| -> Twist {
        let dt_raw = pts[b].0 - pts[a].0;
        if dt_raw <= 0 {
            return Twist::ZERO;
        }
        scale_tw(
            pts[a].1.inverse().compose(&pts[b].1).log(),
            1.0 / dt_raw as f64,
        )
    };
    let node_vel = |i: usize| -> Twist {
        if pts.len() < 2 {
            return Twist::ZERO;
        }
        if i == 0 {
            return seg_vel(0, 1);
        }
        if i == last {
            return seg_vel(last - 1, last);
        }
        let (dt_l, dt_r) = (
            (pts[i].0 - pts[i - 1].0) as f64,
            (pts[i + 1].0 - pts[i].0) as f64,
        );
        if dt_l <= 0.0 || dt_r <= 0.0 {
            return Twist::ZERO;
        }
        let d = dt_l + dt_r;
        add_tw(
            scale_tw(seg_vel(i - 1, i), dt_r / d),
            scale_tw(seg_vel(i, i + 1), dt_l / d),
        )
    };

    let sample_pose = |tau: f64| -> Se3 {
        if pts.len() == 1 || tau <= pts[0].0 as f64 {
            return pts[0].1;
        }
        if tau >= pts[last].0 as f64 {
            return pts[last].1;
        }
        let mut k = 0usize;
        while k + 1 < last && (pts[k + 1].0 as f64) <= tau {
            k += 1;
        }
        if interp == Interp::StepZoh || pts[k + 1].0 <= pts[k].0 {
            return pts[k].1;
        }
        let dt_seg = (pts[k + 1].0 - pts[k].0) as f64;
        let u = ((tau - pts[k].0 as f64) / dt_seg).clamp(0.0, 1.0);
        let rel = pts[k].1.inverse().compose(&pts[k + 1].1);
        if interp == Interp::Linear || pts.len() == 2 {
            return pts[k].1.compose(&Se3::exp(scale_tw(rel.log(), u)));
        }
        let alpha1 = scale_tw(node_vel(k), dt_seg / 3.0);
        let alpha3 = scale_tw(node_vel(k + 1), dt_seg / 3.0);
        let alpha2 = Se3::exp(scale_tw(alpha1, -1.0))
            .compose(&rel)
            .compose(&Se3::exp(scale_tw(alpha3, -1.0)))
            .log();
        let (u2, u3) = (u * u, u * u * u);
        pts[k]
            .1
            .compose(&Se3::exp(scale_tw(alpha1, 1.0 - (1.0 - u).powi(3))))
            .compose(&Se3::exp(scale_tw(alpha2, 3.0 * u2 - 2.0 * u3)))
            .compose(&Se3::exp(scale_tw(alpha3, u3)))
    };

    let t_f = t_flicks as f64;
    let pose = sample_pose(t_f);
    let h_f = (dt_flicks.max(1) as f64 * 0.25).max(1.0);
    let xi = if t_f + h_f <= pts[last].0 as f64 {
        pose.inverse().compose(&sample_pose(t_f + h_f)).log()
    } else if t_f - h_f >= pts[0].0 as f64 {
        sample_pose(t_f - h_f).inverse().compose(&pose).log()
    } else {
        Twist::ZERO
    };
    let inv_dt = 1.0 / (h_f / FLICKS_PER_SECOND as f64).max(1e-12);
    let body_twist = [
        xi.omega[0] * inv_dt,
        xi.omega[1] * inv_dt,
        xi.omega[2] * inv_dt,
        xi.v[0] * inv_dt,
        xi.v[1] * inv_dt,
        xi.v[2] * inv_dt,
    ];
    (pose, body_twist)
}

/// Decompose a compiled 0D/1D [`crate::acoustics::AtomicNetwork`] into the universal
/// Exterior-GENERIC 5-Atom representation `(storages, port_laws, dirac_ports)`.
pub fn decompose_atomic_network(
    net: &crate::acoustics::AtomicNetwork,
) -> (Vec<AtomStorage>, Vec<AtomPortLaw>, Vec<AtomDiracPort>) {
    let storages = net
        .storages
        .iter()
        .cloned()
        .map(AtomStorage::from)
        .collect();
    let port_laws = net
        .port_laws
        .iter()
        .cloned()
        .map(AtomPortLaw::from)
        .collect();
    let free_nodes = net.num_nodes.saturating_sub(1).max(1);
    let dirac_ports = net
        .junctions
        .iter()
        .enumerate()
        .filter_map(|(i, j)| {
            AtomDiracPort::from_kirchhoff_junction(format!("junction_{i}"), free_nodes, j).ok()
        })
        .collect();
    (storages, port_laws, dirac_ports)
}

/// Compute stored Hamiltonian energy of a 5-Atom [`crate::acoustics::AtomicNetwork`].
fn atomic_network_energy(net: &crate::acoustics::AtomicNetwork) -> f64 {
    let mut e: f64 = net
        .storages
        .iter()
        .map(|s| AtomStorage::Kirchhoff(s.clone()).energy())
        .sum();
    e += net
        .port_laws
        .iter()
        .map(|pl| pl.potential_energy().max(0.0))
        .sum::<f64>();
    for m in &net.modals {
        for k in 0..m.omega.len() {
            let wk = m.omega[k] * m.omega_scale;
            e += 0.5 * (m.v[k] * m.v[k] + wk * wk * m.q[k] * m.q[k]);
        }
    }
    e.max(0.0)
}

/// Baseline snapshot of mutable control parameters on an [`crate::acoustics::AtomicNetwork`] so
/// per-step annotations and scattering waves reset cleanly when expired and never accumulate DC.
#[derive(Clone, Debug, Default)]
struct BaseAtomicControls {
    flow_sources: Vec<(usize, f64)>,
    stribeck: Vec<(usize, f64, f64)>,
    bernoulli: Vec<(usize, f64, f64)>,
    jfet_ctrl: Vec<(usize, f64)>,
    modal_omega_scale: Vec<f64>,
    modal_port_weights: Vec<Vec<Vec<f64>>>,
    modal_sigma: Vec<Vec<f64>>,
}

impl BaseAtomicControls {
    fn capture(net: &crate::acoustics::AtomicNetwork) -> Self {
        use crate::acoustics::PortLawKind as K;
        let mut out = Self::default();
        for (i, pl) in net.port_laws.iter().enumerate() {
            match pl.kind {
                K::FlowSource { value } => out.flow_sources.push((i, value)),
                K::StribeckFriction {
                    v_bow, f_normal, ..
                } => out.stribeck.push((i, v_bow, f_normal)),
                K::BernoulliValve {
                    p_supply, y_mod, ..
                } => out.bernoulli.push((i, p_supply, y_mod)),
                K::JfetChannel { ctrl, .. } => out.jfet_ctrl.push((i, ctrl)),
                _ => {}
            }
        }
        for m in &net.modals {
            out.modal_omega_scale.push(m.omega_scale);
            out.modal_port_weights
                .push(m.ports.iter().map(|(_, w)| w.clone()).collect());
            out.modal_sigma.push(m.sigma.clone());
        }
        out
    }

    fn restore(&self, net: &mut crate::acoustics::AtomicNetwork) {
        use crate::acoustics::PortLawKind as K;
        for &(i, v) in &self.flow_sources {
            if let Some(pl) = net.port_laws.get_mut(i)
                && let K::FlowSource { value } = &mut pl.kind
            {
                *value = v;
            }
        }
        for &(i, vb, fnm) in &self.stribeck {
            if let Some(pl) = net.port_laws.get_mut(i)
                && let K::StribeckFriction {
                    v_bow, f_normal, ..
                } = &mut pl.kind
            {
                (*v_bow, *f_normal) = (vb, fnm);
            }
        }
        for &(i, ps, ym) in &self.bernoulli {
            if let Some(pl) = net.port_laws.get_mut(i)
                && let K::BernoulliValve {
                    p_supply, y_mod, ..
                } = &mut pl.kind
            {
                (*p_supply, *y_mod) = (ps, ym);
            }
        }
        for &(i, c) in &self.jfet_ctrl {
            if let Some(pl) = net.port_laws.get_mut(i)
                && let K::JfetChannel { ctrl, .. } = &mut pl.kind
            {
                *ctrl = c;
            }
        }
        for (mi, m) in net.modals.iter_mut().enumerate() {
            if let Some(&ws) = self.modal_omega_scale.get(mi) {
                m.omega_scale = ws;
            }
            if let Some(pw) = self.modal_port_weights.get(mi) {
                for ((_, dst), src) in m.ports.iter_mut().zip(pw) {
                    if dst.len() == src.len() {
                        dst.copy_from_slice(src);
                    }
                }
            }
            if let Some(sig) = self.modal_sigma.get(mi)
                && m.sigma.len() == sig.len()
            {
                m.sigma.copy_from_slice(sig);
            }
        }
    }
}

/// Apply typed [`PortExcitation`] controls on top of restored baseline controls (supporting
/// multi-annotation superposition and step-rate-invariant `Impulse` scaling).
fn apply_excitations_to_atomic_net(
    net: &mut crate::acoustics::AtomicNetwork,
    base: &BaseAtomicControls,
    excitations: &[PortExcitation<'_>],
    incoming_wave: f64,
    z0: f64,
    dt_sec: f64,
) -> f64 {
    use crate::acoustics::PortLawKind as K;

    base.restore(net);
    let mut drive_effort = 0.0f64;
    let add_flow = |net: &mut crate::acoustics::AtomicNetwork, delta: f64| -> bool {
        if let Some(pl) = net
            .port_laws
            .iter_mut()
            .find(|p| matches!(p.kind, K::FlowSource { .. }))
            && let K::FlowSource { value } = &mut pl.kind
        {
            *value += delta;
            return true;
        }
        false
    };
    if incoming_wave.is_finite() && incoming_wave.abs() > 1e-12 {
        let i_in = (2.0 / z0.max(1e-6)).sqrt() * incoming_wave;
        drive_effort += i_in.abs();
        if !add_flow(net, i_in)
            && let Some(m) = net.modals.first_mut()
            && !m.v.is_empty()
        {
            m.v[0] += i_in * 0.1;
        }
    }
    let (mut bow_count, mut bow_v_sum, mut bow_f_sum, mut bow_x_opt) = (0usize, 0.0, 0.0, None);

    for ex in excitations {
        match ex.port {
            "bow_contact" | "bow" => {
                let v_bow = ex
                    .eval
                    .get_field("v_bow", 0)
                    .or_else(|| ex.eval.get_field("bow_vel", 0))
                    .unwrap_or(0.35);
                let f_norm = ex
                    .eval
                    .get_field("f_n", 1)
                    .or_else(|| ex.eval.get_field("bow_force", 1))
                    .unwrap_or(0.6);
                let x_pos = ex
                    .eval
                    .get_field("x", 2)
                    .or_else(|| ex.eval.get_field("bow_pos", 2));
                drive_effort += (v_bow * f_norm).abs();
                bow_count += 1;
                bow_v_sum += v_bow;
                bow_f_sum += f_norm;
                if let Some(xp) = x_pos.filter(|v| v.is_finite()) {
                    bow_x_opt = Some(xp.clamp(0.01, 0.99));
                }
            }
            "hammer" | "strike" | "impulse" => {
                let raw = ex
                    .eval
                    .get_field("velocity", 0)
                    .or_else(|| ex.eval.get_field("impulse", 0))
                    .unwrap_or_else(|| ex.eval.as_scalar());
                let vel = if ex.is_impulse { raw * dt_sec } else { raw };
                drive_effort += vel.abs();
                if let Some(s) = net.storages.first_mut() {
                    s.e_prev += vel;
                }
                if let Some(m) = net.modals.first_mut() {
                    for (k, vk) in m.v.iter_mut().enumerate() {
                        *vk += vel * 0.25 / (1.0 + 0.5 * k as f64);
                    }
                }
            }
            "breath" | "valve" => {
                let p_sup = ex
                    .eval
                    .get_field("pressure", 0)
                    .or_else(|| ex.eval.get_field("p", 0))
                    .unwrap_or_else(|| ex.eval.as_scalar());
                let y_mod = ex.eval.get_field("embouchure", 1).unwrap_or(0.0);
                drive_effort += p_sup.abs();
                for pl in &mut net.port_laws {
                    if let K::BernoulliValve {
                        p_supply,
                        y_mod: ym,
                        ..
                    } = &mut pl.kind
                    {
                        *p_supply += p_sup;
                        *ym += y_mod;
                    }
                }
            }
            "v_in" | "cv" | "audio_in" | "flow" | "current" => {
                let v_pitch = ex.eval.get_field("v_pitch", usize::MAX);
                let v_cutoff = ex
                    .eval
                    .get_field("v_cutoff", usize::MAX)
                    .or_else(|| ex.eval.get_field("cutoff", usize::MAX));
                if let Some(vp) = v_pitch.filter(|v| v.is_finite()) {
                    let ratio = 2.0_f64.powf(vp.clamp(-4.0, 4.0));
                    for m in &mut net.modals {
                        m.omega_scale = (m.omega_scale * ratio).clamp(0.05, 16.0);
                    }
                    drive_effort += vp.abs() * 0.25;
                }
                if let Some(vc) = v_cutoff.filter(|v| v.is_finite()) {
                    let mut hit = false;
                    for pl in &mut net.port_laws {
                        if let K::JfetChannel { ctrl, .. } = &mut pl.kind {
                            *ctrl += vc;
                            hit = true;
                        }
                    }
                    if !hit {
                        let scale = (1.0 / (0.25 + vc.abs())).clamp(0.15, 4.0);
                        for m in &mut net.modals {
                            for sig in &mut m.sigma {
                                *sig = (*sig * scale).clamp(0.25, 400.0);
                            }
                        }
                    }
                    drive_effort += vc.abs() * 0.25;
                }
                let explicit = ex
                    .eval
                    .get_field("v_in", usize::MAX)
                    .or_else(|| ex.eval.get_field("value", usize::MAX))
                    .or_else(|| ex.eval.get_field("current", usize::MAX))
                    .or_else(|| ex.eval.get_field("v", usize::MAX));
                let val_opt = explicit.or_else(|| {
                    if v_pitch.is_some() || v_cutoff.is_some() {
                        Some(
                            0.5 * v_cutoff
                                .unwrap_or(0.0)
                                .abs()
                                .max(v_pitch.unwrap_or(0.0).abs())
                                .clamp(0.1, 4.0),
                        )
                    } else {
                        Some(ex.eval.as_scalar())
                    }
                });
                if let Some(val) = val_opt.filter(|v| v.is_finite()) {
                    drive_effort += val.abs();
                    if !add_flow(net, val)
                        && let Some(s) = net.storages.first_mut()
                    {
                        s.e_prev += val * 0.05;
                    }
                }
            }
            "ctrl" | "jfet_ctrl" | "cutoff" => {
                let c = ex
                    .eval
                    .get_field("v_cutoff", 0)
                    .or_else(|| ex.eval.get_field("cutoff", 0))
                    .unwrap_or_else(|| ex.eval.as_scalar());
                drive_effort += c.abs() * 0.1;
                for pl in &mut net.port_laws {
                    if let K::JfetChannel { ctrl, .. } = &mut pl.kind {
                        *ctrl += c;
                    }
                }
            }
            "pitch_ratio" | "pitch" => {
                let r = ex
                    .eval
                    .get_field("pitch_ratio", 0)
                    .or_else(|| ex.eval.get_field("v_pitch", 0).map(|vp| 2.0_f64.powf(vp)))
                    .unwrap_or_else(|| ex.eval.as_scalar())
                    .clamp(0.05, 16.0);
                for m in &mut net.modals {
                    m.omega_scale = (m.omega_scale * r).clamp(0.05, 16.0);
                }
            }
            _ => {
                let v = ex.eval.as_scalar();
                drive_effort += v.abs();
                let _ = add_flow(net, v);
            }
        }
    }

    if bow_count > 0 {
        let (v_bow, f_norm) = (bow_v_sum / bow_count as f64, bow_f_sum);
        if let Some(x_bow) = bow_x_opt {
            for m in &mut net.modals {
                for (_, weights) in &mut m.ports {
                    for (k, w) in weights.iter_mut().enumerate() {
                        *w *= (std::f64::consts::PI * (k as f64 + 1.0) * x_bow).sin();
                    }
                }
            }
        }
        let mut hit_bow = false;
        for pl in &mut net.port_laws {
            if let K::StribeckFriction {
                v_bow: vb,
                f_normal: fnm,
                ..
            } = &mut pl.kind
            {
                (*vb, *fnm, hit_bow) = (v_bow, f_norm, true);
            }
        }
        if !hit_bow {
            let eff = f_norm * v_bow;
            if !add_flow(net, eff)
                && let Some(m) = net.modals.first_mut()
            {
                for (k, vk) in m.v.iter_mut().enumerate() {
                    let shape = bow_x_opt
                        .map_or(1.0, |x| (std::f64::consts::PI * (k as f64 + 1.0) * x).sin());
                    *vk += eff * 0.5 * shape / (1.0 + k as f64);
                }
            }
        }
    }
    drive_effort
}

fn default_resonant_body_spec(material: &str) -> crate::acoustics::AtomicGraphSpec {
    use crate::acoustics::{
        AtomicGraphSpec, MeshSourceSpec, ModalFieldSpec, OutputTapSpec, PortLawSpec, PortSpec,
        StorageSpec,
    };
    let (f0, decay) = match material.to_ascii_lowercase().as_str() {
        "wood" | "cello" | "violin" | "guitar" => (196.0, 2.5),
        "glass" | "ceramic" => (520.0, 1.4),
        "membrane" | "drum" => (110.0, 5.5),
        "concrete" | "stone" => (160.0, 9.0),
        _ => (310.0, 2.0),
    };
    let p1 = PortSpec { pos: 1, neg: 0 };
    AtomicGraphSpec {
        num_nodes: 2,
        oversample: 1,
        storages: vec![StorageSpec::Capacitive {
            port: p1,
            c: 1e-3,
            initial_e: 0.0,
        }],
        wavelines: Vec::new(),
        modals: vec![ModalFieldSpec {
            source: MeshSourceSpec::RawModes {
                freqs_hz: vec![f0, f0 * 2.01, f0 * 3.03, f0 * 4.18, f0 * 5.42],
                sigmas: vec![decay, decay * 1.4, decay * 2.0, decay * 2.8, decay * 3.8],
                ports: vec![(p1, vec![1.0, 0.85, 0.65, 0.45, 0.30])],
                readout: vec![1.0, 0.8, 0.6, 0.4, 0.25],
            },
            mics: None,
            rmt_tail: None,
            spr_radiation: None,
            pseudospectral_qav: None,
            initial_v: Vec::new(),
        }],
        port_laws: vec![
            PortLawSpec::LinearConductance {
                port: p1,
                g: 1e-3,
                seed: 1,
            },
            PortLawSpec::FlowSource {
                port: p1,
                value: 0.0,
                seed: 1,
            },
        ],
        junctions: Vec::new(),
        outputs: vec![OutputTapSpec::ModalMono {
            modal_id: 0,
            gain_l: 0.7,
            gain_r: 0.7,
        }],
        events: Vec::new(),
        curves: Vec::new(),
        output_gain: 1.0,
        soft_clip: true,
    }
}

fn default_circuit_spec() -> crate::acoustics::AtomicGraphSpec {
    use crate::acoustics::{AtomicGraphSpec, OutputTapSpec, PortLawSpec, PortSpec, StorageSpec};
    let p1 = PortSpec { pos: 1, neg: 0 };
    AtomicGraphSpec {
        num_nodes: 2,
        oversample: 1,
        storages: vec![StorageSpec::Capacitive {
            port: p1,
            c: 1e-4,
            initial_e: 0.0,
        }],
        wavelines: Vec::new(),
        modals: Vec::new(),
        port_laws: vec![
            PortLawSpec::LinearConductance {
                port: p1,
                g: 0.2,
                seed: 1,
            },
            PortLawSpec::TanhJunction {
                port: p1,
                i_sat: 0.5,
                v_t: 0.25,
                bias: 0.0,
                asym: 0.0,
                adaa: false,
                seed: 1,
            },
            PortLawSpec::FlowSource {
                port: p1,
                value: 0.0,
                seed: 1,
            },
        ],
        junctions: Vec::new(),
        outputs: vec![OutputTapSpec::NodeEffort {
            node: 1,
            gain_l: 0.7,
            gain_r: 0.7,
        }],
        events: Vec::new(),
        curves: Vec::new(),
        output_gain: 1.0,
        soft_clip: true,
    }
}

const MAX_EPISODE_STEREO_SAMPLES: usize = 48_000 * 2 * 60;

fn recent_stereo_slice<'a>(episode: &'a [f32], last: &'a [f32], num_samples: usize) -> &'a [f32] {
    let src = if !episode.is_empty() { episode } else { last };
    &src[src.len().saturating_sub(num_samples * 2)..]
}

fn compile_atomic_box_graph(
    spec: Option<&crate::acoustics::AtomicGraphSpec>,
    fallback: impl FnOnce() -> crate::acoustics::AtomicGraphSpec,
) -> Result<(crate::acoustics::CompiledAtomicGraph, BaseAtomicControls), String> {
    let owned;
    let active = match spec {
        Some(s)
            if !(s.storages.is_empty()
                && s.modals.is_empty()
                && s.wavelines.is_empty()
                && s.port_laws.is_empty()) =>
        {
            s
        }
        _ => {
            owned = fallback();
            &owned
        }
    };
    let graph = crate::acoustics::CompiledAtomicGraph::compile(active)?;
    let base = BaseAtomicControls::capture(&graph.net);
    Ok((graph, base))
}

struct AtomicBoxMut<'a> {
    graph: &'a mut crate::acoustics::CompiledAtomicGraph,
    base: &'a BaseAtomicControls,
    z0: f64,
    ambient_k: f64,
    entropy: &'a mut f64,
    last_stereo: &'a mut Vec<f32>,
    episode_stereo: &'a mut Vec<f32>,
    last_waves: &'a mut Vec<f64>,
    last_rms: &'a mut f64,
    flicks_rem: &'a mut i64,
}

fn step_atomic_box_ports(
    b: AtomicBoxMut<'_>,
    dt_flicks: i64,
    incoming_waves: &[f64],
    excitations: &[PortExcitation<'_>],
) -> PortBoxStepOutput {
    use gauge_spacetime::time::FLICKS_PER_SECOND;
    let a_in: f64 = incoming_waves.iter().copied().sum();
    let e_before = atomic_network_energy(&b.graph.net);
    let dt_sec = (dt_flicks.max(1) as f64) / (FLICKS_PER_SECOND as f64);
    let drive =
        apply_excitations_to_atomic_net(&mut b.graph.net, b.base, excitations, a_in, b.z0, dt_sec);
    let num = (dt_flicks.max(1) as i128) * 48_000 + (*b.flicks_rem as i128);
    let n_samples = (num / FLICKS_PER_SECOND as i128).max(1) as usize;
    *b.flicks_rem = (num % FLICKS_PER_SECOND as i128) as i64;
    let mut stereo = vec![0.0f32; n_samples * 2];
    b.graph.render_block(n_samples, &mut stereo);
    let sum_sq: f64 = stereo.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let rms = (sum_sq / (stereo.len().max(1) as f64)).sqrt();
    let mean_mono: f64 = stereo
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[l, r]| 0.5 * (f64::from(l) + f64::from(r)))
        .sum::<f64>()
        / (n_samples.max(1) as f64);
    let e_after = atomic_network_energy(&b.graph.net);
    let ext_work = drive * rms * dt_sec;
    let ds = (e_before + ext_work - e_after).max(0.0) / b.ambient_k.max(1.0);
    *b.entropy += ds;
    *b.last_rms = rms;
    *b.last_stereo = stereo.clone();
    b.episode_stereo.extend_from_slice(&stereo);
    if b.episode_stereo.len() > MAX_EPISODE_STEREO_SAMPLES {
        let excess = b.episode_stereo.len() - MAX_EPISODE_STEREO_SAMPLES;
        b.episode_stereo.drain(..(excess & !1));
    }
    let v_out = if mean_mono.abs() > 1e-9 {
        mean_mono.signum() * rms
    } else {
        stereo.last().copied().map(f64::from).unwrap_or(0.0)
    };
    let b_out = (a_in - (2.0 / b.z0.max(1e-6)).sqrt() * v_out)
        .clamp(-(a_in.abs() + rms + 1.0), a_in.abs() + rms + 1.0);
    *b.last_waves = vec![b_out];
    PortBoxStepOutput {
        outgoing_waves: vec![b_out],
        stereo_audio: stereo,
        external_work: ext_work,
        entropy_produced: ds,
    }
}

/// 5-Atom Exterior-GENERIC sounding body box (`PhysicsDomainSpec::AcousticBody`).
#[derive(Clone, Debug)]
pub struct AtomicAcousticBox {
    pub id: String,
    pub pose: gauge_geom::lie::Se3,
    pub material: String,
    pub graph: crate::acoustics::CompiledAtomicGraph,
    pub z0_impedance: f64,
    pub ambient_k: f64,
    pub accumulated_entropy: f64,
    pub last_stereo: Vec<f32>,
    pub episode_stereo: Vec<f32>,
    pub last_outgoing_waves: Vec<f64>,
    pub last_rms: f64,
    flicks_rem: i64,
    base_controls: BaseAtomicControls,
}

impl AtomicAcousticBox {
    pub fn from_spec(
        id: impl Into<String>,
        pose: gauge_geom::lie::Se3,
        material: impl Into<String>,
        spec: Option<&crate::acoustics::AtomicGraphSpec>,
    ) -> Result<Self, String> {
        let material = material.into();
        let (graph, base_controls) =
            compile_atomic_box_graph(spec, || default_resonant_body_spec(&material))?;
        Ok(Self {
            id: id.into(),
            pose,
            material,
            graph,
            z0_impedance: 413.0,
            ambient_k: 293.15,
            accumulated_entropy: 0.0,
            last_stereo: Vec::new(),
            episode_stereo: Vec::new(),
            last_outgoing_waves: vec![0.0],
            last_rms: 0.0,
            flicks_rem: 0,
            base_controls,
        })
    }

    pub fn recent_stereo(&self, num_samples: usize) -> &[f32] {
        recent_stereo_slice(&self.episode_stereo, &self.last_stereo, num_samples)
    }
}

impl ExergeticPortBox for AtomicAcousticBox {
    fn id(&self) -> &str {
        &self.id
    }
    fn energy(&self) -> f64 {
        atomic_network_energy(&self.graph.net)
    }
    fn entropy(&self) -> f64 {
        self.accumulated_entropy
    }
    fn step_ports(
        &mut self,
        dt_flicks: i64,
        incoming_waves: &[f64],
        excitations: &[PortExcitation<'_>],
    ) -> PortBoxStepOutput {
        let b = AtomicBoxMut {
            graph: &mut self.graph,
            base: &self.base_controls,
            z0: self.z0_impedance,
            ambient_k: self.ambient_k,
            entropy: &mut self.accumulated_entropy,
            last_stereo: &mut self.last_stereo,
            episode_stereo: &mut self.episode_stereo,
            last_waves: &mut self.last_outgoing_waves,
            last_rms: &mut self.last_rms,
            flicks_rem: &mut self.flicks_rem,
        };
        step_atomic_box_ports(b, dt_flicks, incoming_waves, excitations)
    }
}

/// 5-Atom Exterior-GENERIC nonlinear analog circuit box (`PhysicsDomainSpec::AnalogCircuit`).
#[derive(Clone, Debug)]
pub struct AtomicCircuitBox {
    pub id: String,
    pub pose: gauge_geom::lie::Se3,
    pub graph: crate::acoustics::CompiledAtomicGraph,
    pub z0_impedance: f64,
    pub ambient_k: f64,
    pub accumulated_entropy: f64,
    pub last_stereo: Vec<f32>,
    pub episode_stereo: Vec<f32>,
    pub last_outgoing_waves: Vec<f64>,
    pub last_rms: f64,
    flicks_rem: i64,
    base_controls: BaseAtomicControls,
}

impl AtomicCircuitBox {
    pub fn from_spec(
        id: impl Into<String>,
        pose: gauge_geom::lie::Se3,
        spec: Option<&crate::acoustics::AtomicGraphSpec>,
    ) -> Result<Self, String> {
        let (graph, base_controls) = compile_atomic_box_graph(spec, default_circuit_spec)?;
        Ok(Self {
            id: id.into(),
            pose,
            graph,
            z0_impedance: 50.0,
            ambient_k: 293.15,
            accumulated_entropy: 0.0,
            last_stereo: Vec::new(),
            episode_stereo: Vec::new(),
            last_outgoing_waves: vec![0.0],
            last_rms: 0.0,
            flicks_rem: 0,
            base_controls,
        })
    }

    pub fn recent_stereo(&self, num_samples: usize) -> &[f32] {
        recent_stereo_slice(&self.episode_stereo, &self.last_stereo, num_samples)
    }
}

impl ExergeticPortBox for AtomicCircuitBox {
    fn id(&self) -> &str {
        &self.id
    }
    fn energy(&self) -> f64 {
        atomic_network_energy(&self.graph.net)
    }
    fn entropy(&self) -> f64 {
        self.accumulated_entropy
    }
    fn step_ports(
        &mut self,
        dt_flicks: i64,
        incoming_waves: &[f64],
        excitations: &[PortExcitation<'_>],
    ) -> PortBoxStepOutput {
        let b = AtomicBoxMut {
            graph: &mut self.graph,
            base: &self.base_controls,
            z0: self.z0_impedance,
            ambient_k: self.ambient_k,
            entropy: &mut self.accumulated_entropy,
            last_stereo: &mut self.last_stereo,
            episode_stereo: &mut self.episode_stereo,
            last_waves: &mut self.last_outgoing_waves,
            last_rms: &mut self.last_rms,
            flicks_rem: &mut self.flicks_rem,
        };
        step_atomic_box_ports(b, dt_flicks, incoming_waves, excitations)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{
        assemble_spd_port_hamiltonian, solve_csr_pcg_certified, AxiomMask, BnnDeflatedOperator,
        DeflationBasis, DimensionlessOperatorSpec, DiracSchurConfig, SubsystemDeflation,
    };
    use gauge_geom::dec::{CellComplex, HodgeStar};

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
        let (ev_raw, _) = gauge_geom::linalg::symmetric_eigen(&k_raw, 4);
        let (ev_tilde, _) = gauge_geom::linalg::symmetric_eigen(&k_tilde, 4);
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

    #[test]
    fn control_annotation_evaluator_impulse_pchip_and_se3_lie_spline() {
        use gauge_geom::lie::{Quat, Se3};
        use gauge_spacetime::physics::{
            AnnotationInterpolation as Interp, AnnotationOrigin, AnnotationValue as Val,
            ControlAnnotation,
        };
        use gauge_spacetime::time::FLICKS_PER_SECOND;
        use std::collections::BTreeMap;

        // 1. Impulse-invariance across 60 Hz vs 240 Hz strata: integral u_bar * dt == I_k!
        let imp = ControlAnnotation {
            id: "imp".into(),
            domain: "drum".into(),
            port: "hammer".into(),
            t_flicks: 11_760_000,
            duration_flicks: None,
            value: Val::Scalar(0.5),
            interpolation: Interp::Impulse,
            origin: AnnotationOrigin::UserControl,
            tags: BTreeMap::new(),
        };
        let dt_60 = FLICKS_PER_SECOND / 60;
        let dt_240 = FLICKS_PER_SECOND / 240;
        let sum_60: f64 = (0..10)
            .filter_map(|k| evaluate_annotation_at_flicks(&imp, k * dt_60, dt_60))
            .map(|e| e.as_scalar() * (dt_60 as f64 / FLICKS_PER_SECOND as f64))
            .sum();
        let sum_240: f64 = (0..40)
            .filter_map(|k| evaluate_annotation_at_flicks(&imp, k * dt_240, dt_240))
            .map(|e| e.as_scalar() * (dt_240 as f64 / FLICKS_PER_SECOND as f64))
            .sum();
        assert!((sum_60 - 0.5).abs() < 1e-12);
        assert!((sum_240 - 0.5).abs() < 1e-12);

        // 2. Fritsch–Carlson PCHIP monotonicity: nonnegative step-like curve never overshoots [0, 1].
        let pchip = ControlAnnotation {
            id: "bow".into(),
            domain: "cello".into(),
            port: "bow_contact".into(),
            t_flicks: 0,
            duration_flicks: Some(FLICKS_PER_SECOND),
            value: Val::Curve(vec![
                (0, vec![0.0]),
                (FLICKS_PER_SECOND / 4, vec![0.0]),
                (FLICKS_PER_SECOND / 2, vec![1.0]),
                (FLICKS_PER_SECOND, vec![1.0]),
            ]),
            interpolation: Interp::Pchip,
            origin: AnnotationOrigin::UserControl,
            tags: BTreeMap::new(),
        };
        let mut prev = 0.0;
        for step in 0..=40 {
            let t = (FLICKS_PER_SECOND * step) / 40;
            let v = evaluate_annotation_at_flicks(&pchip, t, dt_60)
                .expect("pchip sample")
                .as_scalar();
            assert!(
                (-1e-12..=1.0 + 1e-12).contains(&v),
                "PCHIP overshot [0, 1]: {v}"
            );
            assert!(
                v + 1e-12 >= prev,
                "PCHIP violated monotonicity: {prev} -> {v}"
            );
            prev = v;
        }

        // 3. Kim–Kim–Shin SE(3) cumulative cubic B-spline: smooth trajectory + non-zero body twist.
        let cam = ControlAnnotation {
            id: "cam".into(),
            domain: "cam0".into(),
            port: "se3_pose".into(),
            t_flicks: 0,
            duration_flicks: Some(FLICKS_PER_SECOND),
            value: Val::Se3Spline(vec![
                (0, Se3::new(Quat::IDENTITY, [0.0, 1.0, 2.0])),
                (
                    FLICKS_PER_SECOND / 3,
                    Se3::new(Quat::IDENTITY, [1.0, 1.0, 2.0]),
                ),
                (
                    (2 * FLICKS_PER_SECOND) / 3,
                    Se3::new(Quat::from_axis_angle([0.0, 1.0, 0.0], 0.3), [2.0, 1.2, 1.8]),
                ),
                (
                    FLICKS_PER_SECOND,
                    Se3::new(Quat::from_axis_angle([0.0, 1.0, 0.0], 0.6), [3.0, 1.4, 1.5]),
                ),
            ]),
            interpolation: Interp::Se3LieSpline,
            origin: AnnotationOrigin::UserControl,
            tags: BTreeMap::new(),
        };
        let mid = evaluate_annotation_at_flicks(&cam, FLICKS_PER_SECOND / 2, dt_60)
            .expect("se3 spline mid");
        if let EvaluatedAnnotation::Se3 { pose, body_twist } = mid {
            assert!(pose.trans[0] > 0.5 && pose.trans[0] < 2.5);
            assert!(
                body_twist[3] > 0.5,
                "expected positive +X linear twist, got {body_twist:?}"
            );
        } else {
            panic!("expected EvaluatedAnnotation::Se3");
        }
    }

    #[test]
    fn exergetic_port_boxes_sound_and_preserve_second_law_entropy() {
        use gauge_geom::lie::Se3;
        use gauge_spacetime::time::FLICKS_PER_SECOND;
        let dt_60 = FLICKS_PER_SECOND / 60;

        let mut body = AtomicAcousticBox::from_spec("cello", Se3::IDENTITY, "wood", None)
            .expect("compile AcousticBody");
        let strike = [PortExcitation {
            port: "hammer",
            eval: EvaluatedAnnotation::Scalar(4.0),
            is_impulse: false,
        }];
        let out1 = body.step_ports(dt_60, &[], &strike);
        assert_eq!(out1.stereo_audio.len(), 800 * 2);
        let peak_body = out1
            .stereo_audio
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        assert!(
            peak_body > 1e-4,
            "AcousticBody must radiate audible 48 kHz audio (peak={peak_body})"
        );
        assert!(body.entropy() >= 0.0);

        let mut circ = AtomicCircuitBox::from_spec("moog", Se3::IDENTITY, None)
            .expect("compile AnalogCircuit");
        let drive = [PortExcitation {
            port: "v_in",
            eval: EvaluatedAnnotation::Scalar(2.5),
            is_impulse: false,
        }];
        let out_c = circ.step_ports(dt_60, &[], &drive);
        let peak_circ = out_c
            .stereo_audio
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        assert!(
            peak_circ > 1e-4,
            "AnalogCircuit must output audible signal (peak={peak_circ})"
        );
        assert!(circ.entropy() >= 0.0);
    }

    #[test]
    fn p0_pdf_annotation_keys_reset_impulse_invariance_and_spline_continuity() {
        use gauge_geom::lie::{Quat, Se3};
        use gauge_spacetime::physics::{
            AnnotationInterpolation as Interp, AnnotationOrigin, AnnotationValue as Val,
            ControlAnnotation,
        };
        use gauge_spacetime::time::FLICKS_PER_SECOND;
        use std::collections::BTreeMap;

        let dt_60 = FLICKS_PER_SECOND / 60;
        let dt_240 = FLICKS_PER_SECOND / 240;

        // 1. PDF p.6 cello bow_contact keys `{"v_bow": 0.4, "f_n": 1.2, "x": 0.12}` must affect
        //    output (vs default fallback) and reset cleanly once annotation expires.
        let mut cello_a = AtomicAcousticBox::from_spec("cello", Se3::IDENTITY, "wood", None)
            .expect("compile cello");
        let mut cello_b = cello_a.clone();
        let mut bow_map = BTreeMap::new();
        bow_map.insert("v_bow".to_owned(), 0.9);
        bow_map.insert("f_n".to_owned(), 2.5);
        bow_map.insert("x".to_owned(), 0.12);
        let out_a = cello_a.step_ports(
            dt_60,
            &[],
            &[PortExcitation {
                port: "bow_contact",
                eval: EvaluatedAnnotation::Map(bow_map),
                is_impulse: false,
            }],
        );
        let mut bow_map_small = BTreeMap::new();
        bow_map_small.insert("v_bow".to_owned(), 0.1);
        bow_map_small.insert("f_n".to_owned(), 0.2);
        bow_map_small.insert("x".to_owned(), 0.5);
        let out_b = cello_b.step_ports(
            dt_60,
            &[],
            &[PortExcitation {
                port: "bow_contact",
                eval: EvaluatedAnnotation::Map(bow_map_small),
                is_impulse: false,
            }],
        );
        let rms_a: f64 = (out_a
            .stereo_audio
            .iter()
            .map(|&s| f64::from(s * s))
            .sum::<f64>()
            / out_a.stereo_audio.len() as f64)
            .sqrt();
        let rms_b: f64 = (out_b
            .stereo_audio
            .iter()
            .map(|&s| f64::from(s * s))
            .sum::<f64>()
            / out_b.stereo_audio.len() as f64)
            .sqrt();
        assert!(
            rms_a > rms_b * 1.5,
            "v_bow/f_n/x must drive distinct amplitudes: rms_a={rms_a}, rms_b={rms_b}"
        );
        // After excitation ends, baseline FlowSource resets to 0 so energy decays cleanly.
        for _ in 0..30 {
            let _ = cello_a.step_ports(dt_60, &[], &[]);
        }
        assert!(
            cello_a.last_rms < rms_a,
            "excitation must reset after duration_flicks expires"
        );

        // 2. PDF p.6 moog_ladder `{"v_pitch": 1.0, "v_cutoff": 2.4}` drives circuit cleanly.
        let mut moog =
            AtomicCircuitBox::from_spec("moog_ladder", Se3::IDENTITY, None).expect("compile moog");
        let mut moog_map = BTreeMap::new();
        moog_map.insert("v_pitch".to_owned(), 1.0);
        moog_map.insert("v_cutoff".to_owned(), 2.4);
        let out_m = moog.step_ports(
            dt_60,
            &[],
            &[PortExcitation {
                port: "v_in",
                eval: EvaluatedAnnotation::Map(moog_map),
                is_impulse: false,
            }],
        );
        assert!(
            out_m.stereo_audio.iter().any(|&s| s.abs() > 1e-4),
            "moog v_pitch/v_cutoff map must excite circuit"
        );

        // 3. Step-rate-invariant hammer Impulse: 60 Hz vs 240 Hz yield matching initial modal jump.
        let imp_ann = ControlAnnotation {
            id: "hit".into(),
            domain: "cello".into(),
            port: "hammer".into(),
            t_flicks: 0,
            duration_flicks: None,
            value: Val::Scalar(2.0),
            interpolation: Interp::Impulse,
            origin: AnnotationOrigin::UserControl,
            tags: BTreeMap::new(),
        };
        let ev60 = evaluate_annotation_at_flicks(&imp_ann, 0, dt_60).expect("ev60");
        let ev240 = evaluate_annotation_at_flicks(&imp_ann, 0, dt_240).expect("ev240");
        let mut b60 =
            AtomicAcousticBox::from_spec("c60", Se3::IDENTITY, "wood", None).expect("c60");
        let mut b240 =
            AtomicAcousticBox::from_spec("c240", Se3::IDENTITY, "wood", None).expect("c240");
        let o60 = b60.step_ports(
            dt_60,
            &[],
            &[PortExcitation {
                port: "hammer",
                eval: ev60,
                is_impulse: true,
            }],
        );
        let o240 = b240.step_ports(
            dt_240,
            &[],
            &[PortExcitation {
                port: "hammer",
                eval: ev240,
                is_impulse: true,
            }],
        );
        let p60 = o60
            .stereo_audio
            .iter()
            .map(|s| s.abs())
            .fold(0.0f32, f32::max);
        let p240 = o240
            .stereo_audio
            .iter()
            .map(|s| s.abs())
            .fold(0.0f32, f32::max);
        assert!(
            (p60 - p240).abs() < 0.05 * p60.max(1e-4),
            "hammer Impulse peak must be step-rate invariant: p60={p60}, p240={p240}"
        );

        // 4. PCHIP duplicate timestamps must remain bounded within [0, 1].
        let dup_pchip = ControlAnnotation {
            id: "dup".into(),
            domain: "d".into(),
            port: "p".into(),
            t_flicks: 0,
            duration_flicks: Some(FLICKS_PER_SECOND),
            value: Val::Curve(vec![
                (0, vec![0.0]),
                (FLICKS_PER_SECOND / 2, vec![0.0]),
                (FLICKS_PER_SECOND / 2, vec![1.0]),
                (FLICKS_PER_SECOND, vec![1.0]),
            ]),
            interpolation: Interp::Pchip,
            origin: AnnotationOrigin::UserControl,
            tags: BTreeMap::new(),
        };
        for step in 0..=20 {
            let t = (FLICKS_PER_SECOND * step) / 20;
            let v = evaluate_annotation_at_flicks(&dup_pchip, t, dt_60)
                .expect("dup sample")
                .as_scalar();
            assert!(
                (-1e-12..=1.0 + 1e-12).contains(&v),
                "duplicate-timestamp PCHIP overshot [0, 1]: {v}"
            );
        }

        // 5. SE(3) spline must interpolate endpoints continuously with finite body twist.
        let p0 = Se3::new(Quat::IDENTITY, [0.0, 1.0, 2.0]);
        let p1 = Se3::new(Quat::IDENTITY, [1.0, 1.0, 2.0]);
        let p2 = Se3::new(Quat::from_axis_angle([0.0, 1.0, 0.0], 0.4), [2.5, 1.2, 1.8]);
        let p3 = Se3::new(Quat::from_axis_angle([0.0, 1.0, 0.0], 0.8), [4.0, 1.5, 1.5]);
        let se3_ann = ControlAnnotation {
            id: "cam".into(),
            domain: "main_cam".into(),
            port: "se3_pose".into(),
            t_flicks: 0,
            duration_flicks: Some(FLICKS_PER_SECOND),
            value: Val::Se3Spline(vec![
                (0, p0),
                (FLICKS_PER_SECOND / 4, p1),
                ((3 * FLICKS_PER_SECOND) / 4, p2),
                (FLICKS_PER_SECOND, p3),
            ]),
            interpolation: Interp::Se3LieSpline,
            origin: AnnotationOrigin::UserControl,
            tags: BTreeMap::new(),
        };
        let near_start =
            evaluate_annotation_at_flicks(&se3_ann, 100, dt_60).expect("se3 near start");
        let at_end =
            evaluate_annotation_at_flicks(&se3_ann, FLICKS_PER_SECOND, dt_60).expect("se3 at end");
        if let EvaluatedAnnotation::Se3 { pose, body_twist } = near_start {
            assert!(
                (pose.trans[0] - p0.trans[0]).abs() < 1e-4,
                "SE(3) spline jumped discontinuously at start: {:?}",
                pose.trans
            );
            assert!(
                body_twist.iter().all(|v| v.is_finite() && v.abs() < 50.0),
                "SE(3) spline twist exploded at start: {body_twist:?}"
            );
        }
        if let EvaluatedAnnotation::Se3 { pose, body_twist } = at_end {
            assert!(
                (pose.trans[0] - p3.trans[0]).abs() < 1e-6,
                "SE(3) spline missed final keyframe: {:?}",
                pose.trans
            );
            assert!(
                body_twist.iter().all(|v| v.is_finite() && v.abs() < 50.0),
                "SE(3) spline twist exploded at end: {body_twist:?}"
            );
        }
    }

    #[test]
    fn unified_kirchhoff_and_universal_five_atoms_parity() {
        let spec = crate::acoustics::neve_bjt_ladder_spec(800.0, 0.4, 1.0, 1);
        let compiled =
            crate::acoustics::CompiledAtomicGraph::compile(&spec).expect("compile ladder");
        let (storages, port_laws, dirac_ports) = decompose_atomic_network(&compiled.net);
        assert_eq!(storages.len(), compiled.net.storages.len());
        assert_eq!(port_laws.len(), compiled.net.port_laws.len());
        assert_eq!(dirac_ports.len(), compiled.net.junctions.len());

        // Atom 1: AtomStorage::Kirchhoff exact energy parity
        let mut s_cap = Storage::capacitive(Port::grounded(1), 2e-3);
        s_cap.e_prev = 3.0;
        let u_cap = AtomStorage::from(s_cap.clone());
        assert!((u_cap.energy() - s_cap.energy()).abs() < 1e-15);

        // Atom 4: AtomPortLawKind::Kirchhoff non-negative dissipation
        let pl = PortLaw::new(
            Port::grounded(1),
            PortLawKind::TanhJunction {
                i_sat: 0.02,
                v_t: 0.026,
                bias: 0.0,
                asym: 0.1,
            },
            7,
        );
        let u_pl = AtomPortLaw::from(pl);
        let (flows, diss) = u_pl.eval_dissipation(&[0.5, -0.3]);
        assert_eq!(flows.len(), 2);
        assert!(diss > 0.0 && diss.is_finite());

        // Atom 5: AtomDiracPort::from_kirchhoff_junction exact zero power residual
        let gyr = Junction::Gyrator {
            a: Port::grounded(1),
            b: Port::grounded(2),
            g: 1.5,
        };
        let d_gyr =
            AtomDiracPort::from_kirchhoff_junction("gyr", 2, &gyr).expect("gyrator dirac port");
        let mut fa = vec![0.0; 2];
        let mut fb = vec![0.0; 2];
        let res_g = d_gyr
            .apply_power_conserving(&[1.2, -0.7], &[0.4, 2.1], &mut fa, &mut fb)
            .expect("apply gyrator");
        assert!(res_g < 1e-14, "gyrator power residual {res_g}");

        let xf = Junction::Transformer {
            a: Port::grounded(1),
            b: Port::grounded(2),
            ratio: 2.5,
        };
        let d_xf =
            AtomDiracPort::from_kirchhoff_junction("xf", 2, &xf).expect("transformer dirac port");
        let mut fa_x = vec![0.0; 2];
        let mut fb_x = vec![0.0; 1];
        let res_x = d_xf
            .apply_power_conserving(&[0.9, -0.4], &[1.7], &mut fa_x, &mut fb_x)
            .expect("apply transformer");
        assert!(res_x < 1e-14, "transformer power residual {res_x}");
    }
}
