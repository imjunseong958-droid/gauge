//! GEODE 0006 Operator-Space Dimensionless Whitening, Balanced Neumann–Neumann (BNN) SPD
//! Deflation, Grassmannian Amortized Subspace Cache, Dirac–Schur Zero-Shot Algebraic Composition,
//! Contact-Patch Boundary Augmentation, and Zero-Cost Lanczos–Sturm Ritz Certification.
//!
//! Pure `ZeroModel` mathematics inside `gauge-sim`:
//! - **Dimensionless Whitening:** $\tilde{K} = D^{-1/2} K D^{-1/2}$ ($\operatorname{diag}(\tilde{K}) = I$)
//!   removes physical unit & stiffness contrast across $10+$ orders of magnitude.
//! - **BNN SPD Deflation (Nabben & Vuik 2006; Tang et al. 2009):** For any SPD $\tilde{K}$, SPD
//!   local smoother $M_{\text{loc}}^{-1}$ (whitened SSOR, `HodgeAuxPreconditioner`, or 6x6 Block
//!   Jacobi), and full-rank smoothed basis $V_s$ with $E = V_s^\top \tilde{K} V_s \succ 0$:
//!   $$M_{\text{BNN}}^{-1} r = P^\top M_{\text{loc}}^{-1} (P r) + V_s E^{-1} V_s^\top r,
//!   \qquad P r = r - \tilde{K} V_s E^{-1} V_s^\top r$$
//!   is strictly symmetric positive-definite and drops directly into [`SpdOperator`] for PCG,
//!   P-LBFGS, MINRES, Matrix-Free AL-SSN contact, and reverse-mode IFT adjoints.
//! - **Dirac–Schur Composition:** Zero-shot algebraic coupling of standalone subsystem bases
//!   $(V_A, V_C)$ across SPD Port-Hamiltonian and Skew-Dirac interfaces (`dirac_schur`).
//! - **Contact-Patch Augmentation & Ritz Certification:** Two-level contact-boundary basis
//!   enrichment $V_{\partial\mathcal{A}}$, rank-1 Cholesky/Schur Ritz injection, and zero-matvec
//!   Lanczos–Sturm spectral certification (`ritz`).
//! - **Amortization:** [`AmortizedDeflationCache`] caches $V_s$ across forward timesteps,
//!   Newton/contact iterations, and IFT adjoint solves ($K^\top \lambda = \partial\mathcal{L}/\partial u$),
//!   refreshing only on topology change or Grassmannian subspace drift.

mod contact_patch;
mod dirac_schur;
mod etg_partition;
mod ritz;
mod skew_gmres;

pub use contact_patch::*;
pub use dirac_schur::*;
pub use etg_partition::*;
pub use ritz::*;
pub use skew_gmres::*;

use gauge_geom::dec::CsrMatrix;
use serde::{Deserialize, Serialize};

use super::{
    apply_spd_guarded, AdelicGuardReason, AdelicGuardTelemetry, PhysicsAccelerator, SimSolveError,
    SimSolveResult, SlotTelemetry, SlotTelemetrySnapshot, SpdOperator,
};

/// Canonical 8-Axiom bitmask (synced byte-for-byte with `geode/spec.py` & `gauge-geode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AxiomMask(pub u16);

impl AxiomMask {
    pub const TRANSPORT: Self = Self(0x0001);
    pub const DIFFUSION: Self = Self(0x0002);
    pub const POISSON: Self = Self(0x0004);
    pub const WAVE: Self = Self(0x0008);
    pub const ELASTICITY: Self = Self(0x0010);
    pub const STOKES: Self = Self(0x0020);
    pub const MAXWELL: Self = Self(0x0040);
    pub const REACTION: Self = Self(0x0080);
    /// Coupled Chip electro-thermal-mechanical axiom mask (`P | D | E = 0x0016`).
    pub const CHIP_PDE: Self = Self(0x0004 | 0x0002 | 0x0010);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Normalized 8-element axiom prompt vector $a \in \{0, 1\}^8 / \sqrt{\|a\|_0}$.
    pub fn prompt_vector(self) -> [f32; 8] {
        let bits = self.0 & 0x00FF;
        let inv = if bits == 0 {
            0.0
        } else {
            1.0 / (bits.count_ones() as f32).sqrt()
        };
        std::array::from_fn(|i| if ((bits >> i) & 1) != 0 { inv } else { 0.0 })
    }
}

impl std::ops::BitOr for AxiomMask {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

/// Dimensionless Jacobi-whitened SPD sparse operator $\tilde{K} = D^{-1/2} K D^{-1/2}$ handed to
/// `GEODE 0006` deflation builders and [`AmortizedDeflationCache`].
#[derive(Clone, Debug)]
pub struct DimensionlessOperatorSpec {
    pub n: usize,
    pub d_diag: Vec<f64>,
    pub d_inv_sqrt: Vec<f64>,
    pub k_tilde: CsrMatrix,
    pub node_pos: Vec<[f32; 3]>,
    pub free_mask: Vec<bool>,
    pub cochain_grade: u8,
    pub axiom_mask: AxiomMask,
    pub topology_hash: u64,
    pub material_hash: u64,
}

const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

#[inline]
fn fnv1a_mix(h: u64, val: u64) -> u64 {
    (h ^ val).wrapping_mul(0x0000_0100_0000_01b3)
}

impl DimensionlessOperatorSpec {
    /// Whiten a symmetric positive-definite sparse CSR matrix `k` into $\tilde{K} = D^{-1/2} K D^{-1/2}$
    /// with $\operatorname{diag}(\tilde{K}) = I$ on free DOFs and identity rows on pinned DOFs.
    pub fn from_csr(
        k: &CsrMatrix,
        node_pos: Vec<[f32; 3]>,
        free_mask: Vec<bool>,
        cochain_grade: u8,
        axiom_mask: AxiomMask,
    ) -> SimSolveResult<Self> {
        let n = k.n_rows;
        if k.n_cols != n || n == 0 {
            return Err(SimSolveError::InvalidInput(
                "DimensionlessOperatorSpec requires a non-empty square CSR matrix".to_owned(),
            ));
        }
        let free = if free_mask.len() == n {
            free_mask
        } else {
            vec![true; n]
        };
        let (raw_diag, mut d_diag, mut d_inv_sqrt) =
            (k.diagonal(), vec![1.0f64; n], vec![1.0f64; n]);
        for i in 0..n {
            if raw_diag[i].is_finite() && raw_diag[i] > 1e-18 {
                d_diag[i] = raw_diag[i];
                if free[i] {
                    d_inv_sqrt[i] = 1.0 / raw_diag[i].sqrt();
                }
            }
        }
        let (mut row_ptr, mut col_idx, mut vals) = (
            Vec::with_capacity(n + 1),
            Vec::with_capacity(k.nnz()),
            Vec::with_capacity(k.nnz()),
        );
        row_ptr.push(0);
        let mut topo_h = fnv1a_mix(
            fnv1a_mix(fnv1a_mix(FNV1A_OFFSET, n as u64), u64::from(cochain_grade)),
            u64::from(axiom_mask.0),
        );
        let mut mat_h = topo_h;

        for r in 0..n {
            if !free[r] {
                col_idx.push(r);
                vals.push(1.0);
                row_ptr.push(col_idx.len());
                topo_h = fnv1a_mix(topo_h, r as u64);
                continue;
            }
            let dr = d_inv_sqrt[r];
            for idx in k.row_ptr[r]..k.row_ptr[r + 1] {
                let c = k.col_idx[idx];
                if c == r {
                    col_idx.push(r);
                    vals.push(1.0);
                    topo_h = fnv1a_mix(topo_h, r as u64);
                    mat_h = fnv1a_mix(mat_h, (d_diag[r] as f32).to_bits() as u64);
                } else if free[c] {
                    let v = dr * k.vals[idx] * d_inv_sqrt[c];
                    if v.abs() > 1e-15 {
                        col_idx.push(c);
                        vals.push(v);
                        topo_h = fnv1a_mix(topo_h, ((r as u64) << 32) | (c as u64));
                        mat_h = fnv1a_mix(mat_h, (v as f32).to_bits() as u64);
                    }
                }
            }
            row_ptr.push(col_idx.len());
        }

        let pos = if node_pos.len() == n {
            node_pos
        } else {
            (0..n)
                .map(|i| [i as f32 / n.max(1) as f32, 0.0, 0.0])
                .collect()
        };

        Ok(Self {
            n,
            d_diag,
            d_inv_sqrt,
            k_tilde: CsrMatrix {
                n_rows: n,
                n_cols: n,
                row_ptr,
                col_idx,
                vals,
            },
            node_pos: pos,
            free_mask: free,
            cochain_grade,
            axiom_mask,
            topology_hash: topo_h,
            material_hash: mat_h,
        })
    }

    /// Extract 12 dimensionless translation- and scale-invariant per-DOF features matching
    /// `GEODE_FM_NODE_FEATURES = 12` (canonical contract shared with `geode/fm/whitening.py`):
    /// - `[0..3]`: bbox-normalized coords in `[-1, 1]` (`0.0` along any degenerate axis `span < 1e-9`)
    /// - `[3]`: `clamp(log10(D_ii / med_free_D), -8, 8) / 8`
    /// - `[4]`: `clamp(ln_1p(off_sum) / 3, 0, 2)`
    /// - `[5]`: `clamp(ln_1p(deg) / 4, 0, 2)`
    /// - `[6]`: `clamp(max_off / (mean_off + 1e-6) - 1, 0, 8) / 4`
    /// - `[7]`: `free_mask` (`1.0` free, `0.0` pinned)
    /// - `[8..12]`: one-hot `cochain_grade` (`0..=3`)
    pub fn extract_node_features_12(&self) -> Vec<f32> {
        let n = self.n;
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for p in &self.node_pos {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let mut diag_sorted: Vec<f64> = self
            .d_diag
            .iter()
            .zip(&self.free_mask)
            .filter_map(|(&d, &f)| f.then_some(d))
            .collect();
        if diag_sorted.is_empty() {
            diag_sorted.extend_from_slice(&self.d_diag);
        }
        let mid = diag_sorted.len() / 2;
        let med_d = if diag_sorted.is_empty() {
            1.0
        } else {
            (*diag_sorted.select_nth_unstable_by(mid, f64::total_cmp).1).max(1e-18)
        };

        let grade_idx = usize::from(self.cochain_grade.min(3));
        let mut out = vec![0.0f32; n * 12];
        for i in 0..n {
            let p = self.node_pos[i];
            let x_hat = std::array::from_fn::<f32, 3, _>(|a| {
                let span = hi[a] - lo[a];
                if span < 1e-9 {
                    0.0
                } else {
                    2.0 * (p[a] - lo[a]) / span - 1.0
                }
            });
            let log_d = ((self.d_diag[i].max(1e-18) / med_d).log10()).clamp(-8.0, 8.0) / 8.0;
            let (mut deg, mut off_sum, mut max_off) = (0usize, 0.0f64, 0.0f64);
            for idx in self.k_tilde.row_ptr[i]..self.k_tilde.row_ptr[i + 1] {
                if self.k_tilde.col_idx[idx] != i {
                    let a = self.k_tilde.vals[idx].abs();
                    if a > 1e-15 {
                        deg += 1;
                        off_sum += a;
                        max_off = max_off.max(a);
                    }
                }
            }
            let aniso =
                ((max_off / (off_sum / (deg.max(1) as f64) + 1e-6)) - 1.0).clamp(0.0, 8.0) / 4.0;
            let b = i * 12;
            out[b..b + 3].copy_from_slice(&x_hat);
            out[b + 3] = log_d as f32;
            out[b + 4] = (off_sum.ln_1p() / 3.0).clamp(0.0, 2.0) as f32;
            out[b + 5] = ((deg as f64).ln_1p() / 4.0).clamp(0.0, 2.0) as f32;
            out[b + 6] = aniso as f32;
            out[b + 7] = if self.free_mask[i] { 1.0 } else { 0.0 };
            out[b + 8 + grade_idx] = 1.0;
        }
        out
    }

    /// Transform a physical RHS `b` into whitened coordinates $\tilde{b} = D^{-1/2} b$.
    pub fn whiten_rhs(&self, b: &[f64]) -> Vec<f64> {
        b.iter()
            .zip(&self.d_inv_sqrt)
            .zip(&self.free_mask)
            .map(|((&bi, &ds), &f)| if f { bi * ds } else { 0.0 })
            .collect()
    }

    /// Transform a whitened solution $\tilde{u}$ back to physical coordinates $u = D^{-1/2} \tilde{u}$.
    pub fn unwhiten_sol(&self, u_tilde: &[f64]) -> Vec<f64> {
        self.whiten_rhs(u_tilde)
    }
}

pub(super) fn factor_spd_cholesky(a: &[f64], r: usize) -> Option<Vec<f64>> {
    if r == 0 || a.len() != r * r {
        return None;
    }
    let mut l = vec![0.0f64; r * r];
    for i in 0..r {
        for j in 0..=i {
            let sum = a[i * r + j] - (0..j).map(|k| l[i * r + k] * l[j * r + k]).sum::<f64>();
            if i == j {
                if !(sum.is_finite() && sum > 1e-18) {
                    return None;
                }
                l[i * r + j] = sum.sqrt();
            } else {
                l[i * r + j] = sum / l[j * r + j];
            }
        }
    }
    Some(l)
}

/// Maximum relative diagonal shift permitted when factoring the FP64 Galerkin matrix
/// $E = V_s^\top \tilde{K} V_s$ (Open Problem #904 Tier-1 Adelic guard). Any basis requiring a
/// larger shift is rejected to pure FP64 `ZeroModel`.
pub const MAX_GALERKIN_CHOLESKY_SHIFT: f64 = 1e-9;

/// Factor the FP64 Galerkin matrix `e_mat` (`rank x rank`), returning `(L, shift)` if Cholesky
/// succeeds with relative diagonal shift `<= MAX_GALERKIN_CHOLESKY_SHIFT`, else `None`.
pub fn factor_galerkin_spd_cholesky(e_mat: &[f64], rank: usize) -> Option<(Vec<f64>, f64)> {
    if rank == 0 {
        return Some((Vec::new(), 0.0));
    }
    if e_mat.len() != rank * rank || !e_mat.iter().all(|v| v.is_finite()) {
        return None;
    }
    if let Some(l) = factor_spd_cholesky(e_mat, rank) {
        return Some((l, 0.0));
    }
    let trace_scale = (0..rank)
        .map(|i| e_mat[i * rank + i].abs())
        .sum::<f64>()
        .max(1.0)
        / (rank as f64);
    let mut reg = e_mat.to_vec();
    for shift in [1e-12, MAX_GALERKIN_CHOLESKY_SHIFT] {
        for i in 0..rank {
            reg[i * rank + i] = e_mat[i * rank + i] + shift * trace_scale;
        }
        if let Some(l) = factor_spd_cholesky(&reg, rank) {
            return Some((l, shift));
        }
    }
    None
}

/// Smoothed low-rank deflation subspace $V_s = (I - \omega \tilde{K})^{\nu_s} [V_{\text{null}}, V_\theta]$
/// with cached $\tilde{K} V_s$ and pre-factorized FP64 Galerkin Cholesky factor $E = L L^\top$.
#[derive(Clone, Debug)]
pub struct DeflationBasis {
    pub n: usize,
    pub rank: usize,
    /// Orthonormal smoothed columns `v_smoothed[c * n .. (c + 1) * n]`.
    pub v_smoothed: Vec<f64>,
    /// Precomputed products `k_v_smoothed[c * n .. (c + 1) * n] = K_tilde * V_s[:, c]`.
    pub k_v_smoothed: Vec<f64>,
    /// Symmetric positive-definite `rank x rank` Galerkin matrix $E = V_s^\top \tilde{K} V_s$.
    pub e_mat: Vec<f64>,
    /// Pre-factorized lower-triangular Cholesky factor `L` (`rank x rank`) satisfying $E = L L^\top$.
    pub e_chol: Vec<f64>,
    pub operator_hash: u64,
}

impl DeflationBasis {
    pub(super) fn assemble_galerkin(
        op: &DimensionlessOperatorSpec,
        v_smoothed: &[f64],
        rank: usize,
    ) -> SimSolveResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        if !v_smoothed.iter().all(|v| v.is_finite()) {
            return Err(SimSolveError::Backend(
                "non-finite basis vectors in Galerkin assembly".to_owned(),
            ));
        }
        let (n, mut kv_buf) = (op.n, vec![0.0f64; op.n]);
        let mut k_v_smoothed = Vec::with_capacity(rank * n);
        for c in 0..rank {
            op.k_tilde
                .apply(&v_smoothed[c * n..(c + 1) * n], &mut kv_buf)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            for (kvi, &f) in kv_buf.iter_mut().zip(&op.free_mask) {
                if !f {
                    *kvi = 0.0;
                } else if !kvi.is_finite() {
                    return Err(SimSolveError::Backend(
                        "non-finite K_tilde * V product in Galerkin assembly".to_owned(),
                    ));
                }
            }
            k_v_smoothed.extend_from_slice(&kv_buf);
        }
        let mut e_mat = vec![0.0f64; rank * rank];
        for i in 0..rank {
            let vi = &v_smoothed[i * n..(i + 1) * n];
            for j in i..rank {
                let val: f64 = vi
                    .iter()
                    .zip(&k_v_smoothed[j * n..(j + 1) * n])
                    .map(|(&a, &b)| a * b)
                    .sum();
                if !val.is_finite() {
                    return Err(SimSolveError::Backend(
                        "non-finite Galerkin matrix entry".to_owned(),
                    ));
                }
                e_mat[i * rank + j] = val;
                e_mat[j * rank + i] = val;
            }
        }
        let (e_chol, _shift) = factor_galerkin_spd_cholesky(&e_mat, rank).ok_or_else(|| {
            SimSolveError::Backend(
                "Galerkin Cholesky factorization requires shift > 1e-9; rejecting to ZeroModel"
                    .to_owned(),
            )
        })?;
        Ok((k_v_smoothed, e_mat, e_chol))
    }

    /// Validate that this [`DeflationBasis`] is finite, dimension-consistent, Galerkin-consistent,
    /// and strictly SPD with Cholesky shift `<= MAX_GALERKIN_CHOLESKY_SHIFT` (`1e-9`).
    pub fn validate_galerkin_spd(&self) -> Result<f64, AdelicGuardReason> {
        let (n, r) = (self.n, self.rank);
        if n == 0
            || r == 0
            || self.v_smoothed.len() != r * n
            || self.k_v_smoothed.len() != r * n
            || self.e_mat.len() != r * r
            || self.e_chol.len() != r * r
        {
            return Err(AdelicGuardReason::NonFiniteBasis);
        }
        if !self.v_smoothed.iter().all(|v| v.is_finite())
            || !self.k_v_smoothed.iter().all(|v| v.is_finite())
            || !self.e_mat.iter().all(|v| v.is_finite())
            || !self.e_chol.iter().all(|v| v.is_finite())
        {
            return Err(AdelicGuardReason::NonFiniteBasis);
        }
        // Verify Galerkin entries E[i,j] == V_i^T (K V_j) and SPD Cholesky shift <= 1e-9.
        let mut trace_scale = 0.0f64;
        for i in 0..r {
            let vi = &self.v_smoothed[i * n..(i + 1) * n];
            let diag = self.e_mat[i * r + i];
            if !(diag > 1e-18 && self.e_chol[i * r + i] > 1e-18) {
                return Err(AdelicGuardReason::GalerkinCholeskyShiftExceeded);
            }
            trace_scale += diag.abs();
            for j in i..r {
                let kvj = &self.k_v_smoothed[j * n..(j + 1) * n];
                let dot: f64 = vi.iter().zip(kvj).map(|(&a, &b)| a * b).sum();
                let e_ij = self.e_mat[i * r + j];
                let e_ji = self.e_mat[j * r + i];
                let scale = dot.abs().max(e_ij.abs()).max(1.0);
                if (e_ij - e_ji).abs() > 1e-6 * scale || (e_ij - dot).abs() > 1e-5 * scale {
                    return Err(AdelicGuardReason::GalerkinCholeskyShiftExceeded);
                }
            }
        }
        let (_, shift) = factor_galerkin_spd_cholesky(&self.e_mat, r)
            .ok_or(AdelicGuardReason::GalerkinCholeskyShiftExceeded)?;
        let tol_chol = 1e-7 * (trace_scale / (r as f64)).max(1.0);
        for i in 0..r {
            for j in 0..=i {
                let llt: f64 = (0..=j)
                    .map(|k| self.e_chol[i * r + k] * self.e_chol[j * r + k])
                    .sum();
                if (llt - self.e_mat[i * r + j]).abs() > tol_chol {
                    return Err(AdelicGuardReason::GalerkinCholeskyShiftExceeded);
                }
            }
        }
        Ok(shift)
    }

    /// Build a smoothed, orthonormalized [`DeflationBasis`] from deterministic near-nullspace
    /// columns `v_null` and learned/candidate columns `raw_cols`.
    pub fn from_raw_columns(
        op: &DimensionlessOperatorSpec,
        raw_cols: &[Vec<f64>],
        v_null: &[Vec<f64>],
        smooth_steps: usize,
        omega: f64,
    ) -> SimSolveResult<Self> {
        let n = op.n;
        for col in raw_cols {
            if col.len() == n
                && col
                    .iter()
                    .zip(&op.free_mask)
                    .any(|(&x, &f)| f && !x.is_finite())
            {
                return Err(SimSolveError::Backend(
                    "non-finite learned deflation column; rejecting to ZeroModel".to_owned(),
                ));
            }
        }
        let mut lam_max = 1.0f64;
        for r in 0..n {
            if !op.free_mask[r] {
                continue;
            }
            let row_sum: f64 = op.k_tilde.vals[op.k_tilde.row_ptr[r]..op.k_tilde.row_ptr[r + 1]]
                .iter()
                .map(|v| v.abs())
                .sum();
            if row_sum.is_finite() {
                lam_max = lam_max.max(row_sum);
            }
        }
        // Gershgorin-safe ceiling matching `geode/fm/deflation.py::_safe_jacobi_omega` (`1.33 / lam_max`).
        let omega = omega.clamp(0.0, 1.0).min(1.33 / lam_max);
        let mut basis_cols: Vec<Vec<f64>> = Vec::with_capacity(v_null.len() + raw_cols.len());
        let mut kv_buf = vec![0.0f64; n];

        for col in v_null.iter().chain(raw_cols.iter()) {
            if col.len() != n {
                continue;
            }
            let mut v: Vec<f64> = col
                .iter()
                .zip(&op.free_mask)
                .map(|(&x, &f)| if f && x.is_finite() { x } else { 0.0 })
                .collect();
            for _ in 0..smooth_steps {
                let _ = op.k_tilde.apply(&v, &mut kv_buf);
                for i in 0..n {
                    if op.free_mask[i] {
                        v[i] -= omega * kv_buf[i];
                    } else {
                        v[i] = 0.0;
                    }
                }
            }
            // Two-pass Modified Gram-Schmidt orthonormalization.
            for _ in 0..2 {
                for prev in &basis_cols {
                    let dot: f64 = prev.iter().zip(&v).map(|(&a, &b)| a * b).sum();
                    for (vi, &pi) in v.iter_mut().zip(prev) {
                        *vi -= dot * pi;
                    }
                }
            }
            let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nrm > 1e-10 && nrm.is_finite() {
                let inv = 1.0 / nrm;
                for x in &mut v {
                    *x *= inv;
                }
                basis_cols.push(v);
            }
        }

        let rank = basis_cols.len();
        let mut v_smoothed = Vec::with_capacity(rank * n);
        for col in &basis_cols {
            v_smoothed.extend_from_slice(col);
        }
        let (k_v_smoothed, e_mat, e_chol) = Self::assemble_galerkin(op, &v_smoothed, rank)?;

        Ok(Self {
            n,
            rank,
            v_smoothed,
            k_v_smoothed,
            e_mat,
            e_chol,
            operator_hash: op.material_hash,
        })
    }

    /// Re-project the cached orthonormal subspace $V_s$ onto an updated operator `op` with the
    /// same topology, refreshing $\tilde{K}_t V_s$, $E_t = V_s^\top \tilde{K}_t V_s$, and its
    /// pre-factorized Cholesky factor $L_t$ in $O(r \cdot \text{nnz} + r^3)$.
    pub fn reproject(&mut self, op: &DimensionlessOperatorSpec) -> SimSolveResult<()> {
        if op.n != self.n {
            return Err(SimSolveError::InvalidInput(
                "DeflationBasis::reproject dimension mismatch".to_owned(),
            ));
        }
        let (k_v_smoothed, e_mat, e_chol) =
            Self::assemble_galerkin(op, &self.v_smoothed, self.rank)?;
        self.k_v_smoothed = k_v_smoothed;
        self.e_mat = e_mat;
        self.e_chol = e_chol;
        self.operator_hash = op.material_hash;
        Ok(())
    }

    /// Solve $E \alpha = y$ in-place into `out` (`len == rank`) with zero heap allocations.
    #[inline]
    pub fn solve_galerkin_into(&self, y: &[f64], out: &mut [f64]) -> bool {
        let (r, chol) = (self.rank, &self.e_chol);
        if r == 0 || y.len() != r || out.len() != r || chol.len() != r * r {
            return false;
        }
        out.copy_from_slice(y);
        for i in 0..r {
            let sum = out[i] - (0..i).map(|k| chol[i * r + k] * out[k]).sum::<f64>();
            let d = chol[i * r + i];
            if !(d > 1e-18 && d.is_finite()) {
                return false;
            }
            out[i] = sum / d;
        }
        for i in (0..r).rev() {
            let sum = out[i] - ((i + 1)..r).map(|k| chol[k * r + i] * out[k]).sum::<f64>();
            out[i] = sum / chol[i * r + i];
        }
        out.iter().all(|v| v.is_finite())
    }

    /// Solve the small `rank x rank` Galerkin system $E \alpha = y$ in $O(r^2)$ using the
    /// pre-factorized FP64 Cholesky factor $E = L L^\top$.
    #[inline]
    pub fn solve_galerkin(&self, y: &[f64]) -> Option<Vec<f64>> {
        let mut x = vec![0.0; self.rank];
        self.solve_galerkin_into(y, &mut x).then_some(x)
    }

    /// Compute relative subspace operator drift
    /// $\|(\tilde{K}_t - \tilde{K}_0) V_s\|_F / \|\tilde{K}_0 V_s\|_F$
    /// to decide whether a cached deflation basis can be re-projected and amortized across
    /// evolving operators (identically `0.0` when $\tilde{K}_t == \tilde{K}_0$).
    pub fn grassmann_drift(&self, op: &DimensionlessOperatorSpec) -> f64 {
        if self.rank == 0 || op.n != self.n {
            return f64::INFINITY;
        }
        let (n, mut kv, mut diff_sq, mut base_sq) = (self.n, vec![0.0f64; self.n], 0.0f64, 0.0f64);
        for c in 0..self.rank {
            let (vc, kv0) = (
                &self.v_smoothed[c * n..(c + 1) * n],
                &self.k_v_smoothed[c * n..(c + 1) * n],
            );
            if op.k_tilde.apply(vc, &mut kv).is_err() {
                return f64::INFINITY;
            }
            for i in 0..n {
                let d = (if op.free_mask[i] { kv[i] } else { 0.0 }) - kv0[i];
                diff_sq += d * d;
                base_sq += kv0[i] * kv0[i];
            }
        }
        if base_sq <= 1e-30 {
            return if diff_sq <= 1e-30 { 0.0 } else { f64::INFINITY };
        }
        (diff_sq / base_sq).sqrt()
    }
}

/// Balanced Neumann–Neumann (BNN) SPD Deflation Preconditioner implementing [`SpdOperator`]:
/// $$M_{\text{BNN}}^{-1} r = P^\top M_{\text{loc}}^{-1} (P r) + V_s E^{-1} V_s^\top r,
///   \qquad P r = r - \tilde{K} V_s E^{-1} V_s^\top r.$$
///
/// Wraps any SPD local preconditioner (default 1-sweep whitened SSOR, `HodgeAuxPreconditioner`,
/// or 6x6 Block Jacobi) and operates in whitened or physical space via $D^{-1/2} M_{\text{BNN}}^{-1} D^{-1/2}$.
pub struct BnnDeflatedOperator<'a> {
    pub op: &'a DimensionlessOperatorSpec,
    pub basis: &'a DeflationBasis,
    pub local_precond: Option<&'a dyn SpdOperator>,
    pub physical_space: bool,
}

#[derive(Default)]
struct BnnScratch {
    vecs: [Vec<f64>; 5],  // r_tilde, p_r, y, r_phys, z_phys
    small: [Vec<f64>; 4], // vtr, alpha, kvty, beta
}

thread_local! {
    static BNN_SCRATCH: std::cell::RefCell<BnnScratch> =
        std::cell::RefCell::new(BnnScratch::default());
}

#[inline]
fn dot4(a: &[f64], b: &[f64]) -> f64 {
    let ((ac, ar), (bc, br)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    let mut acc = [0.0f64; 4];
    for (x, y) in ac.iter().zip(bc) {
        for k in 0..4 {
            acc[k] += x[k] * y[k];
        }
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + ar.iter().zip(br).map(|(&x, &y)| x * y).sum::<f64>()
}

#[inline]
fn axpy_cols(dst: &mut [f64], cols: &[f64], coeffs: &[f64], n: usize, sign: f64) {
    let mut c = 0;
    while c + 4 <= coeffs.len() {
        let a = std::array::from_fn::<f64, 4, _>(|k| sign * coeffs[c + k]);
        let v = std::array::from_fn::<&[f64], 4, _>(|k| &cols[(c + k) * n..(c + k + 1) * n]);
        for i in 0..n {
            dst[i] += a[0] * v[0][i] + a[1] * v[1][i] + a[2] * v[2][i] + a[3] * v[3][i];
        }
        c += 4;
    }
    for (ci, &coeff) in coeffs.iter().enumerate().skip(c) {
        let ac = sign * coeff;
        for (d, &vi) in dst.iter_mut().zip(&cols[ci * n..(ci + 1) * n]) {
            *d += ac * vi;
        }
    }
}

impl<'a> BnnDeflatedOperator<'a> {
    pub fn new(
        op: &'a DimensionlessOperatorSpec,
        basis: &'a DeflationBasis,
        local_precond: Option<&'a dyn SpdOperator>,
        physical_space: bool,
    ) -> Self {
        Self {
            op,
            basis,
            local_precond,
            physical_space,
        }
    }

    fn apply_local_with(
        &self,
        r_tilde: &[f64],
        z_out: &mut [f64],
        r_phys: &mut Vec<f64>,
        z_phys: &mut Vec<f64>,
    ) {
        let (n, free) = (self.op.n, &self.op.free_mask);
        if let Some(loc) = self.local_precond {
            if self.physical_space {
                r_phys.resize(n, 0.0);
                z_phys.resize(n, 0.0);
                z_phys.fill(0.0);
                let dis = &self.op.d_inv_sqrt;
                for i in 0..n {
                    r_phys[i] = if free[i] { r_tilde[i] / dis[i] } else { 0.0 };
                }
                if apply_spd_guarded(loc, r_phys, z_phys, Some(free)) {
                    for i in 0..n {
                        z_out[i] = if free[i] { z_phys[i] / dis[i] } else { 0.0 };
                    }
                    return;
                }
            } else {
                z_out.fill(0.0);
                if apply_spd_guarded(loc, r_tilde, z_out, Some(free)) {
                    return;
                }
            }
        }
        // Default 1-sweep sorted-CSR SSOR (I + L^T)^{-1}(I + L)^{-1} = B^T B (1x nnz, zero allocs).
        let (rp, ci, vals) = (
            &self.op.k_tilde.row_ptr,
            &self.op.k_tilde.col_idx,
            &self.op.k_tilde.vals,
        );
        for i in 0..n {
            if !free[i] {
                z_out[i] = 0.0;
                continue;
            }
            let mut s = r_tilde[i];
            for (&j, &v) in ci[rp[i]..rp[i + 1]].iter().zip(&vals[rp[i]..rp[i + 1]]) {
                if j >= i {
                    break;
                }
                s -= v * z_out[j];
            }
            z_out[i] = s;
        }
        let (mut ok, mut rz) = (true, 0.0f64);
        for i in (0..n).rev() {
            if !free[i] {
                continue;
            }
            let mut s = z_out[i];
            for (&j, &v) in ci[rp[i]..rp[i + 1]]
                .iter()
                .zip(&vals[rp[i]..rp[i + 1]])
                .rev()
            {
                if j <= i {
                    break;
                }
                s -= v * z_out[j];
            }
            z_out[i] = s;
            ok &= s.is_finite();
            rz += r_tilde[i] * s;
        }
        if !ok || !rz.is_finite() || rz <= 0.0 {
            for i in 0..n {
                z_out[i] = if free[i] { r_tilde[i] } else { 0.0 };
            }
        }
    }

    fn apply_spd_with(&self, r: &[f64], z_out: &mut [f64], sc: &mut BnnScratch) {
        let (n, rank, free, dis) = (
            self.op.n,
            self.basis.rank,
            &self.op.free_mask,
            &self.op.d_inv_sqrt,
        );
        let [r_tilde, p_r, y, r_phys, z_phys] = &mut sc.vecs;
        let [vtr, alpha, kvty, beta] = &mut sc.small;
        r_tilde.resize(n, 0.0);
        y.resize(n, 0.0);
        let scale_mask = |src: &[f64], dst: &mut [f64]| {
            for i in 0..n {
                dst[i] = if !free[i] {
                    0.0
                } else if self.physical_space {
                    src[i] * dis[i]
                } else {
                    src[i]
                };
            }
        };
        scale_mask(r, r_tilde);
        if rank == 0 {
            self.apply_local_with(r_tilde, y, r_phys, z_phys);
            scale_mask(y, z_out);
            return;
        }
        vtr.resize(rank, 0.0);
        alpha.resize(rank, 0.0);
        for c in 0..rank {
            vtr[c] = dot4(&self.basis.v_smoothed[c * n..(c + 1) * n], &r_tilde[..n]);
        }
        if !self.basis.solve_galerkin_into(vtr, alpha) {
            self.apply_local_with(r_tilde, y, r_phys, z_phys);
            scale_mask(y, z_out);
            return;
        }
        p_r.resize(n, 0.0);
        p_r.copy_from_slice(r_tilde);
        axpy_cols(p_r, &self.basis.k_v_smoothed, alpha, n, -1.0);
        self.apply_local_with(p_r, y, r_phys, z_phys);
        kvty.resize(rank, 0.0);
        beta.resize(rank, 0.0);
        for c in 0..rank {
            kvty[c] = dot4(&self.basis.k_v_smoothed[c * n..(c + 1) * n], &y[..n]);
        }
        if !self.basis.solve_galerkin_into(kvty, beta) {
            beta.fill(0.0);
        }
        for c in 0..rank {
            alpha[c] -= beta[c];
        }
        axpy_cols(y, &self.basis.v_smoothed, alpha, n, 1.0);
        scale_mask(y, z_out);
    }
}

impl SpdOperator for BnnDeflatedOperator<'_> {
    fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
        if r.len() != self.op.n || z_out.len() != self.op.n {
            return Err(SimSolveError::InvalidInput(
                "BnnDeflatedOperator vector length mismatch".to_owned(),
            ));
        }
        BNN_SCRATCH.with(|cell| {
            if let Ok(mut sc) = cell.try_borrow_mut() {
                self.apply_spd_with(r, z_out, &mut sc);
            } else {
                let mut local = BnnScratch::default();
                self.apply_spd_with(r, z_out, &mut local);
            }
        });
        Ok(())
    }
}

/// Owned wrapper around [`BnnDeflatedOperator`] implementing `'static` [`SpdOperator`] so
/// drivers (`PreconditionedVariationalDriver`, `WorldArena`) can box a GEODE 0006 BNN-deflated
/// preconditioner (standalone or composed with a local SPD smoother).
pub struct OwnedBnnDeflatedOperator {
    pub op: DimensionlessOperatorSpec,
    pub basis: DeflationBasis,
    pub local_precond: Option<Box<dyn SpdOperator>>,
    pub physical_space: bool,
}

impl OwnedBnnDeflatedOperator {
    pub fn new(
        op: DimensionlessOperatorSpec,
        basis: DeflationBasis,
        local_precond: Option<Box<dyn SpdOperator>>,
        physical_space: bool,
    ) -> Self {
        Self {
            op,
            basis,
            local_precond,
            physical_space,
        }
    }
}

impl SpdOperator for OwnedBnnDeflatedOperator {
    fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
        BnnDeflatedOperator::new(
            &self.op,
            &self.basis,
            self.local_precond.as_deref(),
            self.physical_space,
        )
        .apply_spd(r, z_out)
    }
}

/// Amortized cache reusing one `GEODE 0006` [`DeflationBasis`] across multiple forward timesteps,
/// Newton/contact solves, and reverse-mode IFT adjoint solves ($K^\top \lambda = g$), with built-in
/// Tier-1 Adelic dual-error guard telemetry (Open Problem #904).
#[derive(Clone, Debug)]
pub struct AmortizedDeflationCache {
    basis: Option<DeflationBasis>,
    topology_hash: u64,
    material_hash: u64,
    accel_key: Option<(bool, Option<[u8; 32]>, u64)>,
    cumulative_drift: f64,
    custom_drift_tol: bool,
    basis_from_learned: bool,
    last_galerkin_shift: f64,
    telemetry: SlotTelemetry,
    last_adelic_guard: AdelicGuardTelemetry,
    pub drift_tol: f64,
    pub builds: usize,
    pub hits: usize,
    pub reprojections: usize,
}

#[inline]
fn accel_cache_key(accel: &dyn PhysicsAccelerator) -> (bool, Option<[u8; 32]>, u64) {
    let mut id_h = FNV1A_OFFSET;
    for &b in accel.descriptor().id.as_bytes() {
        id_h = fnv1a_mix(id_h, u64::from(b));
    }
    (accel.is_active(), accel.digest(), id_h)
}

impl Default for AmortizedDeflationCache {
    fn default() -> Self {
        Self {
            basis: None,
            topology_hash: 0,
            material_hash: 0,
            accel_key: None,
            cumulative_drift: 0.0,
            custom_drift_tol: false,
            basis_from_learned: false,
            last_galerkin_shift: 0.0,
            telemetry: SlotTelemetry::default(),
            last_adelic_guard: AdelicGuardTelemetry::default(),
            drift_tol: 0.15,
            builds: 0,
            hits: 0,
            reprojections: 0,
        }
    }
}

impl AmortizedDeflationCache {
    pub fn new(drift_tol: f64) -> Self {
        Self {
            custom_drift_tol: true,
            drift_tol: drift_tol.max(1e-4),
            ..Self::default()
        }
    }

    pub fn invalidate(&mut self) {
        self.basis = None;
        self.accel_key = None;
        self.cumulative_drift = 0.0;
        self.basis_from_learned = false;
        self.last_galerkin_shift = 0.0;
    }

    pub fn cached_basis(&self) -> Option<&DeflationBasis> {
        self.basis.as_ref()
    }

    /// Whether the currently cached basis was produced by an active learned accelerator
    /// (as opposed to pure analytical FP64 `ZeroModel` near-nullspace columns).
    #[inline]
    pub fn basis_from_learned(&self) -> bool {
        self.basis.is_some() && self.basis_from_learned
    }

    /// Relative Galerkin Cholesky shift recorded when the current basis was validated.
    #[inline]
    pub fn last_galerkin_shift(&self) -> f64 {
        self.last_galerkin_shift
    }

    /// Cumulative slot-level call & fallback counters for this deflation cache.
    #[inline]
    pub fn telemetry(&self) -> SlotTelemetrySnapshot {
        self.telemetry.snapshot()
    }

    /// Latest Tier-1 Adelic dual-error guard snapshot recorded on this cache.
    #[inline]
    pub fn last_adelic_guard(&self) -> AdelicGuardTelemetry {
        self.last_adelic_guard
    }

    /// Record a Tier-1 Adelic guard outcome (incrementing `SlotTelemetry` and snapshotting telemetry).
    pub fn record_adelic_outcome(&mut self, mut outcome: AdelicGuardTelemetry) {
        self.telemetry.record(outcome.fallback_triggered);
        outcome.slot = self.telemetry.snapshot();
        self.last_adelic_guard = outcome;
    }

    /// Attach the certified pure-FP64 `ZeroModel` recovery residual & certificate after a
    /// pre-solve basis rejection inside [`Self::get_or_build`].
    pub fn update_last_adelic_recovery(
        &mut self,
        true_rel_res: f64,
        residual_drift: f64,
        ritz_cert: LanczosRitzCertificate,
    ) {
        self.last_adelic_guard.true_rel_res = true_rel_res;
        self.last_adelic_guard.residual_drift = residual_drift;
        self.last_adelic_guard.ritz_cert = ritz_cert;
        self.last_adelic_guard.slot = self.telemetry.snapshot();
    }

    fn build_zero_model_basis(
        op: &DimensionlessOperatorSpec,
        v_null: &[Vec<f64>],
    ) -> Option<DeflationBasis> {
        if v_null.is_empty() {
            return None;
        }
        DeflationBasis::from_raw_columns(op, &[], v_null, 1, 2.0 / 3.0)
            .ok()
            .filter(|b| b.rank > 0)
    }

    /// Return the cached [`DeflationBasis`] if `op` has matching topology, matching accelerator
    /// identity/digest, and relative subspace drift below tolerance — re-projecting $\tilde{K}_t V_s$,
    /// $E_t$, and its Cholesky factor whenever `material_hash` changes within tolerance — otherwise
    /// query `accel.build_deflation_basis(op)` with Tier-1 Adelic Galerkin/FP16 validation,
    /// falling back to a deterministic FP64 `ZeroModel` `v_null` basis on any violation.
    pub fn get_or_build(
        &mut self,
        op: &DimensionlessOperatorSpec,
        accel: &dyn PhysicsAccelerator,
        v_null: &[Vec<f64>],
    ) -> Option<&DeflationBasis> {
        let req_key = accel_cache_key(accel);
        let eff_tol = if self.custom_drift_tol {
            self.drift_tol
        } else {
            accel
                .deflation_drift_tol()
                .filter(|t| t.is_finite() && *t > 0.0)
                .unwrap_or(self.drift_tol)
        };
        if self.accel_key == Some(req_key)
            && self.topology_hash == op.topology_hash
            && let Some(ref mut b) = self.basis
        {
            if self.material_hash == op.material_hash {
                self.hits += 1;
                return self.basis.as_ref();
            }
            let drift = b.grassmann_drift(op);
            if drift.is_finite()
                && self.cumulative_drift + drift <= eff_tol
                && b.reproject(op).is_ok()
                && let Ok(shift) = b.validate_galerkin_spd()
            {
                (self.material_hash, self.cumulative_drift) =
                    (op.material_hash, self.cumulative_drift + drift);
                self.last_galerkin_shift = shift;
                (self.hits, self.reprojections) = (self.hits + 1, self.reprojections + 1);
                return self.basis.as_ref();
            }
        }

        let mut from_learned = false;
        let mut galerkin_shift = 0.0f64;
        let built = match accel.build_deflation_basis(op, v_null) {
            Some(Ok(b)) if b.rank > 0 => match b.validate_galerkin_spd() {
                Ok(shift) => {
                    from_learned = accel.is_active();
                    galerkin_shift = shift;
                    Some(b)
                }
                Err(reason) => {
                    self.record_adelic_outcome(AdelicGuardTelemetry {
                        quantized_fp16: accel.is_quantized(),
                        fallback_triggered: true,
                        reason,
                        galerkin_shift: if reason
                            == AdelicGuardReason::GalerkinCholeskyShiftExceeded
                        {
                            f64::INFINITY
                        } else {
                            0.0
                        },
                        ..AdelicGuardTelemetry::default()
                    });
                    Self::build_zero_model_basis(op, v_null)
                }
            },
            Some(Ok(_)) => {
                // Learned accelerator returned an empty/zero-rank basis -> fallback to ZeroModel.
                if accel.is_active() {
                    self.record_adelic_outcome(AdelicGuardTelemetry {
                        quantized_fp16: accel.is_quantized(),
                        fallback_triggered: true,
                        reason: AdelicGuardReason::NonFiniteBasis,
                        ..AdelicGuardTelemetry::default()
                    });
                }
                Self::build_zero_model_basis(op, v_null)
            }
            Some(Err(err)) => {
                let msg = err.to_string().to_ascii_lowercase();
                let reason = if msg.contains("non-finite") || msg.contains("nan") {
                    AdelicGuardReason::NonFiniteBasis
                } else {
                    AdelicGuardReason::GalerkinCholeskyShiftExceeded
                };
                self.record_adelic_outcome(AdelicGuardTelemetry {
                    quantized_fp16: accel.is_quantized(),
                    fallback_triggered: true,
                    reason,
                    galerkin_shift: if reason == AdelicGuardReason::GalerkinCholeskyShiftExceeded {
                        f64::INFINITY
                    } else {
                        0.0
                    },
                    ..AdelicGuardTelemetry::default()
                });
                Self::build_zero_model_basis(op, v_null)
            }
            None => Self::build_zero_model_basis(op, v_null),
        };
        (self.cumulative_drift, self.basis) = (0.0, built);
        self.basis_from_learned = from_learned;
        self.last_galerkin_shift = galerkin_shift;
        if self.basis.is_some() {
            (self.topology_hash, self.material_hash) = (op.topology_hash, op.material_hash);
            self.accel_key = Some(req_key);
            self.builds += 1;
        } else {
            self.accel_key = None;
        }
        self.basis.as_ref()
    }

    /// Store an externally constructed [`DeflationBasis`] (e.g. deterministic smooth basis or
    /// custom learned basis) into the amortization cache.
    pub fn store(&mut self, op: &DimensionlessOperatorSpec, basis: DeflationBasis) {
        self.topology_hash = op.topology_hash;
        self.material_hash = op.material_hash;
        self.accel_key = Some(accel_cache_key(&super::ZeroModelAccelerator));
        self.cumulative_drift = 0.0;
        self.basis_from_learned = false;
        self.last_galerkin_shift = 0.0;
        self.builds += 1;
        self.basis = Some(basis);
    }
}

/// Evaluate the Tier-1 Adelic dual-error PCG guard (Open Problem #904): checks finiteness,
/// true FP64 residual drift $\epsilon_{\text{drift}} \le \max(10\cdot\text{tol}, 10^{-7})$,
/// zero-matvec [`LanczosRitzCertificate`] validity, and target residual convergence.
pub fn check_adelic_pcg_guard(
    true_rel_res: f64,
    rel_res_rec: f64,
    cert: &LanczosRitzCertificate,
    tol: f64,
    u_all_finite: bool,
) -> Result<f64, AdelicGuardReason> {
    if !u_all_finite || !true_rel_res.is_finite() || !rel_res_rec.is_finite() {
        return Err(AdelicGuardReason::NonFiniteBasis);
    }
    let residual_drift = (true_rel_res - rel_res_rec).abs();
    let drift_tol = (10.0 * tol).max(1e-7);
    if !residual_drift.is_finite() || residual_drift > drift_tol {
        return Err(AdelicGuardReason::ResidualDriftExceeded);
    }
    if cert.iters > 0 {
        let bad_spectrum = !(cert.lambda_min_est.is_finite() && cert.lambda_min_est > 0.0)
            || !cert.cond_est.is_finite();
        let bad_unconverged_ritz = true_rel_res > tol
            && (cert.cond_est > 1e8 || cert.min_eig_residual_bound > 0.5 * cert.lambda_min_est);
        if bad_spectrum || bad_unconverged_ritz {
            return Err(AdelicGuardReason::RitzCertificateFailed);
        }
    }
    if true_rel_res > tol {
        return Err(AdelicGuardReason::NonConvergedResidual);
    }
    Ok(residual_drift)
}

fn true_free_rel_residual(
    k_mat: &CsrMatrix,
    eff_rhs: &[f64],
    u: &[f64],
    free_mask: &[bool],
    b_norm: f64,
) -> f64 {
    let n = k_mat.n_rows;
    let mut ku = vec![0.0f64; n];
    if k_mat.apply(u, &mut ku).is_err() {
        return f64::INFINITY;
    }
    let mut r_sq = 0.0f64;
    for i in 0..n {
        if free_mask.get(i).copied().unwrap_or(true) {
            let ri = eff_rhs[i] - ku[i];
            if !ri.is_finite() {
                return f64::INFINITY;
            }
            r_sq += ri * ri;
        }
    }
    let r_norm = r_sq.sqrt();
    if b_norm <= 1e-18 {
        r_norm
    } else {
        r_norm / (b_norm + 1e-30)
    }
}

/// Optional Rayleigh-optimal warm start $u_0 = \alpha^* D^{-1/2}\tilde{u}_0$ guaranteeing strict
/// energy and residual reduction before residual-shift PCG (`K du = eff_rhs - K u0`).
fn build_rayleigh_warm_start(
    k_mat: &CsrMatrix,
    eff_rhs: &[f64],
    spec: &DimensionlessOperatorSpec,
    accel: &dyn PhysicsAccelerator,
    b_norm: f64,
) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    if b_norm <= 1e-18 || !accel.is_active() {
        return None;
    }
    let u_tilde = accel.predict_warm_start(spec)?.ok()?;
    if u_tilde.len() != spec.n {
        return None;
    }
    if u_tilde
        .iter()
        .zip(&spec.free_mask)
        .any(|(&v, &f)| f && !v.is_finite())
    {
        return None;
    }
    let mut u0 = spec.unwhiten_sol(&u_tilde);
    let mut ku0 = vec![0.0f64; spec.n];
    k_mat.apply(&u0, &mut ku0).ok()?;
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for i in 0..spec.n {
        if spec.free_mask[i] {
            num += eff_rhs[i] * u0[i];
            den += u0[i] * ku0[i];
        }
    }
    if !(den.is_finite() && den > 1e-30 && num.is_finite()) {
        return None;
    }
    let alpha = num / den;
    if !alpha.is_finite() || alpha == 0.0 {
        return None;
    }
    let mut r0 = vec![0.0f64; spec.n];
    let mut r0_sq = 0.0f64;
    for i in 0..spec.n {
        if spec.free_mask[i] {
            u0[i] *= alpha;
            let ri = eff_rhs[i] - alpha * ku0[i];
            if !ri.is_finite() {
                return None;
            }
            r0[i] = ri;
            r0_sq += ri * ri;
        } else {
            u0[i] = 0.0;
        }
    }
    let r0_norm = r0_sq.sqrt();
    (r0_norm.is_finite() && r0_norm < 0.999 * b_norm).then_some((u0, r0, r0_norm))
}

/// Run certified PCG (`solve_csr_pcg_certified`, zero extra matvecs during iteration) with the
/// amortized `GEODE 0006` deflation basis, optional Rayleigh-optimal warm start, and Tier-1 Adelic
/// dual-error guard (Open Problem #904).
///
/// On ANY FP16 residual drift, Galerkin instability, Ritz certification failure, or non-convergence
/// under a learned basis or warm start, automatically invalidates the learned basis, logs a
/// [`SlotTelemetry`] fallback + [`AdelicGuardTelemetry`], and cleanly re-solves on pure FP64
/// `ZeroModel` (`v_null` + `local_precond`).
pub fn solve_csr_pcg_adelic_guarded(
    k_mat: &CsrMatrix,
    eff_rhs: &[f64],
    u_out: &mut [f64],
    spec: &DimensionlessOperatorSpec,
    accel: &dyn PhysicsAccelerator,
    cache: &mut AmortizedDeflationCache,
    opts: (&[Vec<f64>], Option<&dyn SpdOperator>, f64, usize),
) -> SimSolveResult<(usize, f64)> {
    let (v_null, local_precond, tol, max_iters) = opts;
    let free_mask = &spec.free_mask;
    let b_norm = eff_rhs
        .iter()
        .zip(free_mask)
        .filter_map(|(&bi, &f)| f.then_some(bi * bi))
        .sum::<f64>()
        .sqrt();

    let prev_fallbacks = cache.telemetry().fallbacks;
    let basis_opt = cache.get_or_build(spec, accel, v_null).cloned();
    let build_rejected = cache.telemetry().fallbacks > prev_fallbacks;
    let warm = build_rayleigh_warm_start(k_mat, eff_rhs, spec, accel, b_norm);
    let used_learned = cache.basis_from_learned() || warm.is_some();
    let galerkin_shift = cache.last_galerkin_shift();
    let quantized_fp16 = accel.is_quantized();

    let primary = if let Some((u0, r0, r0_norm)) = warm {
        let rel0 = r0_norm / (b_norm + 1e-30);
        if rel0 <= tol {
            u_out.copy_from_slice(&u0);
            Ok((0usize, rel0, LanczosRitzCertificate::default()))
        } else {
            let eff_tol = (tol * (b_norm / r0_norm.max(1e-30))).clamp(tol, 0.5);
            let mut du = vec![0.0f64; spec.n];
            let res = if let Some(ref basis) = basis_opt {
                let bnn = BnnDeflatedOperator::new(spec, basis, local_precond, true);
                solve_csr_pcg_certified(
                    k_mat,
                    &r0,
                    &mut du,
                    Some(&bnn),
                    Some(free_mask),
                    eff_tol,
                    max_iters,
                )
            } else {
                solve_csr_pcg_certified(
                    k_mat,
                    &r0,
                    &mut du,
                    local_precond,
                    Some(free_mask),
                    eff_tol,
                    max_iters,
                )
            };
            res.map(|(it, rr, cert)| {
                for i in 0..spec.n {
                    u_out[i] = u0[i] + du[i];
                }
                (it, rr * rel0, cert)
            })
        }
    } else if let Some(ref basis) = basis_opt {
        let bnn = BnnDeflatedOperator::new(spec, basis, local_precond, true);
        solve_csr_pcg_certified(
            k_mat,
            eff_rhs,
            u_out,
            Some(&bnn),
            Some(free_mask),
            tol,
            max_iters,
        )
    } else {
        solve_csr_pcg_certified(
            k_mat,
            eff_rhs,
            u_out,
            local_precond,
            Some(free_mask),
            tol,
            max_iters,
        )
    };

    let (iters, rel_res_rec, cert, true_rel_res, guard_res) = match primary {
        Ok((it, rr, cert)) => {
            let all_fin = u_out.iter().all(|v| v.is_finite());
            let tr = if all_fin {
                true_free_rel_residual(k_mat, eff_rhs, u_out, free_mask, b_norm)
            } else {
                f64::INFINITY
            };
            let gr = check_adelic_pcg_guard(tr, rr, &cert, tol, all_fin);
            (it, rr, cert, tr, gr)
        }
        Err(err) if used_learned => {
            let cert = LanczosRitzCertificate::default();
            let _ = err;
            (
                0,
                f64::INFINITY,
                cert,
                f64::INFINITY,
                Err(AdelicGuardReason::NonFiniteBasis),
            )
        }
        Err(err) => return Err(err),
    };

    if used_learned && let Err(reason) = guard_res {
        let drift = if true_rel_res.is_finite() && rel_res_rec.is_finite() {
            (true_rel_res - rel_res_rec).abs()
        } else {
            f64::INFINITY
        };
        cache.invalidate();
        u_out.fill(0.0);
        let zm_basis = AmortizedDeflationCache::build_zero_model_basis(spec, v_null);
        let (fb_iters, _fb_rec, fb_cert) = if let Some(ref b) = zm_basis {
            let bnn = BnnDeflatedOperator::new(spec, b, local_precond, true);
            solve_csr_pcg_certified(
                k_mat,
                eff_rhs,
                u_out,
                Some(&bnn),
                Some(free_mask),
                tol,
                max_iters,
            )?
        } else {
            solve_csr_pcg_certified(
                k_mat,
                eff_rhs,
                u_out,
                local_precond,
                Some(free_mask),
                tol,
                max_iters,
            )?
        };
        let fb_true_res = true_free_rel_residual(k_mat, eff_rhs, u_out, free_mask, b_norm);
        cache.record_adelic_outcome(AdelicGuardTelemetry {
            quantized_fp16,
            fallback_triggered: true,
            reason,
            residual_drift: drift,
            true_rel_res: fb_true_res,
            galerkin_shift,
            ritz_cert: if cert.iters > 0 { cert } else { fb_cert },
            slot: SlotTelemetrySnapshot::default(),
        });
        return Ok((fb_iters, fb_true_res));
    }

    let drift = match guard_res {
        Ok(d) => d,
        Err(_) => (true_rel_res - rel_res_rec).abs(),
    };
    if used_learned && etg_partition::should_grow_rank_from_ritz(&cert, 1.0e4) {
        // Post-hoc ETG Ritz growth trigger (Open Problem #903): invalidate the cached basis
        // so the next solve rebuilds/re-enriches the deflation subspace.
        cache.invalidate();
    }
    if build_rejected {
        cache.update_last_adelic_recovery(true_rel_res, drift, cert);
    } else {
        cache.record_adelic_outcome(AdelicGuardTelemetry {
            quantized_fp16,
            fallback_triggered: false,
            reason: AdelicGuardReason::None,
            residual_drift: drift,
            true_rel_res,
            galerkin_shift,
            ritz_cert: cert,
            slot: SlotTelemetrySnapshot::default(),
        });
    }
    Ok((iters, true_rel_res))
}

/// Adelic dual-error guarded wrapper around [`solve_csr_pcg_certified`] for all live
/// GEODE-preconditioned PCG sites (Dirac–Schur interface, Hodge Maxwell HX, Contact AL-SSN,
/// Saltation, and NILSAS adjoints; Open Problem #904).
///
/// Computes exact FP64 true residual drift and validates the Lanczos–Sturm Ritz certificate;
/// on any guard violation or solver error under `precond`, resets `u_out` and cleanly re-solves
/// on pure FP64 `ZeroModel` (`fallback_precond`).
pub fn solve_csr_pcg_certified_adelic_guarded(
    k_mat: &CsrMatrix,
    rhs: &[f64],
    u_out: &mut [f64],
    precond: Option<&dyn SpdOperator>,
    fallback_precond: Option<&dyn SpdOperator>,
    free_mask: Option<&[bool]>,
    tol_max: (f64, usize),
) -> SimSolveResult<(usize, f64, LanczosRitzCertificate)> {
    let (tol, max_iters) = tol_max;
    let n = k_mat.n_rows;
    let all_free;
    let mask: &[bool] = match free_mask {
        Some(m) => m,
        None => {
            all_free = vec![true; n];
            &all_free
        }
    };
    let b_norm = rhs
        .iter()
        .zip(mask)
        .filter_map(|(&bi, &f)| f.then_some(bi * bi))
        .sum::<f64>()
        .sqrt();

    let primary = solve_csr_pcg_certified(k_mat, rhs, u_out, precond, free_mask, tol, max_iters);
    let tripped = match &primary {
        Ok((_, rr, cert)) => {
            let all_fin = u_out.iter().all(|v| v.is_finite());
            let tr = if all_fin {
                true_free_rel_residual(k_mat, rhs, u_out, mask, b_norm)
            } else {
                f64::INFINITY
            };
            check_adelic_pcg_guard(tr, *rr, cert, tol, all_fin).is_err()
        }
        Err(_) => true,
    };

    if precond.is_some() && tripped {
        u_out.fill(0.0);
        return solve_csr_pcg_certified(
            k_mat,
            rhs,
            u_out,
            fallback_precond,
            free_mask,
            tol,
            max_iters,
        );
    }
    primary
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::solve_csr_pcg;
    use gauge_geom::dec::{CellComplex, HodgeStar};

    #[test]
    fn bnn_deflated_operator_is_strictly_spd_and_reduces_pcg_iters() {
        let c = CellComplex::from_grid_2d(10, 10, 1.0, 1.0).expect("grid");
        let mut hs = HodgeStar::unit(&c);
        // 1000x heterogeneous conductivity jump
        for (ei, &[u, _]) in c.edge_nodes.iter().enumerate() {
            hs.star1[ei] = if (u as usize % 10) < 5 { 1000.0 } else { 1.0 };
        }
        let mut diag_pin = vec![0.0; c.n0];
        let mut free = vec![true; c.n0];
        for i in 0..10 {
            free[i] = false;
            diag_pin[i] = 1.0;
        }
        let k = c
            .assemble_laplacian_0(&hs.star1, Some(&diag_pin))
            .expect("L");
        let pos: Vec<[f32; 3]> = c
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let spec =
            DimensionlessOperatorSpec::from_csr(&k, pos, free.clone(), 0, AxiomMask::POISSON)
                .expect("spec");

        // Build smooth candidate deflation modes (low-frequency Fourier modes).
        let mut raw_cols = Vec::new();
        for kx in 1..=3 {
            for ky in 1..=3 {
                let col: Vec<f64> = (0..c.n0)
                    .map(|idx| {
                        let x = (idx % 10) as f64 / 9.0;
                        let y = (idx / 10) as f64 / 9.0;
                        (std::f64::consts::PI * kx as f64 * x).sin()
                            * (std::f64::consts::PI * ky as f64 * y).sin()
                    })
                    .collect();
                raw_cols.push(col);
            }
        }
        let v_null = vec![vec![1.0; c.n0]];
        let basis = DeflationBasis::from_raw_columns(&spec, &raw_cols, &v_null, 2, 2.0 / 3.0)
            .expect("basis");
        assert!(basis.rank >= 6);

        let bnn = BnnDeflatedOperator::new(&spec, &basis, None, true);
        // Verify strict symmetry and positive-definiteness on random vectors.
        let r1: Vec<f64> = (0..c.n0)
            .map(|i| {
                if free[i] {
                    ((i * 7 + 3) % 13) as f64 - 6.0
                } else {
                    0.0
                }
            })
            .collect();
        let r2: Vec<f64> = (0..c.n0)
            .map(|i| {
                if free[i] {
                    ((i * 11 + 5) % 17) as f64 - 8.0
                } else {
                    0.0
                }
            })
            .collect();
        let mut z1 = vec![0.0; c.n0];
        let mut z2 = vec![0.0; c.n0];
        bnn.apply_spd(&r1, &mut z1).expect("z1");
        bnn.apply_spd(&r2, &mut z2).expect("z2");
        let r1z1: f64 = r1.iter().zip(&z1).map(|(a, b)| a * b).sum();
        let r1z2: f64 = r1.iter().zip(&z2).map(|(a, b)| a * b).sum();
        let r2z1: f64 = r2.iter().zip(&z1).map(|(a, b)| a * b).sum();
        assert!(r1z1 > 0.0);
        assert!((r1z2 - r2z1).abs() < 1e-10 * r1z2.abs().max(1.0));

        // Compare Jacobi PCG vs BNN Deflated PCG.
        let rhs: Vec<f64> = (0..c.n0)
            .map(|i| {
                if free[i] {
                    1.0 + 0.1 * (i % 7) as f64
                } else {
                    0.0
                }
            })
            .collect();
        let mut x_jac = vec![0.0; c.n0];
        let mut x_bnn = vec![0.0; c.n0];
        let (it_jac, res_jac) =
            solve_csr_pcg(&k, &rhs, &mut x_jac, None, Some(&free), 1e-10, 400).expect("jac");
        let (it_bnn, res_bnn) =
            solve_csr_pcg(&k, &rhs, &mut x_bnn, Some(&bnn), Some(&free), 1e-10, 400).expect("bnn");
        assert!(res_jac <= 1e-10 && res_bnn <= 1e-10);
        assert!(
            it_bnn < it_jac,
            "BNN deflation should cut PCG iterations: {it_bnn} vs {it_jac}"
        );

        // Amortized cache reuses basis on identical/near-identical operator.
        let mut cache = AmortizedDeflationCache::default();
        cache.store(&spec, basis);
        let hit = cache.get_or_build(&spec, &crate::accel::ZeroModelAccelerator, &v_null);
        assert!(hit.is_some());
        assert_eq!(cache.builds, 1);
        assert_eq!(cache.hits, 1);
    }

    #[test]
    fn node_features_12_match_canonical_contract_and_cache_reprojects_on_material_drift() {
        let c = CellComplex::from_grid_2d(6, 6, 0.5, 0.5).expect("grid");
        let n = c.n0;
        let mut hs = HodgeStar::unit(&c);
        for (ei, &[u, _]) in c.edge_nodes.iter().enumerate() {
            hs.star1[ei] = if (u as usize % 6) < 3 { 10.0 } else { 1.0 };
        }
        let mut free = vec![true; n];
        let mut pin = vec![0.0; n];
        free[0] = false;
        pin[0] = 1.0;
        let k0 = c.assemble_laplacian_0(&hs.star1, Some(&pin)).expect("K0");
        let pos: Vec<[f32; 3]> = c
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let spec0 = DimensionlessOperatorSpec::from_csr(
            &k0,
            pos.clone(),
            free.clone(),
            1,
            AxiomMask::MAXWELL,
        )
        .expect("spec0");
        let feats0 = spec0.extract_node_features_12();
        assert_eq!(feats0.len(), n * 12);
        // Flat z-axis (span == 0 < 1e-9) maps cleanly to 0.0, not -1.0!
        for i in 0..n {
            assert_eq!(feats0[i * 12 + 2], 0.0);
            assert_eq!(feats0[i * 12 + 7], if free[i] { 1.0 } else { 0.0 });
            // Cochain grade 1 => one-hot at channel 8 + 1 = 9
            assert_eq!(feats0[i * 12 + 8], 0.0);
            assert_eq!(feats0[i * 12 + 9], 1.0);
            assert_eq!(feats0[i * 12 + 10], 0.0);
            assert_eq!(feats0[i * 12 + 11], 0.0);
        }

        // Exact scaling invariance K -> 1e5 * K and translation+scale invariance of coordinates
        let hs_scaled = HodgeStar {
            star1: hs.star1.iter().map(|&v| v * 1e5).collect(),
            ..hs.clone()
        };
        let k_scaled = c
            .assemble_laplacian_0(&hs_scaled.star1, Some(&pin))
            .expect("K scaled");
        let pos_shift: Vec<[f32; 3]> = pos
            .iter()
            .map(|p| [p[0] * 3.5 + 10.0, p[1] * 3.5 - 4.0, 2.0])
            .collect();
        let spec_scaled = DimensionlessOperatorSpec::from_csr(
            &k_scaled,
            pos_shift,
            free.clone(),
            1,
            AxiomMask::MAXWELL,
        )
        .expect("spec_scaled");
        let feats_scaled = spec_scaled.extract_node_features_12();
        for i in 1..n {
            for ch in 0..12 {
                assert!(
                    (feats0[i * 12 + ch] - feats_scaled[i * 12 + ch]).abs() < 1e-4,
                    "feature mismatch at node {i} ch {ch}: {} vs {}",
                    feats0[i * 12 + ch],
                    feats_scaled[i * 12 + ch]
                );
            }
        }

        // Mild material perturbation (3%) triggers reproject (not stale K0, not full rebuild)
        let v_null = vec![vec![1.0; n]];
        let basis0 = DeflationBasis::from_raw_columns(&spec0, &[], &v_null, 1, 2.0 / 3.0).unwrap();
        assert_eq!(basis0.grassmann_drift(&spec0), 0.0);
        let mut cache = AmortizedDeflationCache::new(0.2);
        cache.store(&spec0, basis0);

        let mut hs1 = hs.clone();
        for (ei, s) in hs1.star1.iter_mut().enumerate() {
            *s *= 1.0 + 0.04 * ((ei % 3) as f64);
        }
        let k1 = c.assemble_laplacian_0(&hs1.star1, Some(&pin)).expect("K1");
        let spec1 =
            DimensionlessOperatorSpec::from_csr(&k1, pos, free, 1, AxiomMask::MAXWELL).unwrap();
        assert_ne!(spec1.material_hash, spec0.material_hash);
        let b1 = cache
            .get_or_build(&spec1, &crate::accel::ZeroModelAccelerator, &v_null)
            .expect("reprojected basis");
        assert_eq!(b1.operator_hash, spec1.material_hash);
        // After reprojection, drift relative to spec1 must be 0.0!
        assert!(b1.grassmann_drift(&spec1) < 1e-14);
        assert_eq!(cache.builds, 1);
        assert_eq!(cache.hits, 1);
        assert_eq!(cache.reprojections, 1);
    }

    #[test]
    fn gate7_adelic_guard_rejects_fp16_corruption_galerkin_instability_and_ritz_failure() {
        use crate::accel::{SolverBackendKind, SolverDescriptor};
        use crate::port_hamiltonian::{AmortizedSolveCtx, GenericLinearProblem};

        let c = CellComplex::from_grid_2d(8, 8, 1.0, 1.0).expect("grid");
        let n = c.n0;
        let mut hs = HodgeStar::unit(&c);
        for (ei, &[u, _]) in c.edge_nodes.iter().enumerate() {
            hs.star1[ei] = if (u as usize % 8) < 4 { 200.0 } else { 1.0 };
        }
        let mut free = vec![true; n];
        let mut pin = vec![0.0; n];
        for i in 0..8 {
            free[i] = false;
            pin[i] = 1.0;
        }
        let k = c.assemble_laplacian_0(&hs.star1, Some(&pin)).expect("K");
        let pos: Vec<[f32; 3]> = c
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let prob = GenericLinearProblem {
            k_mat: k.clone(),
            free_mask: free.clone(),
            node_pos: pos,
            cochain_grade: 0,
            axiom_mask: AxiomMask::POISSON,
        };
        let rhs: Vec<f64> = (0..n)
            .map(|i| {
                if free[i] {
                    1.0 + 0.3 * (i as f64).sin()
                } else {
                    0.0
                }
            })
            .collect();
        let v_null = vec![vec![1.0; n]];
        let tol = 1e-10;

        // 1. Galerkin Cholesky shift > 1e-9 must be rejected immediately.
        let near_singular = [1.0, 1.0, 1.0, 1.0 - 1e-5];
        assert!(
            factor_galerkin_spd_cholesky(&near_singular, 2).is_none(),
            "indefinite/shift>1e-9 Galerkin matrix must be rejected"
        );
        let exact_spd = [2.0, 0.5, 0.5, 2.0];
        let (_, shift0) = factor_galerkin_spd_cholesky(&exact_spd, 2).expect("exact SPD");
        assert_eq!(shift0, 0.0);

        // 2. Direct check_adelic_pcg_guard triggers on FP16 residual drift & bad Ritz spectra.
        let good_cert = LanczosRitzCertificate {
            lambda_min_est: 0.5,
            lambda_max_est: 20.0,
            cond_est: 40.0,
            min_eig_residual_bound: 1e-6,
            iters: 10,
        };
        assert!(check_adelic_pcg_guard(1e-11, 1e-11, &good_cert, tol, true).is_ok());
        assert_eq!(
            check_adelic_pcg_guard(1e-5, 1e-11, &good_cert, tol, true),
            Err(AdelicGuardReason::ResidualDriftExceeded)
        );
        let bad_ritz = LanczosRitzCertificate {
            lambda_min_est: -1e-4,
            lambda_max_est: 10.0,
            cond_est: f64::INFINITY,
            min_eig_residual_bound: 1.0,
            iters: 12,
        };
        assert_eq!(
            check_adelic_pcg_guard(1e-11, 1e-11, &bad_ritz, tol, true),
            Err(AdelicGuardReason::RitzCertificateFailed)
        );
        let bad_unconverged_ritz = LanczosRitzCertificate {
            lambda_min_est: 1e-6,
            lambda_max_est: 1e4,
            cond_est: 1e10,
            min_eig_residual_bound: 1e-5,
            iters: 25,
        };
        assert_eq!(
            check_adelic_pcg_guard(1e-4, 1e-4, &bad_unconverged_ritz, tol, true),
            Err(AdelicGuardReason::RitzCertificateFailed)
        );

        // 3. Adversarial FP16-quantized accelerator returning NaN basis, forged Cholesky, and
        //    singular/shift>1e-9 Galerkin matrix must auto-fallback to FP64 ZeroModel with < tol!
        #[derive(Clone, Copy)]
        enum CorruptMode {
            NanColumns,
            ForgedCholesky,
            ShiftExceeded,
            ZeroRank,
        }
        struct CorruptFp16Geode(CorruptMode);
        impl PhysicsAccelerator for CorruptFp16Geode {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: "test.fp16.corrupt".to_owned(),
                    name: "Corrupt FP16 GEODE".to_owned(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0006".to_owned(),
                }
            }
            fn is_quantized(&self) -> bool {
                true
            }
            fn build_deflation_basis(
                &self,
                op: &DimensionlessOperatorSpec,
                _v_null: &[Vec<f64>],
            ) -> Option<SimSolveResult<DeflationBasis>> {
                match self.0 {
                    CorruptMode::NanColumns => {
                        let mut bad = vec![1.0; op.n];
                        bad[op.n / 2] = f64::NAN;
                        Some(DeflationBasis::from_raw_columns(op, &[bad], &[], 1, 0.5))
                    }
                    CorruptMode::ForgedCholesky => Some(Ok(DeflationBasis {
                        n: op.n,
                        rank: 1,
                        v_smoothed: vec![1.0; op.n],
                        k_v_smoothed: vec![-1.0; op.n],
                        e_mat: vec![-1.0],
                        e_chol: vec![1.0],
                        operator_hash: op.material_hash,
                    })),
                    CorruptMode::ShiftExceeded => {
                        // Two identical columns produce rank-1 singular Galerkin E requiring huge shift.
                        let mut v = vec![0.0; op.n];
                        for i in 0..op.n {
                            if op.free_mask[i] {
                                v[i] = 1.0;
                            }
                        }
                        let mut kv = vec![0.0; op.n];
                        let _ = op.k_tilde.apply(&v, &mut kv);
                        for (kvi, &f) in kv.iter_mut().zip(&op.free_mask) {
                            if !f {
                                *kvi = 0.0;
                            }
                        }
                        let dot: f64 = v.iter().zip(&kv).map(|(&a, &b)| a * b).sum();
                        let v2 = [v.clone(), v].concat();
                        let kv2 = [kv.clone(), kv].concat();
                        Some(Ok(DeflationBasis {
                            n: op.n,
                            rank: 2,
                            v_smoothed: v2,
                            k_v_smoothed: kv2,
                            e_mat: vec![dot, dot, dot, dot - 1e-4 * dot],
                            e_chol: vec![dot.sqrt(), 0.0, dot.sqrt(), 1.0],
                            operator_hash: op.material_hash,
                        }))
                    }
                    CorruptMode::ZeroRank => Some(Ok(DeflationBasis {
                        n: op.n,
                        rank: 0,
                        v_smoothed: Vec::new(),
                        k_v_smoothed: Vec::new(),
                        e_mat: Vec::new(),
                        e_chol: Vec::new(),
                        operator_hash: op.material_hash,
                    })),
                }
            }
        }

        for (mode, expected_reason) in [
            (CorruptMode::NanColumns, AdelicGuardReason::NonFiniteBasis),
            (
                CorruptMode::ForgedCholesky,
                AdelicGuardReason::GalerkinCholeskyShiftExceeded,
            ),
            (
                CorruptMode::ShiftExceeded,
                AdelicGuardReason::GalerkinCholeskyShiftExceeded,
            ),
            (CorruptMode::ZeroRank, AdelicGuardReason::NonFiniteBasis),
        ] {
            let accel = CorruptFp16Geode(mode);
            let mut cache = AmortizedDeflationCache::default();
            let mut u = vec![0.0; n];
            let mut ctx = AmortizedSolveCtx {
                accel: &accel,
                cache: &mut cache,
                v_null: &v_null,
                local_precond: None,
                tol,
                max_iters: 400,
            };
            let (iters, rel_res) = prob
                .solve_amortized(&rhs, &mut u, &mut ctx)
                .expect("ZeroModel recovery must succeed");
            assert!(
                iters > 0 && rel_res <= tol && u.iter().all(|v| v.is_finite()),
                "recovered FP64 ZeroModel solve must achieve < tol: rel_res={rel_res}"
            );
            let guard = cache.last_adelic_guard();
            assert!(guard.quantized_fp16);
            assert!(guard.fallback_triggered);
            assert_eq!(guard.reason, expected_reason);
            assert!(guard.true_rel_res <= tol);
            assert_eq!(cache.telemetry().fallbacks, 1);
            assert!(!cache.basis_from_learned());
        }

        // 4. Adversarial learned basis that passes Galerkin build yet breaks PCG convergence
        //    (poisoned k_v_smoothed with extreme mismatch 1e-12 vs actual K_tilde) must trigger
        //    post-PCG Adelic fallback, invalidate the learned basis, log SlotTelemetry fallback,
        //    and cleanly re-solve to < tol on pure FP64 ZeroModel!
        struct PoisonedPostSolveGeode;
        impl PhysicsAccelerator for PoisonedPostSolveGeode {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: "test.fp16.post_poison".to_owned(),
                    name: "Post-Solve Poisoned FP16 GEODE".to_owned(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0006".to_owned(),
                }
            }
            fn is_quantized(&self) -> bool {
                true
            }
            fn build_deflation_basis(
                &self,
                op: &DimensionlessOperatorSpec,
                _v_null: &[Vec<f64>],
            ) -> Option<SimSolveResult<DeflationBasis>> {
                // Self-consistent Galerkin basis using an adversarial wrong operator scale
                // (k_v_smoothed = 1e-17 * v_smoothed != op.k_tilde * v_smoothed): validate_galerkin_spd
                // accepts (v, kv, E=1e-17, L=3.16e-9), while BnnDeflatedOperator injects 1e17 along v,
                // causing FP64 residual drift / spectral blowup so the post-PCG Adelic guard triggers!
                let mut v = vec![0.0; op.n];
                for i in 0..op.n {
                    if op.free_mask[i] {
                        v[i] = if i % 2 == 0 { 1.0 } else { -1.0 };
                    }
                }
                let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                for x in &mut v {
                    *x /= nrm;
                }
                let e_val = 1e-17f64;
                let kv: Vec<f64> = v.iter().map(|&x| e_val * x).collect();
                Some(Ok(DeflationBasis {
                    n: op.n,
                    rank: 1,
                    v_smoothed: v,
                    k_v_smoothed: kv,
                    e_mat: vec![e_val],
                    e_chol: vec![e_val.sqrt()],
                    operator_hash: op.material_hash,
                }))
            }
        }
        let poisoned = PoisonedPostSolveGeode;
        let mut cache = AmortizedDeflationCache::default();
        let mut u = vec![0.0; n];
        let mut ctx = AmortizedSolveCtx {
            accel: &poisoned,
            cache: &mut cache,
            v_null: &v_null,
            local_precond: None,
            tol,
            max_iters: 400,
        };
        let (iters, rel_res) = prob
            .solve_amortized(&rhs, &mut u, &mut ctx)
            .expect("post-solve Adelic fallback must recover cleanly");
        assert!(
            iters > 0 && rel_res <= tol && u.iter().all(|v| v.is_finite()),
            "post-solve FP64 ZeroModel recovery must converge < tol: rel_res={rel_res}"
        );
        let guard = cache.last_adelic_guard();
        assert!(guard.quantized_fp16);
        assert!(
            guard.fallback_triggered,
            "poisoned basis causing PCG instability must trigger post-PCG Adelic fallback: {guard:?}"
        );
        assert!(
            matches!(
                guard.reason,
                AdelicGuardReason::ResidualDriftExceeded
                    | AdelicGuardReason::RitzCertificateFailed
                    | AdelicGuardReason::NonConvergedResidual
            ),
            "unexpected fallback reason: {:?}",
            guard.reason
        );
        assert!(
            cache.cached_basis().is_none() && !cache.basis_from_learned(),
            "learned basis must be invalidated after post-PCG Adelic fallback"
        );
        assert_eq!(cache.telemetry().fallbacks, 1);
        // Verify true residual independently against K u = rhs on free DOFs.
        let mut ku = vec![0.0; n];
        k.apply(&u, &mut ku).unwrap();
        let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
        let r_true = (0..n)
            .filter(|&i| free[i])
            .map(|i| (rhs[i] - ku[i]).powi(2))
            .sum::<f64>()
            .sqrt()
            / b_norm;
        assert!(r_true <= tol, "independent FP64 residual check: {r_true}");
    }

    #[test]
    fn pinned_dof_scaling_invariance_cache_accel_keying_and_rayleigh_warm_start() {
        use crate::accel::{SolverBackendKind, SolverDescriptor, ZeroModelAccelerator};

        let c = CellComplex::from_grid_2d(5, 5, 1.0, 1.0).expect("grid");
        let n = c.n0;
        let hs = HodgeStar::unit(&c);
        let mut free = vec![true; n];
        let mut pin = vec![0.0; n];
        free[0] = false;
        pin[0] = 1.0;
        let k = c.assemble_laplacian_0(&hs.star1, Some(&pin)).expect("K");
        let mut k_scaled = k.clone();
        for v in &mut k_scaled.vals {
            *v *= 1.0e5;
        }
        let pos: Vec<[f32; 3]> = c
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let spec0 = DimensionlessOperatorSpec::from_csr(
            &k,
            pos.clone(),
            free.clone(),
            0,
            AxiomMask::POISSON,
        )
        .unwrap();
        let spec_s = DimensionlessOperatorSpec::from_csr(
            &k_scaled,
            pos,
            free.clone(),
            0,
            AxiomMask::POISSON,
        )
        .unwrap();
        let (f0, fs) = (
            spec0.extract_node_features_12(),
            spec_s.extract_node_features_12(),
        );
        // Every DOF including pinned node 0 is strictly invariant under K -> alpha * K.
        for i in 0..n {
            for ch in 0..12 {
                assert!(
                    (f0[i * 12 + ch] - fs[i * 12 + ch]).abs() < 1e-5,
                    "pinned/free feature drift at node {i} ch {ch}: {} vs {}",
                    f0[i * 12 + ch],
                    fs[i * 12 + ch]
                );
            }
        }

        // Exact warm-start accelerator converges in 0 PCG iterations; digest swap invalidates cache.
        let rhs: Vec<f64> = (0..n).map(|i| if free[i] { 1.0 } else { 0.0 }).collect();
        let mut u_exact = vec![0.0; n];
        let (_, _) = solve_csr_pcg(&k, &rhs, &mut u_exact, None, Some(&free), 1e-13, 400).unwrap();
        let u_tilde_exact: Vec<f64> = u_exact
            .iter()
            .zip(&spec0.d_diag)
            .zip(&free)
            .map(|((&u, &d), &f)| if f { u * d.sqrt() } else { 0.0 })
            .collect();

        struct WarmAccel {
            digest: [u8; 32],
            u_tilde: Vec<f64>,
        }
        impl PhysicsAccelerator for WarmAccel {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: "test.warm.accel".to_owned(),
                    name: "Warm Accel".to_owned(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0006".to_owned(),
                }
            }
            fn digest(&self) -> Option<[u8; 32]> {
                Some(self.digest)
            }
            fn build_deflation_basis(
                &self,
                op: &DimensionlessOperatorSpec,
                v_null: &[Vec<f64>],
            ) -> Option<SimSolveResult<DeflationBasis>> {
                Some(DeflationBasis::from_raw_columns(
                    op,
                    &[],
                    v_null,
                    1,
                    2.0 / 3.0,
                ))
            }
            fn predict_warm_start(
                &self,
                _op: &DimensionlessOperatorSpec,
            ) -> Option<SimSolveResult<Vec<f64>>> {
                Some(Ok(self.u_tilde.clone()))
            }
        }

        let v_null = vec![vec![1.0; n]];
        let a1 = WarmAccel {
            digest: [1u8; 32],
            u_tilde: u_tilde_exact,
        };
        let a2 = WarmAccel {
            digest: [2u8; 32],
            u_tilde: vec![f64::NAN; n],
        };
        let mut cache = AmortizedDeflationCache::default();
        let mut u = vec![0.0; n];
        let (iters, rel) = solve_csr_pcg_adelic_guarded(
            &k,
            &rhs,
            &mut u,
            &spec0,
            &a1,
            &mut cache,
            (&v_null, None, 1e-10, 400),
        )
        .unwrap();
        assert_eq!(
            iters, 0,
            "exact Rayleigh warm start must converge in 0 PCG iters"
        );
        assert!(rel < 1e-10);
        assert_eq!(cache.builds, 1);

        // Switching to a new digest invalidates the cache (builds increments), and NaN warm start is safely skipped.
        let mut u2 = vec![0.0; n];
        let (_, rel2) = solve_csr_pcg_adelic_guarded(
            &k,
            &rhs,
            &mut u2,
            &spec0,
            &a2,
            &mut cache,
            (&v_null, None, 1e-10, 400),
        )
        .unwrap();
        assert!(rel2 < 1e-10 && u2.iter().all(|v| v.is_finite()));
        assert_eq!(
            cache.builds, 2,
            "digest swap must invalidate deflation cache"
        );

        // Switching back to ZeroModel also invalidates the learned basis.
        let _ = cache.get_or_build(&spec0, &ZeroModelAccelerator, &v_null);
        assert_eq!(
            cache.builds, 3,
            "ZeroModel switch must invalidate learned cache"
        );
        assert!(!cache.basis_from_learned());
    }
}
