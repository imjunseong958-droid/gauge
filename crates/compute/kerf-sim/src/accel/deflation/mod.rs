//! GEODE 0006 Operator-Space Dimensionless Whitening, Balanced Neumann–Neumann (BNN) SPD
//! Deflation, Grassmannian Amortized Subspace Cache, Dirac–Schur Zero-Shot Algebraic Composition,
//! Contact-Patch Boundary Augmentation, and Zero-Cost Lanczos–Sturm Ritz Certification.
//!
//! Pure `ZeroModel` mathematics inside `kerf-sim`:
//! - **Dimensionless Whitening:** $\tilde{K} = D^{-1/2} K D^{-1/2}$ ($\operatorname{diag}(\tilde{K}) = I$)
//!   removes physical unit & stiffness contrast across $10+$ orders of magnitude.
//! - **BNN SPD Deflation (Nabben & Vuik 2006; Tang et al. 2009):** For any SPD $\tilde{K}$, SPD
//!   local smoother $M_{\text{loc}}^{-1}$ (Jacobi, `HodgeAuxPreconditioner`, or `GEODE 0004` Sheaf
//!   V-cycle), and full-rank smoothed basis $V_s$ with $E = V_s^\top \tilde{K} V_s \succ 0$:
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
mod ritz;
mod skew_gmres;

pub use contact_patch::*;
pub use dirac_schur::*;
pub use ritz::*;
pub use skew_gmres::*;

use kerf_geom::dec::CsrMatrix;
use serde::{Deserialize, Serialize};

use super::{apply_spd_guarded, PhysicsAccelerator, SimSolveError, SimSolveResult, SpdOperator};

/// Canonical 8-Axiom bitmask (synced byte-for-byte with `geode/spec.py` & `kerf-geode`).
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
        let count = bits.count_ones();
        if count == 0 {
            return [0.0; 8];
        }
        let inv = 1.0 / (count as f32).sqrt();
        let mut out = [0.0f32; 8];
        for (i, slot) in out.iter_mut().enumerate() {
            if ((bits >> i) & 1) != 0 {
                *slot = inv;
            }
        }
        out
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

fn fnv1a_init() -> u64 {
    0xcbf2_9ce4_8422_2325
}

#[inline]
fn fnv1a_mix(mut h: u64, val: u64) -> u64 {
    h ^= val;
    h.wrapping_mul(0x0000_0100_0000_01b3)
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
        let raw_diag = k.diagonal();
        let mut d_diag = vec![1.0f64; n];
        let mut d_inv_sqrt = vec![1.0f64; n];
        for i in 0..n {
            if free[i] && raw_diag[i].is_finite() && raw_diag[i] > 1e-18 {
                d_diag[i] = raw_diag[i];
                d_inv_sqrt[i] = 1.0 / raw_diag[i].sqrt();
            }
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(k.nnz());
        let mut vals = Vec::with_capacity(k.nnz());
        row_ptr.push(0);
        let mut topo_h = fnv1a_mix(fnv1a_init(), n as u64);
        topo_h = fnv1a_mix(topo_h, u64::from(cochain_grade));
        topo_h = fnv1a_mix(topo_h, u64::from(axiom_mask.0));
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
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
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
            .filter(|&(_, &f)| f)
            .map(|(&d, _)| d)
            .collect();
        if diag_sorted.is_empty() {
            diag_sorted.extend_from_slice(&self.d_diag);
        }
        diag_sorted.sort_by(f64::total_cmp);
        let med_d = diag_sorted
            .get(diag_sorted.len() / 2)
            .copied()
            .unwrap_or(1.0)
            .max(1e-18);

        let grade_idx = usize::from(self.cochain_grade.min(3));
        let mut out = vec![0.0f32; n * 12];
        for i in 0..n {
            let p = self.node_pos[i];
            let mut x_hat = [0.0f32; 3];
            for a in 0..3 {
                let span = hi[a] - lo[a];
                x_hat[a] = if span < 1e-9 {
                    0.0
                } else {
                    2.0 * (p[a] - lo[a]) / span - 1.0
                };
            }
            let log_d = ((self.d_diag[i].max(1e-18) / med_d).log10()).clamp(-8.0, 8.0) / 8.0;
            let mut deg = 0usize;
            let mut off_sum = 0.0f64;
            let mut max_off = 0.0f64;
            for idx in self.k_tilde.row_ptr[i]..self.k_tilde.row_ptr[i + 1] {
                if self.k_tilde.col_idx[idx] == i {
                    continue;
                }
                let a = self.k_tilde.vals[idx].abs();
                if a > 1e-15 {
                    deg += 1;
                    off_sum += a;
                    max_off = max_off.max(a);
                }
            }
            let mean_off = off_sum / (deg.max(1) as f64);
            let aniso = ((max_off / (mean_off + 1e-6)) - 1.0).clamp(0.0, 8.0) / 4.0;
            let base = i * 12;
            out[base] = x_hat[0];
            out[base + 1] = x_hat[1];
            out[base + 2] = x_hat[2];
            out[base + 3] = log_d as f32;
            out[base + 4] = (off_sum.ln_1p() / 3.0).clamp(0.0, 2.0) as f32;
            out[base + 5] = ((deg as f64).ln_1p() / 4.0).clamp(0.0, 2.0) as f32;
            out[base + 6] = aniso as f32;
            out[base + 7] = if self.free_mask[i] { 1.0 } else { 0.0 };
            out[base + 8 + grade_idx] = 1.0;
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
        u_tilde
            .iter()
            .zip(&self.d_inv_sqrt)
            .zip(&self.free_mask)
            .map(|((&ui, &ds), &f)| if f { ui * ds } else { 0.0 })
            .collect()
    }
}

pub(super) fn factor_spd_cholesky(a: &[f64], r: usize) -> Option<Vec<f64>> {
    if r == 0 || a.len() != r * r {
        return None;
    }
    let mut l = vec![0.0f64; r * r];
    for i in 0..r {
        for j in 0..=i {
            let mut sum = a[i * r + j];
            for k in 0..j {
                sum -= l[i * r + k] * l[j * r + k];
            }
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
        let n = op.n;
        let mut kv_buf = vec![0.0f64; n];
        let mut k_v_smoothed = Vec::with_capacity(rank * n);
        for c in 0..rank {
            let col = &v_smoothed[c * n..(c + 1) * n];
            op.k_tilde
                .apply(col, &mut kv_buf)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            for (kvi, &f) in kv_buf.iter_mut().zip(&op.free_mask) {
                if !f {
                    *kvi = 0.0;
                }
            }
            k_v_smoothed.extend_from_slice(&kv_buf);
        }
        let mut e_mat = vec![0.0f64; rank * rank];
        for i in 0..rank {
            let vi = &v_smoothed[i * n..(i + 1) * n];
            for j in i..rank {
                let kvj = &k_v_smoothed[j * n..(j + 1) * n];
                let val: f64 = vi.iter().zip(kvj).map(|(&a, &b)| a * b).sum();
                e_mat[i * rank + j] = val;
                e_mat[j * rank + i] = val;
            }
            if e_mat[i * rank + i] < 1e-12 {
                e_mat[i * rank + i] = 1e-12;
            }
        }
        let e_chol = if rank == 0 {
            Vec::new()
        } else {
            factor_spd_cholesky(&e_mat, rank).unwrap_or_else(|| {
                let mut reg = e_mat.clone();
                let trace_scale = (0..rank)
                    .map(|i| reg[i * rank + i].abs())
                    .sum::<f64>()
                    .max(1.0)
                    / (rank as f64);
                for shift in [1e-12, 1e-9, 1e-6, 1e-3] {
                    for i in 0..rank {
                        reg[i * rank + i] = e_mat[i * rank + i] + shift * trace_scale;
                    }
                    if let Some(l) = factor_spd_cholesky(&reg, rank) {
                        return l;
                    }
                }
                Vec::new()
            })
        };
        Ok((k_v_smoothed, e_mat, e_chol))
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
        let omega = omega.clamp(0.0, 1.0);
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

    /// Solve the small `rank x rank` Galerkin system $E \alpha = y$ in $O(r^2)$ using the
    /// pre-factorized FP64 Cholesky factor $E = L L^\top$.
    #[inline]
    pub fn solve_galerkin(&self, y: &[f64]) -> Option<Vec<f64>> {
        let r = self.rank;
        if r == 0 || y.len() != r || self.e_chol.len() != r * r {
            return None;
        }
        let mut x = y.to_vec();
        // Forward substitution: L w = y
        for i in 0..r {
            let mut sum = x[i];
            for k in 0..i {
                sum -= self.e_chol[i * r + k] * x[k];
            }
            let d = self.e_chol[i * r + i];
            if !(d > 1e-18 && d.is_finite()) {
                return None;
            }
            x[i] = sum / d;
        }
        // Back substitution: L^T alpha = w
        for i in (0..r).rev() {
            let mut sum = x[i];
            for k in (i + 1)..r {
                sum -= self.e_chol[k * r + i] * x[k];
            }
            x[i] = sum / self.e_chol[i * r + i];
        }
        x.iter().all(|v| v.is_finite()).then_some(x)
    }

    /// Compute relative subspace operator drift
    /// $\|(\tilde{K}_t - \tilde{K}_0) V_s\|_F / \|\tilde{K}_0 V_s\|_F$
    /// to decide whether a cached deflation basis can be re-projected and amortized across
    /// evolving operators (identically `0.0` when $\tilde{K}_t == \tilde{K}_0$).
    pub fn grassmann_drift(&self, op: &DimensionlessOperatorSpec) -> f64 {
        if self.rank == 0 || op.n != self.n {
            return f64::INFINITY;
        }
        let n = self.n;
        let r = self.rank;
        let mut kv = vec![0.0f64; n];
        let mut diff_sq = 0.0f64;
        let mut base_sq = 0.0f64;
        for c in 0..r {
            let vc = &self.v_smoothed[c * n..(c + 1) * n];
            let kv0 = &self.k_v_smoothed[c * n..(c + 1) * n];
            if op.k_tilde.apply(vc, &mut kv).is_err() {
                return f64::INFINITY;
            }
            for i in 0..n {
                let kvt = if op.free_mask[i] { kv[i] } else { 0.0 };
                let d = kvt - kv0[i];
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
/// Wraps any SPD local preconditioner (Jacobi, `HodgeAuxPreconditioner`, or `GEODE 0004` Sheaf
/// V-cycle) and operates either directly in whitened space or transparently in physical space
/// via $D^{-1/2} M_{\text{BNN}}^{-1} D^{-1/2}$.
pub struct BnnDeflatedOperator<'a> {
    pub op: &'a DimensionlessOperatorSpec,
    pub basis: &'a DeflationBasis,
    pub local_precond: Option<&'a dyn SpdOperator>,
    pub physical_space: bool,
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

    fn apply_local(&self, r_tilde: &[f64], z_out: &mut [f64]) {
        if let Some(loc) = self.local_precond {
            if self.physical_space {
                let mut r_phys = vec![0.0; self.op.n];
                let mut z_phys = vec![0.0; self.op.n];
                for i in 0..self.op.n {
                    if self.op.free_mask[i] {
                        r_phys[i] = r_tilde[i] / self.op.d_inv_sqrt[i];
                    }
                }
                if apply_spd_guarded(loc, &r_phys, &mut z_phys, Some(&self.op.free_mask)) {
                    for i in 0..self.op.n {
                        z_out[i] = if self.op.free_mask[i] {
                            z_phys[i] / self.op.d_inv_sqrt[i]
                        } else {
                            0.0
                        };
                    }
                    return;
                }
            } else if apply_spd_guarded(loc, r_tilde, z_out, Some(&self.op.free_mask)) {
                return;
            }
        }
        // Default whitened Jacobi smoother: diag(K_tilde) == I => M_loc^{-1} = I.
        for i in 0..self.op.n {
            z_out[i] = if self.op.free_mask[i] {
                r_tilde[i]
            } else {
                0.0
            };
        }
    }
}

impl SpdOperator for BnnDeflatedOperator<'_> {
    fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
        let n = self.op.n;
        if r.len() != n || z_out.len() != n {
            return Err(SimSolveError::InvalidInput(
                "BnnDeflatedOperator vector length mismatch".to_owned(),
            ));
        }
        let r_tilde: Vec<f64> = if self.physical_space {
            self.op.whiten_rhs(r)
        } else {
            r.iter()
                .zip(&self.op.free_mask)
                .map(|(&ri, &f)| if f { ri } else { 0.0 })
                .collect()
        };

        let rank = self.basis.rank;
        if rank == 0 {
            let mut z_tilde = vec![0.0; n];
            self.apply_local(&r_tilde, &mut z_tilde);
            if self.physical_space {
                for i in 0..n {
                    z_out[i] = if self.op.free_mask[i] {
                        z_tilde[i] * self.op.d_inv_sqrt[i]
                    } else {
                        0.0
                    };
                }
            } else {
                z_out.copy_from_slice(&z_tilde);
            }
            return Ok(());
        }

        // 1. Coarse solve: alpha = E^{-1} V_s^T r_tilde
        let mut vtr = vec![0.0f64; rank];
        for c in 0..rank {
            let vc = &self.basis.v_smoothed[c * n..(c + 1) * n];
            vtr[c] = vc.iter().zip(&r_tilde).map(|(&a, &b)| a * b).sum();
        }
        let Some(alpha) = self.basis.solve_galerkin(&vtr) else {
            let mut z_tilde = vec![0.0; n];
            self.apply_local(&r_tilde, &mut z_tilde);
            z_out.copy_from_slice(&if self.physical_space {
                self.op.unwhiten_sol(&z_tilde)
            } else {
                z_tilde
            });
            return Ok(());
        };

        // 2. Deflated residual: p_r = r_tilde - (K_tilde V_s) alpha
        let mut p_r = r_tilde.clone();
        for (c, &ac) in alpha.iter().enumerate() {
            let kvc = &self.basis.k_v_smoothed[c * n..(c + 1) * n];
            for (pr_i, &kvi) in p_r.iter_mut().zip(kvc) {
                *pr_i -= ac * kvi;
            }
        }

        // 3. Local SPD smoothing: y = M_loc^{-1} p_r
        let mut y = vec![0.0f64; n];
        self.apply_local(&p_r, &mut y);

        // 4. Adjoint projection: P^T y = y - V_s E^{-1} (K_tilde V_s)^T y
        let mut kvty = vec![0.0f64; rank];
        for c in 0..rank {
            let kvc = &self.basis.k_v_smoothed[c * n..(c + 1) * n];
            kvty[c] = kvc.iter().zip(&y).map(|(&a, &b)| a * b).sum();
        }
        let beta = self
            .basis
            .solve_galerkin(&kvty)
            .unwrap_or_else(|| vec![0.0; rank]);

        // 5. Combine: z_tilde = y + V_s (alpha - beta)
        let mut z_tilde = y;
        for c in 0..rank {
            let coeff = alpha[c] - beta[c];
            let vc = &self.basis.v_smoothed[c * n..(c + 1) * n];
            for (zi, &vi) in z_tilde.iter_mut().zip(vc) {
                *zi += coeff * vi;
            }
        }

        if self.physical_space {
            for i in 0..n {
                z_out[i] = if self.op.free_mask[i] {
                    z_tilde[i] * self.op.d_inv_sqrt[i]
                } else {
                    0.0
                };
            }
        } else {
            for i in 0..n {
                z_out[i] = if self.op.free_mask[i] {
                    z_tilde[i]
                } else {
                    0.0
                };
            }
        }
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
/// Newton/contact solves, and reverse-mode IFT adjoint solves ($K^\top \lambda = g$).
#[derive(Clone, Debug)]
pub struct AmortizedDeflationCache {
    basis: Option<DeflationBasis>,
    topology_hash: u64,
    material_hash: u64,
    cumulative_drift: f64,
    custom_drift_tol: bool,
    pub drift_tol: f64,
    pub builds: usize,
    pub hits: usize,
    pub reprojections: usize,
}

impl Default for AmortizedDeflationCache {
    fn default() -> Self {
        Self {
            basis: None,
            topology_hash: 0,
            material_hash: 0,
            cumulative_drift: 0.0,
            custom_drift_tol: false,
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
        self.cumulative_drift = 0.0;
    }

    pub fn cached_basis(&self) -> Option<&DeflationBasis> {
        self.basis.as_ref()
    }

    /// Return the cached [`DeflationBasis`] if `op` has matching topology and relative subspace
    /// drift below tolerance — re-projecting $\tilde{K}_t V_s$, $E_t$, and its Cholesky factor
    /// whenever `material_hash` changes within tolerance — otherwise query
    /// `accel.build_deflation_basis(op)` (or build a deterministic `v_null` basis if non-empty).
    pub fn get_or_build(
        &mut self,
        op: &DimensionlessOperatorSpec,
        accel: &dyn PhysicsAccelerator,
        v_null: &[Vec<f64>],
    ) -> Option<&DeflationBasis> {
        let eff_tol = if self.custom_drift_tol {
            self.drift_tol
        } else {
            accel
                .deflation_drift_tol()
                .filter(|t| t.is_finite() && *t > 0.0)
                .unwrap_or(self.drift_tol)
        };
        if self.topology_hash == op.topology_hash
            && let Some(ref mut b) = self.basis
        {
            if self.material_hash == op.material_hash {
                self.hits += 1;
                return self.basis.as_ref();
            }
            let step_drift = b.grassmann_drift(op);
            if step_drift.is_finite()
                && self.cumulative_drift + step_drift <= eff_tol
                && b.reproject(op).is_ok()
            {
                self.material_hash = op.material_hash;
                self.cumulative_drift += step_drift;
                self.hits += 1;
                self.reprojections += 1;
                return self.basis.as_ref();
            }
        }
        let built = match accel.build_deflation_basis(op, v_null) {
            Some(Ok(b)) if b.rank > 0 => Some(b),
            _ if !v_null.is_empty() => {
                DeflationBasis::from_raw_columns(op, &[], v_null, 1, 2.0 / 3.0)
                    .ok()
                    .filter(|b| b.rank > 0)
            }
            _ => None,
        };
        if let Some(b) = built {
            self.topology_hash = op.topology_hash;
            self.material_hash = op.material_hash;
            self.cumulative_drift = 0.0;
            self.builds += 1;
            self.basis = Some(b);
            self.basis.as_ref()
        } else {
            self.basis = None;
            self.cumulative_drift = 0.0;
            None
        }
    }

    /// Store an externally constructed [`DeflationBasis`] (e.g. deterministic smooth basis or
    /// custom learned basis) into the amortization cache.
    pub fn store(&mut self, op: &DimensionlessOperatorSpec, basis: DeflationBasis) {
        self.topology_hash = op.topology_hash;
        self.material_hash = op.material_hash;
        self.cumulative_drift = 0.0;
        self.builds += 1;
        self.basis = Some(basis);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::solve_csr_pcg;
    use kerf_geom::dec::{CellComplex, HodgeStar};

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
}
