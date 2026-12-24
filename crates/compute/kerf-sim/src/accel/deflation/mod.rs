//! GEODE 0006 Operator-Space Dimensionless Whitening, Balanced Neumann–Neumann (BNN) SPD
//! Deflation, Grassmannian Amortized Subspace Cache, Dirac–Schur Zero-Shot Algebraic Composition,
//! Contact-Patch Boundary Augmentation, and Zero-Cost Lanczos–Sturm Ritz Certification.
//!
//! Pure `ZeroModel` mathematics inside `kerf-sim`:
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
            if free[i] && raw_diag[i].is_finite() && raw_diag[i] > 1e-18 {
                d_diag[i] = raw_diag[i];
                d_inv_sqrt[i] = 1.0 / raw_diag[i].sqrt();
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
        let (n, mut kv_buf) = (op.n, vec![0.0f64; op.n]);
        let mut k_v_smoothed = Vec::with_capacity(rank * n);
        for c in 0..rank {
            op.k_tilde
                .apply(&v_smoothed[c * n..(c + 1) * n], &mut kv_buf)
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
                let val = vi
                    .iter()
                    .zip(&k_v_smoothed[j * n..(j + 1) * n])
                    .map(|(&a, &b)| a * b)
                    .sum();
                e_mat[i * rank + j] = val;
                e_mat[j * rank + i] = val;
            }
            e_mat[i * rank + i] = e_mat[i * rank + i].max(1e-12);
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
            let drift = b.grassmann_drift(op);
            if drift.is_finite()
                && self.cumulative_drift + drift <= eff_tol
                && b.reproject(op).is_ok()
            {
                (self.material_hash, self.cumulative_drift) =
                    (op.material_hash, self.cumulative_drift + drift);
                (self.hits, self.reprojections) = (self.hits + 1, self.reprojections + 1);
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
        (self.cumulative_drift, self.basis) = (0.0, built);
        if self.basis.is_some() {
            (self.topology_hash, self.material_hash) = (op.topology_hash, op.material_hash);
            self.builds += 1;
        }
        self.basis.as_ref()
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
