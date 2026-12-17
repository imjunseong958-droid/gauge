//! Zero-allocation Geometric Multigrid V-Cycle Preconditioned Conjugate Gradient (MGPCG,
//! McAdams et al., SCA 2010) for the 3D staggered MAC Poisson pressure system, plus native
//! [`kerf_oracle::LinearPreconditionerSlot`] integration.
//!
//! Honors the Suite B-4 empirical finding: pure Geometric Multigrid V-cycle remains the fast
//! deterministic default (7–9 PCG iterations), with all hierarchy buffers pre-allocated once per
//! [`MgpcgWorkspace`] while accepting an optional [`LinearPreconditionerSlot`] (e.g. a GPU-resident
//! `.kmdl` neural preconditioner wrapped in [`kerf_oracle::SpdGuardedPreconditioner`]).

use super::advect::cidx;
use kerf_oracle::{
    LinearGridSpec, LinearPreconditionerSlot, OracleBackendKind, OracleDescriptor, OracleError,
    OracleResult,
};
use rayon::prelude::*;
use std::sync::Mutex;

#[derive(Clone, Debug)]
struct MgLevelBufs {
    dims: [usize; 3],
    tmp: Vec<f32>,
    c_rhs: Vec<f32>,
    c_x: Vec<f32>,
}

/// Pre-allocated MGPCG workspace eliminating all per-step heap allocations inside pressure solves.
#[derive(Clone, Debug)]
pub struct MgpcgWorkspace {
    dims: [usize; 3],
    r: Vec<f32>,
    z: Vec<f32>,
    d: Vec<f32>,
    ad: Vec<f32>,
    levels: Vec<MgLevelBufs>,
}

impl MgpcgWorkspace {
    pub fn new(dims: [usize; 3]) -> Self {
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        let mut levels = Vec::with_capacity(6);
        let mut cur = dims;
        for depth in 0..6 {
            let [lx, ly, lz] = cur;
            let ln = lx * ly * lz;
            let can_coarsen = lx >= 6 && ly >= 6 && lz >= 6 && depth < 5;
            let (c_rhs, c_x) = if can_coarsen {
                let cnx = lx.div_ceil(2);
                let cny = ly.div_ceil(2);
                let cnz = lz.div_ceil(2);
                let cn = cnx * cny * cnz;
                (vec![0.0f32; cn], vec![0.0f32; cn])
            } else {
                (Vec::new(), Vec::new())
            };
            levels.push(MgLevelBufs {
                dims: cur,
                tmp: vec![0.0f32; ln],
                c_rhs,
                c_x,
            });
            if !can_coarsen {
                break;
            }
            cur = [lx.div_ceil(2), ly.div_ceil(2), lz.div_ceil(2)];
        }
        Self {
            dims,
            r: vec![0.0f32; n],
            z: vec![0.0f32; n],
            d: vec![0.0f32; n],
            ad: vec![0.0f32; n],
            levels,
        }
    }

    /// Run one symmetric Geometric Multigrid V-cycle $z = M^{-1} r$ using pre-allocated buffers.
    pub fn apply_vcycle(&mut self, open_top: bool, rhs: &[f32], x: &mut [f32]) {
        x.fill(0.0);
        mg_vcycle_levels(&mut self.levels, open_top, rhs, x);
    }

    /// Solve $A p = \text{rhs}$ with pre-allocated MGPCG, optionally using an external
    /// [`LinearPreconditionerSlot`] (such as an SPD-guarded GPU `.kmdl` preconditioner) in place of
    /// the built-in symmetric V-cycle.
    pub fn solve(
        &mut self,
        open_top: bool,
        rhs: &[f32],
        p_sol: &mut [f32],
        max_iters: usize,
        rel_tol: f32,
        external_precond: Option<&dyn LinearPreconditionerSlot>,
    ) {
        let dims = self.dims;
        let n = rhs.len();
        p_sol.fill(0.0);
        self.r.copy_from_slice(rhs);
        let rhs_norm = self
            .r
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        if rhs_norm <= 1e-12 {
            return;
        }
        let stop_norm = f64::from(rel_tol) * rhs_norm;
        let spec = LinearGridSpec { dims, open_top };

        apply_precond_step(
            &mut self.levels,
            &spec,
            &self.r,
            &mut self.z,
            external_precond,
        );
        self.d.copy_from_slice(&self.z);

        let mut rz: f64 = self
            .r
            .iter()
            .zip(&self.z)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        if !(rz.is_finite() && rz > 1e-30) {
            return;
        }

        for _ in 0..max_iters.max(1) {
            apply_poisson_3d(dims, open_top, &self.d, &mut self.ad);
            let d_ad: f64 = self
                .d
                .iter()
                .zip(&self.ad)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            if !(d_ad.is_finite() && d_ad > 1e-30) {
                break;
            }
            let alpha = (rz / d_ad) as f32;
            if !alpha.is_finite() {
                break;
            }
            let mut r_norm_sq = 0.0f64;
            for i in 0..n {
                p_sol[i] += alpha * self.d[i];
                self.r[i] -= alpha * self.ad[i];
                r_norm_sq += f64::from(self.r[i]) * f64::from(self.r[i]);
            }
            if r_norm_sq.sqrt() <= stop_norm {
                break;
            }
            apply_precond_step(
                &mut self.levels,
                &spec,
                &self.r,
                &mut self.z,
                external_precond,
            );
            let rz_new: f64 = self
                .r
                .iter()
                .zip(&self.z)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            if !(rz_new.is_finite() && rz_new > 1e-30) {
                break;
            }
            let beta = (rz_new / rz) as f32;
            for i in 0..n {
                self.d[i] = self.z[i] + beta * self.d[i];
            }
            rz = rz_new;
        }
    }
}

fn apply_precond_step(
    levels: &mut [MgLevelBufs],
    spec: &LinearGridSpec,
    r: &[f32],
    z: &mut [f32],
    external: Option<&dyn LinearPreconditionerSlot>,
) {
    if let Some(slot) = external {
        z.fill(0.0);
        if slot.apply(spec, None, r, z).is_ok() {
            let rz: f64 = r
                .iter()
                .zip(z.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            if rz.is_finite() && rz > 1e-30 && z.iter().all(|v| v.is_finite()) {
                return;
            }
        }
    }
    z.fill(0.0);
    mg_vcycle_levels(levels, spec.open_top, r, z);
}

/// Deterministic zero-model Geometric Multigrid V-cycle exposed as a
/// [`kerf_oracle::LinearPreconditionerSlot`] (also serves as the exact SPD fallback underneath
/// [`kerf_oracle::SpdGuardedPreconditioner`]).
pub struct MgVcyclePreconditioner {
    workspace: Mutex<Option<MgpcgWorkspace>>,
}

impl MgVcyclePreconditioner {
    pub fn new() -> Self {
        Self {
            workspace: Mutex::new(None),
        }
    }
}

impl Default for MgVcyclePreconditioner {
    fn default() -> Self {
        Self::new()
    }
}

impl LinearPreconditionerSlot for MgVcyclePreconditioner {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            id: "kerf.zero_model.mg_vcycle".to_owned(),
            name: "Geometric Multigrid V-Cycle Preconditioner".to_owned(),
            kind: OracleBackendKind::ZeroModel,
            deterministic: true,
            version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    fn apply(
        &self,
        spec: &LinearGridSpec,
        _solid_mask: Option<&[u8]>,
        residual: &[f32],
        out_z: &mut [f32],
    ) -> OracleResult<()> {
        let [nx, ny, nz] = spec.dims;
        let n = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| OracleError::InvalidInput("grid dims overflow".to_owned()))?;
        if residual.len() != n || out_z.len() != n {
            return Err(OracleError::InvalidInput(
                "MG V-cycle slice length mismatch".to_owned(),
            ));
        }
        let mut guard = self
            .workspace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let realloc = guard.as_ref().is_none_or(|w| w.dims != spec.dims);
        if realloc {
            *guard = Some(MgpcgWorkspace::new(spec.dims));
        }
        let ws = guard
            .as_mut()
            .ok_or_else(|| OracleError::Backend("MG workspace unavailable".to_owned()))?;
        ws.apply_vcycle(spec.open_top, residual, out_z);
        Ok(())
    }
}

/// Apply 3D 7-point MAC discrete Poisson operator `(A x)[i,j,k] = deg*x - sum_nbr x` in parallel.
pub(super) fn apply_poisson_3d(dims: [usize; 3], open_top: bool, x: &[f32], out: &mut [f32]) {
    let [nx, ny, nz] = dims;
    let slab = nx * ny;
    out.par_chunks_mut(slab)
        .enumerate()
        .for_each(|(k, out_slab)| {
            for j in 0..ny {
                for i in 0..nx {
                    let local = i + nx * j;
                    let id = k * slab + local;
                    let mut sum = 0.0f32;
                    let mut deg = 0.0f32;
                    if i > 0 {
                        sum += x[id - 1];
                        deg += 1.0;
                    }
                    if i + 1 < nx {
                        sum += x[id + 1];
                        deg += 1.0;
                    }
                    if j > 0 {
                        sum += x[id - nx];
                        deg += 1.0;
                    }
                    if j + 1 < ny {
                        sum += x[id + nx];
                        deg += 1.0;
                    } else if open_top {
                        deg += 1.0;
                    }
                    if k > 0 {
                        sum += x[id - slab];
                        deg += 1.0;
                    }
                    if k + 1 < nz {
                        sum += x[id + slab];
                        deg += 1.0;
                    }
                    out_slab[local] = deg * x[id] - sum;
                }
            }
        });
}

fn rbgs_color_sweep(
    dims: [usize; 3],
    open_top: bool,
    rhs: &[f32],
    src: &[f32],
    dst: &mut [f32],
    parity: usize,
) {
    let [nx, ny, nz] = dims;
    let slab = nx * ny;
    dst.par_chunks_mut(slab)
        .enumerate()
        .for_each(|(k, out_slab)| {
            for j in 0..ny {
                for i in 0..nx {
                    let local = i + nx * j;
                    let id = k * slab + local;
                    if (i + j + k) & 1 != parity {
                        out_slab[local] = src[id];
                        continue;
                    }
                    let mut sum = 0.0f32;
                    let mut deg = 0.0f32;
                    if i > 0 {
                        sum += src[id - 1];
                        deg += 1.0;
                    }
                    if i + 1 < nx {
                        sum += src[id + 1];
                        deg += 1.0;
                    }
                    if j > 0 {
                        sum += src[id - nx];
                        deg += 1.0;
                    }
                    if j + 1 < ny {
                        sum += src[id + nx];
                        deg += 1.0;
                    } else if open_top {
                        deg += 1.0;
                    }
                    if k > 0 {
                        sum += src[id - slab];
                        deg += 1.0;
                    }
                    if k + 1 < nz {
                        sum += src[id + slab];
                        deg += 1.0;
                    }
                    out_slab[local] = if deg > 0.0 {
                        (sum + rhs[id]) / deg
                    } else {
                        0.0
                    };
                }
            }
        });
}

fn mg_vcycle_levels(levels: &mut [MgLevelBufs], open_top: bool, rhs: &[f32], x: &mut [f32]) {
    let (head, tail) = levels.split_at_mut(1);
    let lvl = &mut head[0];
    let dims = lvl.dims;
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let can_coarsen = !tail.is_empty() && !lvl.c_rhs.is_empty();

    if !can_coarsen {
        for _ in 0..16 {
            rbgs_color_sweep(dims, open_top, rhs, x, &mut lvl.tmp, 0);
            rbgs_color_sweep(dims, open_top, rhs, &lvl.tmp, x, 1);
        }
        return;
    }

    // Pre-smooth: Red -> Black (2 sweeps).
    for _ in 0..2 {
        rbgs_color_sweep(dims, open_top, rhs, x, &mut lvl.tmp, 0);
        rbgs_color_sweep(dims, open_top, rhs, &lvl.tmp, x, 1);
    }

    // Fine residual r_fine = rhs - A x into lvl.tmp.
    apply_poisson_3d(dims, open_top, x, &mut lvl.tmp);
    for i in 0..n {
        lvl.tmp[i] = rhs[i] - lvl.tmp[i];
    }

    // 2x2x2 box restriction onto coarse level.
    let cnx = nx.div_ceil(2);
    let cny = ny.div_ceil(2);
    let cnz = nz.div_ceil(2);
    for ck in 0..cnz {
        for cj in 0..cny {
            for ci in 0..cnx {
                let mut acc = 0.0f32;
                let mut cnt = 0.0f32;
                for dz in 0..2 {
                    let fz = ck * 2 + dz;
                    if fz >= nz {
                        continue;
                    }
                    for dy in 0..2 {
                        let fy = cj * 2 + dy;
                        if fy >= ny {
                            continue;
                        }
                        for dx in 0..2 {
                            let fx = ci * 2 + dx;
                            if fx >= nx {
                                continue;
                            }
                            acc += lvl.tmp[cidx(fx, fy, fz, nx, ny)];
                            cnt += 1.0;
                        }
                    }
                }
                lvl.c_rhs[cidx(ci, cj, ck, cnx, cny)] =
                    if cnt > 0.0 { 4.0 * (acc / cnt) } else { 0.0 };
            }
        }
    }

    lvl.c_x.fill(0.0);
    mg_vcycle_levels(tail, open_top, &lvl.c_rhs, &mut lvl.c_x);

    // Prolongation (exact transpose of box restriction): x_fine += e_coarse.
    let slab = nx * ny;
    let c_x = &lvl.c_x;
    x.par_chunks_mut(slab).enumerate().for_each(|(fk, x_slab)| {
        let ck = (fk / 2).min(cnz - 1);
        for fj in 0..ny {
            let cj = (fj / 2).min(cny - 1);
            for fi in 0..nx {
                let ci = (fi / 2).min(cnx - 1);
                x_slab[fi + nx * fj] += c_x[cidx(ci, cj, ck, cnx, cny)];
            }
        }
    });

    // Post-smooth: Black -> Red (exact adjoint of pre-smooth, 2 sweeps).
    for _ in 0..2 {
        rbgs_color_sweep(dims, open_top, rhs, x, &mut lvl.tmp, 1);
        rbgs_color_sweep(dims, open_top, rhs, &lvl.tmp, x, 0);
    }
}
