//! Zero-allocation Geometric Multigrid V-Cycle Preconditioned Conjugate Gradient (MGPCG,
//! McAdams et al., SCA 2010) for the 3D staggered MAC Poisson pressure system, plus native
//! [`LinearGridPreconditioner`] and Grade-0 coarse-brick SPD preconditioner support.
//!
//! Honors the 2-domain split: uniform-density obstacle-free regular grids stay on pure Geometric
//! Multigrid V-cycle (`ZeroModel`), while multiphase variable-density and obstacle/FSI grids can
//! attach an embedded [`PhysicsAccelerator`] Grade-0 coarse-brick SPD preconditioner.

use super::advect::cidx;
use crate::accel::{
    LinearGridPreconditioner, LinearGridSpec, SimSolveError, SimSolveResult, SolverBackendKind,
    SolverDescriptor,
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
    /// [`LinearGridPreconditioner`] in place of the built-in symmetric V-cycle. What that does not
    /// bring to `rel_tol` is solved again by the V-cycle, and the nearer answer kept.
    pub fn solve(
        &mut self,
        open_top: bool,
        rhs: &[f32],
        p_sol: &mut [f32],
        max_iters: usize,
        rel_tol: f32,
        external_precond: Option<&dyn LinearGridPreconditioner>,
    ) {
        let left = self.pcg(open_top, rhs, p_sol, max_iters, rel_tol, external_precond);
        if external_precond.is_none() || left <= f64::from(rel_tol) {
            return;
        }
        let helped = p_sol.to_vec();
        let alone = self.pcg(open_top, rhs, p_sol, max_iters, rel_tol, None);
        if left <= alone {
            p_sol.copy_from_slice(&helped);
        }
    }

    /// How much of `rhs` is left unsolved.
    fn pcg(
        &mut self,
        open_top: bool,
        rhs: &[f32],
        p_sol: &mut [f32],
        max_iters: usize,
        rel_tol: f32,
        external_precond: Option<&dyn LinearGridPreconditioner>,
    ) -> f64 {
        let dims = self.dims;
        p_sol.fill(0.0);
        self.r.copy_from_slice(rhs);
        let rhs_norm = dot(&self.r, &self.r).sqrt();
        if rhs_norm <= 1e-12 {
            return 0.0;
        }
        let mut left = rhs_norm;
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

        let mut rz = dot(&self.r, &self.z);
        if !(rz.is_finite() && rz > 1e-30) {
            return 1.0;
        }

        for _ in 0..max_iters.max(1) {
            apply_poisson_3d(dims, open_top, &self.d, &mut self.ad);
            let d_ad = dot(&self.d, &self.ad);
            if !(d_ad.is_finite() && d_ad > 1e-30) {
                break;
            }
            let alpha = (rz / d_ad) as f32;
            if !alpha.is_finite() {
                break;
            }
            update(p_sol, &self.d, |p, d| p + alpha * d);
            update(&mut self.r, &self.ad, |r, ad| r - alpha * ad);
            left = dot(&self.r, &self.r).sqrt();
            if left <= stop_norm {
                break;
            }
            apply_precond_step(
                &mut self.levels,
                &spec,
                &self.r,
                &mut self.z,
                external_precond,
            );
            let rz_new = dot(&self.r, &self.z);
            if !(rz_new.is_finite() && rz_new > 1e-30) {
                break;
            }
            let beta = (rz_new / rz) as f32;
            update(&mut self.d, &self.z, |d, z| z + beta * d);
            rz = rz_new;
        }
        if external_precond.is_some() {
            if !p_sol.iter().all(|v| v.is_finite()) {
                return f64::INFINITY;
            }
            apply_poisson_3d(dims, open_top, p_sol, &mut self.ad);
            let true_sq: f64 = rhs
                .iter()
                .zip(&self.ad)
                .map(|(&b, &ap)| {
                    let d = f64::from(b) - f64::from(ap);
                    d * d
                })
                .sum();
            let true_left = true_sq.sqrt();
            return if true_left.is_finite() {
                true_left.max(left) / rhs_norm
            } else {
                f64::INFINITY
            };
        }
        left / rhs_norm
    }
}

fn apply_precond_step(
    levels: &mut [MgLevelBufs],
    spec: &LinearGridSpec,
    r: &[f32],
    z: &mut [f32],
    external: Option<&dyn LinearGridPreconditioner>,
) {
    if let Some(slot) = external {
        z.fill(0.0);
        if slot.apply(spec, None, r, z).is_ok() {
            let rz = dot(r, z);
            if rz.is_finite() && rz > 1e-30 && z.iter().all(|v| v.is_finite()) {
                return;
            }
        }
    }
    z.fill(0.0);
    mg_vcycle_levels(levels, spec.open_top, r, z);
}

/// Deterministic zero-model Geometric Multigrid V-cycle exposed as a [`LinearGridPreconditioner`].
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

impl LinearGridPreconditioner for MgVcyclePreconditioner {
    fn descriptor(&self) -> SolverDescriptor {
        SolverDescriptor {
            id: "gauge.zero_model.mg_vcycle".to_owned(),
            name: "Geometric Multigrid V-Cycle Preconditioner".to_owned(),
            kind: SolverBackendKind::ZeroModel,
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
    ) -> SimSolveResult<()> {
        let [nx, ny, nz] = spec.dims;
        let n = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| SimSolveError::InvalidInput("grid dims overflow".to_owned()))?;
        if residual.len() != n || out_z.len() != n {
            return Err(SimSolveError::InvalidInput(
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
            .ok_or_else(|| SimSolveError::Backend("MG workspace unavailable".to_owned()))?;
        ws.apply_vcycle(spec.open_top, residual, out_z);
        Ok(())
    }
}

/// Fewest cells worth handing to another thread.
const PER_THREAD: usize = 4096;

/// Sets each `x` to `to(x, y)`.
fn update(xs: &mut [f32], ys: &[f32], to: impl Fn(f32, f32) -> f32 + Sync) {
    let xs = xs.par_iter_mut().with_min_len(PER_THREAD);
    xs.zip(ys).for_each(|(x, &y)| *x = to(*x, y));
}

/// The sum of the products. Where it is cut in two depends on its length alone, so it is the same on
/// any number of threads.
fn dot(a: &[f32], b: &[f32]) -> f64 {
    if a.len() <= PER_THREAD {
        let products = a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b));
        return products.sum();
    }
    let half = a.len() / 2;
    let ((a0, a1), (b0, b1)) = (a.split_at(half), b.split_at(half));
    let (first, second) = rayon::join(|| dot(a0, b0), || dot(a1, b1));
    first + second
}

/// The layers of a grid, `slab` cells each, numbered and shared out among the threads.
fn slabs(
    cells: &mut [f32],
    slab: usize,
) -> impl IndexedParallelIterator<Item = (usize, &mut [f32])> {
    cells
        .par_chunks_mut(slab)
        .with_min_len(PER_THREAD.div_ceil(slab))
        .enumerate()
}

/// Apply 3D 7-point MAC discrete Poisson operator `(A x)[i,j,k] = deg*x - sum_nbr x` in parallel.
pub(super) fn apply_poisson_3d(dims: [usize; 3], open_top: bool, x: &[f32], out: &mut [f32]) {
    let [nx, ny, nz] = dims;
    let slab = nx * ny;
    slabs(out, slab).for_each(|(k, out_slab)| {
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
    slabs(dst, slab).for_each(|(k, out_slab)| {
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
    update(&mut lvl.tmp, rhs, |ax, b| b - ax);

    // 2x2x2 box restriction onto coarse level.
    let cnx = nx.div_ceil(2);
    let cny = ny.div_ceil(2);
    let cnz = nz.div_ceil(2);
    let tmp = &lvl.tmp;
    slabs(&mut lvl.c_rhs, cnx * cny).for_each(|(ck, c_rhs)| {
        for cj in 0..cny {
            for ci in 0..cnx {
                let mut acc = 0.0f32;
                let mut cnt = 0.0f32;
                for fz in (ck * 2..ck * 2 + 2).take_while(|&z| z < nz) {
                    for fy in (cj * 2..cj * 2 + 2).take_while(|&y| y < ny) {
                        for fx in (ci * 2..ci * 2 + 2).take_while(|&x| x < nx) {
                            acc += tmp[cidx(fx, fy, fz, nx, ny)];
                            cnt += 1.0;
                        }
                    }
                }
                c_rhs[ci + cnx * cj] = if cnt > 0.0 { 4.0 * (acc / cnt) } else { 0.0 };
            }
        }
    });

    lvl.c_x.fill(0.0);
    mg_vcycle_levels(tail, open_top, &lvl.c_rhs, &mut lvl.c_x);

    // Prolongation (exact transpose of box restriction): x_fine += e_coarse.
    let slab = nx * ny;
    let c_x = &lvl.c_x;
    slabs(x, slab).for_each(|(fk, x_slab)| {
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
