//! Zero-allocation Geometric Multigrid V-Cycle Preconditioned Conjugate Gradient (MGPCG,
//! McAdams et al., SCA 2010) for the 3D staggered MAC Poisson pressure system, plus native
//! [`kerf_oracle::LinearPreconditionerSlot`] integration.
//!
//! Honors the Suite B-4 empirical finding: pure Geometric Multigrid V-cycle remains the fast
//! deterministic default (7–9 PCG iterations), with all hierarchy buffers pre-allocated once per
//! [`MgpcgWorkspace`] while accepting an optional [`LinearPreconditionerSlot`] (e.g. a GPU-resident
//! `.kmdl` neural preconditioner wrapped in [`kerf_oracle::SpdGuardedPreconditioner`]).

use super::advect::{cidx, uidx, vidx, widx};
use kerf_oracle::{
    GeodeSgsReport, GeodeSheafEdge, GeodeSheafGraph, LinearGridSpec, LinearPreconditionerSlot,
    OracleBackendKind, OracleDescriptor, OracleError, OracleRegistry, OracleResult, SpdOperator,
    VariationalStepSlot, GEODE_EDGE_SCALAR_FLUX, GEODE_FIBER_SCALAR_FIELD,
};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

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
        p_sol.fill(0.0);
        self.r.copy_from_slice(rhs);
        let rhs_norm = dot(&self.r, &self.r).sqrt();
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

        let mut rz = dot(&self.r, &self.z);
        if !(rz.is_finite() && rz > 1e-30) {
            return;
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
            if dot(&self.r, &self.r).sqrt() <= stop_norm {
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
            let rz = dot(r, z);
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

#[inline]
fn adaptive_brick_dim(dims: [usize; 3]) -> usize {
    let min_d = dims[0].min(dims[1]).min(dims[2]);
    if min_d >= 24 {
        8
    } else if min_d >= 12 {
        4
    } else if min_d >= 4 {
        2
    } else {
        1
    }
}

type CachedBrickOp = ([usize; 3], bool, Arc<dyn SpdOperator>);

/// Unified GEODE 2.0 Grade-0 coarse-brick 3D fluid SPD preconditioner implementing
/// [`LinearPreconditionerSlot`]:
/// $$M_{\text{GEODE}} = \omega D^{-1} + (I - \omega D^{-1} A)\,R^\top P_\theta\,R\,(I - \omega A D^{-1}).$$
///
/// Provably symmetric and strictly positive definite on both open-top (Dirichlet) and closed-box
/// (Neumann zero-mean $\Pi_0$) 3D MAC pressure systems, unifying fluid pressure solves inside
/// Domain 2 (`ArenaSolverDomain::Geode`) using the exact same GEODE 2.0 `.kmdl` capsule.
pub struct GeodeCoarseBrickPreconditioner {
    slot: Arc<dyn VariationalStepSlot>,
    cached_op: Mutex<Option<CachedBrickOp>>,
}

impl GeodeCoarseBrickPreconditioner {
    pub fn new(slot: Arc<dyn VariationalStepSlot>) -> Self {
        Self {
            slot,
            cached_op: Mutex::new(None),
        }
    }
}

impl LinearPreconditionerSlot for GeodeCoarseBrickPreconditioner {
    fn descriptor(&self) -> OracleDescriptor {
        let base = self.slot.descriptor();
        OracleDescriptor {
            id: format!("{}.grade0_brick", base.id),
            name: format!("GEODE Grade-0 Brick Fluid Preconditioner ({})", base.name),
            kind: base.kind,
            deterministic: base.deterministic,
            version: base.version,
        }
    }

    fn capsule_digest(&self) -> Option<[u8; 32]> {
        self.slot.capsule_digest()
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
                "GEODE fluid preconditioner slice length mismatch".to_owned(),
            ));
        }
        if n == 0 {
            return Ok(());
        }

        // Exact fine Poisson diagonal D_ii (1..=6) and fine Jacobi action D^{-1} r.
        let mut inv_d = vec![0.0f32; n];
        let mut d_inv_r = vec![0.0f32; n];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let id = cidx(i, j, k, nx, ny);
                    let mut deg = 0.0f32;
                    if i > 0 {
                        deg += 1.0;
                    }
                    if i + 1 < nx {
                        deg += 1.0;
                    }
                    if j > 0 {
                        deg += 1.0;
                    }
                    if j + 1 < ny || spec.open_top {
                        deg += 1.0;
                    }
                    if k > 0 {
                        deg += 1.0;
                    }
                    if k + 1 < nz {
                        deg += 1.0;
                    }
                    let inv = if deg > 0.0 { 1.0 / deg } else { 0.0 };
                    inv_d[id] = inv;
                    d_inv_r[id] = residual[id] * inv;
                }
            }
        }

        let omega = 0.65f32;
        let mut a_dinv_r = vec![0.0f32; n];
        apply_poisson_3d(spec.dims, spec.open_top, &d_inv_r, &mut a_dinv_r);
        let mut w_fine = vec![0.0f32; n];
        for id in 0..n {
            w_fine[id] = residual[id] - omega * a_dinv_r[id];
        }

        // Coarsen onto adaptive Grade-0 bricks (up to 8^3) via exact box restriction R.
        let b = adaptive_brick_dim(spec.dims);
        let (bx, by, bz) = (nx.div_ceil(b), ny.div_ceil(b), nz.div_ceil(b));
        let nb = bx * by * bz;
        let mut r_c = vec![0.0f64; nb];
        for k in 0..nz {
            let ck = k / b;
            for j in 0..ny {
                let cj = j / b;
                for i in 0..nx {
                    let ci = i / b;
                    let cid = cidx(ci, cj, ck, bx, by);
                    r_c[cid] += f64::from(w_fine[cidx(i, j, k, nx, ny)]);
                }
            }
        }

        // Build or reuse the geometry-conditioned Grade-0 coarse brick SPD operator so M is
        // strictly linear and symmetric across all PCG iterations and frames.
        let cached = self.cached_op.lock().ok().and_then(|g| {
            g.as_ref()
                .filter(|(d, o, _)| *d == spec.dims && *o == spec.open_top)
                .map(|(_, _, op)| Arc::clone(op))
        });
        let op: Arc<dyn SpdOperator> = if let Some(op) = cached {
            op
        } else {
            let mut edges = Vec::with_capacity(nb * 3);
            let mut diag_c = vec![0.0f32; nb];
            let mut node_pos = Vec::with_capacity(nb);
            let brick_span = |c: usize, dim: usize| -> usize { ((c + 1) * b).min(dim) - c * b };
            for ck in 0..bz {
                let sz = brick_span(ck, nz);
                for cj in 0..by {
                    let sy = brick_span(cj, ny);
                    for ci in 0..bx {
                        let sx = brick_span(ci, nx);
                        let u = cidx(ci, cj, ck, bx, by);
                        node_pos.push([
                            (ci * b) as f32 + 0.5 * sx as f32,
                            (cj * b) as f32 + 0.5 * sy as f32,
                            (ck * b) as f32 + 0.5 * sz as f32,
                        ]);
                        if ci + 1 < bx {
                            let v = cidx(ci + 1, cj, ck, bx, by);
                            let k_e = ((sy * sz) as f32 / b as f32).max(1e-3);
                            edges.push(GeodeSheafEdge {
                                src: u as u32,
                                dst: v as u32,
                                stiffness: k_e,
                                rest_len: b as f32,
                                edge_dir: [1.0, 0.0, 0.0],
                                strain: 0.0,
                                edge_kind: GEODE_EDGE_SCALAR_FLUX,
                            });
                            diag_c[u] += k_e;
                            diag_c[v] += k_e;
                        }
                        if cj + 1 < by {
                            let v = cidx(ci, cj + 1, ck, bx, by);
                            let k_e = ((sx * sz) as f32 / b as f32).max(1e-3);
                            edges.push(GeodeSheafEdge {
                                src: u as u32,
                                dst: v as u32,
                                stiffness: k_e,
                                rest_len: b as f32,
                                edge_dir: [0.0, 1.0, 0.0],
                                strain: 0.0,
                                edge_kind: GEODE_EDGE_SCALAR_FLUX,
                            });
                            diag_c[u] += k_e;
                            diag_c[v] += k_e;
                        } else if spec.open_top {
                            diag_c[u] += ((sx * sz) as f32 / b as f32).max(1e-3);
                        }
                        if ck + 1 < bz {
                            let v = cidx(ci, cj, ck + 1, bx, by);
                            let k_e = ((sx * sy) as f32 / b as f32).max(1e-3);
                            edges.push(GeodeSheafEdge {
                                src: u as u32,
                                dst: v as u32,
                                stiffness: k_e,
                                rest_len: b as f32,
                                edge_dir: [0.0, 0.0, 1.0],
                                strain: 0.0,
                                edge_kind: GEODE_EDGE_SCALAR_FLUX,
                            });
                            diag_c[u] += k_e;
                            diag_c[v] += k_e;
                        }
                    }
                }
            }
            edges.sort_by_key(|e| (e.src, e.dst));
            let d_phys = diag_c
                .iter()
                .map(|&d| [d.max(1e-4), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                .collect();
            let g_phys = vec![[0.0f32; 3]; nb];
            let graph = GeodeSheafGraph {
                num_nodes: nb,
                fiber_kind: vec![GEODE_FIBER_SCALAR_FIELD; nb],
                free_mask: vec![true; nb],
                d_phys,
                d_mass: None,
                stiff_ratio: vec![1.0; nb],
                edges,
                node_pos: Some(node_pos),
                nullspace_zero_mean: (!spec.open_top).then(|| vec![true; nb]),
            };
            let built: Arc<dyn SpdOperator> = Arc::from(
                self.slot
                    .build_spd_operator_from_graph(&graph, &g_phys)
                    .ok_or_else(|| {
                        OracleError::Backend(
                            "VariationalStepSlot does not expose graph SPD operator".to_owned(),
                        )
                    })??,
            );
            if let Ok(mut guard) = self.cached_op.lock() {
                *guard = Some((spec.dims, spec.open_top, Arc::clone(&built)));
            }
            built
        };
        let mut r_c_3d = vec![0.0f64; nb * 3];
        for c in 0..nb {
            r_c_3d[c * 3] = r_c[c];
        }
        let mut z_c_3d = vec![0.0f64; nb * 3];
        op.apply_spd(&r_c_3d, &mut z_c_3d)?;

        // Prolongate p_f = R^T z_c and finish symmetric M = w D^{-1} + T^T R^T P_theta R T.
        let mut p_f = vec![0.0f32; n];
        for k in 0..nz {
            let ck = k / b;
            for j in 0..ny {
                let cj = j / b;
                for i in 0..nx {
                    let ci = i / b;
                    p_f[cidx(i, j, k, nx, ny)] = z_c_3d[cidx(ci, cj, ck, bx, by) * 3] as f32;
                }
            }
        }
        let mut a_pf = vec![0.0f32; n];
        apply_poisson_3d(spec.dims, spec.open_top, &p_f, &mut a_pf);
        for id in 0..n {
            out_z[id] = omega * d_inv_r[id] + (p_f[id] - omega * inv_d[id] * a_pf[id]);
        }
        Ok(())
    }
}

/// Select the active 3D fluid pressure preconditioner from `oracle_reg`:
/// 1. Explicit non-ZeroModel Slot 2 (`linear_preconditioner`) if installed,
/// 2. Otherwise unified Domain 2 GEODE 2.0 Grade-0 coarse-brick preconditioner wrapping Slot 1
///    (`variational_step`) whenever a non-ZeroModel GEODE capsule is loaded,
/// 3. Otherwise `None` (built-in deterministic ZeroModel Geometric Multigrid V-cycle).
pub fn select_fluid_preconditioner(
    oracle_reg: &OracleRegistry,
) -> Option<Arc<dyn LinearPreconditionerSlot>> {
    if let Some(p) = oracle_reg
        .embedded
        .linear_preconditioner
        .as_ref()
        .filter(|p| p.descriptor().kind != OracleBackendKind::ZeroModel)
    {
        return Some(Arc::clone(p));
    }
    oracle_reg
        .embedded
        .variational_step
        .as_ref()
        .filter(|s| s.descriptor().kind != OracleBackendKind::ZeroModel)
        .map(|slot| {
            Arc::new(GeodeCoarseBrickPreconditioner::new(Arc::clone(slot)))
                as Arc<dyn LinearPreconditionerSlot>
        })
}

/// Apply GEODE 2.0 Track 6 GENERIC conservative-flux SGS closure onto coarse 3D MAC velocity
/// bricks and inject the momentum-conserving, energy-passive delta back onto interior MAC faces.
pub fn apply_geode_sgs_mac_velocities(
    dims: [usize; 3],
    voxel_size: f32,
    dt: f32,
    u: &mut [f32],
    v: &mut [f32],
    w: &mut [f32],
    slot: &dyn VariationalStepSlot,
) -> Option<GeodeSgsReport> {
    let [nx, ny, nz] = dims;
    if nx < 2 || ny < 2 || nz < 2 || !(dt.is_finite() && dt > 0.0) {
        return None;
    }
    let b = adaptive_brick_dim(dims);
    let (bx, by, bz) = (nx.div_ceil(b), ny.div_ceil(b), nz.div_ceil(b));
    let nb = bx * by * bz;
    let mut u_bricks = vec![[0.0f32; 3]; nb];
    let mut counts = vec![0.0f32; nb];
    for k in 0..nz {
        let ck = k / b;
        for j in 0..ny {
            let cj = j / b;
            for i in 0..nx {
                let ci = i / b;
                let cid = cidx(ci, cj, ck, bx, by);
                let uc = 0.5 * (u[uidx(i, j, k, nx, ny)] + u[uidx(i + 1, j, k, nx, ny)]);
                let vc = 0.5 * (v[vidx(i, j, k, nx, ny)] + v[vidx(i, j + 1, k, nx, ny)]);
                let wc = 0.5 * (w[widx(i, j, k, nx, ny)] + w[widx(i, j, k + 1, nx, ny)]);
                u_bricks[cid][0] += uc;
                u_bricks[cid][1] += vc;
                u_bricks[cid][2] += wc;
                counts[cid] += 1.0;
            }
        }
    }
    for cid in 0..nb {
        let inv = 1.0 / counts[cid].max(1.0);
        u_bricks[cid][0] *= inv;
        u_bricks[cid][1] *= inv;
        u_bricks[cid][2] *= inv;
    }
    let brick_h = (b as f32) * voxel_size.max(1e-5);
    let mut edges = Vec::with_capacity(nb * 3);
    for ck in 0..bz {
        for cj in 0..by {
            for ci in 0..bx {
                let id = cidx(ci, cj, ck, bx, by) as u32;
                if ci + 1 < bx {
                    edges.push((
                        id,
                        cidx(ci + 1, cj, ck, bx, by) as u32,
                        [1.0, 0.0, 0.0],
                        brick_h,
                    ));
                }
                if cj + 1 < by {
                    edges.push((
                        id,
                        cidx(ci, cj + 1, ck, bx, by) as u32,
                        [0.0, 1.0, 0.0],
                        brick_h,
                    ));
                }
                if ck + 1 < bz {
                    edges.push((
                        id,
                        cidx(ci, cj, ck + 1, bx, by) as u32,
                        [0.0, 0.0, 1.0],
                        brick_h,
                    ));
                }
            }
        }
    }
    let u_orig = u_bricks.clone();
    let rep = slot.apply_sgs_flux(&mut u_bricks, &edges, dt, brick_h)?;
    if rep.ke_after > rep.ke_before + 1e-5 {
        return None;
    }
    let du_brick: Vec<[f32; 3]> = u_bricks
        .iter()
        .zip(&u_orig)
        .map(|(n_v, o_v)| [n_v[0] - o_v[0], n_v[1] - o_v[1], n_v[2] - o_v[2]])
        .collect();
    for k in 0..nz {
        let ck = k / b;
        for j in 0..ny {
            let cj = j / b;
            for i in 1..nx {
                let c0 = cidx((i - 1) / b, cj, ck, bx, by);
                let c1 = cidx(i / b, cj, ck, bx, by);
                u[uidx(i, j, k, nx, ny)] += 0.5 * (du_brick[c0][0] + du_brick[c1][0]);
            }
        }
    }
    for k in 0..nz {
        let ck = k / b;
        for j in 1..ny {
            for i in 0..nx {
                let c0 = cidx(i / b, (j - 1) / b, ck, bx, by);
                let c1 = cidx(i / b, j / b, ck, bx, by);
                v[vidx(i, j, k, nx, ny)] += 0.5 * (du_brick[c0][1] + du_brick[c1][1]);
            }
        }
    }
    for k in 1..nz {
        for j in 0..ny {
            let cj = j / b;
            for i in 0..nx {
                let c0 = cidx(i / b, cj, (k - 1) / b, bx, by);
                let c1 = cidx(i / b, cj, k / b, bx, by);
                w[widx(i, j, k, nx, ny)] += 0.5 * (du_brick[c0][2] + du_brick[c1][2]);
            }
        }
    }
    Some(rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fluid::{FluidConfig, FluidEmitter, FluidGrid};
    use kerf_oracle::{build_geode_capsule, CapsuleGeodeSlot, GeodeHyper};

    #[test]
    fn geode_coarse_brick_preconditioner_is_exact_linear_spd_open_and_closed_neumann() {
        let cap =
            build_geode_capsule("kerf.fluid.geode_v2", GeodeHyper::nano(), true, 131).unwrap();
        let slot: Arc<dyn VariationalStepSlot> =
            Arc::new(CapsuleGeodeSlot::new(Arc::new(cap)).unwrap());
        let mut reg = OracleRegistry::zero_model();
        assert!(select_fluid_preconditioner(&reg).is_none());
        reg.embedded.variational_step = Some(Arc::clone(&slot));
        let precond =
            select_fluid_preconditioner(&reg).expect("GEODE selects Grade-0 brick precond");

        for open_top in [true, false] {
            let spec = LinearGridSpec {
                dims: [8, 8, 8],
                open_top,
            };
            let n = 8 * 8 * 8;
            let mut u: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.73).sin()).collect();
            let mut v: Vec<f32> = (0..n).map(|i| ((i as f32) * 1.19).cos()).collect();
            if !open_top {
                let mu = u.iter().sum::<f32>() / n as f32;
                let mv = v.iter().sum::<f32>() / n as f32;
                for x in &mut u {
                    *x -= mu;
                }
                for x in &mut v {
                    *x -= mv;
                }
            }
            let (mut mu_v, mut mv_v) = (vec![0.0f32; n], vec![0.0f32; n]);
            precond.apply(&spec, None, &u, &mut mu_v).unwrap();
            precond.apply(&spec, None, &v, &mut mv_v).unwrap();

            let u_mv: f64 = u
                .iter()
                .zip(&mv_v)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let v_mu: f64 = v
                .iter()
                .zip(&mu_v)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let u_mu: f64 = u
                .iter()
                .zip(&mu_v)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let rel_sym = (u_mv - v_mu).abs() / (u_mv.abs().max(v_mu.abs()).max(1e-12));
            assert!(
                rel_sym < 1e-5,
                "open_top={open_top}: GeodeCoarseBrickPreconditioner not symmetric: rel={rel_sym:.3e}"
            );
            assert!(
                u_mu > 0.0 && u_mu.is_finite(),
                "open_top={open_top}: GeodeCoarseBrickPreconditioner not positive definite: u^T M u = {u_mu}"
            );
        }

        // End-to-end FluidGrid step with GEODE Grade-0 preconditioner + GENERIC SGS closure.
        let mut grid = FluidGrid::new(FluidConfig {
            dims: [12, 12, 12],
            voxel_size: 0.1,
            open_top: false,
            ..FluidConfig::default()
        })
        .unwrap();
        let emitter = FluidEmitter {
            center: [0.0, 0.3, 0.0],
            radius: 0.2,
            density_rate: 2.0,
            temperature: 4.0,
            fuel_rate: 0.0,
            velocity: [0.4, 1.5, -0.3],
        };
        let st = grid.step_with_preconditioner(&[emitter], 1.0 / 60.0, Some(precond.as_ref()));
        assert!(st.max_speed.is_finite() && st.max_divergence_after < 1e-2);
        let sgs = grid
            .apply_geode_sgs_closure(1.0 / 60.0, slot.as_ref())
            .expect("GEODE 2.0 Nano SGS closure must run on MAC grid");
        assert!(
            sgs.ke_after <= sgs.ke_before + 1e-5,
            "GENERIC SGS must be energy-passive: before={} after={}",
            sgs.ke_before,
            sgs.ke_after
        );
    }
}
