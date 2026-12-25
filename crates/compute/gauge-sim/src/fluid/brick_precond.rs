//! Grade-0 coarse-brick SPD preconditioners for 3D staggered MAC fluid pressure projection
//! (obstacle-masked uniform grids and 1000:1 $\rho^{-1}$-weighted multiphase grids).
//!
//! Honors the 2-domain split: uniform-density obstacle-free regular grids stay on pure
//! `ZeroModel` Geometric Multigrid V-cycle (`fluid/mgpcg.rs`), while obstacle/FSI and
//! multiphase variable-density grids attach an embedded [`PhysicsAccelerator`] Grade-0
//! coarse-brick SPD preconditioner:
//! $$M_{\text{brick}} = \omega D^{-1} + (I - \omega D^{-1} A)\,R^\top P_\theta\,R\,(I - \omega A D^{-1}).$$

use super::advect::cidx;
use super::mgpcg::apply_poisson_3d;
use crate::accel::{
    AmortizedDeflationCache, AxiomMask, DimensionlessOperatorSpec, LinearGridPreconditioner,
    LinearGridSpec, OwnedBnnDeflatedOperator, PhysicsAccelerator, PhysicsCouplingKind, PhysicsEdge,
    PhysicsGraph, PhysicsNodeKind, SimSolveError, SimSolveResult, SolverBackendKind,
    SolverDescriptor, SpdOperator,
};
use gauge_geom::dec::CsrMatrix;
use std::sync::{Arc, Mutex};

#[inline]
pub(super) fn adaptive_brick_dim(dims: [usize; 3]) -> usize {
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

type CachedBrickOp = (
    [usize; 3],
    bool,
    u64,
    Option<[u8; 32]>,
    String,
    Arc<dyn SpdOperator>,
);

#[derive(Default)]
struct BrickPrecondState {
    cached_op: Option<CachedBrickOp>,
    deflation_cache: AmortizedDeflationCache,
    inv_d: Vec<f32>,
    d_inv_r: Vec<f32>,
    a_tmp: Vec<f32>,
    w_fine: Vec<f32>,
    p_f: Vec<f32>,
    r_c: Vec<f64>,
    z_c: Vec<f64>,
}

/// Per-`FluidGrid` cache for coarse-brick SPD preconditioners (replaces global static cache).
pub(super) struct BrickPrecondCache {
    state: Mutex<BrickPrecondState>,
}

impl Default for BrickPrecondCache {
    fn default() -> Self {
        Self {
            state: Mutex::new(BrickPrecondState::default()),
        }
    }
}

impl Clone for BrickPrecondCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for BrickPrecondCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BrickPrecondCache").finish()
    }
}

impl BrickPrecondCache {
    pub(super) fn as_preconditioner<'a>(
        &'a self,
        accel: &'a dyn PhysicsAccelerator,
    ) -> BorrowedBrickPreconditioner<'a> {
        BorrowedBrickPreconditioner {
            accel,
            state: &self.state,
        }
    }
}

/// Zero-allocation borrowed [`LinearGridPreconditioner`] backed by a [`super::FluidGrid`]'s
/// [`BrickPrecondCache`] and a caller-supplied `&dyn PhysicsAccelerator`.
pub(super) struct BorrowedBrickPreconditioner<'a> {
    accel: &'a dyn PhysicsAccelerator,
    state: &'a Mutex<BrickPrecondState>,
}

impl LinearGridPreconditioner for BorrowedBrickPreconditioner<'_> {
    fn descriptor(&self) -> SolverDescriptor {
        let base = self.accel.descriptor();
        SolverDescriptor {
            id: format!("{}.grade0_brick", base.id),
            name: format!("Grade-0 Brick Fluid Preconditioner ({})", base.name),
            kind: base.kind,
            deterministic: base.deterministic,
            version: base.version,
        }
    }

    fn digest(&self) -> Option<[u8; 32]> {
        self.accel.digest()
    }

    fn apply(
        &self,
        spec: &LinearGridSpec,
        solid_mask: Option<&[u8]>,
        residual: &[f32],
        out_z: &mut [f32],
    ) -> SimSolveResult<()> {
        apply_brick_precond_core(self.accel, self.state, spec, solid_mask, residual, out_z)
    }
}

fn hash_solid_mask(mask: Option<&[u8]>) -> u64 {
    let Some(m) = mask else { return 0 };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in m {
        h ^= u64::from(b != 0);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h | 1
}

/// Build a Grade-0 coarse-brick scalar [`PhysicsGraph`] over a 3D MAC grid with optional solid
/// occupancy mask and optional variable density `cell_rho` ($\rho^{-1}$-weighted harmonic face
/// conductances for 1000:1 multiphase fluids). Returns `(graph, brick_dim, [bx, by, bz])`.
pub(super) fn build_fluid_brick_graph(
    dims: [usize; 3],
    open_top: bool,
    solid_mask: Option<&[u8]>,
    cell_rho: Option<&[f32]>,
) -> (PhysicsGraph, usize, [usize; 3]) {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let mask = solid_mask.filter(|m| m.len() == n);
    let rho = cell_rho.filter(|r| r.len() == n);
    let is_fluid = |id: usize| mask.is_none_or(|m| m[id] == 0);
    let b = adaptive_brick_dim(dims);
    let (bx, by, bz) = (nx.div_ceil(b), ny.div_ceil(b), nz.div_ceil(b));
    let nb = bx * by * bz;

    let mut edges = Vec::with_capacity(nb * 3);
    let mut diag_c = vec![0.0f32; nb];
    let mut fluid_cnt = vec![0u32; nb];
    let mut node_pos = Vec::with_capacity(nb);
    let brick_span = |c: usize, dim: usize| -> usize { ((c + 1) * b).min(dim) - c * b };
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                if is_fluid(cidx(i, j, k, nx, ny)) {
                    fluid_cnt[cidx(i / b, j / b, k / b, bx, by)] += 1;
                }
            }
        }
    }
    let face_conductance = |ci: usize, cj: usize, ck: usize, axis: usize| -> f32 {
        let lim = [nx, ny, nz];
        let lo = [ci * b, cj * b, ck * b];
        let hi = [
            ((ci + 1) * b).min(nx),
            ((cj + 1) * b).min(ny),
            ((ck + 1) * b).min(nz),
        ];
        let (c0, c1) = (lo[axis] + b - 1, lo[axis] + b);
        let mut cond = 0.0f64;
        let a1 = (axis + 1) % 3;
        let a2 = (axis + 2) % 3;
        for v2 in lo[a2]..hi[a2] {
            for v1 in lo[a1]..hi[a1] {
                let (mut p0, mut p1) = ([0; 3], [0; 3]);
                (p0[axis], p0[a1], p0[a2]) = (c0, v1, v2);
                (p1[axis], p1[a1], p1[a2]) = (c1, v1, v2);
                let id0 = cidx(p0[0], p0[1], p0[2], nx, ny);
                if !is_fluid(id0) {
                    continue;
                }
                if axis == 1 && c1 == lim[1] {
                    cond += match rho {
                        Some(r) => 1.0 / f64::from(r[id0].max(1e-4)),
                        None => 1.0,
                    };
                } else {
                    let id1 = cidx(p1[0], p1[1], p1[2], nx, ny);
                    if is_fluid(id1) {
                        cond += match rho {
                            Some(r) => {
                                2.0 / (f64::from(r[id0].max(1e-4)) + f64::from(r[id1].max(1e-4)))
                            }
                            None => 1.0,
                        };
                    }
                }
            }
        }
        (cond / b as f64) as f32
    };
    let mut push_edge = |diag_c: &mut [f32], u: usize, v: usize, k_e: f32, dir: [f32; 3]| {
        if k_e > 0.0 && k_e.is_finite() {
            edges.push(PhysicsEdge::new(
                [u as u32, v as u32],
                k_e,
                b as f32,
                dir,
                0.0,
                PhysicsCouplingKind::ScalarFlux,
                1.0,
            ));
            diag_c[u] += k_e;
            diag_c[v] += k_e;
        }
    };
    let mut ext_c = vec![0.0f32; nb];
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
                    push_edge(
                        &mut diag_c,
                        u,
                        cidx(ci + 1, cj, ck, bx, by),
                        face_conductance(ci, cj, ck, 0),
                        [1.0, 0.0, 0.0],
                    );
                }
                if cj + 1 < by {
                    push_edge(
                        &mut diag_c,
                        u,
                        cidx(ci, cj + 1, ck, bx, by),
                        face_conductance(ci, cj, ck, 1),
                        [0.0, 1.0, 0.0],
                    );
                } else if open_top {
                    let g_top = face_conductance(ci, cj, ck, 1);
                    diag_c[u] += g_top;
                    ext_c[u] += g_top;
                }
                if ck + 1 < bz {
                    push_edge(
                        &mut diag_c,
                        u,
                        cidx(ci, cj, ck + 1, bx, by),
                        face_conductance(ci, cj, ck, 2),
                        [0.0, 0.0, 1.0],
                    );
                }
            }
        }
    }
    edges.sort_by_key(|e| (e.src, e.dst));
    let free_mask: Vec<bool> = fluid_cnt.iter().map(|&c| c > 0).collect();
    let d_phys = diag_c
        .iter()
        .zip(&free_mask)
        .map(|(&d, &f)| {
            let mut m = [0.0f32; 9];
            if f {
                m[0] = d.max(1e-8);
            }
            m
        })
        .collect();
    let has_ext = open_top && ext_c.iter().any(|&v| v > 0.0);
    let d_ext = has_ext.then(|| {
        ext_c
            .iter()
            .zip(&free_mask)
            .map(|(&e, &f)| {
                let mut m = [0.0f32; 9];
                if f {
                    m[0] = e.max(0.0);
                }
                m
            })
            .collect()
    });
    let stiff_ratio: Vec<f32> = diag_c
        .iter()
        .zip(&ext_c)
        .map(|(&d, &e)| ((d - e).max(0.0) / d.max(1e-8)).clamp(0.0, 1.0))
        .collect();
    let graph = PhysicsGraph {
        num_nodes: nb,
        node_kind: vec![PhysicsNodeKind::ScalarField; nb],
        free_mask: free_mask.clone(),
        d_phys,
        d_phys6: None,
        d_mass: None,
        d_ext,
        stiff_ratio,
        edges,
        rigid_pairs: None,
        d_rigid6: None,
        node_pos: Some(node_pos),
        nullspace_zero_mean: (!open_top).then_some(free_mask),
        dof_layout_6dof: false,
    };
    (graph, b, [bx, by, bz])
}

fn build_fluid_brick_bnn_op(
    graph: &PhysicsGraph,
    open_top: bool,
    multiphase: bool,
    accel: &dyn PhysicsAccelerator,
    cache: &mut AmortizedDeflationCache,
) -> Option<Box<dyn SpdOperator>> {
    let nb = graph.num_nodes;
    if nb == 0 {
        return None;
    }
    let mut triplets = Vec::with_capacity(nb + graph.edges.len() * 2);
    let mut free_mask = Vec::with_capacity(nb);
    for i in 0..nb {
        let free = graph.free_mask.get(i).copied().unwrap_or(false);
        let d = f64::from(graph.d_phys[i][0]);
        let is_free = free && d.is_finite() && d > 1e-18;
        free_mask.push(is_free);
        triplets.push((i, i, if is_free { d } else { 1.0 }));
    }
    for e in &graph.edges {
        let (u, v, k) = (e.src as usize, e.dst as usize, f64::from(e.stiffness));
        if u < nb && v < nb && u != v && k.is_finite() && k > 0.0 && free_mask[u] && free_mask[v] {
            triplets.push((u, v, -k));
            triplets.push((v, u, -k));
        }
    }
    let k_mat = CsrMatrix::from_triplets(nb, nb, &triplets).ok()?;
    let node_pos = graph
        .node_pos
        .clone()
        .unwrap_or_else(|| (0..nb).map(|i| [i as f32, 0.0, 0.0]).collect());
    let axiom = if multiphase {
        AxiomMask::POISSON | AxiomMask::STOKES
    } else {
        AxiomMask::POISSON
    };
    let spec =
        DimensionlessOperatorSpec::from_csr(&k_mat, node_pos, free_mask.clone(), 0, axiom).ok()?;
    let v_null: Vec<Vec<f64>> = if !open_top {
        let ones: Vec<f64> = free_mask
            .iter()
            .map(|&f| if f { 1.0 } else { 0.0 })
            .collect();
        if ones.iter().any(|&v| v > 0.0) {
            vec![ones]
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let basis = cache.get_or_build(&spec, accel, &v_null)?.clone();
    Some(Box::new(OwnedBnnDeflatedOperator::new(
        spec, basis, None, true,
    )))
}

/// Reusable Grade-0 $\rho^{-1}$-weighted coarse-brick SPD preconditioner for 1000:1 multiphase
/// variable-density PCG, with automatic Krylov SPD guard and diagonal Jacobi fallback.
pub(super) struct MultiphaseBrickPreconditioner {
    dims: [usize; 3],
    brick_op: Option<(Box<dyn SpdOperator>, usize, [usize; 3])>,
    d_inv_r: Vec<f64>,
    a_tmp: Vec<f64>,
    p_f: Vec<f64>,
    r_c: Vec<f64>,
    z_c: Vec<f64>,
    pub(super) used_accel: bool,
}

impl MultiphaseBrickPreconditioner {
    pub(super) fn new(
        dims: [usize; 3],
        open_top: bool,
        rho: &[f32],
        accel: Option<&dyn PhysicsAccelerator>,
    ) -> Self {
        let n = dims[0] * dims[1] * dims[2];
        let brick_op = accel
            .filter(|a| a.descriptor().kind != SolverBackendKind::ZeroModel)
            .and_then(|a| {
                let (graph, b_dim, b_dims) =
                    build_fluid_brick_graph(dims, open_top, None, Some(rho));
                let mut cache = AmortizedDeflationCache::default();
                let op = build_fluid_brick_bnn_op(&graph, open_top, true, a, &mut cache)?;
                Some((op, b_dim, b_dims))
            });
        let nb = brick_op
            .as_ref()
            .map_or(0, |(_, _, [bx, by, bz])| bx * by * bz);
        let fine = if brick_op.is_some() { n } else { 0 };
        Self {
            dims,
            brick_op,
            d_inv_r: vec![0.0; fine],
            a_tmp: vec![0.0; fine],
            p_f: vec![0.0; fine],
            r_c: vec![0.0; nb],
            z_c: vec![0.0; nb],
            used_accel: false,
        }
    }

    pub(super) fn leave_out_the_model(&mut self) {
        self.brick_op = None;
    }

    pub(super) fn apply<F>(
        &mut self,
        diag: &[f64],
        r_in: &[f64],
        z_out: &mut [f64],
        mut apply_a: F,
    ) -> f64
    where
        F: FnMut(&[f64], &mut [f64]),
    {
        let [nx, ny, nz] = self.dims;
        let n = nx * ny * nz;
        if let Some((ref op, b, [bx, by, _bz])) = self.brick_op {
            let omega = 0.65f64;
            for c in 0..n {
                self.d_inv_r[c] = r_in[c] / diag[c];
            }
            apply_a(&self.d_inv_r, &mut self.a_tmp);
            self.r_c.fill(0.0);
            for k in 0..nz {
                let ck = k / b;
                for j in 0..ny {
                    let cj = j / b;
                    for i in 0..nx {
                        let c = cidx(i, j, k, nx, ny);
                        let w_f = r_in[c] - omega * self.a_tmp[c];
                        self.r_c[cidx(i / b, cj, ck, bx, by)] += w_f;
                    }
                }
            }
            if op.apply_spd(&self.r_c, &mut self.z_c).is_ok()
                && self.z_c.iter().all(|v| v.is_finite())
            {
                for k in 0..nz {
                    for j in 0..ny {
                        for i in 0..nx {
                            self.p_f[cidx(i, j, k, nx, ny)] =
                                self.z_c[cidx(i / b, j / b, k / b, bx, by)];
                        }
                    }
                }
                apply_a(&self.p_f, &mut self.a_tmp);
                let mut rz_p = 0.0f64;
                let mut ok = true;
                for c in 0..n {
                    let val =
                        omega * self.d_inv_r[c] + (self.p_f[c] - omega * self.a_tmp[c] / diag[c]);
                    ok &= val.is_finite();
                    z_out[c] = val;
                    rz_p += r_in[c] * val;
                }
                if ok && rz_p.is_finite() && rz_p > 1e-30 {
                    self.used_accel = true;
                    return rz_p;
                }
            }
        }
        let mut rz_j = 0.0f64;
        for c in 0..n {
            z_out[c] = r_in[c] / diag[c];
            rz_j += r_in[c] * z_out[c];
        }
        rz_j
    }
}

fn apply_poisson_masked(dims: [usize; 3], open_top: bool, mask: &[u8], x: &[f32], out: &mut [f32]) {
    let [nx, ny, nz] = dims;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let id = cidx(i, j, k, nx, ny);
                if mask[id] != 0 {
                    out[id] = 0.0;
                    continue;
                }
                let xc = x[id];
                let (mut diag, mut nb) = (0.0f32, 0.0f32);
                let mut add_nb = |nid: usize| {
                    if mask[nid] == 0 {
                        diag += 1.0;
                        nb += x[nid];
                    }
                };
                if i > 0 {
                    add_nb(cidx(i - 1, j, k, nx, ny));
                }
                if i + 1 < nx {
                    add_nb(cidx(i + 1, j, k, nx, ny));
                }
                if j > 0 {
                    add_nb(cidx(i, j - 1, k, nx, ny));
                }
                if j + 1 < ny {
                    add_nb(cidx(i, j + 1, k, nx, ny));
                }
                if k > 0 {
                    add_nb(cidx(i, j, k - 1, nx, ny));
                }
                if k + 1 < nz {
                    add_nb(cidx(i, j, k + 1, nx, ny));
                }
                drop(add_nb);
                if j + 1 == ny && open_top {
                    diag += 1.0;
                }
                out[id] = diag * xc - nb;
            }
        }
    }
}

fn apply_brick_precond_core(
    accel: &dyn PhysicsAccelerator,
    state_mtx: &Mutex<BrickPrecondState>,
    spec: &LinearGridSpec,
    solid_mask: Option<&[u8]>,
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
            "coarse-brick fluid preconditioner slice length mismatch".to_owned(),
        ));
    }
    if n == 0 {
        return Ok(());
    }
    let mask = solid_mask.filter(|m| m.len() == n);
    let mask_hash = hash_solid_mask(mask);
    let is_fluid = |id: usize| mask.is_none_or(|m| m[id] == 0);

    let mut st = state_mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.inv_d.resize(n, 0.0);
    st.d_inv_r.resize(n, 0.0);
    st.a_tmp.resize(n, 0.0);
    st.w_fine.resize(n, 0.0);
    st.p_f.resize(n, 0.0);

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let id = cidx(i, j, k, nx, ny);
                if !is_fluid(id) {
                    (st.inv_d[id], st.d_inv_r[id]) = (0.0, 0.0);
                    continue;
                }
                let mut deg = 0.0f32;
                if i > 0 && is_fluid(cidx(i - 1, j, k, nx, ny)) {
                    deg += 1.0;
                }
                if i + 1 < nx && is_fluid(cidx(i + 1, j, k, nx, ny)) {
                    deg += 1.0;
                }
                if j > 0 && is_fluid(cidx(i, j - 1, k, nx, ny)) {
                    deg += 1.0;
                }
                if (j + 1 < ny && is_fluid(cidx(i, j + 1, k, nx, ny)))
                    || (j + 1 == ny && spec.open_top)
                {
                    deg += 1.0;
                }
                if k > 0 && is_fluid(cidx(i, j, k - 1, nx, ny)) {
                    deg += 1.0;
                }
                if k + 1 < nz && is_fluid(cidx(i, j, k + 1, nx, ny)) {
                    deg += 1.0;
                }
                let inv = if deg > 0.0 { 1.0 / deg } else { 0.0 };
                st.inv_d[id] = inv;
                st.d_inv_r[id] = residual[id] * inv;
            }
        }
    }

    let omega = 0.65f32;
    let BrickPrecondState {
        cached_op,
        deflation_cache,
        inv_d,
        d_inv_r,
        a_tmp,
        w_fine,
        p_f,
        r_c,
        z_c,
    } = &mut *st;
    match mask {
        Some(m) => apply_poisson_masked(spec.dims, spec.open_top, m, d_inv_r, a_tmp),
        None => apply_poisson_3d(spec.dims, spec.open_top, d_inv_r, a_tmp),
    }
    for id in 0..n {
        w_fine[id] = if is_fluid(id) {
            residual[id] - omega * a_tmp[id]
        } else {
            0.0
        };
    }

    let b = adaptive_brick_dim(spec.dims);
    let (bx, by, bz) = (nx.div_ceil(b), ny.div_ceil(b), nz.div_ceil(b));
    let nb = bx * by * bz;
    r_c.resize(nb, 0.0);
    r_c.fill(0.0);
    for k in 0..nz {
        let ck = k / b;
        for j in 0..ny {
            let cj = j / b;
            for i in 0..nx {
                let id = cidx(i, j, k, nx, ny);
                if is_fluid(id) {
                    r_c[cidx(i / b, cj, ck, bx, by)] += f64::from(w_fine[id]);
                }
            }
        }
    }

    let accel_digest = accel.digest();
    let accel_id = accel.descriptor().id;
    let op: Arc<dyn SpdOperator> = if let Some((_, _, _, _, _, op)) =
        cached_op.as_ref().filter(|(d, o, h, dig, id, _)| {
            *d == spec.dims
                && *o == spec.open_top
                && *h == mask_hash
                && *dig == accel_digest
                && *id == accel_id
        }) {
        Arc::clone(op)
    } else {
        let (graph, _, _) = build_fluid_brick_graph(spec.dims, spec.open_top, mask, None);
        let built: Arc<dyn SpdOperator> = Arc::from(
            build_fluid_brick_bnn_op(&graph, spec.open_top, false, accel, deflation_cache)
                .ok_or_else(|| {
                    SimSolveError::Backend(
                        "PhysicsAccelerator does not expose GEODE 0006 deflation basis".to_owned(),
                    )
                })?,
        );
        *cached_op = Some((
            spec.dims,
            spec.open_top,
            mask_hash,
            accel_digest,
            accel_id,
            Arc::clone(&built),
        ));
        built
    };

    z_c.resize(nb, 0.0);
    op.apply_spd(r_c, z_c)?;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let id = cidx(i, j, k, nx, ny);
                p_f[id] = if is_fluid(id) {
                    z_c[cidx(i / b, j / b, k / b, bx, by)] as f32
                } else {
                    0.0
                };
            }
        }
    }
    match mask {
        Some(m) => apply_poisson_masked(spec.dims, spec.open_top, m, p_f, a_tmp),
        None => apply_poisson_3d(spec.dims, spec.open_top, p_f, a_tmp),
    }
    for id in 0..n {
        out_z[id] = if is_fluid(id) {
            omega * d_inv_r[id] + (p_f[id] - omega * inv_d[id] * a_tmp[id])
        } else {
            0.0
        };
    }
    Ok(())
}

/// Owned Grade-0 coarse-brick 3D fluid SPD preconditioner implementing [`LinearGridPreconditioner`]:
/// $$M_{\text{brick}} = \omega D^{-1} + (I - \omega D^{-1} A)\,R^\top P_\theta\,R\,(I - \omega A D^{-1}).$$
pub struct CoarseBrickPreconditioner {
    accel: Arc<dyn PhysicsAccelerator>,
    state: Mutex<BrickPrecondState>,
}

impl CoarseBrickPreconditioner {
    pub fn new(accel: Arc<dyn PhysicsAccelerator>) -> Self {
        Self {
            accel,
            state: Mutex::new(BrickPrecondState::default()),
        }
    }
}

impl LinearGridPreconditioner for CoarseBrickPreconditioner {
    fn descriptor(&self) -> SolverDescriptor {
        let base = self.accel.descriptor();
        SolverDescriptor {
            id: format!("{}.grade0_brick", base.id),
            name: format!("Grade-0 Brick Fluid Preconditioner ({})", base.name),
            kind: base.kind,
            deterministic: base.deterministic,
            version: base.version,
        }
    }

    fn digest(&self) -> Option<[u8; 32]> {
        self.accel.digest()
    }

    fn apply(
        &self,
        spec: &LinearGridSpec,
        solid_mask: Option<&[u8]>,
        residual: &[f32],
        out_z: &mut [f32],
    ) -> SimSolveResult<()> {
        apply_brick_precond_core(
            self.accel.as_ref(),
            &self.state,
            spec,
            solid_mask,
            residual,
            out_z,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fluid::{FluidConfig, FluidEmitter, FluidGrid};

    struct MockFluidAccel;
    impl PhysicsAccelerator for MockFluidAccel {
        fn descriptor(&self) -> SolverDescriptor {
            SolverDescriptor {
                id: "test.fluid.geode0006".into(),
                name: "MockFluidGeode0006".into(),
                kind: SolverBackendKind::EmbeddedAccelerator,
                deterministic: true,
                version: "0006".into(),
            }
        }
        fn build_deflation_basis(
            &self,
            op: &DimensionlessOperatorSpec,
            v_null: &[Vec<f64>],
        ) -> Option<SimSolveResult<crate::accel::DeflationBasis>> {
            let col0: Vec<f64> = op
                .node_pos
                .iter()
                .map(|p| f64::from(p[0]) + 0.5 * f64::from(p[1]))
                .collect();
            let col1: Vec<f64> = op
                .node_pos
                .iter()
                .map(|p| f64::from(p[2]) - 0.5 * f64::from(p[0]))
                .collect();
            Some(crate::accel::DeflationBasis::from_raw_columns(
                op,
                &[col0, col1],
                v_null,
                1,
                2.0 / 3.0,
            ))
        }
        fn mori_zwanzig_dims(&self) -> Option<(usize, usize)> {
            Some((1, 2))
        }
        fn apply_mori_zwanzig_closure(
            &self,
            p_c: &mut [f64],
            z_c: &mut [f64],
            edges: &[(u32, u32)],
            dt: f64,
        ) -> Option<crate::accel::MoriZwanzigClosureReport> {
            let ke_before: f64 = 0.5 * p_c.iter().map(|v| v * v).sum::<f64>();
            let c = (0.05 * dt).clamp(0.0, 0.1);
            let mut dp = vec![0.0f64; p_c.len()];
            for &(s, d) in edges {
                let (su, dv) = (s as usize, d as usize);
                if su < p_c.len() && dv < p_c.len() {
                    let f = c * (p_c[dv] - p_c[su]);
                    dp[su] += f;
                    dp[dv] -= f;
                }
            }
            for (p, d) in p_c.iter_mut().zip(&dp) {
                *p += *d;
            }
            let _ = z_c;
            let ke_after: f64 = 0.5 * p_c.iter().map(|v| v * v).sum::<f64>();
            Some(crate::accel::MoriZwanzigClosureReport {
                energy_before: ke_before,
                energy_after: ke_after,
                internal_energy_before: 0.0,
                internal_energy_after: 0.0,
                dissipated_energy: (ke_before - ke_after).max(0.0),
                passive: ke_after <= ke_before + 1e-10,
            })
        }
    }

    #[test]
    fn coarse_brick_preconditioner_is_exact_linear_spd_open_and_closed_neumann() {
        let accel: Arc<dyn PhysicsAccelerator> = Arc::new(MockFluidAccel);
        let precond = CoarseBrickPreconditioner::new(Arc::clone(&accel));

        let spec_m = LinearGridSpec {
            dims: [8, 8, 8],
            open_top: true,
        };
        let nm = 8 * 8 * 8;
        let mut mask = vec![0u8; nm];
        for k in 2..6 {
            for j in 2..6 {
                for i in 2..6 {
                    mask[cidx(i, j, k, 8, 8)] = 1;
                }
            }
        }
        let u_m: Vec<f32> = (0..nm)
            .map(|i| {
                if mask[i] == 0 {
                    ((i as f32) * 0.53).sin()
                } else {
                    99.0
                }
            })
            .collect();
        let v_m: Vec<f32> = (0..nm)
            .map(|i| {
                if mask[i] == 0 {
                    ((i as f32) * 1.07).cos()
                } else {
                    -42.0
                }
            })
            .collect();
        let (mut mu_m, mut mv_m) = (vec![0.0f32; nm], vec![0.0f32; nm]);
        precond
            .apply(&spec_m, Some(&mask), &u_m, &mut mu_m)
            .unwrap();
        precond
            .apply(&spec_m, Some(&mask), &v_m, &mut mv_m)
            .unwrap();
        for i in 0..nm {
            if mask[i] != 0 {
                assert_eq!(mu_m[i], 0.0, "solid cell must output 0");
            }
        }
        let umv: f64 = u_m
            .iter()
            .zip(&mv_m)
            .enumerate()
            .filter(|&(i, _)| mask[i] == 0)
            .map(|(_, (&a, &b))| f64::from(a) * f64::from(b))
            .sum();
        let vmu: f64 = v_m
            .iter()
            .zip(&mu_m)
            .enumerate()
            .filter(|&(i, _)| mask[i] == 0)
            .map(|(_, (&a, &b))| f64::from(a) * f64::from(b))
            .sum();
        let umu: f64 = u_m
            .iter()
            .zip(&mu_m)
            .enumerate()
            .filter(|&(i, _)| mask[i] == 0)
            .map(|(_, (&a, &b))| f64::from(a) * f64::from(b))
            .sum();
        assert!((umv - vmu).abs() / umv.abs().max(1e-12) < 1e-5);
        assert!(umu > 0.0);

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
                "open_top={open_top}: CoarseBrickPreconditioner not symmetric: rel={rel_sym:.3e}"
            );
            assert!(
                u_mu > 0.0 && u_mu.is_finite(),
                "open_top={open_top}: CoarseBrickPreconditioner not positive definite: u^T M u = {u_mu}"
            );
        }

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
        let st = grid.step_with_preconditioner(&[emitter], 1.0 / 60.0, Some(&precond));
        assert!(st.max_speed.is_finite() && st.max_divergence_after < 1e-2);
        let sgs = grid
            .apply_subgrid_closure(1.0 / 60.0, accel.as_ref())
            .expect("mock MZ closure must run on MAC grid");
        assert!(
            sgs.ke_after <= sgs.ke_before + 1e-5,
            "subgrid closure must be energy-passive: before={} after={}",
            sgs.ke_before,
            sgs.ke_after
        );
    }

    #[test]
    fn open_top_brick_graph_and_mz_never_masks_explicit_turbulence_models() {
        let (g_open, _b, [bx, by, bz]) = build_fluid_brick_graph([8, 8, 8], true, None, None);
        let d_ext = g_open
            .d_ext
            .as_ref()
            .expect("open_top fluid graph must populate d_ext");
        assert_eq!(d_ext.len(), bx * by * bz);
        for ck in 0..bz {
            for cj in 0..by {
                for ci in 0..bx {
                    let id = cidx(ci, cj, ck, bx, by);
                    if cj + 1 == by {
                        assert!(d_ext[id][0] > 0.0);
                        assert!(g_open.stiff_ratio[id] < 1.0);
                    } else {
                        assert_eq!(d_ext[id][0], 0.0);
                    }
                }
            }
        }
        let (g_closed, _, _) = build_fluid_brick_graph([8, 8, 8], false, None, None);
        assert!(g_closed.d_ext.is_none());
        assert!(g_closed.nullspace_zero_mean.is_some());

        // Regression test: active GEODE 0006 `mz.*` MUST NOT mask WavePacketSgs or SymplecticReservoirSgs.
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct MzSpyAccel(AtomicUsize);
        impl PhysicsAccelerator for MzSpyAccel {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: "test.mz_spy".to_owned(),
                    name: "MZ Spy".to_owned(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0006".to_owned(),
                }
            }
            fn mori_zwanzig_dims(&self) -> Option<(usize, usize)> {
                Some((1, 2))
            }
            fn apply_mori_zwanzig_closure(
                &self,
                p_c: &mut [f64],
                _z_c: &mut [f64],
                _edges: &[(u32, u32)],
                _dt: f64,
            ) -> Option<crate::accel::MoriZwanzigClosureReport> {
                self.0.fetch_add(1, Ordering::SeqCst);
                let ke = 0.5 * p_c.iter().map(|v| v * v).sum::<f64>();
                Some(crate::accel::MoriZwanzigClosureReport {
                    energy_before: ke,
                    energy_after: ke,
                    passive: true,
                    ..Default::default()
                })
            }
        }

        for model in [
            crate::fluid::TurbulenceModel::WavePacketSgs(
                crate::fluid::WavePacketSgsConfig::default(),
            ),
            crate::fluid::TurbulenceModel::SymplecticReservoirSgs(
                crate::fluid::SymplecticReservoirSgsConfig::default(),
            ),
            crate::fluid::TurbulenceModel::None,
        ] {
            let spy = MzSpyAccel(AtomicUsize::new(0));
            let mut grid = FluidGrid::new(FluidConfig {
                dims: [8, 8, 8],
                voxel_size: 0.1,
                vorticity_confinement: 0.0,
                turbulence_model: Some(model),
                ..FluidConfig::default()
            })
            .unwrap();
            grid.apply_turbulence_or_sgs(1.0 / 60.0, Some(&spy));
            assert_eq!(
                spy.0.load(Ordering::SeqCst),
                0,
                "mz.* must NEVER mask explicit TurbulenceModel::{model:?}"
            );
        }
    }
}
