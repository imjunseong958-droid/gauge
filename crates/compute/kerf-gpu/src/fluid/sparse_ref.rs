//! Sparse $8^3$ brick topology and deterministic CPU parity references for `fluid_sparse.wgsl`
//! (sparse RK2 scalar advection, Covector Flow-Map 1-form pullback, and conservative WKB
//! Wave-Packet Reynolds Stress SGS closure).

use super::FluidAdvectParams;

/// Edge length of one sparse fluid/MPM brick (`8×8×8 = 512` voxels, matching VDB `LEAF_DIM`).
pub const SPARSE_BRICK_DIM: u32 = 8;

/// Borrowed staggered MAC velocity slices `(u, v, w)`.
#[derive(Clone, Copy, Debug)]
pub struct MacVelocitySlice<'a> {
    pub u: &'a [f32],
    pub v: &'a [f32],
    pub w: &'a [f32],
}

/// Owned staggered MAC velocity field `(u, v, w)`.
#[derive(Clone, Debug)]
pub struct MacVelocityOwned {
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    pub w: Vec<f32>,
}

impl MacVelocityOwned {
    #[inline]
    pub fn as_slice(&self) -> MacVelocitySlice<'_> {
        MacVelocitySlice {
            u: &self.u,
            v: &self.v,
            w: &self.w,
        }
    }
}

/// Compact list of active $8^3$ bricks (`[bx, by, bz, brick_id]`) for sparse GPU/CPU dispatch.
#[derive(Clone, Debug)]
pub struct SparseBrickGrid {
    dims: [u32; 3],
    brick_dims: [u32; 3],
    active_bricks: Vec<[u32; 4]>,
}

impl SparseBrickGrid {
    /// Build a sparse $8^3$ active-brick topology from any cell-centered scalar field (density,
    /// temperature, speed magnitude), dilating by `halo_bricks` in every axis so advected fronts
    /// never clip at brick boundaries.
    pub fn from_scalar_field(
        dims: [u32; 3],
        scalar: &[f32],
        threshold: f32,
        halo_bricks: u32,
    ) -> Self {
        let [nx, ny, nz] = dims;
        let bnx = nx.div_ceil(SPARSE_BRICK_DIM);
        let bny = ny.div_ceil(SPARSE_BRICK_DIM);
        let bnz = nz.div_ceil(SPARSE_BRICK_DIM);
        let mut raw = vec![false; (bnx as usize) * (bny as usize) * (bnz as usize)];
        let cells = (nx as usize) * (ny as usize) * (nz as usize);
        if scalar.len() == cells && threshold.is_finite() {
            let thr = threshold.abs();
            for bz in 0..bnz {
                let z0 = (bz * SPARSE_BRICK_DIM) as usize;
                let z1 = (z0 + SPARSE_BRICK_DIM as usize).min(nz as usize);
                for by in 0..bny {
                    let y0 = (by * SPARSE_BRICK_DIM) as usize;
                    let y1 = (y0 + SPARSE_BRICK_DIM as usize).min(ny as usize);
                    for bx in 0..bnx {
                        let x0 = (bx * SPARSE_BRICK_DIM) as usize;
                        let x1 = (x0 + SPARSE_BRICK_DIM as usize).min(nx as usize);
                        'scan: for k in z0..z1 {
                            for j in y0..y1 {
                                let row = (j + ny as usize * k) * nx as usize;
                                for i in x0..x1 {
                                    if scalar[row + i].abs() > thr {
                                        raw[(bx + bnx * (by + bny * bz)) as usize] = true;
                                        break 'scan;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Self::dilate_and_pack(dims, [bnx, bny, bnz], &raw, halo_bricks)
    }

    /// Build a sparse $8^3$ active-brick topology from 3D particle world positions (e.g. MPM
    /// splashes or sparse emitter particles) mapped into `[origin, origin + dims * voxel_size]`.
    pub fn from_positions(
        dims: [u32; 3],
        origin: [f32; 3],
        voxel_size: f32,
        positions: &[[f32; 3]],
        halo_bricks: u32,
    ) -> Self {
        let [nx, ny, nz] = dims;
        let bnx = nx.div_ceil(SPARSE_BRICK_DIM);
        let bny = ny.div_ceil(SPARSE_BRICK_DIM);
        let bnz = nz.div_ceil(SPARSE_BRICK_DIM);
        let mut raw = vec![false; (bnx as usize) * (bny as usize) * (bnz as usize)];
        if voxel_size.is_finite() && voxel_size > 0.0 && bnx > 0 && bny > 0 && bnz > 0 {
            let inv_brick = 1.0 / (voxel_size * SPARSE_BRICK_DIM as f32);
            for p in positions {
                let gx = ((p[0] - origin[0]) * inv_brick).floor() as i32;
                let gy = ((p[1] - origin[1]) * inv_brick).floor() as i32;
                let gz = ((p[2] - origin[2]) * inv_brick).floor() as i32;
                if gx >= 0
                    && gy >= 0
                    && gz >= 0
                    && (gx as u32) < bnx
                    && (gy as u32) < bny
                    && (gz as u32) < bnz
                {
                    raw[(gx as u32 + bnx * (gy as u32 + bny * gz as u32)) as usize] = true;
                }
            }
        }
        Self::dilate_and_pack(dims, [bnx, bny, bnz], &raw, halo_bricks)
    }

    fn dilate_and_pack(dims: [u32; 3], brick_dims: [u32; 3], raw: &[bool], halo: u32) -> Self {
        let [bnx, bny, bnz] = brick_dims;
        let mut dilated = raw.to_vec();
        if halo > 0 {
            for bz in 0..bnz {
                for by in 0..bny {
                    for bx in 0..bnx {
                        if !raw[(bx + bnx * (by + bny * bz)) as usize] {
                            continue;
                        }
                        for nz_b in bz.saturating_sub(halo)..=(bz + halo).min(bnz - 1) {
                            for ny_b in by.saturating_sub(halo)..=(by + halo).min(bny - 1) {
                                for nx_b in bx.saturating_sub(halo)..=(bx + halo).min(bnx - 1) {
                                    dilated[(nx_b + bnx * (ny_b + bny * nz_b)) as usize] = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut active_bricks = Vec::new();
        for bz in 0..bnz {
            for by in 0..bny {
                for bx in 0..bnx {
                    let bid = bx + bnx * (by + bny * bz);
                    if dilated[bid as usize] {
                        active_bricks.push([bx, by, bz, bid]);
                    }
                }
            }
        }
        Self {
            dims,
            brick_dims,
            active_bricks,
        }
    }

    #[inline]
    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }

    #[inline]
    pub fn brick_dims(&self) -> [u32; 3] {
        self.brick_dims
    }

    #[inline]
    pub fn active_bricks(&self) -> &[[u32; 4]] {
        &self.active_bricks
    }

    #[inline]
    pub fn total_bricks(&self) -> usize {
        (self.brick_dims[0] as usize)
            * (self.brick_dims[1] as usize)
            * (self.brick_dims[2] as usize)
    }

    #[inline]
    pub fn active_fraction(&self) -> f32 {
        let total = self.total_bricks();
        if total == 0 {
            0.0
        } else {
            self.active_bricks.len() as f32 / total as f32
        }
    }

    #[inline]
    pub fn skipped_fraction(&self) -> f32 {
        (1.0 - self.active_fraction()).clamp(0.0, 1.0)
    }
}

/// Parameters for GPU/CPU 3D Covector Flow-Map 1-form velocity pullback.
#[derive(Clone, Copy, Debug)]
pub struct CovectorAdvectParams {
    pub dims: [u32; 3],
    pub voxel_size: f32,
    pub dt: f32,
}

/// Parameters for GPU/CPU Conservative WKB Wave-Packet Reynolds Stress SGS closure.
#[derive(Clone, Copy, Debug)]
pub struct WavePacketSgsGpuParams {
    pub dims: [u32; 3],
    pub voxel_size: f32,
    pub dt: f32,
    pub strength: f32,
    pub viscosity: f32,
    pub energy_budget_eta: f32,
}

impl WavePacketSgsGpuParams {
    pub fn default_for(dims: [u32; 3], voxel_size: f32, dt: f32) -> Self {
        Self {
            dims,
            voxel_size,
            dt,
            strength: 0.18,
            viscosity: 2e-4,
            energy_budget_eta: 0.0,
        }
    }
}

/// Exact discrete conservation & passivity telemetry returned by Wave-Packet SGS steps.
#[derive(Clone, Copy, Debug)]
pub struct WavePacketSgsDeltaStats {
    pub sum_du: f64,
    pub sum_dv: f64,
    pub sum_dw: f64,
    pub energy_before: f64,
    pub energy_after: f64,
    pub passive_scale: f32,
}

/// Allocate an identity backward flow map packed as `[phi_x || phi_y || phi_z]` (`3 * cells`).
pub fn init_identity_flow_map(dims: [u32; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let cells = (nx as usize) * (ny as usize) * (nz as usize);
    let mut phi = vec![0.0f32; cells * 3];
    for k in 0..nz as usize {
        for j in 0..ny as usize {
            for i in 0..nx as usize {
                let c = i + nx as usize * (j + ny as usize * k);
                phi[c] = i as f32 + 0.5;
                phi[cells + c] = j as f32 + 0.5;
                phi[2 * cells + c] = k as f32 + 0.5;
            }
        }
    }
    phi
}

/// Allocate initial WKB wave-packet state packed as `[kx, ky, kz, e_sgs]` per cell (`4 * cells`).
pub fn init_wave_packet_sgs_state(dims: [u32; 3]) -> Vec<f32> {
    let cells = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);
    let mut state = vec![0.0f32; cells * 4];
    for c in 0..cells {
        state[c * 4] = 1.0;
    }
    state
}

#[inline]
pub(super) fn cidx(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + nx * (j + ny * k)
}

#[inline]
pub(super) fn uidx(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + (nx + 1) * (j + ny * k)
}

#[inline]
pub(super) fn vidx(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + nx * (j + (ny + 1) * k)
}

#[inline]
pub(super) fn widx(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + nx * (j + ny * k)
}

pub(super) fn validate_mac_dims(
    dims: [u32; 3],
    vel: MacVelocitySlice<'_>,
) -> Option<(usize, usize, usize, usize)> {
    let [nx, ny, nz] = dims;
    if nx == 0 || ny == 0 || nz == 0 {
        return None;
    }
    let cells = (nx as usize)
        .checked_mul(ny as usize)?
        .checked_mul(nz as usize)?;
    let u_len = (nx as usize + 1)
        .checked_mul(ny as usize)?
        .checked_mul(nz as usize)?;
    let v_len = (nx as usize)
        .checked_mul(ny as usize + 1)?
        .checked_mul(nz as usize)?;
    let w_len = (nx as usize)
        .checked_mul(ny as usize)?
        .checked_mul(nz as usize + 1)?;
    if vel.u.len() != u_len || vel.v.len() != v_len || vel.w.len() != w_len {
        return None;
    }
    Some((cells, u_len, v_len, w_len))
}

#[inline]
fn sample_tri_minmax(data: &[f32], dims: [usize; 3], p: [f32; 3]) -> (f32, f32, f32) {
    let [sx, sy, sz] = dims;
    let cx = p[0].clamp(0.0, (sx - 1) as f32);
    let cy = p[1].clamp(0.0, (sy - 1) as f32);
    let cz = p[2].clamp(0.0, (sz - 1) as f32);
    let i0 = (cx.floor() as usize).min(sx - 1);
    let j0 = (cy.floor() as usize).min(sy - 1);
    let k0 = (cz.floor() as usize).min(sz - 1);
    let (i1, j1, k1) = (
        (i0 + 1).min(sx - 1),
        (j0 + 1).min(sy - 1),
        (k0 + 1).min(sz - 1),
    );
    let (tx, ty, tz) = (cx - i0 as f32, cy - j0 as f32, cz - k0 as f32);

    let sz_stride = sx * sy;
    let (r00, r10) = (j0 * sx + k0 * sz_stride, j1 * sx + k0 * sz_stride);
    let (r01, r11) = (j0 * sx + k1 * sz_stride, j1 * sx + k1 * sz_stride);
    let (c000, c100, c010, c110) = (
        data[r00 + i0],
        data[r00 + i1],
        data[r10 + i0],
        data[r10 + i1],
    );
    let (c001, c101, c011, c111) = (
        data[r01 + i0],
        data[r01 + i1],
        data[r11 + i0],
        data[r11 + i1],
    );

    let lo = c000
        .min(c100)
        .min(c010)
        .min(c110)
        .min(c001)
        .min(c101)
        .min(c011)
        .min(c111);
    let hi = c000
        .max(c100)
        .max(c010)
        .max(c110)
        .max(c001)
        .max(c101)
        .max(c011)
        .max(c111);
    let c0 = (c000 + (c100 - c000) * tx)
        + ((c010 + (c110 - c010) * tx) - (c000 + (c100 - c000) * tx)) * ty;
    let c1 = (c001 + (c101 - c001) * tx)
        + ((c011 + (c111 - c011) * tx) - (c001 + (c101 - c001) * tx)) * ty;
    (c0 + (c1 - c0) * tz, lo, hi)
}

#[inline]
fn sample_vel_cpu(vel: MacVelocitySlice<'_>, dims: [usize; 3], p: [f32; 3]) -> [f32; 3] {
    let [nx, ny, nz] = dims;
    [
        sample_tri_minmax(vel.u, [nx + 1, ny, nz], [p[0], p[1] - 0.5, p[2] - 0.5]).0,
        sample_tri_minmax(vel.v, [nx, ny + 1, nz], [p[0] - 0.5, p[1], p[2] - 0.5]).0,
        sample_tri_minmax(vel.w, [nx, ny, nz + 1], [p[0] - 0.5, p[1] - 0.5, p[2]]).0,
    ]
}

#[inline]
fn backtrace_rk2_cpu(
    vel: MacVelocitySlice<'_>,
    dims: [usize; 3],
    pos: [f32; 3],
    dt_h: f32,
) -> [f32; 3] {
    let v0 = sample_vel_cpu(vel, dims, pos);
    let mid = [
        pos[0] - 0.5 * dt_h * v0[0],
        pos[1] - 0.5 * dt_h * v0[1],
        pos[2] - 0.5 * dt_h * v0[2],
    ];
    let vm = sample_vel_cpu(vel, dims, mid);
    [
        pos[0] - dt_h * vm[0],
        pos[1] - dt_h * vm[1],
        pos[2] - dt_h * vm[2],
    ]
}

#[inline]
fn sample_phi_cpu(phi: &[f32], dims: [usize; 3], p: [f32; 3]) -> [f32; 3] {
    let cells = dims[0] * dims[1] * dims[2];
    let q = [p[0] - 0.5, p[1] - 0.5, p[2] - 0.5];
    [
        sample_tri_minmax(&phi[0..cells], dims, q).0,
        sample_tri_minmax(&phi[cells..2 * cells], dims, q).0,
        sample_tri_minmax(&phi[2 * cells..3 * cells], dims, q).0,
    ]
}

fn for_each_voxel(
    dims: [usize; 3],
    bricks: Option<&SparseBrickGrid>,
    mut f: impl FnMut(usize, usize, usize),
) {
    let [nx, ny, nz] = dims;
    if let Some(bg) = bricks {
        for &[bx, by, bz, _] in bg.active_bricks() {
            let (x0, y0, z0) = (
                (bx * SPARSE_BRICK_DIM) as usize,
                (by * SPARSE_BRICK_DIM) as usize,
                (bz * SPARSE_BRICK_DIM) as usize,
            );
            let (x1, y1, z1) = (
                (x0 + SPARSE_BRICK_DIM as usize).min(nx),
                (y0 + SPARSE_BRICK_DIM as usize).min(ny),
                (z0 + SPARSE_BRICK_DIM as usize).min(nz),
            );
            for k in z0..z1 {
                for j in y0..y1 {
                    for i in x0..x1 {
                        f(i, j, k);
                    }
                }
            }
        }
    } else {
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    f(i, j, k);
                }
            }
        }
    }
}

/// CPU exact parity reference for `sparse_brick_advect_scalar` in `fluid_sparse.wgsl`.
pub fn sparse_advect_scalar_cpu(
    params: FluidAdvectParams,
    bricks: &SparseBrickGrid,
    vel: MacVelocitySlice<'_>,
    src_scalar: &[f32],
) -> Option<Vec<f32>> {
    if !params.voxel_size.is_finite() || params.voxel_size <= 0.0 || bricks.dims() != params.dims {
        return None;
    }
    let (cells, _, _, _) = validate_mac_dims(params.dims, vel)?;
    if src_scalar.len() != cells {
        return None;
    }
    let dims = [
        params.dims[0] as usize,
        params.dims[1] as usize,
        params.dims[2] as usize,
    ];
    let dt_h = params.dt / params.voxel_size;
    let decay = (1.0 - params.dissipation * params.dt).clamp(0.0, 1.0);
    let mut dst = vec![0.0f32; cells];
    for_each_voxel(dims, Some(bricks), |i, j, k| {
        let src = backtrace_rk2_cpu(
            vel,
            dims,
            [i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5],
            dt_h,
        );
        let val = sample_tri_minmax(src_scalar, dims, [src[0] - 0.5, src[1] - 0.5, src[2] - 0.5]).0;
        dst[cidx(i, j, k, dims[0], dims[1])] = val * decay;
    });
    Some(dst)
}

#[inline]
fn pullback_component(
    phi: &[f32],
    ref_vel: MacVelocitySlice<'_>,
    dims: [usize; 3],
    pos: [f32; 3],
    axis: usize,
) -> f32 {
    let p = sample_phi_cpu(phi, dims, pos);
    let u0 = sample_vel_cpu(ref_vel, dims, p);
    let (mut pos_p, mut pos_m) = (pos, pos);
    pos_p[axis] += 0.5;
    pos_m[axis] -= 0.5;
    let pp = sample_phi_cpu(phi, dims, pos_p);
    let pm = sample_phi_cpu(phi, dims, pos_m);
    let pulled = (pp[0] - pm[0]) * u0[0] + (pp[1] - pm[1]) * u0[1] + (pp[2] - pm[2]) * u0[2];
    let [nx, ny, nz] = dims;
    let (_, lo, hi) = match axis {
        0 => sample_tri_minmax(ref_vel.u, [nx + 1, ny, nz], [p[0], p[1] - 0.5, p[2] - 0.5]),
        1 => sample_tri_minmax(ref_vel.v, [nx, ny + 1, nz], [p[0] - 0.5, p[1], p[2] - 0.5]),
        _ => sample_tri_minmax(ref_vel.w, [nx, ny, nz + 1], [p[0] - 0.5, p[1] - 0.5, p[2]]),
    };
    let margin = (hi - lo).abs() * 0.5 + 1e-4;
    pulled.clamp(lo - margin, hi + margin)
}

/// CPU exact parity reference for `covector_trace_phi` + `covector_pullback_{u,v,w}`.
pub fn covector_advect_mac_cpu(
    params: CovectorAdvectParams,
    vel: MacVelocitySlice<'_>,
    ref_vel: MacVelocitySlice<'_>,
    phi_packed: &mut [f32],
    bricks: Option<&SparseBrickGrid>,
) -> Option<MacVelocityOwned> {
    if !params.voxel_size.is_finite() || params.voxel_size <= 0.0 {
        return None;
    }
    let (cells, u_len, v_len, w_len) = validate_mac_dims(params.dims, vel)?;
    if validate_mac_dims(params.dims, ref_vel).is_none() || phi_packed.len() != cells * 3 {
        return None;
    }
    if let Some(b) = bricks
        && b.dims() != params.dims
    {
        return None;
    }
    let dims = [
        params.dims[0] as usize,
        params.dims[1] as usize,
        params.dims[2] as usize,
    ];
    let [nx, ny, nz] = dims;
    let dt_h = params.dt / params.voxel_size;
    let mut phi_next = phi_packed.to_vec();
    for_each_voxel(dims, bricks, |i, j, k| {
        let src = backtrace_rk2_cpu(
            vel,
            dims,
            [i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5],
            dt_h,
        );
        let p = sample_phi_cpu(phi_packed, dims, src);
        let c = cidx(i, j, k, nx, ny);
        phi_next[c] = p[0];
        phi_next[cells + c] = p[1];
        phi_next[2 * cells + c] = p[2];
    });
    phi_packed.copy_from_slice(&phi_next);

    let mut u_out = vec![0.0f32; u_len];
    let mut v_out = vec![0.0f32; v_len];
    let mut w_out = vec![0.0f32; w_len];
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..=nx {
                u_out[uidx(i, j, k, nx, ny)] = pullback_component(
                    phi_packed,
                    ref_vel,
                    dims,
                    [i as f32, j as f32 + 0.5, k as f32 + 0.5],
                    0,
                );
            }
        }
    }
    for k in 0..nz {
        for j in 0..=ny {
            for i in 0..nx {
                v_out[vidx(i, j, k, nx, ny)] = pullback_component(
                    phi_packed,
                    ref_vel,
                    dims,
                    [i as f32 + 0.5, j as f32, k as f32 + 0.5],
                    1,
                );
            }
        }
    }
    for k in 0..=nz {
        for j in 0..ny {
            for i in 0..nx {
                w_out[widx(i, j, k, nx, ny)] = pullback_component(
                    phi_packed,
                    ref_vel,
                    dims,
                    [i as f32 + 0.5, j as f32 + 0.5, k as f32],
                    2,
                );
            }
        }
    }
    Some(MacVelocityOwned {
        u: u_out,
        v: v_out,
        w: w_out,
    })
}

pub(super) fn apply_sgs_deltas_with_passivity(
    vel: &mut MacVelocityOwned,
    du: &[f32],
    dv: &[f32],
    dw: &[f32],
    eta: f32,
) -> WavePacketSgsDeltaStats {
    let (mut e_before, mut u_dot_du, mut du_sq) = (0.0f64, 0.0f64, 0.0f64);
    let (mut sum_du, mut sum_dv, mut sum_dw) = (0.0f64, 0.0f64, 0.0f64);
    for (arr, d_arr, s_acc) in [
        (vel.u.as_slice(), du, &mut sum_du),
        (vel.v.as_slice(), dv, &mut sum_dv),
        (vel.w.as_slice(), dw, &mut sum_dw),
    ] {
        for (&v, &d) in arr.iter().zip(d_arr.iter()) {
            let (vf, df) = (v as f64, d as f64);
            e_before += 0.5 * vf * vf;
            u_dot_du += vf * df;
            du_sq += df * df;
            *s_acc += df;
        }
    }
    let max_gain = (eta.max(0.0) as f64) * e_before;
    let alpha = if u_dot_du + 0.5 * du_sq <= max_gain || du_sq <= 1e-24 {
        1.0f32
    } else {
        let disc = (u_dot_du * u_dot_du + 2.0 * du_sq * max_gain)
            .max(0.0)
            .sqrt();
        ((-u_dot_du + disc) / du_sq).clamp(0.0, 1.0) as f32
    };
    for (u, &d) in vel.u.iter_mut().zip(du.iter()) {
        *u += alpha * d;
    }
    for (v, &d) in vel.v.iter_mut().zip(dv.iter()) {
        *v += alpha * d;
    }
    for (w, &d) in vel.w.iter_mut().zip(dw.iter()) {
        *w += alpha * d;
    }
    let e_after: f64 = vel
        .u
        .iter()
        .chain(&vel.v)
        .chain(&vel.w)
        .map(|&x| 0.5 * (x as f64) * (x as f64))
        .sum();
    WavePacketSgsDeltaStats {
        sum_du: sum_du * alpha as f64,
        sum_dv: sum_dv * alpha as f64,
        sum_dw: sum_dw * alpha as f64,
        energy_before: e_before,
        energy_after: e_after,
        passive_scale: alpha,
    }
}

/// CPU exact parity reference for `wave_packet_sgs_stress` + `wave_packet_sgs_flux_{u,v,w}`.
pub fn wave_packet_sgs_step_cpu(
    params: WavePacketSgsGpuParams,
    vel: &mut MacVelocityOwned,
    sgs_state: &mut [f32],
    bricks: Option<&SparseBrickGrid>,
) -> Option<WavePacketSgsDeltaStats> {
    if !params.voxel_size.is_finite() || params.voxel_size <= 0.0 {
        return None;
    }
    let (cells, u_len, v_len, w_len) = validate_mac_dims(params.dims, vel.as_slice())?;
    if sgs_state.len() != cells * 4 {
        return None;
    }
    if let Some(b) = bricks
        && b.dims() != params.dims
    {
        return None;
    }
    let dims = [
        params.dims[0] as usize,
        params.dims[1] as usize,
        params.dims[2] as usize,
    ];
    let [nx, ny, nz] = dims;
    let h = params.voxel_size;
    let (inv_h, inv_2h, dt) = (1.0 / h, 0.5 / h, params.dt);
    let (c_sgs, nu) = (params.strength.max(0.0), params.viscosity.max(0.0));
    let (k_min, k_max) = (std::f32::consts::PI / (4.0 * h), std::f32::consts::PI / h);

    let mut tau = vec![0.0f32; cells * 6];
    for_each_voxel(dims, bricks, |i, j, k| {
        if i == 0 || i + 1 >= nx || j == 0 || j + 1 >= ny || k == 0 || k + 1 >= nz {
            return;
        }
        let du_dx = (vel.u[uidx(i + 1, j, k, nx, ny)] - vel.u[uidx(i, j, k, nx, ny)]) * inv_h;
        let dv_dy = (vel.v[vidx(i, j + 1, k, nx, ny)] - vel.v[vidx(i, j, k, nx, ny)]) * inv_h;
        let dw_dz = (vel.w[widx(i, j, k + 1, nx, ny)] - vel.w[widx(i, j, k, nx, ny)]) * inv_h;
        let du_dy = 0.5
            * ((vel.u[uidx(i, j + 1, k, nx, ny)] + vel.u[uidx(i + 1, j + 1, k, nx, ny)])
                - (vel.u[uidx(i, j - 1, k, nx, ny)] + vel.u[uidx(i + 1, j - 1, k, nx, ny)]))
            * inv_2h;
        let du_dz = 0.5
            * ((vel.u[uidx(i, j, k + 1, nx, ny)] + vel.u[uidx(i + 1, j, k + 1, nx, ny)])
                - (vel.u[uidx(i, j, k - 1, nx, ny)] + vel.u[uidx(i + 1, j, k - 1, nx, ny)]))
            * inv_2h;
        let dv_dx = 0.5
            * ((vel.v[vidx(i + 1, j, k, nx, ny)] + vel.v[vidx(i + 1, j + 1, k, nx, ny)])
                - (vel.v[vidx(i - 1, j, k, nx, ny)] + vel.v[vidx(i - 1, j + 1, k, nx, ny)]))
            * inv_2h;
        let dv_dz = 0.5
            * ((vel.v[vidx(i, j, k + 1, nx, ny)] + vel.v[vidx(i, j + 1, k + 1, nx, ny)])
                - (vel.v[vidx(i, j, k - 1, nx, ny)] + vel.v[vidx(i, j + 1, k - 1, nx, ny)]))
            * inv_2h;
        let dw_dx = 0.5
            * ((vel.w[widx(i + 1, j, k, nx, ny)] + vel.w[widx(i + 1, j, k + 1, nx, ny)])
                - (vel.w[widx(i - 1, j, k, nx, ny)] + vel.w[widx(i - 1, j, k + 1, nx, ny)]))
            * inv_2h;
        let dw_dy = 0.5
            * ((vel.w[widx(i, j + 1, k, nx, ny)] + vel.w[widx(i, j + 1, k + 1, nx, ny)])
                - (vel.w[widx(i, j - 1, k, nx, ny)] + vel.w[widx(i, j - 1, k + 1, nx, ny)]))
            * inv_2h;

        let cid = cidx(i, j, k, nx, ny);
        let sb = cid * 4;
        let (k0, k1, k2) = (sgs_state[sb], sgs_state[sb + 1], sgs_state[sb + 2]);
        let kx = k0 - dt * (du_dx * k0 + dv_dx * k1 + dw_dx * k2);
        let ky = k1 - dt * (du_dy * k0 + dv_dy * k1 + dw_dy * k2);
        let kz = k2 - dt * (du_dz * k0 + dv_dz * k1 + dw_dz * k2);
        let kmag = (kx * kx + ky * ky + kz * kz).sqrt();
        let (knx, kny, knz, k_clamped) = if kmag < 1e-6 {
            (1.0, 0.0, 0.0, k_min)
        } else {
            let ik = 1.0 / kmag;
            (kx * ik, ky * ik, kz * ik, kmag.clamp(k_min, k_max))
        };
        sgs_state[sb] = knx * k_clamped;
        sgs_state[sb + 1] = kny * k_clamped;
        sgs_state[sb + 2] = knz * k_clamped;

        let (sxy, sxz, syz) = (
            0.5 * (du_dy + dv_dx),
            0.5 * (du_dz + dw_dx),
            0.5 * (dv_dz + dw_dy),
        );
        let s2 = du_dx * du_dx
            + dv_dy * dv_dy
            + dw_dz * dw_dz
            + 2.0 * (sxy * sxy + sxz * sxz + syz * syz);
        let s_mag = (2.0 * s2).sqrt();
        let prod = (0.14 * h) * (0.14 * h) * s_mag * s_mag * s_mag;
        let e_new = ((sgs_state[sb + 3] + dt * prod)
            * (-2.0 * nu * k_clamped * k_clamped * dt).exp()
            * (-s_mag * dt * 0.5).exp())
        .clamp(0.0, 4.0);
        sgs_state[sb + 3] = e_new;

        let nu_t = (0.12 * h) * (0.12 * h) * s_mag;
        let amp = c_sgs * e_new;
        let tb = cid * 6;
        tau[tb] = amp * (knx * knx - 1.0 / 3.0) - 2.0 * nu_t * du_dx;
        tau[tb + 1] = amp * (kny * kny - 1.0 / 3.0) - 2.0 * nu_t * dv_dy;
        tau[tb + 2] = amp * (knz * knz - 1.0 / 3.0) - 2.0 * nu_t * dw_dz;
        tau[tb + 3] = amp * (knx * kny) - 2.0 * nu_t * sxy;
        tau[tb + 4] = amp * (knx * knz) - 2.0 * nu_t * sxz;
        tau[tb + 5] = amp * (kny * knz) - 2.0 * nu_t * syz;
    });

    let scale = -dt * inv_h;
    let (sx, sy, sz) = (6usize, nx * 6, nx * ny * 6);
    let shear_diff = |a: usize, b: usize, step: usize, hp: bool, hm: bool, off: usize| -> f32 {
        let vp = if hp {
            0.25 * (tau[a + off] + tau[b + off] + tau[a + step + off] + tau[b + step + off])
        } else {
            0.0
        };
        let vm = if hm {
            0.25 * (tau[a + off] + tau[b + off] + tau[a - step + off] + tau[b - step + off])
        } else {
            0.0
        };
        vp - vm
    };
    let mut du = vec![0.0f32; u_len];
    let mut dv = vec![0.0f32; v_len];
    let mut dw = vec![0.0f32; w_len];

    for k in 1..nz.saturating_sub(1) {
        for j in 1..ny.saturating_sub(1) {
            for i in 1..nx {
                let cr = cidx(i, j, k, nx, ny) * 6;
                let cl = cr - sx;
                let dy = shear_diff(cr, cl, sy, j + 2 < ny, j > 1, 3);
                let dz = shear_diff(cr, cl, sz, k + 2 < nz, k > 1, 4);
                du[uidx(i, j, k, nx, ny)] = scale * ((tau[cr] - tau[cl]) + dy + dz);
            }
        }
    }
    for k in 1..nz.saturating_sub(1) {
        for j in 1..ny {
            for i in 1..nx.saturating_sub(1) {
                let cu = cidx(i, j, k, nx, ny) * 6;
                let cd = cu - sy;
                let dx = shear_diff(cu, cd, sx, i + 2 < nx, i > 1, 3);
                let dz = shear_diff(cu, cd, sz, k + 2 < nz, k > 1, 5);
                dv[vidx(i, j, k, nx, ny)] = scale * (dx + (tau[cu + 1] - tau[cd + 1]) + dz);
            }
        }
    }
    for k in 1..nz {
        for j in 1..ny.saturating_sub(1) {
            for i in 1..nx.saturating_sub(1) {
                let cf = cidx(i, j, k, nx, ny) * 6;
                let cb = cf - sz;
                let dx = shear_diff(cf, cb, sx, i + 2 < nx, i > 1, 4);
                let dy = shear_diff(cf, cb, sy, j + 2 < ny, j > 1, 5);
                dw[widx(i, j, k, nx, ny)] = scale * (dx + dy + (tau[cf + 2] - tau[cb + 2]));
            }
        }
    }
    Some(apply_sgs_deltas_with_passivity(
        vel,
        &du,
        &dv,
        &dw,
        params.energy_budget_eta,
    ))
}
