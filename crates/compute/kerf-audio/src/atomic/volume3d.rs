//! Phase 4 Unified 0D–3D Acoustics & Multirate Symplectic Dirac Coupling:
//!
//! 1. **3D Volumetric DEC / Neumann Helmholtz Cavity Modes** ([`VoxelRoomGrid`],
//!    [`compile_3d_cavity_modes`]): assembles the exact 3D cell-centered Neumann DEC Laplacian
//!    $L_{3\text{D}} = \star_0^{-1} d_0^\top \star_1 d_0$ over any arbitrary 3D interior air mask
//!    (shoebox, L-shaped occluded room, coupled portals), solves its lowest acoustic eigenmodes
//!    via deterministic full-reorthogonalized Lanczos + [`kerf_geom::linalg::symmetric_eigen`],
//!    and compiles them directly into an Atom-3 [`ModalField`] with modal wall absorption and
//!    3D trilinear emitter/listener ports.
//! 2. **Hybrid 3D Room Acoustics** ([`HybridRoomAcoustics`]): power-complementary Linkwitz–Riley
//!    crossover (`~280 Hz`) uniting `< 300 Hz` 3D volumetric DEC cavity modes (capturing true
//!    low-frequency standing waves and L-corner diffraction) with `> 300 Hz` Acoustic Radiance
//!    Cascades ([`kerf_geom::acoustics::solve_acoustic_transfer_with_cascade`] +
//!    [`crate::spatial::AcousticTransferNode`]).
//! 3. **Multirate Symplectic Dirac Bridge** ([`MultirateDiracBridge`]): couples a 240 Hz macro
//!    mechanical degree of freedom (e.g. a [`kerf_sim`] rigid body / robot finger) bidirectionally
//!    to a 48 kHz 5-Atom [`AtomicNetwork`] (`N_sub = 200` Implicit Midpoint sub-steps per macro
//!    tick, r-RESPA Strang outer force splitting) with `< 1e-11` lossless discrete energy drift.

use std::f64::consts::PI;

use kerf_geom::acoustics::{
    solve_acoustic_transfer_with_cascade, AcousticEmitter, AcousticListener, AcousticMaterial,
    AcousticRadianceCascadeConfig, AcousticScene, AcousticTransfer, SPEED_OF_SOUND_MPS,
};
use kerf_geom::bvh::TriangleBvh;
use kerf_geom::lie::Se3;
use kerf_geom::linalg::symmetric_eigen;
use serde::{Deserialize, Serialize};

use crate::atomic::atoms::{Port, PortLaw, PortLawKind, Storage};
use crate::atomic::compiler::AtomicNetwork;
use crate::atomic::modal::ModalField;
use crate::spatial::{AcousticTransferNode, SpatialTransferConfig};
use crate::synth::OnePoleTpt;
use crate::RATE;

/// 3D voxel interior air mask defining an arbitrary volumetric acoustic room cavity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoxelRoomGrid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// Uniform voxel cell edge length $h$ (meters).
    pub cell_size_m: f64,
    /// World-space minimum corner `(x0, y0, z0)` (meters).
    pub origin_m: [f64; 3],
    /// Row-major `air[(z * ny + y) * nx + x]`: `true` = interior air voxel, `false` = rigid wall.
    pub air: Vec<bool>,
}

impl VoxelRoomGrid {
    /// Build a rectangular shoebox room of dimensions `(nx * h, ny * h, nz * h)` meters.
    pub fn shoebox(nx: usize, ny: usize, nz: usize, cell_size_m: f64) -> Self {
        let nx = nx.max(2);
        let ny = ny.max(2);
        let nz = nz.max(2);
        Self {
            nx,
            ny,
            nz,
            cell_size_m: cell_size_m.max(1e-3),
            origin_m: [0.0, 0.0, 0.0],
            air: vec![true; nx * ny * nz],
        }
    }

    /// Build an L-shaped room with an opaque corner wing blocked out (`x >= cut_x && y >= cut_y`),
    /// ideal for benchmarking low-frequency corner diffraction into an occluded shadow zone.
    pub fn l_shaped(
        nx: usize,
        ny: usize,
        nz: usize,
        cut_x: usize,
        cut_y: usize,
        cell_size_m: f64,
    ) -> Self {
        let mut grid = Self::shoebox(nx, ny, nz, cell_size_m);
        for z in 0..grid.nz {
            for y in cut_y..grid.ny {
                for x in cut_x..grid.nx {
                    grid.air[(z * grid.ny + y) * grid.nx + x] = false;
                }
            }
        }
        grid
    }

    #[inline]
    pub fn is_air(&self, x: isize, y: isize, z: isize) -> bool {
        if x < 0 || y < 0 || z < 0 {
            return false;
        }
        let (ux, uy, uz) = (x as usize, y as usize, z as usize);
        if ux >= self.nx || uy >= self.ny || uz >= self.nz {
            return false;
        }
        self.air[(uz * self.ny + uy) * self.nx + ux]
    }

    /// Physical room extents `(Lx, Ly, Lz)` in meters.
    pub fn extents_m(&self) -> [f64; 3] {
        [
            self.nx as f64 * self.cell_size_m,
            self.ny as f64 * self.cell_size_m,
            self.nz as f64 * self.cell_size_m,
        ]
    }

    /// Extract watertight boundary wall mesh (`positions`, `triangles`, `normals`) for ray/ARC
    /// geometric acoustics ([`kerf_geom::acoustics::AcousticScene`]) matching the exact voxel
    /// air/wall interface.
    pub fn boundary_wall_mesh(&self) -> VoxelWallMesh {
        let h = self.cell_size_m;
        let [ox, oy, oz] = self.origin_m;
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        let mut normals = Vec::new();
        let mut push_quad = |q: [[f64; 3]; 4], n: [f64; 3]| {
            let base = positions.len() as u32;
            positions.extend_from_slice(&q);
            triangles.push([base, base + 1, base + 2]);
            triangles.push([base, base + 2, base + 3]);
            normals.push(n);
            normals.push(n);
        };
        for z in 0..self.nz {
            for y in 0..self.ny {
                for x in 0..self.nx {
                    let (ix, iy, iz) = (x as isize, y as isize, z as isize);
                    if !self.is_air(ix, iy, iz) {
                        continue;
                    }
                    let x0 = ox + x as f64 * h;
                    let x1 = x0 + h;
                    let y0 = oy + y as f64 * h;
                    let y1 = y0 + h;
                    let z0 = oz + z as f64 * h;
                    let z1 = z0 + h;
                    let faces = [
                        (
                            (-1isize, 0isize, 0isize),
                            [[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]],
                            [1.0, 0.0, 0.0],
                        ),
                        (
                            (1, 0, 0),
                            [[x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0]],
                            [-1.0, 0.0, 0.0],
                        ),
                        (
                            (0, -1, 0),
                            [[x0, y0, z0], [x0, y0, z1], [x1, y0, z1], [x1, y0, z0]],
                            [0.0, 1.0, 0.0],
                        ),
                        (
                            (0, 1, 0),
                            [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]],
                            [0.0, -1.0, 0.0],
                        ),
                        (
                            (0, 0, -1),
                            [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]],
                            [0.0, 0.0, 1.0],
                        ),
                        (
                            (0, 0, 1),
                            [[x0, y0, z1], [x0, y1, z1], [x1, y1, z1], [x1, y0, z1]],
                            [0.0, 0.0, -1.0],
                        ),
                    ];
                    for ((dx, dy, dz), q, n) in faces {
                        if !self.is_air(ix + dx, iy + dy, iz + dz) {
                            push_quad(q, n);
                        }
                    }
                }
            }
        }
        VoxelWallMesh {
            positions,
            triangles,
            normals,
        }
    }
}

/// Watertight boundary triangle mesh extracted from a [`VoxelRoomGrid`].
#[derive(Clone, Debug)]
pub struct VoxelWallMesh {
    pub positions: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub normals: Vec<[f64; 3]>,
}

/// Compiled 3D volumetric Helmholtz / DEC room cavity eigenmodes ready for [`ModalField`].
#[derive(Clone, Debug)]
pub struct CavityModalData {
    /// Mode angular frequencies $\omega_k = c_0 \sqrt{\lambda_k}$ (rad/s), ascending (`omega > 0`).
    pub omega: Vec<f64>,
    /// Modal frequencies in Hz (`omega / 2pi`).
    pub freqs_hz: Vec<f64>,
    /// Sabine / Morse–Bolt wall-absorption damping rates $\sigma_k$ (1/s).
    pub sigma: Vec<f64>,
    /// Unit-norm discrete eigenvectors `mode_shapes[k][cell_idx]` over interior air cells.
    pub mode_shapes: Vec<Vec<f64>>,
    /// Mapping from voxel `(z * ny + y) * nx + x` -> compact air cell index (`usize::MAX` if wall).
    cell_index: Vec<usize>,
    nx: usize,
    ny: usize,
    nz: usize,
    cell_size_m: f64,
    origin_m: [f64; 3],
}

impl CavityModalData {
    /// Sample mode `k`'s pressure eigenfunction $\psi_k(\mathbf{x})$ at world position `pos_m`
    /// using nearest-interior trilinear interpolation.
    pub fn sample_mode(&self, mode_idx: usize, pos_m: [f64; 3]) -> f64 {
        let shape = &self.mode_shapes[mode_idx];
        let h = self.cell_size_m;
        let gx = ((pos_m[0] - self.origin_m[0]) / h - 0.5).clamp(0.0, (self.nx - 1) as f64);
        let gy = ((pos_m[1] - self.origin_m[1]) / h - 0.5).clamp(0.0, (self.ny - 1) as f64);
        let gz = ((pos_m[2] - self.origin_m[2]) / h - 0.5).clamp(0.0, (self.nz - 1) as f64);
        let x0 = (gx.floor() as usize).min(self.nx - 1);
        let y0 = (gy.floor() as usize).min(self.ny - 1);
        let z0 = (gz.floor() as usize).min(self.nz - 1);
        let x1 = (x0 + 1).min(self.nx - 1);
        let y1 = (y0 + 1).min(self.ny - 1);
        let z1 = (z0 + 1).min(self.nz - 1);
        let fx = gx - x0 as f64;
        let fy = gy - y0 as f64;
        let fz = gz - z0 as f64;

        let mut acc = 0.0;
        let mut w_sum = 0.0;
        for (ix, wx) in [(x0, 1.0 - fx), (x1, fx)] {
            for (iy, wy) in [(y0, 1.0 - fy), (y1, fy)] {
                for (iz, wz) in [(z0, 1.0 - fz), (z1, fz)] {
                    let cid = self.cell_index[(iz * self.ny + iy) * self.nx + ix];
                    if cid != usize::MAX {
                        let w = wx * wy * wz;
                        acc += w * shape[cid];
                        w_sum += w;
                    }
                }
            }
        }
        if w_sum > 1e-12 {
            acc / w_sum
        } else {
            0.0
        }
    }

    /// Evaluate the full modal port vector $\phi_k = \text{gain} \cdot \psi_k(\mathbf{x})$ at
    /// 3D world position `pos_m`.
    pub fn port_vector_at(&self, pos_m: [f64; 3], gain: f64) -> Vec<f64> {
        (0..self.omega.len())
            .map(|k| gain * self.sample_mode(k, pos_m))
            .collect()
    }

    /// Build an Atom-3 [`ModalField`] wired to `ports` (each `(Port, pos_m, gain)`) and reading
    /// pressure at `listener_pos_m`.
    pub fn to_modal_field(
        &self,
        ports: &[(Port, [f64; 3], f64)],
        listener_pos_m: [f64; 3],
    ) -> ModalField {
        let port_vecs: Vec<(Port, Vec<f64>)> = ports
            .iter()
            .map(|&(p, pos, g)| (p, self.port_vector_at(pos, g)))
            .collect();
        let readout = self.port_vector_at(listener_pos_m, 1.0);
        ModalField::new(
            self.omega.clone(),
            self.sigma.clone(),
            Vec::new(),
            port_vecs,
            readout,
        )
    }
}

/// Sparse 6-neighbor 3D Neumann DEC Laplacian $L_{3\text{D}} = \star_0^{-1} d_0^\top \star_1 d_0$.
struct SparseNeumann3d {
    inv_h2: f64,
    neighbors: Vec<[u32; 6]>,
    deg: Vec<u8>,
    wall_faces: Vec<u8>,
}

impl SparseNeumann3d {
    #[inline]
    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        let scale = self.inv_h2;
        for i in 0..self.deg.len() {
            let d = usize::from(self.deg[i]);
            let mut sum = d as f64 * x[i];
            let nb = &self.neighbors[i];
            for &j in nb.iter().take(d) {
                sum -= x[j as usize];
            }
            y[i] = sum * scale;
        }
    }
}

/// Deterministic full-reorthogonalized Lanczos solver targeting the smallest `num_modes`
/// non-constant eigenpairs of the SPD-on-$\mathbf{1}^\perp$ sparse 3D Neumann DEC Laplacian.
fn lanczos_lowest_modes(op: &SparseNeumann3d, num_modes: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = op.deg.len();
    let max_m = (num_modes * 8 + 48).min(n.saturating_sub(1)).max(1);

    // Deterministic isotropic Gaussian starting vector (Kuczyński-Woźniakowski: non-zero
    // projection onto every 3D axial/oblique eigenmode with no symmetry blind spots).
    let mut rng = crate::synth::Rng::new(0x3DCA_7170_2026_0001);
    let mut v0 = vec![0.0f64; n];
    let mut mean = 0.0;
    for val in &mut v0 {
        *val = rng.normal();
        mean += *val;
    }
    mean /= n as f64;
    let mut norm2 = 0.0;
    for val in &mut v0 {
        *val -= mean;
        norm2 += *val * *val;
    }
    let inv_n0 = 1.0 / norm2.sqrt().max(1e-18);
    for val in &mut v0 {
        *val *= inv_n0;
    }

    let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(max_m);
    let mut alpha = Vec::with_capacity(max_m);
    let mut beta = Vec::with_capacity(max_m);
    q_basis.push(v0);

    let mut w = vec![0.0f64; n];
    for j in 0..max_m {
        op.matvec(&q_basis[j], &mut w);
        // Project out constant DC mode (exact kernel of Neumann Laplacian).
        let w_mean = w.iter().sum::<f64>() / n as f64;
        for val in &mut w {
            *val -= w_mean;
        }
        let mut aj = 0.0;
        for i in 0..n {
            aj += q_basis[j][i] * w[i];
        }
        alpha.push(aj);

        // Two-pass Modified Gram–Schmidt full reorthogonalization (prevents ghost eigenvalues).
        for _pass in 0..2 {
            for qk in &q_basis {
                let mut dot = 0.0;
                for i in 0..n {
                    dot += qk[i] * w[i];
                }
                for i in 0..n {
                    w[i] -= dot * qk[i];
                }
            }
            let wm = w.iter().sum::<f64>() / n as f64;
            for val in &mut w {
                *val -= wm;
            }
        }
        let bj = w.iter().map(|v| v * v).sum::<f64>().sqrt();
        if bj < 1e-12 || j + 1 == max_m {
            break;
        }
        beta.push(bj);
        let inv_b = 1.0 / bj;
        q_basis.push(w.iter().map(|v| v * inv_b).collect());
    }

    let m = alpha.len();
    let mut t_mat = vec![0.0f64; m * m];
    for j in 0..m {
        t_mat[j * m + j] = alpha[j];
        if j < beta.len() {
            t_mat[j * m + (j + 1)] = beta[j];
            t_mat[(j + 1) * m + j] = beta[j];
        }
    }
    let (evals, evecs) = symmetric_eigen(&t_mat, m);

    let mut out_lams = Vec::with_capacity(num_modes);
    let mut out_vecs = Vec::with_capacity(num_modes);
    for (col, &lam) in evals.iter().enumerate() {
        if lam <= 1e-9 {
            continue;
        }
        let mut vec = vec![0.0f64; n];
        for (j, qj) in q_basis.iter().enumerate() {
            let c = evecs[j * m + col];
            for i in 0..n {
                vec[i] += c * qj[i];
            }
        }
        let nrm = vec.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-18);
        for v in &mut vec {
            *v /= nrm;
        }
        out_lams.push(lam);
        out_vecs.push(vec);
        if out_lams.len() >= num_modes {
            break;
        }
    }
    (out_lams, out_vecs)
}

/// Compile a 3D [`VoxelRoomGrid`] into volumetric Neumann DEC / Helmholtz eigenmodes.
///
/// Uses direct [`kerf_geom::linalg::symmetric_eigen`] for compact grids ($V \le 96$) and
/// full-reorthogonalized Lanczos + [`symmetric_eigen`] for larger 3D rooms, plus Sabine/Morse–Bolt
/// boundary-wall modal damping $\sigma_k$ derived from each eigenmode's wall pressure energy.
pub fn compile_3d_cavity_modes(
    grid: &VoxelRoomGrid,
    num_modes: usize,
    wall_absorption: f64,
    max_freq_hz: f64,
) -> Result<CavityModalData, String> {
    let total = grid.nx * grid.ny * grid.nz;
    if grid.air.len() != total {
        return Err("VoxelRoomGrid air mask length mismatch".to_owned());
    }
    let mut cell_index = vec![usize::MAX; total];
    let mut coords = Vec::new();
    for z in 0..grid.nz {
        for y in 0..grid.ny {
            for x in 0..grid.nx {
                let flat = (z * grid.ny + y) * grid.nx + x;
                if grid.air[flat] {
                    cell_index[flat] = coords.len();
                    coords.push((x, y, z));
                }
            }
        }
    }
    let n = coords.len();
    if n < 4 {
        return Err("VoxelRoomGrid must contain at least 4 interior air voxels".to_owned());
    }

    let h = grid.cell_size_m;
    let inv_h2 = 1.0 / (h * h);
    let mut neighbors = vec![[0u32; 6]; n];
    let mut deg = vec![0u8; n];
    let mut wall_faces = vec![0u8; n];

    let dirs: [(isize, isize, isize); 6] = [
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    ];
    for (ci, &(x, y, z)) in coords.iter().enumerate() {
        let mut d = 0usize;
        let mut wf = 0u8;
        for (dx, dy, dz) in dirs {
            let nx_i = x as isize + dx;
            let ny_i = y as isize + dy;
            let nz_i = z as isize + dz;
            if grid.is_air(nx_i, ny_i, nz_i) {
                let flat = (nz_i as usize * grid.ny + ny_i as usize) * grid.nx + nx_i as usize;
                neighbors[ci][d] = cell_index[flat] as u32;
                d += 1;
            } else {
                wf += 1;
            }
        }
        deg[ci] = d as u8;
        wall_faces[ci] = wf;
    }

    let op = SparseNeumann3d {
        inv_h2,
        neighbors,
        deg,
        wall_faces,
    };

    let want = num_modes.clamp(1, n.saturating_sub(1));
    let (lams, vecs) = if n <= 96 {
        let mut dense = vec![0.0f64; n * n];
        for i in 0..n {
            let d = usize::from(op.deg[i]);
            dense[i * n + i] = d as f64 * inv_h2;
            for &j in op.neighbors[i].iter().take(d) {
                dense[i * n + j as usize] = -inv_h2;
            }
        }
        let (evals, evecs) = symmetric_eigen(&dense, n);
        let mut out_l = Vec::with_capacity(want);
        let mut out_v = Vec::with_capacity(want);
        for (col, &lam) in evals.iter().enumerate() {
            if lam <= 1e-9 {
                continue;
            }
            let v: Vec<f64> = (0..n).map(|r| evecs[r * n + col]).collect();
            out_l.push(lam);
            out_v.push(v);
            if out_l.len() >= want {
                break;
            }
        }
        (out_l, out_v)
    } else {
        lanczos_lowest_modes(&op, want)
    };

    let alpha_w = wall_absorption.clamp(0.005, 0.95);
    let f_cap = max_freq_hz.max(40.0);
    let mut omega = Vec::new();
    let mut freqs_hz = Vec::new();
    let mut sigma = Vec::new();
    let mut mode_shapes = Vec::new();

    for (lam, shape) in lams.into_iter().zip(vecs) {
        // Exact cell-centered dispersion-aware Helmholtz wavenumber (c0 * sqrt(lambda)).
        let w = SPEED_OF_SOUND_MPS * lam.max(0.0).sqrt();
        let f_hz = w / (2.0 * PI);
        if f_hz > f_cap {
            continue;
        }
        // Modal wall boundary damping via Sabine/Morse-Bolt surface-to-volume wall energy ratio.
        let mut wall_e = 0.0;
        for (ci, &p) in shape.iter().enumerate() {
            wall_e += f64::from(op.wall_faces[ci]) * p * p;
        }
        let sig = (SPEED_OF_SOUND_MPS * alpha_w * wall_e / (4.0 * h)).clamp(0.35, 180.0);
        omega.push(w);
        freqs_hz.push(f_hz);
        sigma.push(sig);
        mode_shapes.push(shape);
    }

    if omega.is_empty() {
        return Err("No 3D cavity modes found below max_freq_hz".to_owned());
    }

    Ok(CavityModalData {
        omega,
        freqs_hz,
        sigma,
        mode_shapes,
        cell_index,
        nx: grid.nx,
        ny: grid.ny,
        nz: grid.nz,
        cell_size_m: h,
        origin_m: grid.origin_m,
    })
}

/// 2nd-order TPT Butterworth SVF section (`Q = 1/sqrt(2)`). Cascading two forms an exact
/// 4th-order Linkwitz–Riley (LR4) crossover whose `LP + HP` sums in-phase to `+0.00 dB` flat
/// (eliminating the `-49 dB` cancellation notch of same-sign LR2).
#[derive(Clone, Copy, Debug, Default)]
struct TptButterworth2 {
    ic1: f64,
    ic2: f64,
}

impl TptButterworth2 {
    #[inline]
    fn step(&mut self, x: f64, g: f64) -> (f64, f64) {
        const K: f64 = std::f64::consts::SQRT_2;
        let a1 = 1.0 / (1.0 + g * (g + K));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = x - self.ic2;
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        let hp = x - K * v1 - v2;
        (v2, hp)
    }
}

/// Hybrid 3-Band 3D Room Acoustics uniting `< crossover_hz` 3D volumetric DEC cavity modes,
/// `300 Hz – 3 kHz` exact bin-integrated Biot–Tolstoy–Medwin (BTM) time-domain edge diffraction,
/// and `> crossover_hz` Acoustic Radiance Cascades via an in-phase 4th-order Linkwitz–Riley (LR4)
/// crossover.
#[derive(Clone, Debug)]
pub struct HybridRoomAcoustics {
    pub crossover_hz: f64,
    pub cavity_freqs_hz: Vec<f64>,
    pub arc_transfer: AcousticTransfer,
    pub btm_edges: Vec<kerf_geom::acoustics::BtmEdgeIr>,
    lf_net: AtomicNetwork,
    hf_node: AcousticTransferNode,
    lp_g: f64,
    lr4_lp1: TptButterworth2,
    lr4_lp2: TptButterworth2,
    lr4_hp1: TptButterworth2,
    lr4_hp2: TptButterworth2,
    lf_gain: f64,
    hf_gain: f64,
    btm_gain: f64,
    ear_readout_l: Vec<f64>,
    ear_readout_r: Vec<f64>,
    btm_ring: Vec<f64>,
    btm_write: usize,
    btm_pan: Vec<(usize, f64, f64)>,
}

impl HybridRoomAcoustics {
    /// Build a 3-band hybrid 3D volumetric + BTM edge diffraction + ARC room processor directly
    /// from a [`VoxelRoomGrid`], emitter position, listener position, and surface material.
    pub fn from_voxel_room(
        grid: &VoxelRoomGrid,
        emitter_pos: [f64; 3],
        listener_pos: [f64; 3],
        material: AcousticMaterial,
        crossover_hz: f64,
        num_cavity_modes: usize,
    ) -> Result<Self, String> {
        let xo = crossover_hz.clamp(120.0, 600.0);
        let wall_alpha = material.absorption[0].clamp(0.02, 0.90);
        let cavity = compile_3d_cavity_modes(grid, num_cavity_modes, wall_alpha, xo * 1.45)?;

        let mut lf_net = AtomicNetwork::new(2, 1);
        let modal = cavity.to_modal_field(&[(Port::grounded(1), emitter_pos, 4.5)], listener_pos);
        lf_net.add_modal(modal);
        lf_net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::FlowSource { value: 0.0 },
            1,
        ));
        lf_net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::LinearConductance { g: 0.25 },
            2,
        ));
        lf_net.compile();

        let ear_l = [listener_pos[0] - 0.09, listener_pos[1], listener_pos[2]];
        let ear_r = [listener_pos[0] + 0.09, listener_pos[1], listener_pos[2]];
        let ear_readout_l = cavity.port_vector_at(ear_l, 1.0);
        let ear_readout_r = cavity.port_vector_at(ear_r, 1.0);

        let wall_mesh = grid.boundary_wall_mesh();
        let bvh = TriangleBvh::build(&wall_mesh.positions, &wall_mesh.triangles);
        let mut scene = AcousticScene::new(&bvh, &wall_mesh.normals);
        scene.default_material = material;
        let emitter = AcousticEmitter::new("cavity_source", emitter_pos, [0.0; 3]);
        let listener = AcousticListener::new(Se3::from_translation(listener_pos), [0.0; 3]);
        let arc_transfer = solve_acoustic_transfer_with_cascade(
            &scene,
            &emitter,
            &listener,
            &AcousticRadianceCascadeConfig::default(),
        );
        let mut hf_node = AcousticTransferNode::new(SpatialTransferConfig::default());
        hf_node.set_transfer(&arc_transfer);

        let sr = f64::from(RATE);
        let lp_g = OnePoleTpt::lp_coeff(xo, sr);

        // Track 5B: Extract convex diffracting wedges & compile 128-tap bin-integrated BTM FIRs.
        let diff_edges = kerf_geom::acoustics::extract_diffracting_edges(
            &wall_mesh.positions,
            &wall_mesh.triangles,
            &wall_mesh.normals,
        );
        let btm_edges = kerf_geom::acoustics::solve_btm_diffraction(
            &diff_edges,
            emitter_pos,
            listener_pos,
            sr,
            kerf_geom::acoustics::DEFAULT_BTM_TAPS,
            Some(&bvh),
        );
        let mut max_delay_samp = 256usize;
        let mut btm_pan = Vec::with_capacity(btm_edges.len());
        for ir in &btm_edges {
            let d_samp = (ir.arrival_delay_sec * sr).round().max(0.0) as usize;
            max_delay_samp = max_delay_samp.max(d_samp + ir.taps.len() + 4);
            let dx = ir.apex_point[0] - listener_pos[0];
            let dy = ir.apex_point[1] - listener_pos[1];
            let dz = ir.apex_point[2] - listener_pos[2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
            let pan = (dx / r).clamp(-1.0, 1.0);
            let ang = (pan + 1.0) * std::f64::consts::FRAC_PI_4;
            btm_pan.push((d_samp, ang.cos(), ang.sin()));
        }
        let ring_cap = max_delay_samp.next_power_of_two().max(512);

        Ok(Self {
            crossover_hz: xo,
            cavity_freqs_hz: cavity.freqs_hz,
            arc_transfer,
            btm_edges,
            lf_net,
            hf_node,
            lp_g,
            lr4_lp1: TptButterworth2::default(),
            lr4_lp2: TptButterworth2::default(),
            lr4_hp1: TptButterworth2::default(),
            lr4_hp2: TptButterworth2::default(),
            lf_gain: 0.45,
            hf_gain: 1.0,
            btm_gain: 4.0 * PI, // normalize free-space 1/(4*pi*R) taps to match ARC 1/R scale
            ear_readout_l,
            ear_readout_r,
            btm_ring: vec![0.0; ring_cap],
            btm_write: 0,
            btm_pan,
        })
    }

    /// Evaluate the exact LR4 crossover split `(low, high)` for diagnostics and sample processing.
    #[inline]
    pub fn split_lr4(&mut self, x: f64) -> (f64, f64) {
        let (lp1, _) = self.lr4_lp1.step(x, self.lp_g);
        let (low, _) = self.lr4_lp2.step(lp1, self.lp_g);
        let (_, hp1) = self.lr4_hp1.step(x, self.lp_g);
        let (_, high) = self.lr4_hp2.step(hp1, self.lp_g);
        (low, high)
    }

    /// Process one 48 kHz dry mono sample through the unified 3-band renderer:
    /// `< crossover_hz` 3D volumetric DEC + BTM edge diffraction + ARC reflections/reverb.
    #[inline]
    pub fn process_sample(&mut self, dry_mono: f64) -> [f32; 2] {
        let dt = 1.0 / f64::from(RATE);
        let (low, high) = self.split_lr4(dry_mono);

        if let PortLawKind::FlowSource { value } = &mut self.lf_net.port_laws[0].kind {
            *value = low;
        }
        self.lf_net.step_sub(dt);

        let modal = &self.lf_net.modals[0];
        let mut lf_l = 0.0;
        let mut lf_r = 0.0;
        for (k, &v) in modal.v.iter().enumerate() {
            lf_l += self.ear_readout_l[k] * v;
            lf_r += self.ear_readout_r[k] * v;
        }

        // Track 5B: Convolve > crossover_hz signal through exact delayed BTM diffraction edge FIRs.
        let mask = self.btm_ring.len() - 1;
        self.btm_ring[self.btm_write] = high;
        let mut btm_l = 0.0;
        let mut btm_r = 0.0;
        for (ei, ir) in self.btm_edges.iter().enumerate() {
            let (d_samp, gl, gr) = self.btm_pan[ei];
            let mut acc = 0.0;
            for (ti, &tap) in ir.taps.iter().enumerate() {
                let idx = self.btm_write.wrapping_sub(d_samp + ti) & mask;
                acc += tap * self.btm_ring[idx];
            }
            let scaled = acc * self.btm_gain;
            btm_l += scaled * gl;
            btm_r += scaled * gr;
        }
        self.btm_write = (self.btm_write + 1) & mask;

        let [hf_l, hf_r] = self.hf_node.process_sample(high as f32);
        [
            (lf_l * self.lf_gain + btm_l + f64::from(hf_l) * self.hf_gain) as f32,
            (lf_r * self.lf_gain + btm_r + f64::from(hf_r) * self.hf_gain) as f32,
        ]
    }
}

/// Per-macro-step energy & recoil audit returned by [`MultirateDiracBridge::step_macro`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultirateStepReport {
    pub h_before: f64,
    pub h_after: f64,
    pub energy_rel_drift: f64,
    pub macro_pos: f64,
    pub macro_vel: f64,
    /// Net impulse transferred from the 48 kHz atomic system back onto the 240 Hz macro body.
    pub recoil_impulse: f64,
}

/// Symplectic r-RESPA Multirate Dirac Bridge coupling a 240 Hz macro mechanical body (`mass`,
/// `macro_pos`, `macro_vel`) bidirectionally to a 48 kHz 5-Atom [`AtomicNetwork`] (`N_sub = 200`
/// sub-steps per macro tick) via a strictly power-conserving Dirac port (`Storage::Capacitive`
/// macro inertia + `Storage::Inductive` elastic coupling spring + optional Rayleigh damper).
#[derive(Clone, Debug)]
pub struct MultirateDiracBridge {
    pub net: AtomicNetwork,
    pub macro_storage_id: usize,
    pub spring_storage_id: usize,
    pub macro_node: usize,
    pub macro_mass: f64,
    pub coupling_stiffness: f64,
    pub macro_pos: f64,
    pub macro_vel: f64,
    pub substeps_per_macro: usize,
    pub dt_audio: f64,
}

impl MultirateDiracBridge {
    /// Attach a 240 Hz macro mechanical body (`macro_mass > 0`) to an existing node
    /// `audio_port_node` inside `net` through a conservative Dirac coupling port of stiffness
    /// `coupling_stiffness` and optional viscous damping `coupling_damping >= 0`.
    ///
    /// Allocates one new node (`macro_node`) inside `net` and compiles the coupled network so
    /// every 48 kHz Implicit Midpoint substep preserves the joint macro+audio Hamiltonian to
    /// machine precision (`< 1e-11` relative drift when lossless).
    pub fn attach(
        mut net: AtomicNetwork,
        audio_port_node: usize,
        macro_mass: f64,
        coupling_stiffness: f64,
        coupling_damping: f64,
        macro_rate_hz: f64,
    ) -> Result<Self, String> {
        if !(macro_mass.is_finite() && macro_mass > 0.0) {
            return Err("macro_mass must be finite and > 0".to_owned());
        }
        if !(coupling_stiffness.is_finite() && coupling_stiffness > 0.0) {
            return Err("coupling_stiffness must be finite and > 0".to_owned());
        }
        let macro_node = net.num_nodes;
        net.num_nodes += 1;
        net.last_efforts.resize(net.num_nodes, 0.0);

        let macro_storage_id =
            net.add_storage(Storage::capacitive(Port::grounded(macro_node), macro_mass));
        let spring_storage_id = net.add_storage(Storage::inductive(
            Port::diff(macro_node, audio_port_node),
            1.0 / coupling_stiffness,
        ));
        if coupling_damping > 0.0 {
            net.add_port_law(PortLaw::new(
                Port::diff(macro_node, audio_port_node),
                PortLawKind::LinearConductance {
                    g: coupling_damping,
                },
                99,
            ));
        }
        net.compile();

        let sr = f64::from(RATE);
        let substeps = (sr / macro_rate_hz.clamp(10.0, sr)).round().max(1.0) as usize;
        let dt_audio = 1.0 / sr;

        Ok(Self {
            net,
            macro_storage_id,
            spring_storage_id,
            macro_node,
            macro_mass,
            coupling_stiffness,
            macro_pos: 0.0,
            macro_vel: 0.0,
            substeps_per_macro: substeps,
            dt_audio,
        })
    }

    /// Synchronize the macro state `(pos, vel)` into the bridge (e.g., initial conditions or
    /// kinematic handover from `kerf-sim::CoupledPhsWorld`).
    pub fn set_macro_state(&mut self, pos: f64, vel: f64) {
        self.macro_pos = pos;
        self.macro_vel = vel;
        self.net.storages[self.macro_storage_id].e_prev = vel;
    }

    /// Total coupled macro + 48 kHz atomic Hamiltonian $H = \frac12 M V^2 + U_{\text{port}} + H_{\text{atomic}}$.
    pub fn total_hamiltonian(&self) -> f64 {
        self.net.total_energy()
    }

    /// Advance one macro tick (`substeps_per_macro` 48 kHz substeps, e.g. `200` for 240 Hz ↔ 48 kHz)
    /// under constant external macro force `ext_force` using Strang / r-RESPA outer half-kicks,
    /// writing the 48 kHz modal readout into `audio_out` (`len >= substeps_per_macro`).
    pub fn step_macro(&mut self, ext_force: f64, audio_out: &mut [f32]) -> MultirateStepReport {
        let dt_macro = self.substeps_per_macro as f64 * self.dt_audio;
        let half_dv = 0.5 * (ext_force / self.macro_mass) * dt_macro;
        let v_start = self.macro_vel;

        // First Strang/r-RESPA outer half-kick for external macro force.
        if half_dv.abs() > 0.0 {
            self.macro_vel += half_dv;
            self.net.storages[self.macro_storage_id].e_prev = self.macro_vel;
        }
        let h_before = self.total_hamiltonian();

        for s in 0..self.substeps_per_macro {
            let v_prev = self.net.storages[self.macro_storage_id].e_prev;
            self.net.step_sub(self.dt_audio);
            let v_next = self.net.storages[self.macro_storage_id].e_prev;
            // Exact midpoint position integral Q^{n+1} = Q^n + dt * 0.5*(v_prev + v_next).
            self.macro_pos += 0.5 * (v_prev + v_next) * self.dt_audio;
            if s < audio_out.len() {
                let sample = self
                    .net
                    .last_modal_out
                    .first()
                    .copied()
                    .unwrap_or(self.net.last_efforts[self.macro_node]);
                audio_out[s] = sample as f32;
            }
        }
        self.macro_vel = self.net.storages[self.macro_storage_id].e_prev;
        let h_after = self.total_hamiltonian();

        // Second Strang/r-RESPA outer half-kick.
        if half_dv.abs() > 0.0 {
            self.macro_vel += half_dv;
            self.net.storages[self.macro_storage_id].e_prev = self.macro_vel;
        }

        let recoil_impulse = self.macro_mass * (self.macro_vel - v_start) - ext_force * dt_macro;
        let energy_rel_drift = (h_after - h_before).abs() / h_before.abs().max(1e-18);

        MultirateStepReport {
            h_before,
            h_after,
            energy_rel_drift,
            macro_pos: self.macro_pos,
            macro_vel: self.macro_vel,
            recoil_impulse,
        }
    }
}
