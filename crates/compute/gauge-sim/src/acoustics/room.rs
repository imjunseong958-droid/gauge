//! Unified 3-Band Hybrid Room Acoustics Engine (`gauge-sim::acoustics::room`):
//!
//! Unites all three acoustic propagation regimes into ONE canonical solver:
//! 1. **Band 1 (`< crossover_hz`, ~280 Hz)**: 3D Volumetric DEC / Neumann Helmholtz Cavity Modes
//!    (`CellComplex::from_voxel_mask_3d` -> exact sparse Laplacian $L_{3\text{D}}$ -> Lanczos
//!    eigenmodes -> Atom-3 [`ModalField`]).
//! 2. **Band 2 (`crossover_hz .. ~3 kHz`)**: BVH/ARC specular & cascade early reflections +
//!    exact bin-integrated Biot–Tolstoy–Medwin (BTM) time-domain edge diffraction.
//! 3. **Band 3 (Late Multi-Room Diffuse Field)**: 3D Coupled Multi-Room Acoustic Energy Diffusion
//!    / Real Laplace double-slope decay ([`crate::accel::solve_scene_transfer`], accelerated by
//!    GEODE 0006 `physics_accelerator()`) feeding ONE canonical [`super::fdn::PassiveOrthogonalFdn`]
//!    inside [`AcousticTransferNode`] (zero duplicate BTM FIR loops!).

use std::f64::consts::PI;

use gauge_geom::acoustics::{
    AcousticEmitter, AcousticListener, AcousticMaterial, AcousticScene, AcousticTransfer,
    BtmEdgeIr, SPEED_OF_SOUND_MPS,
};
use gauge_geom::bvh::TriangleBvh;
use gauge_geom::dec::{CellComplex, CsrMatrix};
use gauge_geom::lie::Se3;
use gauge_geom::linalg::symmetric_eigen;
use serde::{Deserialize, Serialize};

use super::atoms::{Port, PortLaw, PortLawKind};
use super::compiler::AtomicNetwork;
use super::dsp::{OnePoleTpt, Rng, TptButterworth2};
use super::modal::ModalField;
use super::spatial_transfer::{AcousticTransferNode, SpatialTransferConfig};
use super::AUDIO_RATE;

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
    pub fn shoebox(nx: usize, ny: usize, nz: usize, cell_size_m: f64) -> Self {
        let (nx, ny, nz) = (nx.max(2), ny.max(2), nz.max(2));
        Self {
            nx,
            ny,
            nz,
            cell_size_m: cell_size_m.max(1e-3),
            origin_m: [0.0, 0.0, 0.0],
            air: vec![true; nx * ny * nz],
        }
    }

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

    pub fn extents_m(&self) -> [f64; 3] {
        [
            self.nx as f64 * self.cell_size_m,
            self.ny as f64 * self.cell_size_m,
            self.nz as f64 * self.cell_size_m,
        ]
    }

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
                    let (x0, x1) = (ox + x as f64 * h, ox + (x + 1) as f64 * h);
                    let (y0, y1) = (oy + y as f64 * h, oy + (y + 1) as f64 * h);
                    let (z0, z1) = (oz + z as f64 * h, oz + (z + 1) as f64 * h);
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
    /// Construct a 3D [`VoxelRoomGrid`] from cavity box `(dims, voxel_size, origin)` carving out
    /// any voxel whose center lies inside one of `solids` (`signed_distance < 0`).
    ///
    /// Guarantees at least 4 interior air voxels survive even when solids fill nearly all cells.
    pub fn from_cavity_and_solids(
        dims: [usize; 3],
        voxel_size: f64,
        origin: [f64; 3],
        solids: &[crate::coupling::DynamicSolid],
    ) -> Self {
        let nx = dims[0].max(2);
        let ny = dims[1].max(2);
        let nz = dims[2].max(2);
        let h = voxel_size.max(1e-3);
        let n = nx * ny * nz;
        let mut air = vec![true; n];
        if !solids.is_empty() {
            let mut min_phi = vec![f64::INFINITY; n];
            let mut air_count = 0usize;
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let p = [
                            origin[0] + (x as f64 + 0.5) * h,
                            origin[1] + (y as f64 + 0.5) * h,
                            origin[2] + (z as f64 + 0.5) * h,
                        ];
                        let mut phi = f64::INFINITY;
                        for s in solids {
                            phi = phi.min(s.query(p).phi);
                        }
                        let idx = (z * ny + y) * nx + x;
                        min_phi[idx] = phi;
                        let is_air = phi >= 0.0;
                        air[idx] = is_air;
                        if is_air {
                            air_count += 1;
                        }
                    }
                }
            }
            if air_count < 4 {
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| min_phi[b].total_cmp(&min_phi[a]));
                for &idx in order.iter().take(4.min(n)) {
                    air[idx] = true;
                }
            }
        }
        Self {
            nx,
            ny,
            nz,
            cell_size_m: h,
            origin_m: origin,
            air,
        }
    }

    /// Number of active interior air voxels (`true` entries in `air`).
    pub fn air_cell_count(&self) -> usize {
        self.air.iter().filter(|&&b| b).count()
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
    pub omega: Vec<f64>,
    pub freqs_hz: Vec<f64>,
    pub sigma: Vec<f64>,
    pub mode_shapes: Vec<Vec<f64>>,
    pub speed_of_sound: f64,
    pub air_density: f64,
    cell_index: Vec<usize>,
    nx: usize,
    ny: usize,
    nz: usize,
    cell_size_m: f64,
    origin_m: [f64; 3],
}

impl CavityModalData {
    pub fn sample_mode(&self, mode_idx: usize, pos_m: [f64; 3]) -> f64 {
        let shape = &self.mode_shapes[mode_idx];
        let h = self.cell_size_m;
        let gx = ((pos_m[0] - self.origin_m[0]) / h - 0.5).clamp(0.0, (self.nx - 1) as f64);
        let gy = ((pos_m[1] - self.origin_m[1]) / h - 0.5).clamp(0.0, (self.ny - 1) as f64);
        let gz = ((pos_m[2] - self.origin_m[2]) / h - 0.5).clamp(0.0, (self.nz - 1) as f64);
        let (x0, y0, z0) = (
            (gx.floor() as usize).min(self.nx - 1),
            (gy.floor() as usize).min(self.ny - 1),
            (gz.floor() as usize).min(self.nz - 1),
        );
        let (x1, y1, z1) = (
            (x0 + 1).min(self.nx - 1),
            (y0 + 1).min(self.ny - 1),
            (z0 + 1).min(self.nz - 1),
        );
        let (fx, fy, fz) = (gx - x0 as f64, gy - y0 as f64, gz - z0 as f64);

        let (mut acc, mut w_sum) = (0.0, 0.0);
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

    pub fn port_vector_at(&self, pos_m: [f64; 3], gain: f64) -> Vec<f64> {
        (0..self.omega.len())
            .map(|k| gain * self.sample_mode(k, pos_m))
            .collect()
    }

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

struct SparseNeumann3d {
    laplacian: CsrMatrix,
    wall_faces: Vec<u8>,
}

fn lanczos_lowest_modes(op: &SparseNeumann3d, num_modes: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = op.laplacian.n_rows;
    let max_m = (num_modes * 8 + 48).min(n.saturating_sub(1)).max(1);
    let mut rng = Rng::new(0x3DCA_7170_2026_0001);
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
        let _ = op.laplacian.apply(&q_basis[j], &mut w);
        let w_mean = w.iter().sum::<f64>() / n as f64;
        for val in &mut w {
            *val -= w_mean;
        }
        let aj: f64 = q_basis[j].iter().zip(&w).map(|(&a, &b)| a * b).sum();
        alpha.push(aj);

        for _ in 0..2 {
            for qk in &q_basis {
                let dot: f64 = qk.iter().zip(&w).map(|(&a, &b)| a * b).sum();
                for (wi, &qi) in w.iter_mut().zip(qk) {
                    *wi -= dot * qi;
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

/// Compile a 3D [`VoxelRoomGrid`] into volumetric Neumann DEC / Helmholtz eigenmodes using
/// standard air (`343.0 m/s`, `1.225 kg/m³`).
pub fn compile_3d_cavity_modes(
    grid: &VoxelRoomGrid,
    num_modes: usize,
    wall_absorption: f64,
    max_freq_hz: f64,
) -> Result<CavityModalData, String> {
    compile_3d_cavity_modes_with_medium(
        grid,
        num_modes,
        wall_absorption,
        max_freq_hz,
        SPEED_OF_SOUND_MPS,
        1.225,
    )
}

/// Compile a 3D [`VoxelRoomGrid`] into volumetric Neumann DEC / Helmholtz eigenmodes for an
/// arbitrary acoustic medium `(speed_of_sound, air_density)` (e.g. warm air, helium, water).
pub fn compile_3d_cavity_modes_with_medium(
    grid: &VoxelRoomGrid,
    num_modes: usize,
    wall_absorption: f64,
    max_freq_hz: f64,
    speed_of_sound: f64,
    air_density: f64,
) -> Result<CavityModalData, String> {
    let c = if speed_of_sound.is_finite() && speed_of_sound > 1.0 {
        speed_of_sound
    } else {
        SPEED_OF_SOUND_MPS
    };
    let rho = if air_density.is_finite() && air_density > 1e-4 {
        air_density
    } else {
        1.225
    };
    let h = grid.cell_size_m;
    let (complex, cell_index) =
        CellComplex::from_voxel_mask_3d(grid.nx, grid.ny, grid.nz, h, &grid.air)
            .map_err(|e| format!("VoxelRoomGrid CellComplex build failed: {e}"))?;
    let n = complex.n0;
    if n < 4 {
        return Err("VoxelRoomGrid must contain at least 4 interior air voxels".to_owned());
    }

    let inv_h2 = 1.0 / (h * h);
    let star1 = vec![inv_h2; complex.n1];
    let laplacian = complex
        .assemble_laplacian_0(&star1, None)
        .map_err(|e| format!("3D DEC Laplacian assembly failed: {e}"))?;
    let mut deg = vec![0u8; n];
    for &[u, v] in &complex.edge_nodes {
        deg[u as usize] = deg[u as usize].saturating_add(1);
        deg[v as usize] = deg[v as usize].saturating_add(1);
    }
    let wall_faces: Vec<u8> = deg.into_iter().map(|d| 6u8.saturating_sub(d)).collect();
    let op = SparseNeumann3d {
        laplacian,
        wall_faces,
    };

    let want = num_modes.clamp(1, n.saturating_sub(1));
    let (lams, vecs) = if n <= 96 {
        let mut dense = vec![0.0f64; n * n];
        for i in 0..n {
            for idx in op.laplacian.row_ptr[i]..op.laplacian.row_ptr[i + 1] {
                dense[i * n + op.laplacian.col_idx[idx]] = op.laplacian.vals[idx];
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

    let alpha_w = wall_absorption.clamp(0.0, 1.0);
    let f_cap = max_freq_hz.max(40.0);
    let (mut omega, mut freqs_hz, mut sigma, mut mode_shapes) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for (lam, shape) in lams.into_iter().zip(vecs) {
        let w = c * lam.max(0.0).sqrt();
        let f_hz = w / (2.0 * PI);
        if f_hz > f_cap {
            continue;
        }
        let wall_e: f64 = shape
            .iter()
            .enumerate()
            .map(|(ci, &p)| f64::from(op.wall_faces[ci]) * p * p)
            .sum();
        let sig = (c * alpha_w * wall_e / (4.0 * h)).clamp(0.05, 400.0);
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
        speed_of_sound: c,
        air_density: rho,
        cell_index,
        nx: grid.nx,
        ny: grid.ny,
        nz: grid.nz,
        cell_size_m: h,
        origin_m: grid.origin_m,
    })
}

#[inline]
fn is_anechoic_material(material: AcousticMaterial) -> bool {
    material.absorption.iter().all(|&a| a >= 0.985)
}

fn scale_transfer_for_medium_and_anechoic(
    tr: &mut AcousticTransfer,
    speed_of_sound: f64,
    air_density: f64,
    anechoic: bool,
) {
    let c = if speed_of_sound.is_finite() && speed_of_sound > 1.0 {
        speed_of_sound
    } else {
        SPEED_OF_SOUND_MPS
    };
    let rho = if air_density.is_finite() && air_density > 1e-4 {
        air_density
    } else {
        1.225
    };
    let delay_scale = SPEED_OF_SOUND_MPS / c;
    let z_scale = ((rho * c) / (1.225 * SPEED_OF_SOUND_MPS))
        .sqrt()
        .clamp(0.25, 4.0);
    if (delay_scale - 1.0).abs() > 1e-6 {
        tr.direct.delay_sec *= delay_scale;
        for er in &mut tr.early_reflections {
            er.delay_sec *= delay_scale;
        }
        tr.late_reverb.rt60_sec *= delay_scale;
        for rt in &mut tr.late_reverb.rt60_bands {
            *rt *= delay_scale;
        }
        if let Some(ref mut slope) = tr.late_reverb.second_slope {
            for rt in &mut slope.rt60_bands {
                *rt *= delay_scale;
            }
        }
    }
    if (z_scale - 1.0).abs() > 1e-6 {
        tr.direct.gain *= z_scale;
        tr.direct.unoccluded_gain *= z_scale;
        for er in &mut tr.early_reflections {
            er.gain *= z_scale;
            for bg in &mut er.band_gains {
                *bg *= z_scale;
            }
        }
    }
    if anechoic {
        tr.early_reflections.clear();
        tr.diffraction_edges.clear();
        tr.late_reverb = gauge_geom::acoustics::LateReverbEstimate::default();
    }
}

/// Canonical 3-Band Hybrid Room Acoustics engine uniting:
/// - `< crossover_hz`: 3D volumetric DEC cavity modes (`ModalField`),
/// - `> crossover_hz`: BVH/ARC early reflections + BTM edge diffraction + GEODE-accelerated
///   coupled multi-room diffusion late decay (`solve_scene_transfer`) executed inside ONE
///   [`AcousticTransferNode`] backed by [`super::fdn::PassiveOrthogonalFdn`].
#[derive(Clone, Debug)]
pub struct HybridRoomAcoustics {
    pub crossover_hz: f64,
    pub cavity_freqs_hz: Vec<f64>,
    pub arc_transfer: AcousticTransfer,
    pub btm_edges: Vec<BtmEdgeIr>,
    lf_net: AtomicNetwork,
    hf_node: AcousticTransferNode,
    lp_g: f64,
    lr4_lp1: TptButterworth2,
    lr4_lp2: TptButterworth2,
    lr4_hp1: TptButterworth2,
    lr4_hp2: TptButterworth2,
    lf_gain: f64,
    hf_gain: f64,
    anechoic: bool,
    ear_readout_l: Vec<f64>,
    ear_readout_r: Vec<f64>,
}

impl HybridRoomAcoustics {
    pub fn from_voxel_room(
        grid: &VoxelRoomGrid,
        emitter_pos: [f64; 3],
        listener_pos: [f64; 3],
        material: AcousticMaterial,
        crossover_hz: f64,
        num_cavity_modes: usize,
    ) -> Result<Self, String> {
        Self::from_voxel_room_with_medium(
            grid,
            emitter_pos,
            listener_pos,
            material,
            crossover_hz,
            num_cavity_modes,
            (SPEED_OF_SOUND_MPS, 1.225),
        )
    }

    pub fn from_voxel_room_with_medium(
        grid: &VoxelRoomGrid,
        emitter_pos: [f64; 3],
        listener_pos: [f64; 3],
        material: AcousticMaterial,
        crossover_hz: f64,
        num_cavity_modes: usize,
        (speed_of_sound, air_density): (f64, f64),
    ) -> Result<Self, String> {
        let xo = crossover_hz.clamp(120.0, 600.0);
        let wall_alpha = material.absorption[0].clamp(0.0, 1.0);
        let c_scale = (speed_of_sound / SPEED_OF_SOUND_MPS).clamp(0.25, 8.0);
        let cavity = compile_3d_cavity_modes_with_medium(
            grid,
            num_cavity_modes,
            wall_alpha,
            (xo * 1.45 * c_scale).max(400.0),
            speed_of_sound,
            air_density,
        )?;
        Self::from_compiled_cavity(grid, &cavity, emitter_pos, listener_pos, material, xo)
    }

    fn from_compiled_cavity(
        grid: &VoxelRoomGrid,
        cavity: &CavityModalData,
        emitter_pos: [f64; 3],
        listener_pos: [f64; 3],
        material: AcousticMaterial,
        xo: f64,
    ) -> Result<Self, String> {
        let anechoic = is_anechoic_material(material);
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
        let diff_edges = gauge_geom::acoustics::extract_diffracting_edges(
            &wall_mesh.positions,
            &wall_mesh.triangles,
            &wall_mesh.normals,
        );
        let mut scene = AcousticScene::new(&bvh, &wall_mesh.normals);
        scene.default_material = material;
        if !diff_edges.is_empty() {
            scene.diffracting_edges = Some(&diff_edges);
        }
        let emitter = AcousticEmitter::new("cavity_source", emitter_pos, [0.0; 3]);
        let listener = AcousticListener::new(Se3::from_translation(listener_pos), [0.0; 3]);

        // Unified solver: ARC + BTM edge diffraction + GEODE-accelerated CoupledRoomModel PDE!
        let mut arc_transfer = crate::accel::solve_scene_transfer(&scene, &emitter, &listener);
        let sr = f64::from(AUDIO_RATE);
        if !anechoic && arc_transfer.diffraction_edges.is_empty() && !diff_edges.is_empty() {
            arc_transfer.diffraction_edges = gauge_geom::acoustics::solve_btm_diffraction(
                &diff_edges,
                emitter_pos,
                listener_pos,
                sr,
                gauge_geom::acoustics::DEFAULT_BTM_TAPS,
                Some(&bvh),
            );
        }
        scale_transfer_for_medium_and_anechoic(
            &mut arc_transfer,
            cavity.speed_of_sound,
            cavity.air_density,
            anechoic,
        );
        let btm_edges = arc_transfer.diffraction_edges.clone();
        let mut hf_node = AcousticTransferNode::new(SpatialTransferConfig::default());
        hf_node.set_transfer(&arc_transfer);

        let lp_g = OnePoleTpt::lp_coeff(xo, sr);

        Ok(Self {
            crossover_hz: xo,
            cavity_freqs_hz: cavity.freqs_hz.clone(),
            arc_transfer,
            btm_edges,
            lf_net,
            hf_node,
            lp_g,
            lr4_lp1: TptButterworth2::default(),
            lr4_lp2: TptButterworth2::default(),
            lr4_hp1: TptButterworth2::default(),
            lr4_hp2: TptButterworth2::default(),
            lf_gain: if anechoic { 0.0 } else { 0.45 },
            hf_gain: 1.0,
            anechoic,
            ear_readout_l,
            ear_readout_r,
        })
    }

    /// Re-solve Band 2/3 transfer for updated emitter/listener positions in the same room cavity.
    pub fn update_transfer(
        &mut self,
        grid: &VoxelRoomGrid,
        emitter_pos: [f64; 3],
        listener_pos: [f64; 3],
        material: AcousticMaterial,
        speed_of_sound: f64,
        air_density: f64,
    ) {
        let anechoic = is_anechoic_material(material);
        let wall_mesh = grid.boundary_wall_mesh();
        let bvh = TriangleBvh::build(&wall_mesh.positions, &wall_mesh.triangles);
        let diff_edges = gauge_geom::acoustics::extract_diffracting_edges(
            &wall_mesh.positions,
            &wall_mesh.triangles,
            &wall_mesh.normals,
        );
        let mut scene = AcousticScene::new(&bvh, &wall_mesh.normals);
        scene.default_material = material;
        if !diff_edges.is_empty() {
            scene.diffracting_edges = Some(&diff_edges);
        }
        let emitter = AcousticEmitter::new("cavity_source", emitter_pos, [0.0; 3]);
        let listener = AcousticListener::new(Se3::from_translation(listener_pos), [0.0; 3]);
        let mut tr = crate::accel::solve_scene_transfer(&scene, &emitter, &listener);
        let sr = f64::from(AUDIO_RATE);
        if !anechoic && tr.diffraction_edges.is_empty() && !diff_edges.is_empty() {
            tr.diffraction_edges = gauge_geom::acoustics::solve_btm_diffraction(
                &diff_edges,
                emitter_pos,
                listener_pos,
                sr,
                gauge_geom::acoustics::DEFAULT_BTM_TAPS,
                Some(&bvh),
            );
        }
        scale_transfer_for_medium_and_anechoic(&mut tr, speed_of_sound, air_density, anechoic);
        self.btm_edges = tr.diffraction_edges.clone();
        self.hf_node.set_transfer(&tr);
        self.arc_transfer = tr;
        self.anechoic = anechoic;
        self.lf_gain = if anechoic { 0.0 } else { 0.45 };
    }

    #[inline]
    pub fn split_lr4(&mut self, x: f64) -> (f64, f64) {
        let (lp1, _) = self.lr4_lp1.step(x, self.lp_g);
        let (low, _) = self.lr4_lp2.step(lp1, self.lp_g);
        let (_, hp1) = self.lr4_hp1.step(x, self.lp_g);
        let (_, high) = self.lr4_hp2.step(hp1, self.lp_g);
        (low, high)
    }

    /// Process one 48 kHz dry mono sample through the unified 3-Band Hybrid Room Acoustics engine.
    #[inline]
    pub fn process_sample(&mut self, dry_mono: f64) -> [f32; 2] {
        if self.anechoic {
            // Anechoic chamber: broadband direct free-field propagation only (no modal ringing
            // and no FDN/reflection tail).
            let [l, r] = self.hf_node.process_sample(dry_mono as f32);
            return [
                (f64::from(l) * self.hf_gain) as f32,
                (f64::from(r) * self.hf_gain) as f32,
            ];
        }
        let dt = 1.0 / f64::from(AUDIO_RATE);
        let (low, high) = self.split_lr4(dry_mono);

        if let PortLawKind::FlowSource { value } = &mut self.lf_net.port_laws[0].kind {
            *value = low;
        }
        self.lf_net.step_sub(dt);

        let modal = &self.lf_net.modals[0];
        let (mut lf_l, mut lf_r) = (0.0, 0.0);
        for (k, &v) in modal.v.iter().enumerate() {
            lf_l += self.ear_readout_l[k] * v;
            lf_r += self.ear_readout_r[k] * v;
        }

        // Single unified high-band stage: direct + ARC early + BTM diffraction + coupled FDN!
        let [hf_l, hf_r] = self.hf_node.process_sample(high as f32);
        [
            (lf_l * self.lf_gain + f64::from(hf_l) * self.hf_gain) as f32,
            (lf_r * self.lf_gain + f64::from(hf_r) * self.hf_gain) as f32,
        ]
    }

    /// Build a 3-Band [`HybridRoomAcoustics`] instance from explicit room box dimensions
    /// `room_size_m = [sx, sy, sz]` (centered at origin) paired with a pre-solved
    /// [`AcousticTransfer`] (Band 2 BVH/ARC/BTM + Band 3 GEODE-accelerated `CoupledRoomModel`).
    pub fn from_box_dimensions(
        room_size_m: [f64; 3],
        emitter_pos: [f64; 3],
        listener_pos: [f64; 3],
        material: AcousticMaterial,
        arc_transfer: AcousticTransfer,
        crossover_hz: f64,
        num_cavity_modes: usize,
    ) -> Result<Self, String> {
        let [sx, sy, sz] = room_size_m;
        if !(sx.is_finite()
            && sy.is_finite()
            && sz.is_finite()
            && sx > 0.25
            && sy > 0.25
            && sz > 0.25
            && sx.max(sy).max(sz) <= 120.0)
        {
            return Err("room_size_m must describe a bounded physical room enclosure".to_owned());
        }
        let max_dim = sx.max(sy).max(sz);
        let cell = (max_dim / 5.0).max(0.15);
        let nx = (sx / cell).round().clamp(3.0, 6.0) as usize;
        let ny = (sy / cell).round().clamp(3.0, 6.0) as usize;
        let nz = (sz / cell).round().clamp(3.0, 6.0) as usize;
        let mut grid = VoxelRoomGrid::shoebox(nx, ny, nz, max_dim / (nx.max(ny).max(nz) as f64));
        grid.origin_m = [-0.5 * sx, -0.5 * sy, -0.5 * sz];

        let xo = crossover_hz.clamp(120.0, 600.0);
        let anechoic = is_anechoic_material(material);
        let wall_alpha = material.absorption[0].clamp(0.0, 1.0);
        let cavity = compile_3d_cavity_modes(&grid, num_cavity_modes, wall_alpha, xo * 1.45)?;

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

        let mut arc_transfer = arc_transfer;
        if anechoic {
            arc_transfer.early_reflections.clear();
            arc_transfer.diffraction_edges.clear();
            arc_transfer.late_reverb = gauge_geom::acoustics::LateReverbEstimate::default();
        }
        let btm_edges = arc_transfer.diffraction_edges.clone();
        let mut hf_node = AcousticTransferNode::new(SpatialTransferConfig::default());
        hf_node.set_transfer(&arc_transfer);
        let lp_g = OnePoleTpt::lp_coeff(xo, f64::from(AUDIO_RATE));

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
            lf_gain: if anechoic { 0.0 } else { 0.32 },
            hf_gain: 1.0,
            anechoic,
            ear_readout_l,
            ear_readout_r,
        })
    }

    /// Build a 3-Band [`HybridRoomAcoustics`] instance directly from an enclosed [`AcousticScene`]
    /// BVH (extracting room cavity bounds from `scene.bvh.bounds()`, compiling Band 1 DEC cavity
    /// modes, and solving Band 2 BVH/ARC/BTM + Band 3 GEODE-accelerated `CoupledRoomModel`).
    pub fn from_scene_enclosure(
        scene: &AcousticScene<'_>,
        emitter: &AcousticEmitter,
        listener: &AcousticListener,
        crossover_hz: f64,
        num_cavity_modes: usize,
    ) -> Result<Self, String> {
        let Some((bmin, bmax)) = scene.bvh.bounds() else {
            return Err("scene has no enclosure BVH geometry".to_owned());
        };
        let ext = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
        if !(ext[0] > 0.25
            && ext[1] > 0.25
            && ext[2] > 0.25
            && ext[0].max(ext[1]).max(ext[2]) <= 120.0)
        {
            return Err("scene BVH does not form a bounded 3D room cavity".to_owned());
        }
        let arc_transfer = crate::accel::solve_scene_transfer(scene, emitter, listener);
        let center = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
        ];
        let rel_em = [
            emitter.position[0] - center[0],
            emitter.position[1] - center[1],
            emitter.position[2] - center[2],
        ];
        let rel_li = [
            listener.pose.trans[0] - center[0],
            listener.pose.trans[1] - center[1],
            listener.pose.trans[2] - center[2],
        ];
        Self::from_box_dimensions(
            ext,
            rel_em,
            rel_li,
            scene.default_material,
            arc_transfer,
            crossover_hz,
            num_cavity_modes,
        )
    }

    /// Process a dry mono slice through all 3 acoustic bands into interleaved stereo PCM.
    pub fn process_mono(&mut self, mono: &[f32], out_stereo: &mut [f32]) {
        let frames = mono.len().min(out_stereo.len() / 2);
        for i in 0..frames {
            let [l, r] = self.process_sample(f64::from(mono[i]));
            out_stereo[2 * i] = l;
            out_stereo[2 * i + 1] = r;
        }
    }

    /// Spatialize an interleaved stereo dry buffer through all 3 acoustic bands.
    pub fn process_stereo_mix(&mut self, dry_stereo: &[f32]) -> Vec<f32> {
        let frames = dry_stereo.len() / 2;
        let mut out = vec![0.0f32; frames * 2];
        for i in 0..frames {
            let mono = 0.5 * (f64::from(dry_stereo[2 * i]) + f64::from(dry_stereo[2 * i + 1]));
            let [l, r] = self.process_sample(mono);
            out[2 * i] = l;
            out[2 * i + 1] = r;
        }
        out
    }
}

/// Stateful 3D acoustic cavity domain runtime backing `PhysicsDomainSpec::AcousticCavity` inside
/// [`crate::coupling::CoupledMultiphysicsWorld`].
///
/// Unites a solid-carved [`VoxelRoomGrid`], medium-aware 3D DEC Neumann [`CavityModalData`], and
/// 3-Band [`HybridRoomAcoustics`] with an excitation/readout stereo sample ring buffer.
#[derive(Clone, Debug)]
pub struct CoupledAcousticCavity {
    pub grid: VoxelRoomGrid,
    pub modal_data: CavityModalData,
    pub room: HybridRoomAcoustics,
    pub speed_of_sound: f64,
    pub air_density: f64,
    pub sample_rate: u32,
    pub material: AcousticMaterial,
    pub crossover_hz: f64,
    pub num_modes: usize,
    pub default_emitter_pos: [f64; 3],
    pub default_mic_pos: [f64; 3],
    ring_stereo: std::collections::VecDeque<[f32; 2]>,
    total_samples_written: usize,
    pub last_rms: f64,
}

impl CoupledAcousticCavity {
    /// Maximum buffered stereo samples retained in the internal ring before oldest frames drop.
    const MAX_RING_SAMPLES: usize = 48_000 * 4;

    /// Resolve an [`AcousticMaterial`] from optional preset name (`material`) and optional uniform
    /// wall absorption coefficient override (`absorption` in `[0, 1]`).
    pub fn resolve_material(material: Option<&str>, absorption: Option<f64>) -> AcousticMaterial {
        let mut mat = material.map_or(AcousticMaterial::CONCRETE, AcousticMaterial::from_name);
        if let Some(a) = absorption.filter(|v| v.is_finite()) {
            let a = a.clamp(0.0, 1.0);
            let trans = if a >= 0.985 {
                [0.0; 3]
            } else {
                mat.transmission.map(|t| t.min(1.0 - a))
            };
            mat = AcousticMaterial::new([a, a, a], trans, mat.scattering);
        }
        mat
    }

    /// Construct a new [`CoupledAcousticCavity`] carved against `solids` for medium
    /// `(speed_of_sound, air_density)` using concrete walls.
    pub fn new(
        dims: [usize; 3],
        voxel_size: f64,
        origin: [f64; 3],
        speed_of_sound: f64,
        air_density: f64,
        solids: &[crate::coupling::DynamicSolid],
    ) -> Result<Self, String> {
        Self::new_with_material(
            dims,
            voxel_size,
            origin,
            speed_of_sound,
            air_density,
            AcousticMaterial::CONCRETE,
            solids,
        )
    }

    /// Construct a new [`CoupledAcousticCavity`] with explicit wall [`AcousticMaterial`].
    pub fn new_with_material(
        dims: [usize; 3],
        voxel_size: f64,
        origin: [f64; 3],
        speed_of_sound: f64,
        air_density: f64,
        material: AcousticMaterial,
        solids: &[crate::coupling::DynamicSolid],
    ) -> Result<Self, String> {
        let c = if speed_of_sound.is_finite() && speed_of_sound > 1.0 {
            speed_of_sound
        } else {
            SPEED_OF_SOUND_MPS
        };
        let rho = if air_density.is_finite() && air_density > 1e-4 {
            air_density
        } else {
            1.225
        };
        let grid = VoxelRoomGrid::from_cavity_and_solids(dims, voxel_size, origin, solids);
        let ext = grid.extents_m();
        let emitter_pos = [
            origin[0] + 0.35 * ext[0],
            origin[1] + 0.50 * ext[1],
            origin[2] + 0.35 * ext[2],
        ];
        let default_mic_pos = [
            origin[0] + 0.65 * ext[0],
            origin[1] + 0.50 * ext[1],
            origin[2] + 0.65 * ext[2],
        ];
        let crossover_hz = 280.0;
        let num_modes = 16;
        let wall_alpha = material.absorption[0].clamp(0.0, 1.0);
        let c_scale = (c / SPEED_OF_SOUND_MPS).clamp(0.25, 8.0);
        let max_freq_hz = (crossover_hz * 1.45 * c_scale).max(400.0);
        let modal_data =
            compile_3d_cavity_modes_with_medium(&grid, num_modes, wall_alpha, max_freq_hz, c, rho)?;
        let room = HybridRoomAcoustics::from_compiled_cavity(
            &grid,
            &modal_data,
            emitter_pos,
            default_mic_pos,
            material,
            crossover_hz,
        )?;
        Ok(Self {
            grid,
            modal_data,
            room,
            speed_of_sound: c,
            air_density: rho,
            sample_rate: AUDIO_RATE,
            material,
            crossover_hz,
            num_modes,
            default_emitter_pos: emitter_pos,
            default_mic_pos,
            ring_stereo: std::collections::VecDeque::new(),
            total_samples_written: 0,
            last_rms: 0.0,
        })
    }

    /// Update dynamic emitter/microphone transfer geometry when either moves significantly.
    pub fn set_emitter_and_mic(&mut self, emitter_pos: [f64; 3], mic_pos: [f64; 3]) {
        let moved = |a: [f64; 3], b: [f64; 3]| {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() > 0.05
        };
        if !moved(emitter_pos, self.default_emitter_pos) && !moved(mic_pos, self.default_mic_pos) {
            return;
        }
        self.default_emitter_pos = emitter_pos;
        self.default_mic_pos = mic_pos;
        let ear_l = [mic_pos[0] - 0.09, mic_pos[1], mic_pos[2]];
        let ear_r = [mic_pos[0] + 0.09, mic_pos[1], mic_pos[2]];
        let rl = self.modal_data.port_vector_at(ear_l, 1.0);
        let rr = self.modal_data.port_vector_at(ear_r, 1.0);
        if rl.len() == self.room.ear_readout_l.len() {
            self.room.ear_readout_l = rl;
            self.room.ear_readout_r = rr;
        }
        self.room.update_transfer(
            &self.grid,
            emitter_pos,
            mic_pos,
            self.material,
            self.speed_of_sound,
            self.air_density,
        );
    }

    /// Re-carve the voxel air mask against updated solid poses, recompiling modes only when the
    /// carved air mask actually changed. Returns `Ok(true)` if recompiled.
    pub fn update_solids(
        &mut self,
        solids: &[crate::coupling::DynamicSolid],
    ) -> Result<bool, String> {
        let new_grid = VoxelRoomGrid::from_cavity_and_solids(
            [self.grid.nx, self.grid.ny, self.grid.nz],
            self.grid.cell_size_m,
            self.grid.origin_m,
            solids,
        );
        if new_grid.air == self.grid.air {
            return Ok(false);
        }
        let wall_alpha = self.material.absorption[0].clamp(0.0, 1.0);
        let c_scale = (self.speed_of_sound / SPEED_OF_SOUND_MPS).clamp(0.25, 8.0);
        let max_freq_hz = (self.crossover_hz * 1.45 * c_scale).max(400.0);
        let modal_data = compile_3d_cavity_modes_with_medium(
            &new_grid,
            self.num_modes,
            wall_alpha,
            max_freq_hz,
            self.speed_of_sound,
            self.air_density,
        )?;
        let mut room = HybridRoomAcoustics::from_compiled_cavity(
            &new_grid,
            &modal_data,
            self.default_emitter_pos,
            self.default_mic_pos,
            self.material,
            self.crossover_hz,
        )?;
        // Project old modal coordinates onto the new orthonormal eigenbasis over shared air voxels
        // (q_new[j] = sum_k <phi_new_j, phi_old_k> q_old[k]) so eigenmode reordering / sign flips
        // never cause arbitrary phase or energy jumps.
        if let (Some(old_m), Some(new_m)) = (
            self.room.lf_net.modals.first(),
            room.lf_net.modals.first_mut(),
        ) {
            let n_old = old_m.q.len().min(self.modal_data.mode_shapes.len());
            let n_new = new_m.q.len().min(modal_data.mode_shapes.len());
            let n_vox = self
                .modal_data
                .cell_index
                .len()
                .min(modal_data.cell_index.len());
            for j in 0..n_new {
                let phi_new = &modal_data.mode_shapes[j];
                let mut qj = 0.0f64;
                let mut vj = 0.0f64;
                for k in 0..n_old {
                    let phi_old = &self.modal_data.mode_shapes[k];
                    let mut dot = 0.0f64;
                    for v in 0..n_vox {
                        let io = self.modal_data.cell_index[v];
                        let inew = modal_data.cell_index[v];
                        if io != usize::MAX
                            && inew != usize::MAX
                            && io < phi_old.len()
                            && inew < phi_new.len()
                        {
                            dot += phi_new[inew] * phi_old[io];
                        }
                    }
                    qj += dot * old_m.q[k];
                    vj += dot * old_m.v[k];
                }
                new_m.q[j] = qj;
                new_m.v[j] = vj;
            }
        }
        self.grid = new_grid;
        self.modal_data = modal_data;
        self.room = room;
        Ok(true)
    }

    /// Inject mono excitation samples at world position `pos_m` into the 3D cavity modal & HF field,
    /// storing the resulting stereo wave response in the cavity's ring buffer.
    pub fn excite_at(&mut self, pos_m: [f64; 3], samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        self.excite_superposed(&[(pos_m, samples)]);
    }

    /// Superpose multiple concurrent mono excitation streams from distinct 3D world positions in
    /// the SAME macro tick and advance the cavity **once per audio sample** (preserving exact 48 kHz
    /// timebase and pitch regardless of how many sounding bodies radiate into the room).
    pub fn excite_superposed(&mut self, sources: &[([f64; 3], &[f32])]) {
        let n_max = sources.iter().map(|(_, s)| s.len()).max().unwrap_or(0);
        if n_max == 0 {
            return;
        }
        let z0_ref = (1.225 * SPEED_OF_SOUND_MPS).sqrt();
        let z0_med = (self.air_density * self.speed_of_sound).sqrt().max(1e-6);
        let gain = 4.5 * (z0_ref / z0_med).clamp(0.1, 10.0);

        let n_modes = self.modal_data.freqs_hz.len();
        let mut combined_port = vec![0.0f64; n_modes];
        let mut weight_sum = 0.0f64;
        let mut superposed = vec![0.0f64; n_max];

        for &(pos_m, samples) in sources {
            if samples.is_empty() {
                continue;
            }
            let rms = (samples
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum::<f64>()
                / (samples.len() as f64))
                .sqrt();
            let w = rms.max(1e-9);
            let pv = self.modal_data.port_vector_at(pos_m, gain);
            for (dst, &v) in combined_port.iter_mut().zip(&pv) {
                *dst += w * v;
            }
            weight_sum += w;
            for (dst, &s) in superposed.iter_mut().zip(samples) {
                *dst += f64::from(s);
            }
        }
        if weight_sum > 0.0 {
            let inv = 1.0 / weight_sum;
            for v in &mut combined_port {
                *v *= inv;
            }
        }
        if let Some(modal) = self.room.lf_net.modals.first_mut()
            && let Some((_, vec_slot)) = modal.ports.first_mut()
            && vec_slot.len() == combined_port.len()
        {
            vec_slot.copy_from_slice(&combined_port);
        }
        let mut sq_sum = 0.0f64;
        let mut count = 0usize;
        for s in superposed {
            let lr = self.room.process_sample(s);
            let m = 0.5 * (f64::from(lr[0]) + f64::from(lr[1]));
            sq_sum += m * m;
            count += 1;
            if self.ring_stereo.len() >= Self::MAX_RING_SAMPLES {
                let _ = self.ring_stereo.pop_front();
            }
            self.ring_stereo.push_back(lr);
            self.total_samples_written = self.total_samples_written.saturating_add(1);
        }
        self.last_rms = if count > 0 {
            (sq_sum / count as f64).sqrt()
        } else {
            0.0
        };
    }

    /// Read `num_samples` stereo frames (`2 * num_samples` interleaved `f32`) at virtual microphone
    /// position `mic_pos_m`, draining queued excitations and continuing modal/FDN decay tails.
    pub fn render_at_mic(&mut self, mic_pos_m: [f64; 3], num_samples: usize) -> Vec<f32> {
        let (gl, gr) = self.mic_pan_gains(mic_pos_m);
        self.default_mic_pos = mic_pos_m;
        let ear_l = [mic_pos_m[0] - 0.09, mic_pos_m[1], mic_pos_m[2]];
        let ear_r = [mic_pos_m[0] + 0.09, mic_pos_m[1], mic_pos_m[2]];
        let rl = self.modal_data.port_vector_at(ear_l, 1.0);
        let rr = self.modal_data.port_vector_at(ear_r, 1.0);
        if rl.len() == self.room.ear_readout_l.len() {
            self.room.ear_readout_l = rl;
            self.room.ear_readout_r = rr;
        }
        let mut out = Vec::with_capacity(num_samples * 2);
        for _ in 0..num_samples {
            let [l, r] = match self.ring_stereo.pop_front() {
                Some([ql, qr]) => [ql * gl, qr * gr],
                None => self.room.process_sample(0.0),
            };
            out.push(l);
            out.push(r);
        }
        out
    }

    fn mic_pan_gains(&self, mic_pos_m: [f64; 3]) -> (f32, f32) {
        let mic_moved = (mic_pos_m[0] - self.default_mic_pos[0]).abs()
            + (mic_pos_m[1] - self.default_mic_pos[1]).abs()
            + (mic_pos_m[2] - self.default_mic_pos[2]).abs()
            > 1e-4;
        if !mic_moved {
            return (1.0, 1.0);
        }
        let ear_l = [mic_pos_m[0] - 0.09, mic_pos_m[1], mic_pos_m[2]];
        let ear_r = [mic_pos_m[0] + 0.09, mic_pos_m[1], mic_pos_m[2]];
        let rl = self.modal_data.port_vector_at(ear_l, 1.0);
        let rr = self.modal_data.port_vector_at(ear_r, 1.0);
        let l2 = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let ref_l = l2(&self.room.ear_readout_l).max(1e-6);
        let ref_r = l2(&self.room.ear_readout_r).max(1e-6);
        let ext = self.grid.extents_m();
        let center = [
            self.grid.origin_m[0] + 0.5 * ext[0],
            self.grid.origin_m[1] + 0.5 * ext[1],
            self.grid.origin_m[2] + 0.5 * ext[2],
        ];
        let dist_mic = ((mic_pos_m[0] - center[0]).powi(2)
            + (mic_pos_m[1] - center[1]).powi(2)
            + (mic_pos_m[2] - center[2]).powi(2))
        .sqrt();
        let dist_ref = ((self.default_mic_pos[0] - center[0]).powi(2)
            + (self.default_mic_pos[1] - center[1]).powi(2)
            + (self.default_mic_pos[2] - center[2]).powi(2))
        .sqrt();
        let dist_scale = ((1.0 + 0.5 * dist_ref) / (1.0 + 0.5 * dist_mic)).clamp(0.1, 3.0);
        let nl = (l2(&rl) / ref_l).clamp(0.25, 2.5);
        let nr = (l2(&rr) / ref_r).clamp(0.25, 2.5);
        let pan = ((center[0] - mic_pos_m[0]) / (dist_mic + 1.0)).clamp(-1.0, 1.0);
        let angle = (pan + 1.0) * std::f64::consts::FRAC_PI_4;
        (
            (dist_scale * nl * angle.cos() * std::f64::consts::SQRT_2) as f32,
            (dist_scale * nr * angle.sin() * std::f64::consts::SQRT_2) as f32,
        )
    }

    /// Non-draining readout of the **most recent** `num_samples` stereo frames (`2 * num_samples`
    /// interleaved `f32`) from the tail of the internal ring buffer, spatially evaluated at
    /// `mic_pos_m` (aligning the ring tail to its true episode timeline offset if the episode
    /// exceeded `MAX_RING_SAMPLES`, and padding any remainder with gain-matched decay).
    pub fn sample_latest_at_mic(&self, mic_pos_m: [f64; 3], num_samples: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; num_samples * 2];
        let take_n = num_samples.min(self.ring_stereo.len());
        let ring_start = self.ring_stereo.len() - take_n;
        let (gl, gr) = self.mic_pan_gains(mic_pos_m);

        // If the episode ran longer than MAX_RING_SAMPLES, the ring holds the trailing window
        // `[total_samples_written - ring_len .. total_samples_written]`; place it at its true
        // timeline offset rather than jumping back to t = 0.
        let out_offset =
            if self.total_samples_written > self.ring_stereo.len() && num_samples > take_n {
                (self.total_samples_written - take_n).min(num_samples - take_n)
            } else {
                0
            };
        for (i, &[l, r]) in self.ring_stereo.iter().skip(ring_start).enumerate() {
            let f = out_offset + i;
            if f < num_samples {
                out[2 * f] = l * gl;
                out[2 * f + 1] = r * gr;
            }
        }
        let tail_start = out_offset + take_n;
        if tail_start < num_samples {
            let mut room_clone = self.room.clone();
            let ear_l = [mic_pos_m[0] - 0.09, mic_pos_m[1], mic_pos_m[2]];
            let ear_r = [mic_pos_m[0] + 0.09, mic_pos_m[1], mic_pos_m[2]];
            let rl = self.modal_data.port_vector_at(ear_l, 1.0);
            let rr = self.modal_data.port_vector_at(ear_r, 1.0);
            if rl.len() == room_clone.ear_readout_l.len() {
                room_clone.ear_readout_l = rl;
                room_clone.ear_readout_r = rr;
            }
            // Match readout amplitude across the boundary to avoid a gain step click at `tail_start`.
            let tail_scale_l = if gl.is_finite() {
                gl.clamp(0.2, 2.0)
            } else {
                1.0
            };
            let tail_scale_r = if gr.is_finite() {
                gr.clamp(0.2, 2.0)
            } else {
                1.0
            };
            for f in tail_start..num_samples {
                let [l, r] = room_clone.process_sample(0.0);
                out[2 * f] = l * tail_scale_l;
                out[2 * f + 1] = r * tail_scale_r;
            }
        }
        out
    }

    /// Number of active interior air voxels in the carved cavity grid.
    pub fn air_cell_count(&self) -> usize {
        self.grid.air_cell_count()
    }

    /// Number of stereo frames currently queued in the internal ring buffer.
    pub fn buffered_samples(&self) -> usize {
        self.ring_stereo.len()
    }

    /// Latest cavity acoustic pressure sample (stereo mean) for bidirectional scattering feedback
    /// into coupled [`crate::port_hamiltonian::AtomicAcousticBox`] / `AtomicCircuitBox` ports.
    pub fn latest_pressure_sample(&self) -> f64 {
        self.ring_stereo
            .back()
            .map_or(0.0, |&[l, r]| 0.5 * (f64::from(l) + f64::from(r)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coupling::{DynamicSolid, SolidGeometry, SolidOwner};
    use gauge_geom::lie::Twist;

    #[test]
    fn cavity_modes_scale_proportionally_with_speed_of_sound() {
        let grid = VoxelRoomGrid::shoebox(4, 3, 4, 0.5);
        let air = compile_3d_cavity_modes_with_medium(&grid, 6, 0.1, 600.0, 343.0, 1.225)
            .expect("standard air modes");
        let helium = compile_3d_cavity_modes_with_medium(&grid, 6, 0.1, 1800.0, 686.0, 0.178)
            .expect("double-c modes");
        assert!(!air.freqs_hz.is_empty());
        assert_eq!(air.freqs_hz.len(), helium.freqs_hz.len());
        for (f_a, f_h) in air.freqs_hz.iter().zip(&helium.freqs_hz) {
            let ratio = f_h / f_a;
            assert!(
                (ratio - 2.0).abs() < 1e-6,
                "modal frequency must scale linearly with speed_of_sound: ratio={ratio}"
            );
        }
    }

    #[test]
    fn coupled_acoustic_cavity_carves_solids_and_renders_audible_response() {
        let dims = [5, 4, 5];
        let origin = [-1.25, 0.0, -1.25];
        let empty =
            CoupledAcousticCavity::new(dims, 0.5, origin, 343.0, 1.225, &[]).expect("empty cavity");
        let obstacle = DynamicSolid {
            owner: SolidOwner::RigidBody(0),
            geometry: SolidGeometry::Box {
                half_extents: [0.6, 0.6, 0.6],
            },
            pose: Se3::from_translation([0.0, 0.8, 0.0]),
            twist: Twist::ZERO,
            friction: 0.5,
            drag_coeff: 1.0,
        };
        let mut carved = CoupledAcousticCavity::new(dims, 0.5, origin, 343.0, 1.225, &[obstacle])
            .expect("carved cavity");
        assert!(
            carved.air_cell_count() < empty.air_cell_count(),
            "solid box inside cavity must carve air voxels: empty={} carved={}",
            empty.air_cell_count(),
            carved.air_cell_count()
        );
        let mut impulse = vec![0.0f32; 256];
        impulse[0] = 1.0;
        impulse[1] = 0.5;
        carved.excite_at([-0.6, 0.8, -0.6], &impulse);
        assert_eq!(carved.buffered_samples(), 256);
        assert_eq!(carved.sample_rate, AUDIO_RATE);
        let stereo = carved.render_at_mic([0.6, 0.8, 0.6], 512);
        assert_eq!(stereo.len(), 1024);
        assert_eq!(carved.buffered_samples(), 0);
        let peak = stereo.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
        assert!(
            peak.is_finite() && peak > 1e-4,
            "coupled cavity must produce audible stereo tail, got peak={peak}"
        );
        assert!(
            carved.update_solids(&[]).expect("remove solid"),
            "removing solid must recompile cavity mask"
        );
        assert_eq!(carved.air_cell_count(), empty.air_cell_count());
    }

    #[test]
    fn anechoic_cavity_suppresses_reverb_tail_and_medium_scales_delay() {
        let dims = [5, 4, 5];
        let origin = [-1.25, 0.0, -1.25];
        let concrete_mat = CoupledAcousticCavity::resolve_material(Some("concrete"), None);
        let anechoic_mat = CoupledAcousticCavity::resolve_material(Some("anechoic"), Some(1.0));
        let mut live = CoupledAcousticCavity::new_with_material(
            dims,
            0.5,
            origin,
            343.0,
            1.225,
            concrete_mat,
            &[],
        )
        .expect("concrete cavity");
        let mut anechoic = CoupledAcousticCavity::new_with_material(
            dims,
            0.5,
            origin,
            343.0,
            1.225,
            anechoic_mat,
            &[],
        )
        .expect("anechoic cavity");
        assert!(anechoic.room.arc_transfer.early_reflections.is_empty());
        assert_eq!(anechoic.room.arc_transfer.late_reverb.wet_gain, 0.0);

        let mut impulse = vec![0.0f32; 256];
        impulse[0] = 1.0;
        live.excite_at([-0.4, 0.8, -0.4], &impulse);
        anechoic.excite_at([-0.4, 0.8, -0.4], &impulse);
        let live_tail = live.render_at_mic([0.4, 0.8, 0.4], 4096);
        let anech_tail = anechoic.render_at_mic([0.4, 0.8, 0.4], 4096);
        let tail_rms = |buf: &[f32]| -> f64 {
            let tail = &buf[buf.len() / 2..];
            (tail.iter().map(|&x| f64::from(x * x)).sum::<f64>() / tail.len().max(1) as f64).sqrt()
        };
        assert!(
            tail_rms(&anech_tail) < 1e-4 && tail_rms(&live_tail) > 10.0 * tail_rms(&anech_tail),
            "anechoic cavity must suppress late modal/FDN tail: live={} anechoic={}",
            tail_rms(&live_tail),
            tail_rms(&anech_tail)
        );

        let fast = CoupledAcousticCavity::new_with_material(
            dims,
            0.5,
            origin,
            686.0,
            0.178,
            concrete_mat,
            &[],
        )
        .expect("fast medium cavity");
        assert!(
            (fast.room.arc_transfer.direct.delay_sec * 2.0
                - live.room.arc_transfer.direct.delay_sec)
                .abs()
                < 1e-6,
            "Band 2/3 direct propagation delay must scale inversely with speed_of_sound"
        );
    }
}
