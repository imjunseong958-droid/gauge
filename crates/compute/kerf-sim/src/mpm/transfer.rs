//! Sums from the particles to the grid, on several threads and the same to the last bit on any
//! number of them.

use std::ops::Range;

use rayon::prelude::*;

use super::bspline_weights;

/// The 3×3×3 grid nodes around a particle, and how much each of them weighs.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stencil {
    first: [isize; 3],
    frac: [f64; 3],
    weights: [[f64; 3]; 3],
}

impl Stencil {
    #[inline]
    pub(super) fn at(pos: [f64; 3], origin: [f64; 3], inv_dx: f64) -> Self {
        let g = [0, 1, 2].map(|k| (pos[k] - origin[k]) * inv_dx);
        let first = g.map(|x| (x - 0.5).floor() as isize);
        let frac = [0, 1, 2].map(|k| g[k] - first[k] as f64);
        Self {
            first,
            frac,
            weights: frac.map(bspline_weights),
        }
    }

    /// Calls `f(node, weight, node - particle)` for each node in `layers` of the grid, where nodes
    /// count from the first one of those layers.
    #[inline(always)]
    pub(super) fn each(
        &self,
        dims: [usize; 3],
        dx: f64,
        layers: &Range<usize>,
        mut f: impl FnMut(usize, f64, [f64; 3]),
    ) {
        let within = |k: usize| (0..=dims[k] as isize - 3).contains(&self.first[k]);
        if within(0) && within(1) {
            self.walk::<false>(dims, dx, layers, &mut f);
        } else {
            self.walk::<true>(dims, dx, layers, &mut f);
        }
    }

    /// `EDGE` says that nodes may lie outside the grid, which costs a test for each.
    #[inline(always)]
    fn walk<const EDGE: bool>(
        &self,
        dims: [usize; 3],
        dx: f64,
        layers: &Range<usize>,
        f: &mut impl FnMut(usize, f64, [f64; 3]),
    ) {
        let out = |at: isize, from: usize, to: usize| at < from as isize || at >= to as isize;
        let [nx, ny, _] = dims;
        let [x, y, z] = self.first;
        let [wx, wy, wz] = &self.weights;
        let away = self.frac.map(|f| [0.0, 1.0, 2.0].map(|i| (i - f) * dx));
        for k in 0..3 {
            let iz = z + k as isize;
            if out(iz, layers.start, layers.end) {
                continue;
            }
            let layer = (iz as usize - layers.start) * nx * ny;
            for j in 0..3 {
                let iy = y + j as isize;
                if EDGE && out(iy, 0, ny) {
                    continue;
                }
                let row = layer + iy as usize * nx;
                let w_yz = wy[j] * wz[k];
                for i in 0..3 {
                    let ix = x + i as isize;
                    if EDGE && out(ix, 0, nx) {
                        continue;
                    }
                    let d = [away[0][i], away[1][j], away[2][k]];
                    f(row + ix as usize, wx[i] * w_yz, d);
                }
            }
        }
    }
}

/// Fewest particles worth handing to another thread.
pub(super) const PER_THREAD: usize = 512;

/// The grid in bands of whole layers, each with the particles that reach into it.
///
/// Every band lists its particles in the order they are stored in, so a node adds up the same terms
/// in the same order as it would if one thread went through all the particles. A particle that
/// reaches into two bands is listed in both, and adds to either only the nodes there. How thick the
/// bands are changes the time that the sums take and nothing else.
pub(super) struct Bands {
    dims: [usize; 3],
    layers: usize,
    particles: Vec<Vec<u32>>,
}

impl Bands {
    pub(super) fn new<I>(dims: [usize; 3], stencils: I) -> Self
    where
        I: ExactSizeIterator<Item = Stencil> + Clone,
    {
        let nz = dims[2];
        let reach = |s: Stencil| {
            let (first, last) = (
                s.first[2].max(0),
                s.first[2].saturating_add(2).min(nz as isize - 1),
            );
            (first <= last).then_some((first as usize, last as usize))
        };
        let threads = rayon::current_num_threads().min(stencils.len().div_ceil(PER_THREAD));
        let layers = if threads < 2 {
            nz
        } else {
            let of = stencils.clone().filter_map(reach);
            let (lo, hi) = of.fold((nz, 0), |(lo, hi), (a, b)| (lo.min(a), hi.max(b)));
            // Two bands a thread even out how many particles lie in each. In a band of one layer
            // every particle would be listed three times.
            (hi + 1).saturating_sub(lo).div_ceil(2 * threads).max(2)
        };
        let mut particles = vec![Vec::new(); nz.div_ceil(layers)];
        for (p, stencil) in stencils.enumerate() {
            let Some((first, last)) = reach(stencil) else {
                continue;
            };
            for band in &mut particles[first / layers..=last / layers] {
                band.push(p as u32);
            }
        }
        Self {
            dims,
            layers,
            particles,
        }
    }

    /// How many nodes a band has, which is how the grid splits into them.
    pub(super) fn nodes(&self) -> usize {
        self.dims[0] * self.dims[1] * self.layers
    }

    /// Calls `fill(band, layers, particles)` for every band, side by side.
    pub(super) fn fill<T: Send>(
        &self,
        bands: impl IndexedParallelIterator<Item = T>,
        fill: impl Fn(T, &Range<usize>, &[u32]) + Sync,
    ) {
        let bands = bands.zip(&self.particles).enumerate();
        bands.for_each(|(i, (band, particles))| {
            let layers = i * self.layers..((i + 1) * self.layers).min(self.dims[2]);
            fill(band, &layers, particles);
        });
    }
}

/// Build a Grade-1 deformable [`kerf_oracle::GeodeSheafGraph`] over active MPM grid nodes for
/// matrix-free Implicit CG (`iMPM`) SPD preconditioning using per-node heterogeneous stiffness.
pub(super) fn build_impm_geode_graph(
    dims: [usize; 3],
    dx: f64,
    active_nodes: &[usize],
    grid_mass: &[f64],
    node_stiff: &[f32],
    rhs: &[[f64; 3]],
) -> (kerf_oracle::GeodeSheafGraph, Vec<[f32; 3]>) {
    let [nx, ny, nz] = dims;
    let n_act = active_nodes.len();
    let stride_y = nx;
    let stride_z = nx * ny;
    let mut cell_to_act = vec![u32::MAX; nx * ny * nz];
    let mut node_pos = Vec::with_capacity(n_act);
    let mut d_mass = Vec::with_capacity(n_act);
    for (k, &idx) in active_nodes.iter().enumerate() {
        cell_to_act[idx] = k as u32;
        let iz = idx / stride_z;
        let rem = idx - iz * stride_z;
        let iy = rem / stride_y;
        let ix = rem - iy * stride_y;
        node_pos.push([
            (ix as f64 * dx) as f32,
            (iy as f64 * dx) as f32,
            (iz as f64 * dx) as f32,
        ]);
        let m = grid_mass[idx].max(1e-12) as f32;
        d_mass.push([m, 0.0, 0.0, 0.0, m, 0.0, 0.0, 0.0, m]);
    }
    let mut edges = Vec::with_capacity(n_act * 3);
    let mut d_stiff = vec![0.0f32; n_act];
    for (k, &idx) in active_nodes.iter().enumerate() {
        let iz = idx / stride_z;
        let rem = idx - iz * stride_z;
        let iy = rem / stride_y;
        let ix = rem - iy * stride_y;
        for (cond, n_idx, dir) in [
            (ix + 1 < nx, idx + 1, [1.0f32, 0.0, 0.0]),
            (iy + 1 < ny, idx + stride_y, [0.0, 1.0, 0.0]),
            (iz + 1 < nz, idx + stride_z, [0.0, 0.0, 1.0]),
        ] {
            if cond {
                let nb = cell_to_act[n_idx];
                if nb != u32::MAX {
                    let (u, v) = if (k as u32) < nb {
                        (k as u32, nb)
                    } else {
                        (nb, k as u32)
                    };
                    let ku = node_stiff[u as usize].max(1e-6);
                    let kv = node_stiff[v as usize].max(1e-6);
                    // Harmonic mean preserves exact series conductance across heterogeneous interfaces.
                    let k_e = (2.0 * ku * kv / (ku + kv)).max(1e-6);
                    edges.push(kerf_oracle::GeodeSheafEdge {
                        src: u,
                        dst: v,
                        stiffness: k_e,
                        rest_len: dx as f32,
                        edge_dir: dir,
                        strain: 0.0,
                        edge_kind: kerf_oracle::GEODE_EDGE_ELASTIC,
                        iso_ratio: 1.0,
                    });
                    d_stiff[u as usize] += k_e;
                    d_stiff[v as usize] += k_e;
                }
            }
        }
    }
    edges.sort_by_key(|e| (e.src, e.dst));
    let mut d_phys = Vec::with_capacity(n_act);
    let mut stiff_ratio = Vec::with_capacity(n_act);
    for k in 0..n_act {
        let p = (d_mass[k][0] + d_stiff[k]).max(1e-12);
        d_phys.push([p, 0.0, 0.0, 0.0, p, 0.0, 0.0, 0.0, p]);
        stiff_ratio.push((d_stiff[k] / p).clamp(0.0, 1.0));
    }
    let g_phys = rhs
        .iter()
        .map(|r| [-r[0] as f32, -r[1] as f32, -r[2] as f32])
        .collect();
    (
        kerf_oracle::GeodeSheafGraph {
            num_nodes: n_act,
            fiber_kind: vec![kerf_oracle::GEODE_FIBER_DEFORMABLE; n_act],
            free_mask: vec![true; n_act],
            d_phys,
            d_mass: Some(d_mass),
            stiff_ratio,
            edges,
            rigid_pairs: None,
            d_rigid6: None,
            node_pos: Some(node_pos),
            nullspace_zero_mean: None,
        },
        g_phys,
    )
}

/// Separating domain wall contact + Coulomb tangential friction shared by explicit and implicit MPM.
#[inline]
pub(super) fn apply_domain_wall_velocity(
    ux: &mut f64,
    uy: &mut f64,
    uz: &mut f64,
    coord: [usize; 3],
    pad: usize,
    hi: [usize; 3],
    friction: f64,
) {
    let keep = 1.0 - friction;
    if (coord[0] <= pad && *ux < 0.0) || (coord[0] >= hi[0] && *ux > 0.0) {
        *ux = 0.0;
        *uy *= keep;
        *uz *= keep;
    }
    if (coord[1] <= pad && *uy < 0.0) || (coord[1] >= hi[1] && *uy > 0.0) {
        *uy = 0.0;
        *ux *= keep;
        *uz *= keep;
    }
    if (coord[2] <= pad && *uz < 0.0) || (coord[2] >= hi[2] && *uz > 0.0) {
        *uz = 0.0;
        *ux *= keep;
        *uy *= keep;
    }
}

/// Shared parallel G2P APIC/Narrow-Band-FLIP gather, advection, and constitutive plasticity update.
pub(super) fn g2p_and_update_particles(
    solver: &mut super::MpmSolver,
    dt: f64,
    pad: usize,
    hi: [usize; 3],
    prev_grid_vel: Option<(&[f64], &[f64], &[f64])>,
    flip_ratio: f64,
) {
    let [nx, ny, nz] = solver.config.dims;
    let dx = solver.config.voxel_size;
    let inv_dx = 1.0 / dx;
    let d_inv = 4.0 * inv_dx * inv_dx;
    let origin = solver.config.origin;
    let material = solver.config.material;
    let stride_y = nx;
    let stride_z = nx * ny;
    let (grid_vx, grid_vy, grid_vz) = (&solver.grid_vx, &solver.grid_vy, &solver.grid_vz);
    let min_pos = [0, 1, 2].map(|k| origin[k] + (pad as f64 + 0.5) * dx);
    let max_pos = [0, 1, 2].map(|k| origin[k] + (hi[k] as f64 - 0.5) * dx);

    solver.particles.par_iter_mut().for_each(|p| {
        let gx = (p.pos[0] - origin[0]) * inv_dx;
        let gy = (p.pos[1] - origin[1]) * inv_dx;
        let gz = (p.pos[2] - origin[2]) * inv_dx;
        let (bx, by, bz) = (
            (gx - 0.5).floor() as isize,
            (gy - 0.5).floor() as isize,
            (gz - 0.5).floor() as isize,
        );
        let (fx, fy, fz) = (gx - bx as f64, gy - by as f64, gz - bz as f64);
        let (wx, wy, wz) = (
            bspline_weights(fx),
            bspline_weights(fy),
            bspline_weights(fz),
        );
        let (mut v_pic, mut v_prev_pic, mut new_c) = ([0.0; 3], [0.0; 3], super::ZERO3);
        for (dz, &wzk) in wz.iter().enumerate() {
            let iz = bz + dz as isize;
            if iz < 0 || iz >= nz as isize {
                continue;
            }
            let dpos_z = (dz as f64 - fz) * dx;
            let base_z = iz as usize * stride_z;
            for (dy, &wyj) in wy.iter().enumerate() {
                let iy = by + dy as isize;
                if iy < 0 || iy >= ny as isize {
                    continue;
                }
                let dpos_y = (dy as f64 - fy) * dx;
                let w_yz = wyj * wzk;
                let base_yz = base_z + iy as usize * stride_y;
                for (dx_i, &wxi) in wx.iter().enumerate() {
                    let ix = bx + dx_i as isize;
                    if ix < 0 || ix >= nx as isize {
                        continue;
                    }
                    let w = wxi * w_yz;
                    if w <= 0.0 {
                        continue;
                    }
                    let dpos_x = (dx_i as f64 - fx) * dx;
                    let idx = base_yz + ix as usize;
                    let gv = [grid_vx[idx], grid_vy[idx], grid_vz[idx]];
                    for a in 0..3 {
                        v_pic[a] += w * gv[a];
                    }
                    if let Some((pvx, pvy, pvz)) = prev_grid_vel {
                        v_prev_pic[0] += w * pvx[idx];
                        v_prev_pic[1] += w * pvy[idx];
                        v_prev_pic[2] += w * pvz[idx];
                    }
                    let s = w * d_inv;
                    for r in 0..3 {
                        new_c[r][0] += s * gv[r] * dpos_x;
                        new_c[r][1] += s * gv[r] * dpos_y;
                        new_c[r][2] += s * gv[r] * dpos_z;
                    }
                }
            }
        }
        p.vel = if prev_grid_vel.is_some() && flip_ratio > 0.0 {
            let wall_dist = (0..3)
                .map(|k| (p.pos[k] - min_pos[k]).min(max_pos[k] - p.pos[k]))
                .fold(f64::INFINITY, f64::min);
            let alpha = flip_ratio * (wall_dist / dx).clamp(0.0, 1.0);
            [0, 1, 2]
                .map(|k| (1.0 - alpha) * v_pic[k] + alpha * (p.vel[k] + v_pic[k] - v_prev_pic[k]))
        } else {
            v_pic
        };
        p.c = new_c;
        for k in 0..3 {
            let next_x = p.pos[k] + dt * v_pic[k];
            if next_x < min_pos[k] {
                p.pos[k] = min_pos[k];
                if p.vel[k] < 0.0 {
                    p.vel[k] = 0.0;
                }
            } else if next_x > max_pos[k] {
                p.pos[k] = max_pos[k];
                if p.vel[k] > 0.0 {
                    p.vel[k] = 0.0;
                }
            } else {
                p.pos[k] = next_x;
            }
        }
        update_particle_constitutive(p, material, new_c, dt);
    });
}

#[inline]
fn update_particle_constitutive(
    p: &mut super::MpmParticle,
    material: super::MpmMaterial,
    new_c: super::M3,
    dt: f64,
) {
    match material {
        super::MpmMaterial::Liquid { .. } => {
            let tr_c = new_c[0][0] + new_c[1][1] + new_c[2][2];
            p.jp = (p.jp * (1.0 + dt * tr_c)).clamp(0.25, 4.0);
        }
        super::MpmMaterial::NeoHookean { .. } => {
            p.f = super::mul33(super::add_id_scaled(new_c, dt), p.f);
            let j = super::det33(p.f);
            if !j.is_finite() || j < 0.15 {
                let (u, mut s, v) = super::svd33(p.f);
                for sv in &mut s {
                    *sv = sv.clamp(0.55, 2.5);
                }
                p.f = super::reconstruct_svd(u, s, v);
            }
        }
        super::MpmMaterial::Snow {
            critical_compression,
            critical_stretch,
            ..
        } => {
            let f_trial = super::mul33(super::add_id_scaled(new_c, dt), p.f);
            let (u, s, v) = super::svd33(f_trial);
            let lo = (1.0 - critical_compression.clamp(1e-3, 0.45)).max(0.2);
            let hi = 1.0 + critical_stretch.clamp(1e-3, 0.5);
            let (mut clamped, mut ratio) = ([0.0; 3], 1.0);
            for k in 0..3 {
                let sk = s[k].max(1e-5);
                clamped[k] = sk.clamp(lo, hi);
                ratio *= sk / clamped[k];
            }
            p.f = super::reconstruct_svd(u, clamped, v);
            p.jp = (p.jp * ratio).clamp(0.1, 20.0);
        }
    }
}
