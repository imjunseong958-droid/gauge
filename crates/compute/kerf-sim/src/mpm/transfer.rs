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
/// matrix-free Implicit CG (`iMPM`) SPD preconditioning.
pub(super) fn build_impm_geode_graph(
    dims: [usize; 3],
    dx: f64,
    active_nodes: &[usize],
    grid_mass: &[f64],
    avg_mod: f32,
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
                    edges.push(kerf_oracle::GeodeSheafEdge {
                        src: u,
                        dst: v,
                        stiffness: avg_mod,
                        rest_len: dx as f32,
                        edge_dir: dir,
                        strain: 0.0,
                        edge_kind: kerf_oracle::GEODE_EDGE_ELASTIC,
                    });
                    d_stiff[u as usize] += avg_mod;
                    d_stiff[v as usize] += avg_mod;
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
            node_pos: Some(node_pos),
            nullspace_zero_mean: None,
        },
        g_phys,
    )
}
