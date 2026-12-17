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
