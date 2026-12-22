//! What stands in and around a volume, as light in it meets it: how much gets through each face of
//! each cell. The rays of the solve, the diffusion that speeds it up and whoever reads the light
//! between cells all go by the same faces, so none is lit through a wall.

/// The solid things in and around a volume, in its world.
#[derive(Clone, Copy)]
pub struct VolumetricSurroundings<'a> {
    /// How much light gets from one place to another, the volume itself aside: 0 through a wall.
    pub through: &'a (dyn Fn([f32; 3], [f32; 3]) -> f32 + Sync),
    /// How much of the key light gets to a place, the volume itself aside.
    pub key: &'a (dyn Fn([f32; 3]) -> f32 + Sync),
}

/// [`VolumetricSurroundings`] on a grid.
#[derive(Clone, Debug, Default)]
pub struct VolumetricWalls {
    /// How much gets through each cell's faces at -x, +x, -y, +y, -z and +z, those at the edge of
    /// the grid being all the way out.
    pub(super) faces: Vec<[f32; 6]>,
    /// How much of the key light gets to each cell.
    pub(super) key: Vec<f32>,
}

/// How far out of a grid light is looked for, in its widths.
const FAR: f32 = 64.0;

impl VolumetricWalls {
    /// The walls of `around` on a grid of `dims` cells `h` wide from `origin`.
    pub fn of(
        dims: [usize; 3],
        origin: [f32; 3],
        h: f32,
        around: &VolumetricSurroundings<'_>,
    ) -> Self {
        use rayon::prelude::*;
        let [nx, ny, nz] = dims;
        let wide = nx.max(ny).max(nz) as f32 * h;
        let center = |cell: [usize; 3]| [0, 1, 2].map(|a| origin[a] + (cell[a] as f32 + 0.5) * h);
        let key = (0..nx * ny * nz)
            .into_par_iter()
            .map(|id| (around.key)(center(cell_of(id, dims))).clamp(0.0, 1.0))
            .collect();
        // By rays from a quarter of a cell off its middle each way, so that an opening narrower
        // than a cell lets through its share.
        let open = |cell: [usize; 3], axis: usize, by: f32| -> f32 {
            let from = center(cell);
            let mut sum = 0.0;
            for corner in 0..4 {
                let mut a = from;
                a[(axis + 1) % 3] += if corner & 1 == 0 { -0.25 } else { 0.25 } * h;
                a[(axis + 2) % 3] += if corner & 2 == 0 { -0.25 } else { 0.25 } * h;
                let mut b = a;
                b[axis] += by;
                sum += (around.through)(a, b).clamp(0.0, 1.0);
            }
            0.25 * sum
        };
        let mut faces: Vec<[f32; 6]> = (0..nx * ny * nz)
            .into_par_iter()
            .map(|id| {
                let cell = cell_of(id, dims);
                let mut faces = [1.0; 6];
                for axis in 0..3 {
                    let last = cell[axis] + 1 == dims[axis];
                    faces[2 * axis + 1] = open(cell, axis, if last { FAR * wide } else { h });
                    if cell[axis] == 0 {
                        faces[2 * axis] = open(cell, axis, -FAR * wide);
                    }
                }
                faces
            })
            .collect();
        // Two cells share a face.
        for id in 0..faces.len() {
            for (axis, step) in [1, nx, nx * ny].into_iter().enumerate() {
                if cell_of(id, dims)[axis] > 0 {
                    faces[id][2 * axis] = faces[id - step][2 * axis + 1];
                }
            }
        }
        Self { faces, key }
    }

    /// The faces that keep any light back, as
    /// [`build_grid_cayley_dirac_3d`](super::SparseSpdScalarSystem::build_grid_cayley_dirac_3d)
    /// takes them: what does not get through a wall is taken by it.
    pub(super) fn barriers(&self, dims: [usize; 3]) -> Vec<(usize, usize, f64, f64)> {
        let mut barriers = Vec::new();
        for (id, faces) in self.faces.iter().enumerate() {
            let cell = cell_of(id, dims);
            for (axis, step) in [1, dims[0], dims[0] * dims[1]].into_iter().enumerate() {
                let through = f64::from(faces[2 * axis + 1]);
                if cell[axis] + 1 < dims[axis] && through < 1.0 {
                    barriers.push((id, id + step, 0.0, through));
                }
            }
        }
        barriers
    }

    /// How much gets from cell `from` to `to`, a cell off along each axis at most.
    pub(super) fn between(&self, from: [usize; 3], to: [usize; 3], dims: [usize; 3]) -> f32 {
        let (mut at, mut through) = (from, 1.0);
        for axis in 0..3 {
            if to[axis] != at[axis] {
                let id = (at[2] * dims[1] + at[1]) * dims[0] + at[0];
                through *= self.faces[id][2 * axis + usize::from(to[axis] > at[axis])];
                at[axis] = to[axis];
            }
        }
        through
    }
}

impl super::VolumetricRcDsaResult {
    /// `field` read trilinearly at `p`, from the cells no wall parts from the one `p` is in.
    pub(super) fn blend<const N: usize>(
        &self,
        p: [f32; 3],
        field: impl Fn(usize) -> [f32; N],
    ) -> [f32; N] {
        let Some((xs, ys, zs)) = self.trilinear_stencil(p) else {
            return [0.0; N];
        };
        let dims = self.dims;
        let nearest = |two: &[(usize, f32); 2]| two[usize::from(two[1].1 > two[0].1)].0;
        let home = [nearest(&xs), nearest(&ys), nearest(&zs)];
        let (mut out, mut all) = ([0.0f32; N], 0.0f32);
        for &(iz, wz) in &zs {
            for &(iy, wy) in &ys {
                for &(ix, wx) in &xs {
                    let mut w = wx * wy * wz;
                    if let Some(walls) = &self.walls {
                        w *= walls.between(home, [ix, iy, iz], dims);
                        all += w;
                    }
                    let v = field((iz * dims[1] + iy) * dims[0] + ix);
                    for (out, v) in out.iter_mut().zip(v) {
                        *out += w * v;
                    }
                }
            }
        }
        match self.walls {
            Some(_) => out.map(|value| value / all.max(1e-6)),
            None => out,
        }
    }
}

fn cell_of(id: usize, [nx, ny, _]: [usize; 3]) -> [usize; 3] {
    [id % nx, (id / nx) % ny, id / (nx * ny)]
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    /// Two rooms of thin smoke with a wall between them at x = 4, open where `door` says, one with
    /// a fire in it.
    fn rooms(door: impl Fn([f32; 3]) -> bool + Sync) -> VolumetricRcDsaResult {
        let dims = [8, 8, 8];
        let sigma_t = vec![0.4; 512];
        let mut emission = vec![[0.0; 3]; 512];
        emission[(4 * 8 + 4) * 8 + 1] = [50.0; 3];
        let through = |a: [f32; 3], b: [f32; 3]| {
            let crosses = (a[0] < 4.0) != (b[0] < 4.0);
            f32::from(u8::from(!crosses || door(a)))
        };
        let around = VolumetricSurroundings {
            through: &through,
            key: &|_| 1.0,
        };
        let walls = VolumetricWalls::of(dims, [0.0; 3], 1.0, &around);
        let cfg = VolumetricRcDsaConfig {
            smoke_albedo: [0.95; 3],
            phase_g: 0.0,
            light_radiance: [0.0; 3],
            sky_ambient: [0.0; 3],
            ground_ambient: [0.0; 3],
            tol: 1e-5,
            max_sweeps: 40,
            ..VolumetricRcDsaConfig::default()
        };
        solve_volumetric_rc_dsa_grid_clumped(
            &VolumetricGridInput {
                dims,
                origin: [0.0; 3],
                voxel_size: 1.0,
                sigma_t: &sigma_t,
                emission_rgb: &emission,
                clumping_beta: None,
                walls: Some(&walls),
            },
            &cfg,
            None,
        )
    }

    fn lit(result: &VolumetricRcDsaResult, columns: std::ops::Range<usize>) -> f32 {
        let of = |id: &usize| columns.contains(&(id % 8));
        (0..512)
            .filter(of)
            .map(|id| result.fluence_rgb[id][0])
            .sum()
    }

    #[test]
    fn no_light_gets_through_a_wall_and_some_through_a_door() {
        let shut = rooms(|_| false);
        assert_eq!(lit(&shut, 4..8), 0.0);
        let here = lit(&shut, 0..4);
        assert!(here > 1.0 && shut.rel_res < 1e-4, "{here} {}", shut.rel_res);
        // Nor where it is read between the cells on either side of it.
        assert_eq!(shut.sample_fluence_trilinear([4.05, 4.5, 4.5]), [0.0; 3]);
        assert!(shut.sample_fluence_trilinear([3.95, 4.5, 4.5])[0] > 0.0);

        let door = rooms(|at| (3.0..5.0).contains(&at[1]) && at[2] > 3.0 && at[2] < 5.0);
        let none = rooms(|_| true);
        let (by_door, free) = (lit(&door, 4..8), lit(&none, 4..8));
        assert!(0.0 < by_door && by_door < 0.5 * free, "{by_door} of {free}");
        // The room gives up through the door what the other gets.
        assert!(lit(&door, 0..4) > here);
        assert!(door.sweeps <= 12 && door.rel_res < 1e-4, "{}", door.sweeps);
    }
}
