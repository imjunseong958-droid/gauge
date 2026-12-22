//! A volume's light as a problem of numbers, and what is made of its answer, whoever solves it.

use super::sweep::{build_rc3d_direction_levels, trace_segment_3d_rgb, Rc3dEnv, Rc3dField};
use super::{
    diffusion_system, normalize3_f64, transport_corrected_params, SparseSpdScalarSystem,
    VolumetricGridInput, VolumetricRcDsaConfig, VolumetricRcDsaResult,
};
use rayon::prelude::*;

/// The light many scatterings leave in a grid, as a problem of numbers: `J = T J + j0`, where `T`
/// is a sweep of the cascades with no light but what `J` scatters, and `j0` one of the rest.
#[derive(Clone, Debug)]
pub struct VolumetricLightProblem<'a> {
    /// Its cells each way, a multiple of 4.
    pub dims: [usize; 3],
    /// A cell's side.
    pub h: f64,
    /// Of each cell, how much light it stops, corrected for how forward it scatters.
    pub sigma: &'a [f64],
    /// Of what it stops, how much goes on, by channel.
    pub albedo: [f64; 3],
    /// Each cell's own light and what of the key light it scatters.
    pub source: &'a [[f64; 3]],
    pub sky: [f64; 3],
    pub ground: [f64; 3],
    pub clumping: Option<&'a [f32]>,
    /// How much gets through each cell's faces at -x, +x, -y, +y, -z and +z.
    pub faces: Option<&'a [[f32; 6]]>,
    /// 8, then 32, then 128 directions, four of each in one of those before.
    pub directions: [Vec<[f64; 3]>; 3],
    pub bilinear_fix: bool,
    pub tol: f64,
    pub max_sweeps: usize,
    /// Diffusion of each channel, close to what many scatterings do: a preconditioner.
    pub diffusion: [VolumetricStencil; 3],
}

/// A diffusion on a grid's cells: `diagonal` times a cell's value less, for each neighbour, what
/// couples the two times the neighbour's.
#[derive(Clone, Debug)]
pub struct VolumetricStencil {
    pub diagonal: Vec<f64>,
    /// What couples each cell to the next along x, y and z.
    pub coupling: [Vec<f64>; 3],
}

impl VolumetricStencil {
    fn of(system: &SparseSpdScalarSystem) -> Self {
        let mut coupling = [0; 3].map(|_| vec![0.0; system.n]);
        for &(u, _, weight, _, way) in &system.edges {
            let axis = usize::from(way[1] > 0.5) + 2 * usize::from(way[2] > 0.5);
            coupling[axis][u as usize] = weight;
        }
        Self {
            diagonal: system.diag.clone(),
            coupling,
        }
    }
}

/// What a [`VolumetricLightSolver`] answers.
#[derive(Clone, Debug)]
pub struct VolumetricLightSolution {
    /// The mean light of each cell, after a last sweep from what of the answer is not below 0.
    pub fluence_rgb: Vec<[f32; 3]>,
    pub sweeps: usize,
    pub rel_res: f64,
}

/// Something other than this crate that solves a [`VolumetricLightProblem`], as a GPU.
pub trait VolumetricLightSolver: Sync {
    /// The most cells a grid may have each way.
    fn widest(&self) -> usize;
    fn solve(&self, problem: &VolumetricLightProblem<'_>) -> Option<VolumetricLightSolution>;
}

/// [`solve_volumetric_rc_dsa_grid_clumped`] solved `on` something else. Diffusion there is the same
/// each way, not weighed by the light's first moments: it only speeds the solve up.
pub fn solve_volumetric_rc_dsa_grid_on(
    input: &VolumetricGridInput<'_>,
    cfg: &VolumetricRcDsaConfig,
    on: &dyn VolumetricLightSolver,
) -> Option<VolumetricRcDsaResult> {
    let posed = PosedVolume::of(input, cfg)?;
    let field = posed.field(input, &[]);
    let barriers = input.walls_that_fit().map(|w| w.barriers(input.dims));
    let system = |channel: usize| {
        let albedo = posed.albedo_tr[channel];
        VolumetricStencil::of(&diffusion_system(&field, albedo, None, barriers.as_deref()))
    };
    let solution = on.solve(&VolumetricLightProblem {
        dims: input.dims,
        h: posed.h,
        sigma: &posed.sigma_tr,
        albedo: posed.albedo_tr,
        source: &posed.q_ext,
        sky: posed.env.sky,
        ground: posed.env.ground,
        clumping: field.clumping,
        faces: field.walls,
        directions: build_rc3d_direction_levels(),
        bilinear_fix: cfg.bilinear_fix,
        tol: cfg.tol,
        max_sweeps: cfg.max_sweeps.max(2),
        diffusion: [system(0), system(1), system(2)],
    })?;
    if solution.fluence_rgb.len() != posed.sigma_tr.len() {
        return None;
    }
    let light = |cell: usize| solution.fluence_rgb[cell].map(f64::from);
    Some(posed.lit(input, light, solution.sweeps, solution.rel_res, false))
}

/// A grid's volume as light is solved in it.
pub(super) struct PosedVolume {
    pub(super) h: f64,
    albedo: [f64; 3],
    pub(super) albedo_tr: [f64; 3],
    pub(super) sigma_tr: Vec<f64>,
    /// Each cell's own light and what of the key light it scatters.
    pub(super) q_ext: Vec<[f64; 3]>,
    pub(super) env: Rc3dEnv,
}

impl PosedVolume {
    pub(super) fn of(input: &VolumetricGridInput<'_>, cfg: &VolumetricRcDsaConfig) -> Option<Self> {
        let [nx, ny, nz] = input.dims;
        let n = nx * ny * nz;
        if n == 0 || input.sigma_t.len() != n || input.emission_rgb.len() != n {
            return None;
        }
        let h = f64::from(input.voxel_size.max(1e-6));
        let albedo = [0, 1, 2].map(|c| f64::from(cfg.smoke_albedo[c].clamp(0.0, 1.0)));
        let g_aniso = f64::from(cfg.phase_g.clamp(-0.95, 0.95));
        let (tr_scale, albedo_tr) = transport_corrected_params(albedo, g_aniso);
        let mut posed = Self {
            h,
            albedo,
            albedo_tr,
            sigma_tr: input.sigma_t.iter().map(|&st| st * tr_scale).collect(),
            q_ext: Vec::new(),
            env: Rc3dEnv {
                sky: [0, 1, 2].map(|c| f64::from(cfg.sky_ambient[c].max(0.0))),
                ground: [0, 1, 2].map(|c| f64::from(cfg.ground_ambient[c].max(0.0))),
            },
        };
        let l_dir = normalize3_f64([0, 1, 2].map(|c| f64::from(cfg.light_dir[c])));
        let key_iso = [0, 1, 2]
            .map(|c| f64::from(cfg.light_radiance[c].max(0.0)) / (4.0 * std::f64::consts::PI));
        let has_key = key_iso[0] + key_iso[1] + key_iso[2] > 1e-12;
        let max_reach = ((nx * nx + ny * ny + nz * nz) as f64).sqrt() + 2.0;
        let walls = input.walls_that_fit();
        let sigma_tr = &posed.sigma_tr;
        let shadow_field = Rc3dField {
            walls: None, // Its own way in the walls, not the cells', is `VolumetricWalls::key`.
            ..posed.field(input, &[])
        };
        let q_ext = (0..n)
            .into_par_iter()
            .map(|id| {
                let mut q = input.emission_rgb[id];
                if has_key && sigma_tr[id] > 1e-12 {
                    let p0 = [
                        (id % nx) as f64 + 0.5,
                        ((id / nx) % ny) as f64 + 0.5,
                        (id / (nx * ny)) as f64 + 0.5,
                    ];
                    let p1 = [0, 1, 2].map(|a| p0[a] + max_reach * l_dir[a]);
                    let (_, trans, _) = trace_segment_3d_rgb(&shadow_field, p0, p1, false);
                    let trans = trans * walls.map_or(1.0, |w| f64::from(w.key[id]));
                    for c in 0..3 {
                        q[c] += sigma_tr[id] * albedo_tr[c] * key_iso[c] * trans;
                    }
                }
                q
            })
            .collect();
        posed.q_ext = q_ext;
        Some(posed)
    }

    pub(super) fn field<'a>(
        &'a self,
        input: &VolumetricGridInput<'a>,
        total_src: &'a [[f64; 3]],
    ) -> Rc3dField<'a> {
        Rc3dField {
            dims: input.dims,
            h: self.h,
            sigma_t: &self.sigma_tr,
            clumping: input
                .clumping_beta
                .filter(|b| b.len() == self.sigma_tr.len()),
            walls: input.walls_that_fit().map(|w| w.faces.as_slice()),
            total_src,
        }
    }

    /// The volume with `light` in it, a cell at a time.
    pub(super) fn lit(
        &self,
        input: &VolumetricGridInput<'_>,
        light: impl Fn(usize) -> [f64; 3],
        sweeps: usize,
        rel_res: f64,
        accelerator_used: bool,
    ) -> VolumetricRcDsaResult {
        let n = self.sigma_tr.len();
        let mut fluence_rgb = Vec::with_capacity(n);
        let mut radiative_heat_source = Vec::with_capacity(n);
        let four_pi = 4.0 * std::f64::consts::PI;
        for i in 0..n {
            let j = light(i).map(|v| v.max(0.0));
            fluence_rgb.push(j.map(|v| v as f32));
            let [r, g, b] = [0, 1, 2].map(|c| {
                input.sigma_t[i] * (1.0 - self.albedo[c]) * j[c] - input.emission_rgb[i][c]
            });
            radiative_heat_source.push((four_pi * ((r + g + b) / 3.0)) as f32);
        }
        VolumetricRcDsaResult {
            dims: input.dims,
            origin: input.origin,
            voxel_size: input.voxel_size,
            fluence_rgb,
            radiative_heat_source,
            sweeps,
            rel_res,
            accelerator_used,
            walls: input.walls_that_fit().cloned(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::solve_volumetric_rc_dsa_clumped;
    use super::*;
    use kerf_geom::vdb::SparseVolume;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Takes wide grids and has nothing to say of them.
    struct Speechless(AtomicUsize);

    impl VolumetricLightSolver for Speechless {
        fn widest(&self) -> usize {
            50
        }

        fn solve(&self, problem: &VolumetricLightProblem<'_>) -> Option<VolumetricLightSolution> {
            self.0.store(problem.dims[0], Ordering::Relaxed);
            None
        }
    }

    #[test]
    fn where_another_solver_has_nothing_to_say_this_one_answers_on_its_own_grid() {
        let dense = vec![2.0f32; 16 * 8 * 8];
        let smoke = SparseVolume::from_dense([16, 8, 8], 0.1, [0.0; 3], &dense, 0.0, 1e-3);
        let cfg = VolumetricRcDsaConfig {
            max_grid_dim: 64,
            max_sweeps: 3,
            ..VolumetricRcDsaConfig::default()
        };
        let other = Speechless(AtomicUsize::new(0));
        let lit =
            solve_volumetric_rc_dsa_clumped(&smoke, None, None, None, &cfg, None, Some(&other));
        assert_eq!(other.0.load(Ordering::Relaxed), 48);
        assert_eq!(lit.dims, [32, 16, 16]);
        assert!(lit.sample_fluence_trilinear([0.8, 0.4, 0.4])[1] > 0.0);
    }
}
