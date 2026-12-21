//! Two-way Radiation-Hydrodynamics (RHD) thermal heating and Track 19 non-exponential optical
//! clumping coupling for [`FluidGrid`].

use super::{cidx, FluidGrid};

impl FluidGrid {
    /// Two-way Radiation-Hydrodynamics (RHD) thermal feedback: deposit net radiative heating rate
    /// $-\nabla\cdot\mathbf{F}_{\text{rad}} = 4\pi(\sigma_a J - Q)$ from a solved
    /// [`crate::accel::VolumetricRcDsaResult`] into `self.temperature` so sunlit smoke / hot plumes
    /// drive buoyant convection. Returns total Kelvin-volume heat deposited.
    pub fn apply_radiative_heating(
        &mut self,
        rad: &crate::accel::VolumetricRcDsaResult,
        dt: f32,
        heat_capacity: f32,
    ) -> f32 {
        if rad.radiative_heat_source.is_empty() || dt <= 0.0 || heat_capacity <= 1e-6 {
            return 0.0;
        }
        let h = self.cfg.voxel_size;
        let origin = self.cfg.origin;
        let t_min = (self.cfg.ambient_temp * 0.5).max(100.0);
        let scale = dt / heat_capacity;
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let mut deposited = 0.0f64;
        for k in 0..nz {
            let wz = origin[2] + (k as f32 + 0.5) * h;
            for j in 0..ny {
                let wy = origin[1] + (j as f32 + 0.5) * h;
                for i in 0..nx {
                    let id = cidx(i, j, k, nx, ny);
                    let wx = origin[0] + (i as f32 + 0.5) * h;
                    let q_rad = rad.sample_heat_source_trilinear([wx, wy, wz]);
                    if q_rad.is_finite() && q_rad.abs() > 1e-9 {
                        let before = self.temperature[id];
                        let after = (before + q_rad * scale).clamp(t_min, 6000.0);
                        self.temperature[id] = after;
                        deposited += f64::from(after - before);
                    }
                }
            }
        }
        deposited as f32
    }

    /// Access the Track 19 non-exponential optical clumping parameter $\beta \in [0, 2]$ predicted
    /// by the active Metriplectic SGS closure (`GEODE 0003`), if present.
    pub fn optical_clumping_field(&self) -> Option<&[f32]> {
        self.closure_state
            .as_deref()
            .and_then(|st| st.optical_clumping_field())
    }

    /// Resample the coarse-brick Track 19 optical clumping field $\beta(\mathbf{x})$ onto an
    /// arbitrary radiative grid `(dims, origin, voxel_size)` for
    /// [`crate::accel::solve_volumetric_rc_dsa_grid_clumped`].
    pub fn sample_clumping_beta_grid(
        &self,
        dims: [usize; 3],
        origin: [f32; 3],
        voxel_size: f32,
    ) -> Option<Vec<f32>> {
        let beta_bricks = self.optical_clumping_field()?;
        let b = super::brick_precond::adaptive_brick_dim([self.nx, self.ny, self.nz]).max(1);
        let bx = self.nx.div_ceil(b).max(1);
        let by = self.ny.div_ceil(b).max(1);
        let bz = self.nz.div_ceil(b).max(1);
        if beta_bricks.len() != bx * by * bz {
            return None;
        }
        let brick_w = (self.cfg.voxel_size * b as f32).max(1e-5);
        let [gx, gy, gz] = dims;
        let mut out = vec![0.0f32; gx * gy * gz];
        for k in 0..gz {
            let wz = origin[2] + (k as f32 + 0.5) * voxel_size;
            let bk = (((wz - self.cfg.origin[2]) / brick_w).floor() as isize)
                .clamp(0, bz as isize - 1) as usize;
            for j in 0..gy {
                let wy = origin[1] + (j as f32 + 0.5) * voxel_size;
                let bj = (((wy - self.cfg.origin[1]) / brick_w).floor() as isize)
                    .clamp(0, by as isize - 1) as usize;
                for i in 0..gx {
                    let wx = origin[0] + (i as f32 + 0.5) * voxel_size;
                    let bi = (((wx - self.cfg.origin[0]) / brick_w).floor() as isize)
                        .clamp(0, bx as isize - 1) as usize;
                    out[(k * gy + j) * gx + i] =
                        beta_bricks[(bk * by + bj) * bx + bi].clamp(0.0, 2.0);
                }
            }
        }
        Some(out)
    }
}
