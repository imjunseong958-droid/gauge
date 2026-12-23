//! Two-way Radiation-Hydrodynamics (RHD) thermal heating and Track 19 non-exponential optical
//! clumping coupling for [`FluidGrid`].

use super::{cidx, FluidGrid};

impl FluidGrid {
    /// Two-way Radiation-Hydrodynamics (RHD) thermal feedback: deposit net radiative heating rate
    /// $-\nabla\cdot\mathbf{F}_{\text{rad}} = 4\pi(\sigma_a J - Q)$ from a solved
    /// [`crate::accel::VolumetricRcDsaResult`] into `self.temperature` so sunlit smoke / hot plumes
    /// drive buoyant convection.
    ///
    /// Uses Fleck–Cummings semi-implicit thermal linearization on radiative cooling ($q_{\text{rad}} < 0$),
    /// $\Delta T = \frac{(\Delta t / C_v) q_{\text{rad}}}{1 + 4 \Delta t |q_{\text{rad}}| / (C_v T)}$,
    /// preserving the exact explicit small-$\Delta t$ limit while guaranteeing unconditional
    /// positivity and no stiff overshoot in optically thick incandescent fire.
    /// Returns total Kelvin-volume heat deposited.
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
                        let dq = q_rad * scale;
                        let delta = if dq < 0.0 {
                            let t_ref = before.max(t_min);
                            dq / (1.0 + 4.0 * (-dq) / t_ref)
                        } else {
                            dq
                        };
                        let after = (before + delta).clamp(t_min, 6000.0);
                        self.temperature[id] = after;
                        deposited += f64::from(after - before);
                    }
                }
            }
        }
        deposited as f32
    }

    /// Access the non-exponential optical clumping parameter $\beta \in [0, 2]$ predicted
    /// by the active Metriplectic SGS closure (`GEODE 0006`), if present.
    pub fn optical_clumping_field(&self) -> Option<&[f32]> {
        self.closure_state
            .as_deref()
            .and_then(|st| st.optical_clumping_field())
    }

    /// Sample the coarse-brick Track 19 optical clumping parameter $\beta(\mathbf{x}) \in [0, 2]$
    /// at a world-space coordinate `p` (returns `0.0` if no SGS clumping field is active).
    #[inline]
    pub fn sample_clumping_beta_world(&self, p: [f32; 3]) -> f32 {
        let Some(beta_bricks) = self.optical_clumping_field() else {
            return 0.0;
        };
        let b = super::brick_precond::adaptive_brick_dim([self.nx, self.ny, self.nz]).max(1);
        let bx = self.nx.div_ceil(b).max(1);
        let by = self.ny.div_ceil(b).max(1);
        let bz = self.nz.div_ceil(b).max(1);
        if beta_bricks.len() != bx * by * bz {
            return 0.0;
        }
        let brick_w = (self.cfg.voxel_size * b as f32).max(1e-5);
        let bi = (((p[0] - self.cfg.origin[0]) / brick_w).floor() as isize)
            .clamp(0, bx as isize - 1) as usize;
        let bj = (((p[1] - self.cfg.origin[1]) / brick_w).floor() as isize)
            .clamp(0, by as isize - 1) as usize;
        let bk = (((p[2] - self.cfg.origin[2]) / brick_w).floor() as isize)
            .clamp(0, bz as isize - 1) as usize;
        beta_bricks[(bk * by + bj) * bx + bi].clamp(0.0, 2.0)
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
        let [gx, gy, gz] = dims;
        let mut out = vec![0.0f32; gx * gy * gz];
        for k in 0..gz {
            let wz = origin[2] + (k as f32 + 0.5) * voxel_size;
            for j in 0..gy {
                let wy = origin[1] + (j as f32 + 0.5) * voxel_size;
                for i in 0..gx {
                    let wx = origin[0] + (i as f32 + 0.5) * voxel_size;
                    out[(k * gy + j) * gx + i] = self.sample_clumping_beta_world([wx, wy, wz]);
                }
            }
        }
        Some(out)
    }
}

/// Galilean-invariant, momentum-conserving Mori–Zwanzig internal-state closure over coarse 3D
/// fluid velocity bricks when a pure `GEODE 0006` accelerator supplies `mz.*` without legacy SGS.
pub(super) fn apply_mz_brick_closure(
    u_bricks: &mut [[f32; 3]],
    edges: &[(u32, u32, [f32; 3], f32)],
    dt: f32,
    accel: &dyn crate::accel::PhysicsAccelerator,
    state: &mut Option<Box<dyn crate::accel::SubgridClosureState>>,
) -> Option<crate::accel::SubgridClosureReport> {
    let (sd, id) = accel.mori_zwanzig_dims()?;
    let nb = u_bricks.len();
    if nb == 0 || id == 0 || (sd != 1 && sd != 3) {
        return None;
    }
    let edges_uv: Vec<(u32, u32)> = edges.iter().map(|&(a, b_id, _, _)| (a, b_id)).collect();
    let inv_nb = 1.0 / (nb as f64);
    let mut mean = [0.0f64; 3];
    for u_b in u_bricks.iter() {
        for a in 0..3 {
            mean[a] += f64::from(u_b[a]) * inv_nb;
        }
    }
    let (axes, z_stride) = (if sd == 3 { 1 } else { 3 }, nb * id);
    let mut z_buf = vec![0.0f64; axes * z_stride];
    if let Some(st) = state.as_mut().and_then(|s| s.internal_state_mut()) {
        for (dst, &src) in z_buf.iter_mut().zip(st.iter()) {
            *dst = f64::from(src);
        }
    }
    let (mut sgs_before, mut sgs_after) = (0.0f64, 0.0f64);
    for ax in 0..axes {
        let mut p_c = vec![0.0f64; nb * sd];
        for i in 0..nb {
            for d in 0..sd {
                p_c[i * sd + d] = f64::from(u_bricks[i][ax + d]) - mean[ax + d];
            }
        }
        let ke_before = 0.5 * p_c.iter().map(|v| v * v).sum::<f64>();
        let z_sl = &mut z_buf[ax * z_stride..(ax + 1) * z_stride];
        let rep = accel.apply_mori_zwanzig_closure(&mut p_c, z_sl, &edges_uv, f64::from(dt))?;
        let ke_after = 0.5 * p_c.iter().map(|v| v * v).sum::<f64>();
        let tot_before = ke_before + rep.internal_energy_before;
        let tot_after = ke_after + rep.internal_energy_after;
        if !rep.verify_passivity(1e-5)
            || !ke_after.is_finite()
            || tot_after > tot_before + 1e-4 * tot_before.max(1.0)
        {
            return None;
        }
        sgs_before += rep.internal_energy_before;
        sgs_after += rep.internal_energy_after;
        let mut fmean = [0.0f64; 3];
        for i in 0..nb {
            for d in 0..sd {
                fmean[d] += p_c[i * sd + d] * inv_nb;
            }
        }
        for i in 0..nb {
            for d in 0..sd {
                u_bricks[i][ax + d] = (mean[ax + d] + p_c[i * sd + d] - fmean[d]) as f32;
            }
        }
    }
    if let Some(st) = state.as_mut().and_then(|s| s.internal_state_mut()) {
        for (dst, &src) in st.iter_mut().zip(z_buf.iter()) {
            *dst = src as f32;
        }
    }
    Some(crate::accel::SubgridClosureReport {
        sgs_energy_before: sgs_before as f32,
        sgs_energy_after: sgs_after as f32,
        ..crate::accel::SubgridClosureReport::default()
    })
}

#[cfg(test)]
mod tests {
    use super::super::{FluidConfig, FluidGrid};
    use crate::accel::VolumetricRcDsaResult;

    #[test]
    fn fleck_cummings_semi_implicit_cooling_prevents_stiff_undershoot() {
        let mut fluid = FluidGrid::new(FluidConfig {
            dims: [4, 4, 4],
            voxel_size: 0.25,
            origin: [0.0; 3],
            ambient_temp: 300.0,
            ..FluidConfig::default()
        })
        .unwrap();
        fluid.temperature.fill(2000.0);
        // Extreme stiff blackbody cooling rate (-1e6 K/s): explicit Euler would hit t_min in 1 step.
        let rad = VolumetricRcDsaResult {
            dims: [4, 4, 4],
            origin: [0.0; 3],
            voxel_size: 0.25,
            fluence_rgb: vec![[0.0; 3]; 64],
            radiative_heat_source: vec![-1.0e6; 64],
            sweeps: 1,
            rel_res: 0.0,
            accelerator_used: false,
            walls: None,
        };
        let deposited = fluid.apply_radiative_heating(&rad, 0.05, 1.0);
        assert!(deposited < 0.0, "cooling must remove thermal energy");
        for &t in &fluid.temperature {
            // Fleck-Cummings strictly bounds cooling per step to < 25% of T (T_new > 1500 K).
            assert!(
                t > 1500.0 && t < 1600.0,
                "Fleck-Cummings must damp stiff cooling without overshoot: got T={t}"
            );
        }
    }
}
