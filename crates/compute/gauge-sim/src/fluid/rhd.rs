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
    if let Some(st) = state.as_ref().and_then(|s| s.internal_state()) {
        for (dst, &src) in z_buf.iter_mut().zip(st.iter()) {
            if !src.is_finite() {
                return None;
            }
            *dst = f64::from(src);
        }
    }
    // Stage updates into an atomic candidate buffer so any passivity violation on any axis
    // rolls back cleanly to ZeroModel with zero partial mutation to `u_bricks` or `state`.
    let mut u_cand = u_bricks.to_vec();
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
        let z_before_sq: f64 = z_sl.iter().map(|v| v * v).sum();
        let rep = accel.apply_mori_zwanzig_closure(&mut p_c, z_sl, &edges_uv, f64::from(dt))?;
        if !p_c.iter().all(|v| v.is_finite())
            || !z_sl.iter().all(|v| v.is_finite())
            || !(rep.internal_energy_before.is_finite() && rep.internal_energy_before >= 0.0)
            || !(rep.internal_energy_after.is_finite() && rep.internal_energy_after >= 0.0)
            || (z_before_sq == 0.0 && rep.internal_energy_before > 1e-12)
        {
            return None;
        }
        let ke_after = 0.5 * p_c.iter().map(|v| v * v).sum::<f64>();
        let tot_before = ke_before + rep.internal_energy_before;
        let tot_after = ke_after + rep.internal_energy_after;
        let tol_h = 1e-10 * tot_before.max(1.0);
        if !ke_after.is_finite()
            || !tot_before.is_finite()
            || !tot_after.is_finite()
            || !rep.verify_passivity(tol_h)
            || (tot_after - tot_before) > tol_h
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
                let val = (mean[ax + d] + p_c[i * sd + d] - fmean[d]) as f32;
                if !val.is_finite() {
                    return None;
                }
                u_cand[i][ax + d] = val;
            }
        }
    }
    u_bricks.copy_from_slice(&u_cand);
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

    #[test]
    fn gate7_mori_zwanzig_passivity_guard_rolls_back_non_passive_and_corrupt_closures() {
        use crate::accel::{
            MoriZwanzigClosureReport, PhysicsAccelerator, SolverBackendKind, SolverDescriptor,
            SubgridClosureState,
        };
        use std::any::Any;

        #[derive(Clone, Debug)]
        struct TestMzState(Vec<f32>);
        impl SubgridClosureState for TestMzState {
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
            fn reset(&mut self) {
                self.0.fill(0.0);
            }
            fn total_subgrid_energy(&self) -> f32 {
                0.0
            }
            fn internal_state(&self) -> Option<&[f32]> {
                Some(&self.0)
            }
            fn internal_state_mut(&mut self) -> Option<&mut [f32]> {
                Some(&mut self.0)
            }
            fn clone_box(&self) -> Box<dyn SubgridClosureState> {
                Box::new(self.clone())
            }
        }

        #[derive(Clone, Copy)]
        enum BadMzMode {
            TinyEnergyInjectionLyingPassive,
            NegativeInternalEnergy,
            NonFiniteInternalState,
            FabricatedInitialEnergy,
        }
        struct AdversarialMz(BadMzMode);
        impl PhysicsAccelerator for AdversarialMz {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: "test.mz.adversarial".to_owned(),
                    name: "Adversarial MZ".to_owned(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0006".to_owned(),
                }
            }
            fn is_quantized(&self) -> bool {
                true
            }
            fn mori_zwanzig_dims(&self) -> Option<(usize, usize)> {
                Some((1, 2))
            }
            fn create_subgrid_closure_state(
                &self,
                num_bricks: usize,
            ) -> Option<Box<dyn SubgridClosureState>> {
                Some(Box::new(TestMzState(vec![0.25; 3 * num_bricks * 2])))
            }
            fn apply_mori_zwanzig_closure(
                &self,
                p_c: &mut [f64],
                z_c: &mut [f64],
                _edges: &[(u32, u32)],
                _dt: f64,
            ) -> Option<MoriZwanzigClosureReport> {
                let ke0 = 0.5 * p_c.iter().map(|v| v * v).sum::<f64>();
                match self.0 {
                    BadMzMode::TinyEnergyInjectionLyingPassive => {
                        // Injects Delta H_tot ~ 1e-6 * H^n (> 1e-10 guard) while lying passive=true!
                        for v in p_c.iter_mut() {
                            *v *= 1.0 + 1e-6;
                        }
                        for z in z_c.iter_mut() {
                            *z += 0.5;
                        }
                        let ke1 = 0.5 * p_c.iter().map(|v| v * v).sum::<f64>();
                        Some(MoriZwanzigClosureReport {
                            energy_before: ke0,
                            energy_after: ke1,
                            internal_energy_before: 0.0,
                            internal_energy_after: 0.0,
                            dissipated_energy: 0.0,
                            passive: true,
                        })
                    }
                    BadMzMode::NegativeInternalEnergy => Some(MoriZwanzigClosureReport {
                        energy_before: ke0,
                        energy_after: ke0,
                        internal_energy_before: 0.0,
                        internal_energy_after: -1e-4,
                        dissipated_energy: 0.0,
                        passive: true,
                    }),
                    BadMzMode::NonFiniteInternalState => {
                        if let Some(first) = z_c.first_mut() {
                            *first = f64::NAN;
                        }
                        Some(MoriZwanzigClosureReport {
                            energy_before: ke0,
                            energy_after: ke0,
                            internal_energy_before: 0.0,
                            internal_energy_after: 0.0,
                            dissipated_energy: 0.0,
                            passive: true,
                        })
                    }
                    BadMzMode::FabricatedInitialEnergy => {
                        for z in z_c.iter_mut() {
                            *z = 0.0;
                        }
                        for v in p_c.iter_mut() {
                            *v *= 1.5;
                        }
                        let ke1 = 0.5 * p_c.iter().map(|v| v * v).sum::<f64>();
                        Some(MoriZwanzigClosureReport {
                            energy_before: ke0 + 10.0,
                            energy_after: ke1,
                            internal_energy_before: 10.0,
                            internal_energy_after: 0.0,
                            dissipated_energy: 0.0,
                            passive: true,
                        })
                    }
                }
            }
        }

        for mode in [
            BadMzMode::TinyEnergyInjectionLyingPassive,
            BadMzMode::NegativeInternalEnergy,
            BadMzMode::NonFiniteInternalState,
            BadMzMode::FabricatedInitialEnergy,
        ] {
            let mut fluid = FluidGrid::new(FluidConfig {
                dims: [8, 8, 8],
                voxel_size: 0.25,
                origin: [0.0; 3],
                ..FluidConfig::default()
            })
            .unwrap();
            for (i, u) in fluid.u.iter_mut().enumerate() {
                *u = ((i as f32) * 0.37).sin();
            }
            for (i, v) in fluid.v.iter_mut().enumerate() {
                *v = ((i as f32) * 0.23).cos();
            }
            // Seed zero state for FabricatedInitialEnergy, non-zero for others to check rollback.
            let seed_val = if matches!(mode, BadMzMode::FabricatedInitialEnergy) {
                0.0
            } else {
                0.25
            };
            fluid.set_closure_state(Some(Box::new(TestMzState(vec![seed_val; 48]))));
            let u_before = fluid.u.clone();
            let v_before = fluid.v.clone();
            let w_before = fluid.w.clone();

            let accel = AdversarialMz(mode);
            let res = fluid.apply_subgrid_closure(1.0 / 60.0, &accel);
            assert!(
                res.is_none(),
                "non-passive/corrupt MZ closure must be rejected"
            );
            assert_eq!(fluid.u, u_before, "u velocity must roll back to ZeroModel");
            assert_eq!(fluid.v, v_before, "v velocity must roll back to ZeroModel");
            assert_eq!(fluid.w, w_before, "w velocity must roll back to ZeroModel");
            let z_after = fluid
                .closure_state()
                .and_then(|s| s.internal_state())
                .expect("closure state preserved");
            assert!(
                z_after.iter().all(|&z| (z - seed_val).abs() == 0.0),
                "internal state z_c must roll back cleanly on rejection"
            );
        }
    }
}
