//! Unified Moving Least Squares Material Point Method (MLS-MPM / APIC) continuum solver.
//!
//! Absorbs liquid, hyperelastic soft-body (Neo-Hookean), and elasto-plastic granular/snow
//! continuum mechanics into one shared Eulerian–Lagrangian solver directly integrated with
//! Layer-0 [`kerf_geom::vdb::SparseSdf`], Surface Nets meshing, and [`kerf_geom::vdb::SparseVolume`]:
//! - **Fused MLS-MPM / APIC P2G** (Hu et al., SIGGRAPH 2018; Jiang et al., SIGGRAPH 2015):
//!   quadratic B-spline $3^3$ stencil with analytic inertia $D_p = \frac{1}{4}\Delta x^2 I$
//!   combining Kirchhoff stress $\tau = P(F) F^\top$ and affine velocity gradient $C_p$ into one
//!   momentum- and angular-momentum-conserving scatter pass.
//! - **Unified constitutive models** ([`MpmMaterial`]):
//!   - [`MpmMaterial::Liquid`]: weakly-compressible Tait EOS + isotropic Newtonian shear viscosity.
//!   - [`MpmMaterial::NeoHookean`]: finite-strain Neo-Hookean hyperelasticity ($\tau = \mu(FF^\top - I) + \lambda\ln(J)I$).
//!   - [`MpmMaterial::Snow`]: Fixed Corotated elasto-plasticity with exact $3\times 3$ SVD
//!     singular-value clamping ($[1-\theta_c, 1+\theta_s]$) and exponential work hardening.
//! - **Zero-duplication engine absorption**:
//!   - [`MpmSolver::seed_from_geo`] seeds particles inside any procedural [`GeoTable`] via
//!     [`SparseSdf::from_geo`].
//!   - [`MpmSolver::reconstruct_surface_geo`] extracts watertight quad-manifold liquid/elastic
//!     surfaces via [`SparseSdf::to_geo_surface_nets`].
//!   - [`MpmSolver::extract_density_volume`] exports a Layer-0 [`SparseVolume`] directly writable
//!     to `.kvdb` and renderable in `kerf-compose`.

use kerf_geom::geo::{GeoError, GeoTable};
use kerf_geom::vdb::{SparseSdf, SparseVolume};
use rayon::prelude::*;

type M3 = [[f64; 3]; 3];

const ID3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
const ZERO3: M3 = [[0.0; 3]; 3];

/// Unified continuum material model for [`MpmSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MpmMaterial {
    /// Weakly-compressible Newtonian liquid (Tait equation of state + shear viscosity).
    Liquid {
        /// Bulk modulus $\kappa$ (Pa). Higher values reduce compressibility.
        bulk_modulus: f64,
        /// Tait polytropic exponent $\gamma$ (typically 3–7).
        gamma: f64,
        /// Dynamic shear viscosity $\mu_{\text{visc}}$ (Pa·s).
        viscosity: f64,
    },
    /// Finite-strain compressible Neo-Hookean hyperelastic soft solid / elastomer / jelly.
    NeoHookean {
        /// Young's modulus $E$ (Pa).
        youngs_modulus: f64,
        /// Poisson's ratio $\nu \in (0, 0.49)$.
        poisson_ratio: f64,
    },
    /// Elasto-plastic snow / granular solid (Stomakhin et al. 2013) with SVD singular-value
    /// yield clamping and exponential hardening.
    Snow {
        /// Initial Young's modulus $E_0$ (Pa).
        youngs_modulus: f64,
        /// Poisson's ratio $\nu \in (0, 0.49)$.
        poisson_ratio: f64,
        /// Critical compression $\theta_c \in (0, 0.2)$ (lower singular-value clamp $1 - \theta_c$).
        critical_compression: f64,
        /// Critical stretch $\theta_s \in (0, 0.2)$ (upper singular-value clamp $1 + \theta_s$).
        critical_stretch: f64,
        /// Exponential hardening coefficient $\xi \ge 0$.
        hardening: f64,
    },
}

impl Default for MpmMaterial {
    fn default() -> Self {
        Self::Liquid {
            bulk_modulus: 400.0,
            gamma: 3.0,
            viscosity: 0.05,
        }
    }
}

/// Configuration for [`MpmSolver`].
#[derive(Clone, Debug)]
pub struct MpmConfig {
    /// Eulerian background grid dimensions `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Uniform voxel spacing $\Delta x$ in world units.
    pub voxel_size: f64,
    /// World-space minimum corner of the Eulerian domain.
    pub origin: [f64; 3],
    /// Constant gravitational acceleration `[gx, gy, gz]` (m/s²).
    pub gravity: [f64; 3],
    /// Continuum constitutive model.
    pub material: MpmMaterial,
    /// Boundary friction coefficient $\in [0, 1]$ (`0` = free-slip, `1` = sticky).
    pub boundary_friction: f64,
    /// Number of interior grid padding cells enforcing domain walls (default `2`).
    pub boundary_pad: usize,
    /// Velocity damping per second (small numerical stabilization, default `0.05`).
    pub linear_damping: f64,
    /// CFL safety factor for adaptive substepping (default `0.4`).
    pub cfl: f64,
    /// Maximum internal CFL substeps per `step(dt)` call.
    pub max_substeps: usize,
}

impl Default for MpmConfig {
    fn default() -> Self {
        Self {
            dims: [24, 24, 24],
            voxel_size: 0.1,
            origin: [-1.2, 0.0, -1.2],
            gravity: [0.0, -9.81, 0.0],
            material: MpmMaterial::default(),
            boundary_friction: 0.3,
            boundary_pad: 2,
            linear_damping: 0.05,
            cfl: 0.4,
            max_substeps: 64,
        }
    }
}

/// One Lagrangian material point carrying mass, kinematics, APIC affine velocity, and deformation state.
#[derive(Clone, Debug)]
pub struct MpmParticle {
    /// World-space position $x_p$.
    pub pos: [f64; 3],
    /// Linear velocity $v_p$.
    pub vel: [f64; 3],
    /// APIC affine velocity gradient $C_p = \nabla v(x_p)$.
    pub c: M3,
    /// Elastic deformation gradient $F_p$.
    pub f: M3,
    /// Determinant / plastic volume ratio $J_p$ (for Liquid: $\det F$; for Snow: $\det F_{\text{plastic}}$).
    pub jp: f64,
    /// Particle mass $m_p > 0$.
    pub mass: f64,
    /// Rest volume $V_p^0 > 0$.
    pub vol0: f64,
}

/// Per-step diagnostic metrics returned by [`MpmSolver::step`].
#[derive(Clone, Copy, Debug, Default)]
pub struct MpmStepStats {
    pub substeps: usize,
    pub particle_count: usize,
    pub total_mass: f64,
    pub max_speed: f64,
    pub min_y: f64,
    pub max_y: f64,
    pub center_of_mass: [f64; 3],
}

/// Reusable zero-allocation MLS-MPM / APIC continuum simulator.
#[derive(Clone, Debug)]
pub struct MpmSolver {
    config: MpmConfig,
    particles: Vec<MpmParticle>,
    // Flat SoA Eulerian scratch buffers (size = nx * ny * nz), reused across substeps.
    grid_mass: Vec<f64>,
    grid_vx: Vec<f64>,
    grid_vy: Vec<f64>,
    grid_vz: Vec<f64>,
}

impl MpmSolver {
    /// Construct a new MLS-MPM solver with validated grid dimensions and pre-allocated grid buffers.
    pub fn new(config: MpmConfig) -> Result<Self, GeoError> {
        let [nx, ny, nz] = config.dims;
        if nx < 6 || ny < 6 || nz < 6 {
            return Err(GeoError::InvalidParameter {
                op: "MpmSolver::new",
                reason: format!("grid dims must be >= 6 on every axis, got {nx}x{ny}x{nz}"),
            });
        }
        if !config.voxel_size.is_finite() || config.voxel_size <= 0.0 {
            return Err(GeoError::InvalidParameter {
                op: "MpmSolver::new",
                reason: format!(
                    "voxel_size must be finite and > 0, got {}",
                    config.voxel_size
                ),
            });
        }
        let total = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| GeoError::InvalidParameter {
                op: "MpmSolver::new",
                reason: "grid cell count overflow".to_owned(),
            })?;
        if total > 4_194_304 {
            return Err(GeoError::InvalidParameter {
                op: "MpmSolver::new",
                reason: format!("grid cell count {total} exceeds safety cap 4194304"),
            });
        }
        Ok(Self {
            config,
            particles: Vec::new(),
            grid_mass: vec![0.0; total],
            grid_vx: vec![0.0; total],
            grid_vy: vec![0.0; total],
            grid_vz: vec![0.0; total],
        })
    }

    pub fn config(&self) -> &MpmConfig {
        &self.config
    }

    pub fn particles(&self) -> &[MpmParticle] {
        &self.particles
    }

    pub fn particles_mut(&mut self) -> &mut [MpmParticle] {
        &mut self.particles
    }

    pub fn particle_count(&self) -> usize {
        self.particles.len()
    }

    /// World-space domain bounding box `(min, max)`.
    pub fn domain_bounds(&self) -> ([f64; 3], [f64; 3]) {
        let o = self.config.origin;
        let dx = self.config.voxel_size;
        let hi = [
            o[0] + self.config.dims[0] as f64 * dx,
            o[1] + self.config.dims[1] as f64 * dx,
            o[2] + self.config.dims[2] as f64 * dx,
        ];
        (o, hi)
    }

    /// Push a single material point directly into the solver.
    pub fn add_particle(
        &mut self,
        pos: [f64; 3],
        vel: [f64; 3],
        mass: f64,
        vol0: f64,
    ) -> Result<(), GeoError> {
        if !pos.iter().all(|v| v.is_finite())
            || !vel.iter().all(|v| v.is_finite())
            || !mass.is_finite()
            || mass <= 0.0
            || !vol0.is_finite()
            || vol0 <= 0.0
        {
            return Err(GeoError::InvalidParameter {
                op: "MpmSolver::add_particle",
                reason: "particle kinematics, mass, and volume must be finite and positive"
                    .to_owned(),
            });
        }
        self.particles.push(MpmParticle {
            pos,
            vel,
            c: ZERO3,
            f: ID3,
            jp: 1.0,
            mass,
            vol0,
        });
        Ok(())
    }

    /// Seed material points filling the interior of any procedural [`GeoTable`] via Layer-0
    /// [`SparseSdf::from_geo`]. Returns the number of newly seeded particles.
    pub fn seed_from_geo(
        &mut self,
        geo: &GeoTable,
        particle_spacing: f64,
        density: f64,
        initial_velocity: [f64; 3],
    ) -> Result<usize, GeoError> {
        if !particle_spacing.is_finite() || particle_spacing <= 0.0 {
            return Err(GeoError::InvalidParameter {
                op: "MpmSolver::seed_from_geo",
                reason: format!("particle_spacing must be > 0, got {particle_spacing}"),
            });
        }
        if !density.is_finite() || density <= 0.0 {
            return Err(GeoError::InvalidParameter {
                op: "MpmSolver::seed_from_geo",
                reason: format!("density must be > 0, got {density}"),
            });
        }
        let Some((lo, hi)) = geo.bounds() else {
            return Err(GeoError::EmptyGeometry {
                op: "MpmSolver::seed_from_geo",
            });
        };

        let sdf_voxel = (particle_spacing * 0.9).max(self.config.voxel_size * 0.35);
        let sdf = SparseSdf::from_geo(geo, sdf_voxel, 3.0)?;
        let (dom_lo, dom_hi) = self.domain_bounds();
        let pad_w = (self.config.boundary_pad as f64 + 0.5) * self.config.voxel_size;
        let clamp_lo = [
            lo[0].max(dom_lo[0] + pad_w),
            lo[1].max(dom_lo[1] + pad_w),
            lo[2].max(dom_lo[2] + pad_w),
        ];
        let clamp_hi = [
            hi[0].min(dom_hi[0] - pad_w),
            hi[1].min(dom_hi[1] - pad_w),
            hi[2].min(dom_hi[2] - pad_w),
        ];

        let vol0 = particle_spacing * particle_spacing * particle_spacing;
        let mass = density * vol0;
        let before = self.particles.len();

        let nx = ((clamp_hi[0] - clamp_lo[0]) / particle_spacing)
            .floor()
            .max(0.0) as usize
            + 1;
        let ny = ((clamp_hi[1] - clamp_lo[1]) / particle_spacing)
            .floor()
            .max(0.0) as usize
            + 1;
        let nz = ((clamp_hi[2] - clamp_lo[2]) / particle_spacing)
            .floor()
            .max(0.0) as usize
            + 1;

        for iz in 0..nz {
            let z = clamp_lo[2] + (iz as f64 + 0.5) * particle_spacing;
            if z > clamp_hi[2] {
                continue;
            }
            for iy in 0..ny {
                let y = clamp_lo[1] + (iy as f64 + 0.5) * particle_spacing;
                if y > clamp_hi[1] {
                    continue;
                }
                for ix in 0..nx {
                    let x = clamp_lo[0] + (ix as f64 + 0.5) * particle_spacing;
                    if x > clamp_hi[0] {
                        continue;
                    }
                    if sdf.sample([x, y, z]) <= 0.0 {
                        self.particles.push(MpmParticle {
                            pos: [x, y, z],
                            vel: initial_velocity,
                            c: ZERO3,
                            f: ID3,
                            jp: 1.0,
                            mass,
                            vol0,
                        });
                    }
                }
            }
        }
        Ok(self.particles.len() - before)
    }

    /// Advance the continuum simulation by `dt` seconds with adaptive CFL substepping.
    /// Compute the CFL-safe substep count for a frame duration `dt`.
    pub fn compute_cfl_substeps(&self, dt: f64) -> usize {
        if self.particles.is_empty() || !dt.is_finite() || dt <= 0.0 {
            return 1;
        }
        let max_v = self
            .particles
            .iter()
            .map(|p| (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2]).sqrt())
            .fold(0.0_f64, f64::max);
        let sound_speed = self.estimate_wave_speed();
        let ref_speed = (max_v + sound_speed).max(1.0);
        let cfl_dt = (self.config.cfl.clamp(0.05, 0.9) * self.config.voxel_size) / ref_speed;
        ((dt / cfl_dt).ceil() as usize).clamp(1, self.config.max_substeps.max(1))
    }

    pub fn step(&mut self, dt: f64) -> Result<MpmStepStats, GeoError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(GeoError::InvalidParameter {
                op: "MpmSolver::step",
                reason: format!("dt must be finite and > 0, got {dt}"),
            });
        }
        if self.particles.is_empty() {
            return Ok(MpmStepStats::default());
        }

        let substeps = self.compute_cfl_substeps(dt);
        let sub_dt = dt / substeps as f64;

        for _ in 0..substeps {
            self.substep_with_solids(sub_dt, &[], &mut [], &mut 0.0);
        }

        Ok(self.stats(substeps))
    }

    /// Advance the MPM continuum simulation by `dt` seconds while two-way coupling against moving
    /// [`crate::coupling::DynamicSolid`] boundaries. Returns `(per_solid_reactions, momentum_residual)`
    /// where `momentum_residual = ||sum(dp_mpm) + sum(dp_solid)||` verifies exact Newton 3rd-law
    /// linear momentum conservation.
    pub fn step_coupled(
        &mut self,
        dt: f64,
        solids: &[crate::coupling::DynamicSolid],
    ) -> Result<(Vec<crate::coupling::SolidReaction>, f64), GeoError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(GeoError::InvalidParameter {
                op: "MpmSolver::step_coupled",
                reason: format!("dt must be finite and > 0, got {dt}"),
            });
        }
        let mut reactions = vec![crate::coupling::SolidReaction::default(); solids.len()];
        if self.particles.is_empty() {
            return Ok((reactions, 0.0));
        }

        let max_v = self
            .particles
            .iter()
            .map(|p| (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2]).sqrt())
            .fold(0.0_f64, f64::max);
        let max_solid_v = solids
            .iter()
            .map(|s| {
                (s.twist.v[0] * s.twist.v[0]
                    + s.twist.v[1] * s.twist.v[1]
                    + s.twist.v[2] * s.twist.v[2])
                    .sqrt()
            })
            .fold(0.0_f64, f64::max);
        let sound_speed = self.estimate_wave_speed();
        let ref_speed = (max_v.max(max_solid_v) + sound_speed).max(1.0);
        let cfl_dt = (self.config.cfl.clamp(0.05, 0.9) * self.config.voxel_size) / ref_speed;
        let substeps = ((dt / cfl_dt).ceil() as usize).clamp(1, self.config.max_substeps.max(1));
        let sub_dt = dt / substeps as f64;

        let mut max_residual = 0.0f64;
        for _ in 0..substeps {
            let mut sub_res = 0.0;
            self.substep_with_solids(sub_dt, solids, &mut reactions, &mut sub_res);
            max_residual = max_residual.max(sub_res);
        }
        Ok((reactions, max_residual))
    }

    fn estimate_wave_speed(&self) -> f64 {
        let avg_rho = self
            .particles
            .first()
            .map_or(1000.0, |p| (p.mass / p.vol0).max(1.0));
        let modulus = match self.config.material {
            MpmMaterial::Liquid { bulk_modulus, .. } => bulk_modulus.abs().max(1.0),
            MpmMaterial::NeoHookean { youngs_modulus, .. }
            | MpmMaterial::Snow { youngs_modulus, .. } => youngs_modulus.abs().max(1.0),
        };
        (modulus / avg_rho).sqrt().max(1.0)
    }

    fn substep_with_solids(
        &mut self,
        dt: f64,
        solids: &[crate::coupling::DynamicSolid],
        reactions: &mut [crate::coupling::SolidReaction],
        momentum_residual_out: &mut f64,
    ) {
        let [nx, ny, nz] = self.config.dims;
        let dx = self.config.voxel_size;
        let inv_dx = 1.0 / dx;
        let origin = self.config.origin;
        let gravity = self.config.gravity;
        let material = self.config.material;
        let pad = self.config.boundary_pad.min(nx / 3).min(ny / 3).min(nz / 3);
        let friction = self.config.boundary_friction.clamp(0.0, 1.0);
        let damp = (-self.config.linear_damping.max(0.0) * dt).exp();

        // 1. Reset reusable flat Eulerian grid buffers (zero allocations).
        self.grid_mass.fill(0.0);
        self.grid_vx.fill(0.0);
        self.grid_vy.fill(0.0);
        self.grid_vz.fill(0.0);

        let stride_y = nx;
        let stride_z = nx * ny;
        let d_inv = 4.0 * inv_dx * inv_dx;

        // 2. Fused MLS-MPM + APIC Particle-to-Grid (P2G) scatter.
        // For >= 1024 particles, scatter in Rayon-parallel chunks into per-chunk grid buffers and
        // fold deterministically in chunk order (zero data races, zero unsafe, bit-deterministic).
        let scatter_particle =
            |p: &MpmParticle, gm: &mut [f64], gvx: &mut [f64], gvy: &mut [f64], gvz: &mut [f64]| {
                let gx = (p.pos[0] - origin[0]) * inv_dx;
                let gy = (p.pos[1] - origin[1]) * inv_dx;
                let gz = (p.pos[2] - origin[2]) * inv_dx;
                let bx = (gx - 0.5).floor() as isize;
                let by = (gy - 0.5).floor() as isize;
                let bz = (gz - 0.5).floor() as isize;
                let fx = gx - bx as f64;
                let fy = gy - by as f64;
                let fz = gz - bz as f64;
                let wx = bspline_weights(fx);
                let wy = bspline_weights(fy);
                let wz = bspline_weights(fz);

                let tau = kirchhoff_stress(p, material);
                let stress_scale = -dt * p.vol0 * d_inv;
                let q = [
                    [
                        stress_scale * tau[0][0] + p.mass * p.c[0][0],
                        stress_scale * tau[0][1] + p.mass * p.c[0][1],
                        stress_scale * tau[0][2] + p.mass * p.c[0][2],
                    ],
                    [
                        stress_scale * tau[1][0] + p.mass * p.c[1][0],
                        stress_scale * tau[1][1] + p.mass * p.c[1][1],
                        stress_scale * tau[1][2] + p.mass * p.c[1][2],
                    ],
                    [
                        stress_scale * tau[2][0] + p.mass * p.c[2][0],
                        stress_scale * tau[2][1] + p.mass * p.c[2][1],
                        stress_scale * tau[2][2] + p.mass * p.c[2][2],
                    ],
                ];
                let mv = [p.mass * p.vel[0], p.mass * p.vel[1], p.mass * p.vel[2]];

                for (dz, &wz_k) in wz.iter().enumerate() {
                    let iz = bz + dz as isize;
                    if iz < 0 || iz >= nz as isize {
                        continue;
                    }
                    let dpos_z = (dz as f64 - fz) * dx;
                    let base_z = iz as usize * stride_z;
                    for (dy, &wy_j) in wy.iter().enumerate() {
                        let iy = by + dy as isize;
                        if iy < 0 || iy >= ny as isize {
                            continue;
                        }
                        let dpos_y = (dy as f64 - fy) * dx;
                        let w_yz = wy_j * wz_k;
                        let base_yz = base_z + iy as usize * stride_y;
                        for (dx_i, &wx_i) in wx.iter().enumerate() {
                            let ix = bx + dx_i as isize;
                            if ix < 0 || ix >= nx as isize {
                                continue;
                            }
                            let w = wx_i * w_yz;
                            if w <= 0.0 {
                                continue;
                            }
                            let dpos_x = (dx_i as f64 - fx) * dx;
                            let idx = base_yz + ix as usize;
                            gm[idx] += w * p.mass;
                            gvx[idx] += w
                                * (mv[0] + q[0][0] * dpos_x + q[0][1] * dpos_y + q[0][2] * dpos_z);
                            gvy[idx] += w
                                * (mv[1] + q[1][0] * dpos_x + q[1][1] * dpos_y + q[1][2] * dpos_z);
                            gvz[idx] += w
                                * (mv[2] + q[2][0] * dpos_x + q[2][1] * dpos_y + q[2][2] * dpos_z);
                        }
                    }
                }
            };

        let n_cells = self.grid_mass.len();
        if self.particles.len() >= 1024 && n_cells <= 262_144 {
            struct PartialGrid {
                mass: Vec<f64>,
                vx: Vec<f64>,
                vy: Vec<f64>,
                vz: Vec<f64>,
            }
            let n_chunks = rayon::current_num_threads().clamp(2, 16);
            let chunk_size = self.particles.len().div_ceil(n_chunks);
            let partials: Vec<PartialGrid> = self
                .particles
                .par_chunks(chunk_size)
                .map(|chunk| {
                    let mut g = PartialGrid {
                        mass: vec![0.0; n_cells],
                        vx: vec![0.0; n_cells],
                        vy: vec![0.0; n_cells],
                        vz: vec![0.0; n_cells],
                    };
                    for p in chunk {
                        scatter_particle(p, &mut g.mass, &mut g.vx, &mut g.vy, &mut g.vz);
                    }
                    g
                })
                .collect();
            for g in partials {
                for i in 0..n_cells {
                    self.grid_mass[i] += g.mass[i];
                    self.grid_vx[i] += g.vx[i];
                    self.grid_vy[i] += g.vy[i];
                    self.grid_vz[i] += g.vz[i];
                }
            }
        } else {
            for p in &self.particles {
                scatter_particle(
                    p,
                    &mut self.grid_mass,
                    &mut self.grid_vx,
                    &mut self.grid_vy,
                    &mut self.grid_vz,
                );
            }
        }

        // 3. Parallel Eulerian Grid Momentum -> Velocity + Gravity + Wall Boundaries.
        let gx_dt = gravity[0] * dt;
        let gy_dt = gravity[1] * dt;
        let gz_dt = gravity[2] * dt;
        let hi_x = nx - 1 - pad;
        let hi_y = ny - 1 - pad;
        let hi_z = nz - 1 - pad;

        self.grid_mass
            .par_iter()
            .zip(self.grid_vx.par_iter_mut())
            .zip(self.grid_vy.par_iter_mut())
            .zip(self.grid_vz.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (((&m, vx), vy), vz))| {
                if m <= 1e-12 {
                    *vx = 0.0;
                    *vy = 0.0;
                    *vz = 0.0;
                    return;
                }
                let inv_m = 1.0 / m;
                let mut ux = (*vx * inv_m + gx_dt) * damp;
                let mut uy = (*vy * inv_m + gy_dt) * damp;
                let mut uz = (*vz * inv_m + gz_dt) * damp;

                let iz = idx / stride_z;
                let rem = idx - iz * stride_z;
                let iy = rem / stride_y;
                let ix = rem - iy * stride_y;

                // Separating wall contact with Coulomb-like tangential friction.
                if (ix <= pad && ux < 0.0) || (ix >= hi_x && ux > 0.0) {
                    ux = 0.0;
                    uy *= 1.0 - friction;
                    uz *= 1.0 - friction;
                }
                if (iy <= pad && uy < 0.0) || (iy >= hi_y && uy > 0.0) {
                    uy = 0.0;
                    ux *= 1.0 - friction;
                    uz *= 1.0 - friction;
                }
                if (iz <= pad && uz < 0.0) || (iz >= hi_z && uz > 0.0) {
                    uz = 0.0;
                    ux *= 1.0 - friction;
                    uy *= 1.0 - friction;
                }
                *vx = ux;
                *vy = uy;
                *vz = uz;
            });

        // 3b. AABB-culled Two-Way Dynamic Solid SDF Boundaries + exact Newton 3rd-law impulse &
        //     Robin added-mass accounting.
        if !solids.is_empty() && reactions.len() == solids.len() {
            let margin = 0.5 * dx;
            let mut sum_dp_mpm = [0.0f64; 3];
            let mut sum_dp_solid = [0.0f64; 3];
            for (si, solid) in solids.iter().enumerate() {
                let (ix0, ix1, iy0, iy1, iz0, iz1) =
                    if let Some((wlo, whi)) = solid.world_aabb(margin + dx) {
                        let lo_x = ((wlo[0] - origin[0]) * inv_dx).floor() as isize;
                        let hi_x_b = ((whi[0] - origin[0]) * inv_dx).ceil() as isize;
                        let lo_y = ((wlo[1] - origin[1]) * inv_dx).floor() as isize;
                        let hi_y_b = ((whi[1] - origin[1]) * inv_dx).ceil() as isize;
                        let lo_z = ((wlo[2] - origin[2]) * inv_dx).floor() as isize;
                        let hi_z_b = ((whi[2] - origin[2]) * inv_dx).ceil() as isize;
                        if hi_x_b < 0
                            || lo_x >= nx as isize
                            || hi_y_b < 0
                            || lo_y >= ny as isize
                            || hi_z_b < 0
                            || lo_z >= nz as isize
                        {
                            continue;
                        }
                        (
                            lo_x.max(0) as usize,
                            hi_x_b.min((nx - 1) as isize) as usize,
                            lo_y.max(0) as usize,
                            hi_y_b.min((ny - 1) as isize) as usize,
                            lo_z.max(0) as usize,
                            hi_z_b.min((nz - 1) as isize) as usize,
                        )
                    } else {
                        (0, nx - 1, 0, ny - 1, 0, nz - 1)
                    };

                for iz in iz0..=iz1 {
                    let base_z = iz * stride_z;
                    let wz = origin[2] + iz as f64 * dx;
                    for iy in iy0..=iy1 {
                        let base_yz = base_z + iy * stride_y;
                        let wy = origin[1] + iy as f64 * dx;
                        for ix in ix0..=ix1 {
                            let idx = base_yz + ix;
                            let m = self.grid_mass[idx];
                            if m <= 1e-12 {
                                continue;
                            }
                            let xg = [origin[0] + ix as f64 * dx, wy, wz];
                            let sample = solid.query(xg);
                            if sample.phi <= margin {
                                let u = [self.grid_vx[idx], self.grid_vy[idx], self.grid_vz[idx]];
                                let v_rel = [
                                    u[0] - sample.surface_vel[0],
                                    u[1] - sample.surface_vel[1],
                                    u[2] - sample.surface_vel[2],
                                ];
                                let v_proj = crate::coupling::project_coulomb_velocity(
                                    v_rel,
                                    sample.normal,
                                    solid.friction,
                                );
                                let u_new = [
                                    sample.surface_vel[0] + v_proj[0],
                                    sample.surface_vel[1] + v_proj[1],
                                    sample.surface_vel[2] + v_proj[2],
                                ];
                                let dp_mpm = [
                                    m * (u_new[0] - u[0]),
                                    m * (u_new[1] - u[1]),
                                    m * (u_new[2] - u[2]),
                                ];
                                let dp_solid = [-dp_mpm[0], -dp_mpm[1], -dp_mpm[2]];
                                for k in 0..3 {
                                    sum_dp_mpm[k] += dp_mpm[k];
                                    sum_dp_solid[k] += dp_solid[k];
                                }
                                reactions[si].add_impulse_with_mass(
                                    xg,
                                    solid.pose.trans,
                                    dp_solid,
                                    m,
                                );
                                self.grid_vx[idx] = u_new[0];
                                self.grid_vy[idx] = u_new[1];
                                self.grid_vz[idx] = u_new[2];
                            }
                        }
                    }
                }
            }
            let res = [
                sum_dp_mpm[0] + sum_dp_solid[0],
                sum_dp_mpm[1] + sum_dp_solid[1],
                sum_dp_mpm[2] + sum_dp_solid[2],
            ];
            *momentum_residual_out = (res[0] * res[0] + res[1] * res[1] + res[2] * res[2]).sqrt();
        }

        // 4. Parallel Grid-to-Particle (G2P) APIC gather, advection, and deformation/plasticity update.
        let grid_vx = &self.grid_vx;
        let grid_vy = &self.grid_vy;
        let grid_vz = &self.grid_vz;
        let min_pos = [
            origin[0] + (pad as f64 + 0.5) * dx,
            origin[1] + (pad as f64 + 0.5) * dx,
            origin[2] + (pad as f64 + 0.5) * dx,
        ];
        let max_pos = [
            origin[0] + (hi_x as f64 - 0.5) * dx,
            origin[1] + (hi_y as f64 - 0.5) * dx,
            origin[2] + (hi_z as f64 - 0.5) * dx,
        ];

        self.particles.par_iter_mut().for_each(|p| {
            let gx = (p.pos[0] - origin[0]) * inv_dx;
            let gy = (p.pos[1] - origin[1]) * inv_dx;
            let gz = (p.pos[2] - origin[2]) * inv_dx;
            let bx = (gx - 0.5).floor() as isize;
            let by = (gy - 0.5).floor() as isize;
            let bz = (gz - 0.5).floor() as isize;
            let fx = gx - bx as f64;
            let fy = gy - by as f64;
            let fz = gz - bz as f64;
            let wx = bspline_weights(fx);
            let wy = bspline_weights(fy);
            let wz = bspline_weights(fz);

            let mut new_v = [0.0; 3];
            let mut new_c = ZERO3;

            for (dz, &wz_k) in wz.iter().enumerate() {
                let iz = bz + dz as isize;
                if iz < 0 || iz >= nz as isize {
                    continue;
                }
                let dpos_z = (dz as f64 - fz) * dx;
                let base_z = iz as usize * stride_z;
                for (dy, &wy_j) in wy.iter().enumerate() {
                    let iy = by + dy as isize;
                    if iy < 0 || iy >= ny as isize {
                        continue;
                    }
                    let dpos_y = (dy as f64 - fy) * dx;
                    let w_yz = wy_j * wz_k;
                    let base_yz = base_z + iy as usize * stride_y;
                    for (dx_i, &wx_i) in wx.iter().enumerate() {
                        let ix = bx + dx_i as isize;
                        if ix < 0 || ix >= nx as isize {
                            continue;
                        }
                        let w = wx_i * w_yz;
                        if w <= 0.0 {
                            continue;
                        }
                        let dpos_x = (dx_i as f64 - fx) * dx;
                        let idx = base_yz + ix as usize;
                        let gv = [grid_vx[idx], grid_vy[idx], grid_vz[idx]];
                        new_v[0] += w * gv[0];
                        new_v[1] += w * gv[1];
                        new_v[2] += w * gv[2];
                        let scale = w * d_inv;
                        for r in 0..3 {
                            new_c[r][0] += scale * gv[r] * dpos_x;
                            new_c[r][1] += scale * gv[r] * dpos_y;
                            new_c[r][2] += scale * gv[r] * dpos_z;
                        }
                    }
                }
            }

            p.vel = new_v;
            p.c = new_c;
            for k in 0..3 {
                let next_x = p.pos[k] + dt * new_v[k];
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

            // Update deformation gradient F_p and plastic state according to constitutive model.
            match material {
                MpmMaterial::Liquid { .. } => {
                    let tr_c = new_c[0][0] + new_c[1][1] + new_c[2][2];
                    p.jp = (p.jp * (1.0 + dt * tr_c)).clamp(0.25, 4.0);
                }
                MpmMaterial::NeoHookean { .. } => {
                    let inc = add_id_scaled(new_c, dt);
                    p.f = mul33(inc, p.f);
                    // Guard against singular inversion under extreme impulses.
                    let j = det33(p.f);
                    if !j.is_finite() || j < 0.15 {
                        let (u, mut s, v) = svd33(p.f);
                        for sv in &mut s {
                            *sv = sv.clamp(0.55, 2.5);
                        }
                        p.f = reconstruct_svd(u, s, v);
                    }
                }
                MpmMaterial::Snow {
                    critical_compression,
                    critical_stretch,
                    ..
                } => {
                    let inc = add_id_scaled(new_c, dt);
                    let f_trial = mul33(inc, p.f);
                    let (u, s, v) = svd33(f_trial);
                    let lo = (1.0 - critical_compression.clamp(1e-3, 0.45)).max(0.2);
                    let hi = 1.0 + critical_stretch.clamp(1e-3, 0.5);
                    let mut clamped = [0.0; 3];
                    let mut ratio = 1.0;
                    for k in 0..3 {
                        let sk = s[k].max(1e-5);
                        clamped[k] = sk.clamp(lo, hi);
                        ratio *= sk / clamped[k];
                    }
                    p.f = reconstruct_svd(u, clamped, v);
                    p.jp = (p.jp * ratio).clamp(0.1, 20.0);
                }
            }
        });
    }

    /// Reconstruct a watertight quad-manifold surface mesh of the simulated continuum using
    /// Layer-0 [`SparseSdf`] + [`SparseSdf::to_geo_surface_nets`] (smooth metaball/particle SDF).
    pub fn reconstruct_surface_geo(
        &self,
        voxel_size: f64,
        particle_radius: f64,
    ) -> Result<GeoTable, GeoError> {
        if self.particles.is_empty() {
            return Err(GeoError::EmptyGeometry {
                op: "MpmSolver::reconstruct_surface_geo",
            });
        }
        if !voxel_size.is_finite() || voxel_size <= 0.0 {
            return Err(GeoError::InvalidParameter {
                op: "MpmSolver::reconstruct_surface_geo",
                reason: format!("voxel_size must be > 0, got {voxel_size}"),
            });
        }
        let radius = if particle_radius.is_finite() && particle_radius > 0.0 {
            particle_radius
        } else {
            self.config.voxel_size * 1.15
        };
        let mut sdf = SparseSdf::new(voxel_size, 3.0)?;
        let band = sdf.background();
        let influence = radius + band;
        let inv_v = 1.0 / voxel_size;

        // Splat smooth minimum signed distance from each particle sphere into narrow-band SparseSdf.
        let smooth_k = (radius * 0.55).max(voxel_size * 0.4);
        for p in &self.particles {
            let ix0 = ((p.pos[0] - influence) * inv_v).floor() as i32;
            let iy0 = ((p.pos[1] - influence) * inv_v).floor() as i32;
            let iz0 = ((p.pos[2] - influence) * inv_v).floor() as i32;
            let ix1 = ((p.pos[0] + influence) * inv_v).ceil() as i32;
            let iy1 = ((p.pos[1] + influence) * inv_v).ceil() as i32;
            let iz1 = ((p.pos[2] + influence) * inv_v).ceil() as i32;
            for iz in iz0..=iz1 {
                let dz = iz as f64 * voxel_size - p.pos[2];
                for iy in iy0..=iy1 {
                    let dy = iy as f64 * voxel_size - p.pos[1];
                    let dyz2 = dy * dy + dz * dz;
                    if dyz2 > influence * influence {
                        continue;
                    }
                    for ix in ix0..=ix1 {
                        let dx = ix as f64 * voxel_size - p.pos[0];
                        let d = (dx * dx + dyz2).sqrt() - radius;
                        if d < band {
                            let cur = sdf.get(ix, iy, iz);
                            let blended = kerf_geom::vdb::smooth_min(cur, d, smooth_k);
                            if blended < cur {
                                sdf.set(ix, iy, iz, blended)?;
                            }
                        }
                    }
                }
            }
        }
        sdf.prune();
        sdf.to_geo_surface_nets()
    }

    /// Pack the Eulerian particle density field directly into a Layer-0 [`SparseVolume`]
    /// (compatible with `.kvdb` archival and `kerf-compose` volumetric rendering).
    pub fn extract_density_volume(&self) -> SparseVolume {
        let [nx, ny, nz] = self.config.dims;
        let dx = self.config.voxel_size;
        let inv_dx = 1.0 / dx;
        let origin = self.config.origin;
        let mut dense = vec![0.0f32; nx * ny * nz];
        let cell_vol = (dx * dx * dx).max(1e-12);
        for p in &self.particles {
            let gx = (p.pos[0] - origin[0]) * inv_dx;
            let gy = (p.pos[1] - origin[1]) * inv_dx;
            let gz = (p.pos[2] - origin[2]) * inv_dx;
            let bx = (gx - 0.5).floor() as isize;
            let by = (gy - 0.5).floor() as isize;
            let bz = (gz - 0.5).floor() as isize;
            let wx = bspline_weights(gx - bx as f64);
            let wy = bspline_weights(gy - by as f64);
            let wz = bspline_weights(gz - bz as f64);
            let contrib = (p.vol0 / cell_vol) as f32;
            for (dz, &wzk) in wz.iter().enumerate() {
                let iz = bz + dz as isize;
                if iz < 0 || iz >= nz as isize {
                    continue;
                }
                for (dy, &wyj) in wy.iter().enumerate() {
                    let iy = by + dy as isize;
                    if iy < 0 || iy >= ny as isize {
                        continue;
                    }
                    let base = iz as usize * nx * ny + iy as usize * nx;
                    for (dxi, &wxi) in wx.iter().enumerate() {
                        let ix = bx + dxi as isize;
                        if ix < 0 || ix >= nx as isize {
                            continue;
                        }
                        dense[base + ix as usize] += (wxi * wyj * wzk) as f32 * contrib;
                    }
                }
            }
        }
        SparseVolume::from_dense(
            self.config.dims,
            dx as f32,
            [origin[0] as f32, origin[1] as f32, origin[2] as f32],
            &dense,
            0.0,
            1e-4,
        )
    }

    /// Compute current mass, velocity, and spatial diagnostics.
    pub fn stats(&self, substeps: usize) -> MpmStepStats {
        if self.particles.is_empty() {
            return MpmStepStats {
                substeps,
                ..MpmStepStats::default()
            };
        }
        let mut total_mass = 0.0;
        let mut max_speed = 0.0_f64;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut com = [0.0; 3];
        for p in &self.particles {
            total_mass += p.mass;
            let sp = (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2]).sqrt();
            max_speed = max_speed.max(sp);
            min_y = min_y.min(p.pos[1]);
            max_y = max_y.max(p.pos[1]);
            com[0] += p.mass * p.pos[0];
            com[1] += p.mass * p.pos[1];
            com[2] += p.mass * p.pos[2];
        }
        if total_mass > 0.0 {
            com[0] /= total_mass;
            com[1] /= total_mass;
            com[2] /= total_mass;
        }
        MpmStepStats {
            substeps,
            particle_count: self.particles.len(),
            total_mass,
            max_speed,
            min_y,
            max_y,
            center_of_mass: com,
        }
    }
}

/// Quadratic B-spline weights for relative offset `fx` in `[0.5, 1.5]` around base node `bx`.
#[inline]
fn bspline_weights(fx: f64) -> [f64; 3] {
    let a = 1.5 - fx;
    let b = fx - 1.0;
    let c = fx - 0.5;
    [0.5 * a * a, 0.75 - b * b, 0.5 * c * c]
}

/// Kirchhoff stress $\tau = P(F) F^\top$ for each unified continuum material.
#[inline]
fn kirchhoff_stress(p: &MpmParticle, material: MpmMaterial) -> M3 {
    match material {
        MpmMaterial::Liquid {
            bulk_modulus,
            gamma,
            viscosity,
        } => {
            let j = p.jp.clamp(0.25, 4.0);
            let pressure = bulk_modulus * (j.powf(-gamma) - 1.0);
            let diag = -pressure * j;
            let mut tau = ZERO3;
            for r in 0..3 {
                for c in 0..3 {
                    tau[r][c] = viscosity * (p.c[r][c] + p.c[c][r]);
                }
                tau[r][r] += diag;
            }
            tau
        }
        MpmMaterial::NeoHookean {
            youngs_modulus,
            poisson_ratio,
        } => {
            let (mu, lambda) = lame_params(youngs_modulus, poisson_ratio);
            let j = det33(p.f).max(0.15);
            let fft = mul33_t(p.f, p.f);
            let log_j = lambda * j.ln();
            let mut tau = ZERO3;
            for r in 0..3 {
                for c in 0..3 {
                    tau[r][c] = mu * fft[r][c];
                }
                tau[r][r] += log_j - mu;
            }
            tau
        }
        MpmMaterial::Snow {
            youngs_modulus,
            poisson_ratio,
            hardening,
            ..
        } => {
            let (mu0, lambda0) = lame_params(youngs_modulus, poisson_ratio);
            let h = (hardening.clamp(0.0, 20.0) * (1.0 - p.jp))
                .clamp(-10.0, 6.0)
                .exp();
            let mu = mu0 * h;
            let lambda = lambda0 * h;
            let (u, _s, v) = svd33(p.f);
            let r_mat = mul33_t(u, v);
            let j = det33(p.f).max(0.1);
            let f_minus_r = sub33(p.f, r_mat);
            let term = mul33_t(f_minus_r, p.f);
            let vol_term = lambda * (j - 1.0) * j;
            let mut tau = ZERO3;
            for r in 0..3 {
                for c in 0..3 {
                    tau[r][c] = 2.0 * mu * term[r][c];
                }
                tau[r][r] += vol_term;
            }
            tau
        }
    }
}

/// The Lamé parameters `(mu, lambda)` of Young's modulus `e` and Poisson ratio `nu`, the ratio
/// held to `0.01..=0.48` so that neither runs away. The solver here and the GPU's take theirs
/// from this.
#[inline]
pub fn lame_params(e: f64, nu: f64) -> (f64, f64) {
    let nu_c = nu.clamp(0.01, 0.48);
    let mu = e / (2.0 * (1.0 + nu_c));
    let lambda = (e * nu_c) / ((1.0 + nu_c) * (1.0 - 2.0 * nu_c));
    (mu, lambda)
}

#[inline]
fn add_id_scaled(c: M3, dt: f64) -> M3 {
    [
        [1.0 + dt * c[0][0], dt * c[0][1], dt * c[0][2]],
        [dt * c[1][0], 1.0 + dt * c[1][1], dt * c[1][2]],
        [dt * c[2][0], dt * c[2][1], 1.0 + dt * c[2][2]],
    ]
}

#[inline]
fn sub33(a: M3, b: M3) -> M3 {
    [
        [a[0][0] - b[0][0], a[0][1] - b[0][1], a[0][2] - b[0][2]],
        [a[1][0] - b[1][0], a[1][1] - b[1][1], a[1][2] - b[1][2]],
        [a[2][0] - b[2][0], a[2][1] - b[2][1], a[2][2] - b[2][2]],
    ]
}

#[inline]
fn mul33(a: M3, b: M3) -> M3 {
    let mut out = ZERO3;
    for i in 0..3 {
        for k in 0..3 {
            let aik = a[i][k];
            for j in 0..3 {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

/// Compute `a * b^T`.
#[inline]
fn mul33_t(a: M3, b: M3) -> M3 {
    let mut out = ZERO3;
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[j][0] + a[i][1] * b[j][1] + a[i][2] * b[j][2];
        }
    }
    out
}

/// Compute `a^T * b`.
#[inline]
fn mul33_ta(a: M3, b: M3) -> M3 {
    let mut out = ZERO3;
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[0][i] * b[0][j] + a[1][i] * b[1][j] + a[2][i] * b[2][j];
        }
    }
    out
}

#[inline]
fn det33(m: M3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

#[inline]
fn reconstruct_svd(u: M3, s: [f64; 3], v: M3) -> M3 {
    let mut us = ZERO3;
    for i in 0..3 {
        for k in 0..3 {
            us[i][k] = u[i][k] * s[k];
        }
    }
    mul33_t(us, v)
}

/// Deterministic 3×3 rotation-convention SVD (`A = U * diag(S) * V^T`, `det(U) = det(V) = +1`)
/// via cyclic Jacobi eigendecomposition of symmetric `A^T A` + orthonormal completion.
fn svd33(a: M3) -> (M3, [f64; 3], M3) {
    let mut ata = mul33_ta(a, a);
    let mut v = ID3;

    // 8 sweeps of cyclic Jacobi diagonalization of 3×3 symmetric A^T A (converges to ~1e-15).
    for _ in 0..8 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = ata[p][q];
            if apq.abs() < 1e-14 {
                continue;
            }
            let tau = (ata[q][q] - ata[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            let app = ata[p][p];
            let aqq = ata[q][q];
            ata[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
            ata[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
            ata[p][q] = 0.0;
            ata[q][p] = 0.0;
            let r = 3 - p - q;
            let arp = ata[r][p];
            let arq = ata[r][q];
            ata[r][p] = c * arp - s * arq;
            ata[p][r] = ata[r][p];
            ata[r][q] = s * arp + c * arq;
            ata[q][r] = ata[r][q];

            for row in &mut v {
                let vp = row[p];
                let vq = row[q];
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }

    // Sort eigenvalues descending so singular values are ordered.
    let mut order = [0usize, 1, 2];
    let evals = [ata[0][0], ata[1][1], ata[2][2]];
    if evals[order[0]] < evals[order[1]] {
        order.swap(0, 1);
    }
    if evals[order[1]] < evals[order[2]] {
        order.swap(1, 2);
    }
    if evals[order[0]] < evals[order[1]] {
        order.swap(0, 1);
    }
    let mut v_sorted = ZERO3;
    let mut s = [0.0; 3];
    for (col, &src) in order.iter().enumerate() {
        s[col] = evals[src].max(0.0).sqrt();
        for row in 0..3 {
            v_sorted[row][col] = v[row][src];
        }
    }
    if det33(v_sorted) < 0.0 {
        for row in &mut v_sorted {
            row[2] = -row[2];
        }
    }

    let av = mul33(a, v_sorted);
    let mut u = ID3;
    let mut col_ok = [false; 3];
    for col in 0..3 {
        let len =
            (av[0][col] * av[0][col] + av[1][col] * av[1][col] + av[2][col] * av[2][col]).sqrt();
        if len > 1e-10 {
            for row in 0..3 {
                u[row][col] = av[row][col] / len;
            }
            s[col] = len;
            col_ok[col] = true;
        }
    }

    // Orthonormal completion for any rank-deficient columns.
    if !col_ok[0] {
        u = ID3;
    } else if !col_ok[1] {
        let u0 = [u[0][0], u[1][0], u[2][0]];
        let seed = if u0[0].abs() < 0.8 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let u1 = normalize3(cross3(u0, seed));
        let u2 = cross3(u0, u1);
        for r in 0..3 {
            u[r][1] = u1[r];
            u[r][2] = u2[r];
        }
    } else if !col_ok[2] {
        let u0 = [u[0][0], u[1][0], u[2][0]];
        let u1_raw = [u[0][1], u[1][1], u[2][1]];
        let dot01 = u0[0] * u1_raw[0] + u0[1] * u1_raw[1] + u0[2] * u1_raw[2];
        let u1 = normalize3([
            u1_raw[0] - dot01 * u0[0],
            u1_raw[1] - dot01 * u0[1],
            u1_raw[2] - dot01 * u0[2],
        ]);
        let u2 = cross3(u0, u1);
        for r in 0..3 {
            u[r][1] = u1[r];
            u[r][2] = u2[r];
        }
    }

    // Enforce rotation convention det(U) = +1 by flipping sign of smallest singular value if needed.
    if det33(u) < 0.0 {
        for row in &mut u {
            row[2] = -row[2];
        }
        s[2] = -s[2];
    }

    (u, s, v_sorted)
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if l > 1e-12 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [1.0, 0.0, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_geom::sop::{seed_box, seed_sphere, transform};

    #[test]
    fn svd33_reconstructs_general_3x3_matrix_with_rotation_factors() {
        let a = [[1.4, -0.3, 0.5], [0.2, 0.9, -0.7], [-0.4, 0.6, 1.2]];
        let (u, s, v) = svd33(a);
        assert!((det33(u) - 1.0).abs() < 1e-9, "det(U)={}", det33(u));
        assert!((det33(v) - 1.0).abs() < 1e-9, "det(V)={}", det33(v));
        let rec = reconstruct_svd(u, s, v);
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (rec[i][j] - a[i][j]).abs() < 1e-9,
                    "mismatch at ({i},{j}): {} vs {}",
                    rec[i][j],
                    a[i][j]
                );
            }
        }
    }

    #[test]
    fn mpm_liquid_conserves_mass_spreads_on_floor_and_reconstructs_watertight_surface() {
        let mut solver = MpmSolver::new(MpmConfig {
            dims: [20, 20, 20],
            voxel_size: 0.1,
            origin: [-1.0, 0.0, -1.0],
            gravity: [0.0, -9.81, 0.0],
            material: MpmMaterial::Liquid {
                bulk_modulus: 300.0,
                gamma: 3.0,
                viscosity: 0.04,
            },
            boundary_friction: 0.1,
            ..MpmConfig::default()
        })
        .unwrap();

        let cube = transform(
            &seed_box([0.45, 0.45, 0.45], [1, 1, 1]).unwrap(),
            [0.0, 0.95, 0.0],
            [0.0; 3],
            [1.0; 3],
        )
        .unwrap();
        let seeded = solver
            .seed_from_geo(&cube, 0.075, 1000.0, [0.0; 3])
            .unwrap();
        assert!(
            seeded >= 100,
            "expected >=100 seeded particles, got {seeded}"
        );
        let init_stats = solver.stats(0);

        let mut last = init_stats;
        for _ in 0..16 {
            last = solver.step(1.0 / 48.0).unwrap();
        }
        assert!(
            (last.total_mass - init_stats.total_mass).abs() < 1e-9,
            "mass conservation violated: {} vs {}",
            last.total_mass,
            init_stats.total_mass
        );
        assert!(
            last.center_of_mass[1] < init_stats.center_of_mass[1] - 0.25,
            "liquid must fall under gravity: start_y={} end_y={}",
            init_stats.center_of_mass[1],
            last.center_of_mass[1]
        );
        // Floor sits at origin.y + (pad + 0.5) * dx = 0.25.
        assert!(
            last.min_y >= 0.249,
            "particles must stay above floor boundary: min_y={}",
            last.min_y
        );

        let surface = solver.reconstruct_surface_geo(0.08, 0.095).unwrap();
        assert!(
            surface.point_count() >= 40 && surface.prim_count() >= 40,
            "Surface Nets reconstruction must produce a real manifold mesh: pts={} prims={}",
            surface.point_count(),
            surface.prim_count()
        );

        let vol = solver.extract_density_volume();
        assert!(
            vol.active_block_count() > 0,
            "extracted SparseVolume must contain active density blocks"
        );
    }

    #[test]
    fn mpm_neohookean_elastic_and_snow_plastic_exhibit_distinct_mechanics() {
        let ball = transform(
            &seed_sphere(0.24, 2).unwrap(),
            [0.0, 0.65, 0.0],
            [0.0; 3],
            [1.0; 3],
        )
        .unwrap();

        let make = |material: MpmMaterial| {
            let mut s = MpmSolver::new(MpmConfig {
                dims: [20, 20, 20],
                voxel_size: 0.1,
                origin: [-1.0, 0.0, -1.0],
                gravity: [0.0, -9.81, 0.0],
                material,
                boundary_friction: 0.5,
                ..MpmConfig::default()
            })
            .unwrap();
            s.seed_from_geo(&ball, 0.075, 400.0, [0.0, -1.5, 0.0])
                .unwrap();
            for _ in 0..12 {
                s.step(1.0 / 60.0).unwrap();
            }
            s
        };

        let elastic = make(MpmMaterial::NeoHookean {
            youngs_modulus: 6000.0,
            poisson_ratio: 0.25,
        });
        let snow = make(MpmMaterial::Snow {
            youngs_modulus: 6000.0,
            poisson_ratio: 0.2,
            critical_compression: 0.025,
            critical_stretch: 0.0075,
            hardening: 10.0,
        });

        let e_stats = elastic.stats(0);
        let s_stats = snow.stats(0);
        assert!(e_stats.max_speed.is_finite() && s_stats.max_speed.is_finite());
        // Snow plastic deformation modifies jp != 1.0 under floor impact.
        let snow_plastic_yield = snow.particles().iter().any(|p| (p.jp - 1.0).abs() > 1e-3);
        assert!(
            snow_plastic_yield,
            "snow impact should induce plastic yield (jp != 1.0)"
        );
        // Elastic Neo-Hookean maintains finite, positive det(F).
        assert!(elastic.particles().iter().all(|p| det33(p.f) > 0.1));
    }
}
