//! Non-visual Physical AI robot sensors and ZeroModel Real2Sim Bayesian inversion built on
//! Gauge's deterministic physics, Layer-0 BVH, and Layer-0 DEC [`gauge_geom::dec::CellComplex`]:
//! - **6-Axis Force/Torque & Tactile Taxel Array** ([`ForceTorqueSpec`], [`TactileArraySpec`]):
//!   extracts exact normal pressure and tangential shear forces/torques from
//!   [`ArticulationContactPatch`]es transformed into sensor-local coordinates.
//! - **MEMS IMU Sensor** ([`ImuSpec`], [`ImuState`]): computes true proper acceleration
//!   $a_{\mathrm{proper}} = R^\top (a_{\mathrm{world}} - g)$ and body angular velocity
//!   $\omega_{\mathrm{body}}$ with deterministic Box–Muller white noise and random-walk bias drift.
//! - **3D LiDAR Point Cloud Sensor** ([`LidarSpec`], [`scan_lidar`]): deterministic multi-ring
//!   ray-casting reusing Layer-0 [`TriangleBvh`] plus optional ground plane.
//! - **ZeroModel Real2Sim Inverse Posterior** ([`operators`], [`real2sim`]): Physics-Metric Dual
//!   Woodbury MAP, SPDE-Matérn & IRLS-Sparse priors, box KKT active-set passivity, Matrix-Free
//!   FP64 Schur PCG, calibrated state uncertainty, and nonlinear IFT Gauss–Newton material
//!   conductivity inversion with `GEODE 0006` amortized deflation reuse.

mod operators;
mod real2sim;
mod real2sim_mf;
mod real2sim_spec;

pub use operators::{
    verify_operator_adjoint, CompositeSensorOperator, ForceTorqueOperator, GridDownsampleOperator,
    LidarRayOperator, LinearMatrixOperator, ObservationModality, ObservationOperator,
    PointProbeOperator, TactileShearOperator,
};
pub use real2sim::{
    solve_physics_woodbury, PhysicsWoodburyConfig, PhysicsWoodburyResult, Real2SimPrior,
    Real2SimSolverMode,
};
pub use real2sim_mf::{invert_edge_conductivity, MaterialInversionConfig, MaterialInversionResult};
pub use real2sim_spec::{
    run_real2sim_on_chip_domain, run_real2sim_spec, Real2SimOutput, Real2SimSpec, ScalarOrField,
};

use gauge_geom::bvh::TriangleBvh;
use gauge_geom::lie::Se3;
use serde::{Deserialize, Serialize};

use crate::articulation::{ArticulationContactPatch, ArticulationState};

/// Deterministic SplitMix64 + Box–Muller Gaussian noise generator for reproducible sensor models.
#[derive(Clone, Debug)]
struct SensorRng(u64);

impl SensorRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard normal $N(0, 1)$ sample via Box–Muller transform.
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform01().max(1e-12);
        let u2 = self.uniform01();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// 6-axis Force/Torque sensor mounted on an articulation link (e.g. wrist F/T or ankle load cell).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForceTorqueSpec {
    pub name: String,
    #[serde(default)]
    pub articulation_index: usize,
    pub link_index: usize,
    #[serde(default)]
    pub local_pose: Se3,
    #[serde(default)]
    pub force_noise_std: f64,
    #[serde(default)]
    pub torque_noise_std: f64,
}

/// Measured 6-axis wrench in sensor-local coordinates (`force` in N, `torque` in N·m).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForceTorqueReading {
    pub name: String,
    pub force: [f64; 3],
    pub torque: [f64; 3],
    pub normal_force_norm: f64,
    pub shear_force_norm: f64,
    pub contact_count: usize,
}

/// Sample a 6-axis Force/Torque sensor from an [`ArticulationState`]'s live contact patches.
pub fn sample_force_torque(
    spec: &ForceTorqueSpec,
    art: &ArticulationState,
    noise_seed: u64,
) -> ForceTorqueReading {
    let Some(&link_pose) = art.link_poses().get(spec.link_index) else {
        return ForceTorqueReading {
            name: spec.name.clone(),
            force: [0.0; 3],
            torque: [0.0; 3],
            normal_force_norm: 0.0,
            shear_force_norm: 0.0,
            contact_count: 0,
        };
    };
    let sensor_pose = link_pose.compose(&spec.local_pose);
    let inv_rot = sensor_pose.rot.inverse();

    let mut f_world = [0.0; 3];
    let mut t_world = [0.0; 3];
    let mut fn_norm = 0.0;
    let mut ft_norm = 0.0;
    let mut count = 0usize;

    for c in art.contacts() {
        if c.link_index != spec.link_index {
            continue;
        }
        let total_f = add3(c.normal_force, c.friction_force);
        f_world = add3(f_world, total_f);
        let r = sub3(c.world_point, sensor_pose.trans);
        t_world = add3(t_world, cross3(r, total_f));
        fn_norm += len3(c.normal_force);
        ft_norm += len3(c.friction_force);
        count += 1;
    }

    let mut force = inv_rot.rotate_vec(f_world);
    let mut torque = inv_rot.rotate_vec(t_world);

    if spec.force_noise_std > 0.0 || spec.torque_noise_std > 0.0 {
        let mut rng = SensorRng::new(noise_seed);
        for k in 0..3 {
            force[k] += spec.force_noise_std * rng.normal();
            torque[k] += spec.torque_noise_std * rng.normal();
        }
    }

    ForceTorqueReading {
        name: spec.name.clone(),
        force,
        torque,
        normal_force_norm: fn_norm,
        shear_force_norm: ft_norm,
        contact_count: count,
    }
}

/// $M \times N$ tactile taxel pad mounted on a robot link face (local XY plane, normal along `+Z`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TactileArraySpec {
    pub name: String,
    #[serde(default)]
    pub articulation_index: usize,
    pub link_index: usize,
    #[serde(default)]
    pub local_pose: Se3,
    pub rows: usize,
    pub cols: usize,
    /// Pad physical width (along sensor local X) and height (along sensor local Y) in meters.
    pub size: [f64; 2],
    /// Gaussian spatial smoothing radius in meters for distributing point contacts across taxels.
    #[serde(default = "default_taxel_sigma")]
    pub kernel_sigma: f64,
}

fn default_taxel_sigma() -> f64 {
    0.02
}

/// Measured tactile taxel map (`rows * cols` entries, row-major).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TactileArrayReading {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    /// Per-taxel normal contact force (N).
    pub normal_force: Vec<f64>,
    /// Per-taxel tangential shear along sensor local X (N).
    pub shear_x: Vec<f64>,
    /// Per-taxel tangential shear along sensor local Y (N).
    pub shear_y: Vec<f64>,
    pub total_normal_force: f64,
    pub total_shear_force: f64,
}

/// Sample a tactile taxel array from contact patches on `spec.link_index`.
pub fn sample_tactile_array(
    spec: &TactileArraySpec,
    art: &ArticulationState,
) -> TactileArrayReading {
    sample_tactile_from_patches(spec, art.link_poses(), art.contacts())
}

/// Lower-level tactile sampling over explicit link poses and contact patches (usable from both
/// `ArticulationState` and `CoupledMultiphysicsWorld`).
pub fn sample_tactile_from_patches(
    spec: &TactileArraySpec,
    link_poses: &[Se3],
    patches: &[ArticulationContactPatch],
) -> TactileArrayReading {
    let rows = spec.rows.max(1);
    let cols = spec.cols.max(1);
    let n = rows * cols;
    let mut normal_force = vec![0.0; n];
    let mut shear_x = vec![0.0; n];
    let mut shear_y = vec![0.0; n];

    let Some(&link_pose) = link_poses.get(spec.link_index) else {
        return TactileArrayReading {
            name: spec.name.clone(),
            rows,
            cols,
            normal_force,
            shear_x,
            shear_y,
            total_normal_force: 0.0,
            total_shear_force: 0.0,
        };
    };

    let sensor_pose = link_pose.compose(&spec.local_pose);
    let inv_pose = sensor_pose.inverse();
    let inv_rot = sensor_pose.rot.inverse();
    let sigma = spec.kernel_sigma.max(1e-4);
    let inv_2sig2 = 0.5 / (sigma * sigma);
    let sx = spec.size[0].max(1e-4);
    let sy = spec.size[1].max(1e-4);

    for patch in patches {
        if patch.link_index != spec.link_index {
            continue;
        }
        let p_loc = inv_pose.apply_point(patch.world_point);
        let fn_mag = len3(patch.normal_force);
        let ft_loc = inv_rot.rotate_vec(patch.friction_force);

        let mut weights = vec![0.0; n];
        let mut w_sum = 0.0;
        for r in 0..rows {
            let ty = ((r as f64 + 0.5) / rows as f64 - 0.5) * sy;
            for c in 0..cols {
                let tx = ((c as f64 + 0.5) / cols as f64 - 0.5) * sx;
                let d2 = (p_loc[0] - tx).powi(2) + (p_loc[1] - ty).powi(2);
                let w = (-d2 * inv_2sig2).exp();
                weights[r * cols + c] = w;
                w_sum += w;
            }
        }
        if w_sum > 1e-15 {
            let inv_w = 1.0 / w_sum;
            for i in 0..n {
                let frac = weights[i] * inv_w;
                normal_force[i] += fn_mag * frac;
                shear_x[i] += ft_loc[0] * frac;
                shear_y[i] += ft_loc[1] * frac;
            }
        }
    }

    let total_normal_force: f64 = normal_force.iter().sum();
    let total_shear_force: f64 = shear_x
        .iter()
        .zip(shear_y.iter())
        .map(|(x, y)| x.hypot(*y))
        .sum();

    TactileArrayReading {
        name: spec.name.clone(),
        rows,
        cols,
        normal_force,
        shear_x,
        shear_y,
        total_normal_force,
        total_shear_force,
    }
}

/// IMU sensor specification with realistic white noise and random-walk bias parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImuSpec {
    pub name: String,
    #[serde(default)]
    pub articulation_index: usize,
    pub link_index: usize,
    #[serde(default)]
    pub local_pose: Se3,
    /// Accelerometer white-noise standard deviation ($\mathrm{m/s^2}$).
    #[serde(default)]
    pub accel_noise_std: f64,
    /// Gyroscope white-noise standard deviation ($\mathrm{rad/s}$).
    #[serde(default)]
    pub gyro_noise_std: f64,
    /// Accelerometer bias random-walk rate ($\mathrm{m/s^2 / \sqrt{s}}$).
    #[serde(default)]
    pub accel_bias_walk: f64,
    /// Gyroscope bias random-walk rate ($\mathrm{rad/s / \sqrt{s}}$).
    #[serde(default)]
    pub gyro_bias_walk: f64,
}

/// Stateful IMU sensor carrying drifting gyroscope & accelerometer biases.
#[derive(Clone, Debug)]
pub struct ImuState {
    pub spec: ImuSpec,
    pub accel_bias: [f64; 3],
    pub gyro_bias: [f64; 3],
    rng: SensorRng,
}

/// One IMU measurement sample in sensor-local coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImuReading {
    pub name: String,
    /// Specific force (proper acceleration) $R^\top(a_{\mathrm{world}} - g) + b_a + \eta_a$.
    pub linear_accel: [f64; 3],
    /// Body-frame angular velocity $R^\top \omega_{\mathrm{world}} + b_g + \eta_g$.
    pub angular_vel: [f64; 3],
    pub accel_bias: [f64; 3],
    pub gyro_bias: [f64; 3],
}

impl ImuState {
    pub fn new(spec: ImuSpec, seed: u64) -> Self {
        Self {
            spec,
            accel_bias: [0.0; 3],
            gyro_bias: [0.0; 3],
            rng: SensorRng::new(seed),
        }
    }

    /// Sample IMU proper acceleration and angular velocity at step duration `dt > 0`.
    pub fn sample(&mut self, art: &ArticulationState, dt: f64) -> ImuReading {
        let Some(&link_pose) = art.link_poses().get(self.spec.link_index) else {
            return ImuReading {
                name: self.spec.name.clone(),
                linear_accel: [0.0; 3],
                angular_vel: [0.0; 3],
                accel_bias: self.accel_bias,
                gyro_bias: self.gyro_bias,
            };
        };
        let sensor_pose = link_pose.compose(&self.spec.local_pose);
        let inv_rot = sensor_pose.rot.inverse();
        let twist = art.link_twists()[self.spec.link_index];
        let a_origin = art.link_world_accelerations()[self.spec.link_index];

        let r_world = sub3(sensor_pose.trans, link_pose.trans);
        let a_centrip = cross3(twist.omega, cross3(twist.omega, r_world));
        let a_world = add3(a_origin, a_centrip);
        let proper_world = sub3(a_world, art.config.gravity);

        let mut linear_accel = inv_rot.rotate_vec(proper_world);
        let mut angular_vel = inv_rot.rotate_vec(twist.omega);

        let sqrt_dt = dt.max(0.0).sqrt();
        for k in 0..3 {
            if self.spec.accel_bias_walk > 0.0 {
                self.accel_bias[k] += self.spec.accel_bias_walk * sqrt_dt * self.rng.normal();
            }
            if self.spec.gyro_bias_walk > 0.0 {
                self.gyro_bias[k] += self.spec.gyro_bias_walk * sqrt_dt * self.rng.normal();
            }
            linear_accel[k] += self.accel_bias[k] + self.spec.accel_noise_std * self.rng.normal();
            angular_vel[k] += self.gyro_bias[k] + self.spec.gyro_noise_std * self.rng.normal();
        }

        ImuReading {
            name: self.spec.name.clone(),
            linear_accel,
            angular_vel,
            accel_bias: self.accel_bias,
            gyro_bias: self.gyro_bias,
        }
    }
}

/// Multi-beam 3D LiDAR scanner specification (reuses Layer-0 [`TriangleBvh`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LidarSpec {
    pub name: String,
    #[serde(default)]
    pub articulation_index: usize,
    /// Optional articulation link index to mount the LiDAR onto (static world pose if `None`).
    #[serde(default)]
    pub mount_link: Option<usize>,
    #[serde(default)]
    pub pose: Se3,
    pub h_beams: usize,
    pub v_beams: usize,
    /// Horizontal field of view in degrees (e.g. `360.0` for spinning LiDAR, `120.0` for solid-state).
    pub h_fov_deg: f64,
    /// Vertical elevation range `[min_deg, max_deg]` (e.g. `[-15.0, 15.0]`).
    pub v_fov_deg: [f64; 2],
    pub min_range: f64,
    pub max_range: f64,
    #[serde(default)]
    pub range_noise_std: f64,
}

/// One LiDAR return point.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LidarPoint {
    pub point_sensor: [f64; 3],
    pub point_world: [f64; 3],
    pub range: f64,
    /// Grazing-angle incidence intensity `|dot(ray_dir, surface_normal)|` in `[0, 1]`.
    pub intensity: f32,
}

/// Complete LiDAR scan frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LidarScan {
    pub name: String,
    pub points: Vec<LidarPoint>,
    pub total_rays: usize,
}

/// Cast deterministic multi-ring LiDAR rays against a [`TriangleBvh`] plus optional horizontal
/// ground plane `ground_y`.
pub fn scan_lidar(
    spec: &LidarSpec,
    sensor_world_pose: Se3,
    bvh: &TriangleBvh,
    tri_normals: &[[f64; 3]],
    ground_y: Option<f64>,
    noise_seed: u64,
) -> LidarScan {
    let h_n = spec.h_beams.max(1);
    let v_n = spec.v_beams.max(1);
    let total_rays = h_n * v_n;
    let mut points = Vec::with_capacity(total_rays);
    let mut rng = SensorRng::new(noise_seed);

    let h_fov = spec.h_fov_deg.to_radians();
    let v_min = spec.v_fov_deg[0].to_radians();
    let v_max = spec.v_fov_deg[1].to_radians();
    let min_r = spec.min_range.max(1e-4);
    let max_r = spec.max_range.max(min_r + 1e-3);
    let orig = sensor_world_pose.trans;

    for vi in 0..v_n {
        let vt = if v_n == 1 {
            0.5
        } else {
            vi as f64 / (v_n - 1) as f64
        };
        let elev = v_min + vt * (v_max - v_min);
        let (sin_e, cos_e) = elev.sin_cos();

        for hi in 0..h_n {
            let ht = if h_n == 1 {
                0.5
            } else if (spec.h_fov_deg - 360.0).abs() < 1e-6 {
                hi as f64 / h_n as f64
            } else {
                hi as f64 / (h_n - 1) as f64
            };
            let az = -0.5 * h_fov + ht * h_fov;
            let (sin_a, cos_a) = az.sin_cos();
            let dir_sensor = [cos_e * sin_a, sin_e, cos_e * cos_a];
            let dir_world = sensor_world_pose.rot.rotate_vec(dir_sensor);

            let mut best_t = f64::INFINITY;
            let mut hit_n = [0.0, 1.0, 0.0];

            if let Some(hit) = bvh.first_hit(orig, dir_world, min_r, max_r) {
                best_t = hit.t;
                hit_n = tri_normals
                    .get(hit.tri_index as usize)
                    .copied()
                    .unwrap_or([0.0, 1.0, 0.0]);
            }

            if let Some(gy) = ground_y
                && dir_world[1].abs() > 1e-9
            {
                let tg = (gy - orig[1]) / dir_world[1];
                if tg >= min_r && tg <= max_r && tg < best_t {
                    best_t = tg;
                    hit_n = [0.0, 1.0, 0.0];
                }
            }

            if best_t.is_finite() {
                let noisy_r = if spec.range_noise_std > 0.0 {
                    (best_t + spec.range_noise_std * rng.normal()).clamp(min_r, max_r)
                } else {
                    best_t
                };
                let p_sensor = mul3(dir_sensor, noisy_r);
                let p_world = sensor_world_pose.apply_point(p_sensor);
                let intensity = dot3(dir_world, hit_n).abs().clamp(0.0, 1.0) as f32;
                points.push(LidarPoint {
                    point_sensor: p_sensor,
                    point_world: p_world,
                    range: noisy_r,
                    intensity,
                });
            }
        }
    }

    LidarScan {
        name: spec.name.clone(),
        points,
        total_rays,
    }
}

/// Return the indices into `targets` (`(world_pos, entity_id)`) that lie inside the camera
/// frustum `(cam_pose, fov_y_deg, width, height)` AND have an unobstructed [`TriangleBvh`]
/// line of sight from `cam_pose.trans` (ignoring triangles belonging to the target's own `entity_id`).
pub fn visible_targets_in_camera_frustum(
    cam_pose: Se3,
    fov_y_deg: f64,
    (width, height): (u32, u32),
    targets: &[([f64; 3], u32)],
    bvh: &TriangleBvh,
    tri_entity_ids: &[u32],
) -> Vec<usize> {
    let w = width.max(1) as f64;
    let h = height.max(1) as f64;
    let fy = 0.5 * h / (0.5 * fov_y_deg.clamp(5.0, 160.0).to_radians()).tan();
    let eye = cam_pose.trans;
    let inv_cam = cam_pose.inverse();
    let mut visible = Vec::new();
    for (idx, &(p_world, eid)) in targets.iter().enumerate() {
        let p_cam = inv_cam.apply_point(p_world);
        if !(p_cam[2] > 0.05 && p_cam[2].is_finite()) {
            continue;
        }
        let u = 0.5 * w + fy * (p_cam[0] / p_cam[2]);
        let v = 0.5 * h + fy * (p_cam[1] / p_cam[2]);
        if !(0.0..=w).contains(&u) || !(0.0..=h).contains(&v) {
            continue;
        }
        let to_p = [
            p_world[0] - eye[0],
            p_world[1] - eye[1],
            p_world[2] - eye[2],
        ];
        let dist = (to_p[0] * to_p[0] + to_p[1] * to_p[1] + to_p[2] * to_p[2]).sqrt();
        if dist <= 1e-4 {
            visible.push(idx);
            continue;
        }
        let dir = [to_p[0] / dist, to_p[1] / dist, to_p[2] / dist];
        let occluded = bvh
            .first_hit_filtered(eye, dir, 1e-3, dist, |tri_idx, _| {
                tri_entity_ids.get(tri_idx as usize).copied() != Some(eid)
            })
            .is_some();
        if !occluded {
            visible.push(idx);
        }
    }
    visible
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Deduplicated per-body strongest rigid contact impacts and friction scrapes from a frame's XPBD stream.
#[derive(Clone, Debug, Default)]
pub struct AggregatedRigidImpulses {
    pub impacts: Vec<(usize, f64, [f64; 3])>,
    pub scrapes: Vec<(usize, f64, [f64; 3], f64)>,
}

/// Deduplicate per-body strongest rigid contact impacts and friction scrapes from a frame's
/// XPBD [`crate::ArenaImpulseEvent`] stream, ignoring static bodies (`!dynamic_mask[i]`) and
/// sub-threshold impulses (`<= 0.05 N·s`).
pub fn aggregate_rigid_impulse_events(
    events: &[crate::ArenaImpulseEvent],
    dynamic_mask: &[bool],
) -> AggregatedRigidImpulses {
    let mut impacts: std::collections::BTreeMap<usize, (f64, [f64; 3])> =
        std::collections::BTreeMap::new();
    let mut scrapes: std::collections::BTreeMap<usize, (f64, [f64; 3], f64)> =
        std::collections::BTreeMap::new();
    for ev in events {
        if !ev.impulse_ns.is_finite() || ev.impulse_ns <= 0.05 {
            continue;
        }
        for pi in [ev.body_a as usize, ev.body_b as usize] {
            if !dynamic_mask.get(pi).copied().unwrap_or(false) {
                continue;
            }
            match ev.kind {
                crate::ArenaEventKind::RigidContact => {
                    let e = impacts.entry(pi).or_insert((0.0, ev.pos));
                    if ev.impulse_ns > e.0 {
                        *e = (ev.impulse_ns, ev.pos);
                    }
                }
                crate::ArenaEventKind::FrictionSlip => {
                    let spd = len3(ev.normal).max(0.15);
                    let e = scrapes.entry(pi).or_insert((0.0, ev.pos, spd));
                    if ev.impulse_ns > e.0 {
                        *e = (ev.impulse_ns, ev.pos, spd);
                    }
                }
                _ => {}
            }
        }
    }
    AggregatedRigidImpulses {
        impacts: impacts
            .into_iter()
            .map(|(i, (imp, pos))| (i, imp, pos))
            .collect(),
        scrapes: scrapes
            .into_iter()
            .map(|(i, (imp, pos, spd))| (i, imp, pos, spd))
            .collect(),
    }
}

/// Detect acoustic/circuit energy onsets (`prev <= 1e-3 && cur > 1e-3`) and local maxima
/// (`prev > 1e-3 && prev > prev_prev * 1.05 && prev >= cur`), returning the peak magnitude.
#[inline]
pub fn detect_rms_peak(prev_prev: f64, prev: f64, cur: f64) -> Option<f64> {
    let cur = if cur.is_finite() { cur.max(0.0) } else { 0.0 };
    let onset = prev <= 1e-3 && cur > 1e-3;
    let local_max = prev > 1e-3 && prev > prev_prev * 1.05 && prev >= cur;
    if onset {
        Some(cur)
    } else if local_max {
        Some(prev)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::articulation::ArticulationConfig;
    use crate::port_hamiltonian::{AmortizedSolveCtx, GenericLinearProblem};
    use crate::world::Collider;
    use gauge_geom::skel::{JointSpec, JointType, LinkCollider, LinkInertia, LinkShape, Skeleton};
    use gauge_geom::sop::seed_box;

    fn make_contact_leg() -> ArticulationState {
        let mut skel = Skeleton::new("leg");
        skel.add_joint(JointSpec {
            name: "foot".into(),
            parent: None,
            rest_local: Se3::from_translation([0.0, 0.12, 0.0]),
            joint_type: JointType::Prismatic {
                axis: [0.0, 1.0, 0.0],
            },
            limits: None,
            inertia: LinkInertia::from_sphere(2.0, 0.1),
            collider: Some(LinkCollider {
                shape: LinkShape::Sphere { radius: 0.1 },
                local_pose: Se3::IDENTITY,
                friction: 0.7,
                restitution: 0.05,
            }),
            extra_colliders: Vec::new(),
        })
        .unwrap();
        ArticulationState::new(skel, ArticulationConfig::default())
    }

    #[test]
    fn tactile_and_6axis_ft_sensors_extract_contact_weight_and_shear() {
        let mut art = make_contact_leg();
        let ground = [Collider::Plane {
            normal: [0.0, 1.0, 0.0],
            offset: 0.0,
        }];
        let mut bodies = [];
        for _ in 0..400 {
            art.step(1.0 / 480.0, &ground, &mut bodies);
        }

        let ft_spec = ForceTorqueSpec {
            name: "ankle_ft".into(),
            articulation_index: 0,
            link_index: 0,
            local_pose: Se3::IDENTITY,
            force_noise_std: 0.0,
            torque_noise_std: 0.0,
        };
        let ft = sample_force_torque(&ft_spec, &art, 1);
        assert!(ft.contact_count >= 1);
        assert!(
            (ft.force[1] - 19.62).abs() < 2.0,
            "6-axis F/T should measure ~19.62 N weight, got {:?}",
            ft.force
        );

        let tac_spec = TactileArraySpec {
            name: "sole_pad".into(),
            articulation_index: 0,
            link_index: 0,
            local_pose: Se3::IDENTITY,
            rows: 4,
            cols: 4,
            size: [0.15, 0.15],
            kernel_sigma: 0.03,
        };
        let tac = sample_tactile_array(&tac_spec, &art);
        assert_eq!(tac.normal_force.len(), 16);
        assert!(
            (tac.total_normal_force - ft.normal_force_norm).abs() < 1e-6,
            "taxel grid must conserve total normal contact force"
        );
    }

    #[test]
    fn imu_sensor_reads_proper_gravity_and_accumulates_deterministic_bias_walk() {
        let art = make_contact_leg();
        let spec = ImuSpec {
            name: "trunk_imu".into(),
            articulation_index: 0,
            link_index: 0,
            local_pose: Se3::IDENTITY,
            accel_noise_std: 0.01,
            gyro_noise_std: 0.002,
            accel_bias_walk: 0.02,
            gyro_bias_walk: 0.005,
        };
        let mut imu_a = ImuState::new(spec.clone(), 42);
        let mut imu_b = ImuState::new(spec, 42);
        let r_a = imu_a.sample(&art, 0.01);
        let r_b = imu_b.sample(&art, 0.01);
        assert_eq!(r_a, r_b);
        assert!(
            (r_a.linear_accel[1] - 9.81).abs() < 0.2,
            "stationary IMU should read +g proper accel, got {:?}",
            r_a.linear_accel
        );
    }

    #[test]
    fn lidar_scan_reuses_triangle_bvh_to_detect_box_and_ground() {
        let mut cube = seed_box([0.6, 0.6, 0.6], [1, 1, 1]).unwrap();
        for p in &mut cube.positions {
            p[1] += 0.3;
            p[2] += 2.0;
        }
        let tris = cube.triangulate_point_indices();
        let normals: Vec<[f64; 3]> = tris
            .iter()
            .map(|t| {
                let p0 = cube.positions[t[0] as usize];
                let p1 = cube.positions[t[1] as usize];
                let p2 = cube.positions[t[2] as usize];
                let n = cross3(sub3(p1, p0), sub3(p2, p0));
                let l = len3(n).max(1e-12);
                [n[0] / l, n[1] / l, n[2] / l]
            })
            .collect();
        let bvh = TriangleBvh::build(&cube.positions, &tris);
        let spec = LidarSpec {
            name: "front_lidar".into(),
            articulation_index: 0,
            mount_link: None,
            pose: Se3::from_translation([0.0, 0.3, 0.0]),
            h_beams: 32,
            v_beams: 8,
            h_fov_deg: 90.0,
            v_fov_deg: [-20.0, 20.0],
            min_range: 0.1,
            max_range: 10.0,
            range_noise_std: 0.0,
        };
        let scan = scan_lidar(&spec, spec.pose, &bvh, &normals, Some(0.0), 7);
        assert_eq!(scan.total_rays, 256);
        let min_ground_r = scan
            .points
            .iter()
            .filter(|p| p.point_world[1].abs() < 1e-4)
            .map(|p| p.range)
            .fold(f64::INFINITY, f64::min);
        assert!(
            (min_ground_r - 0.3 / 20.0_f64.to_radians().sin()).abs() < 0.02,
            "LiDAR should detect ground plane at ~0.877m, got {min_ground_r}"
        );
        let min_box_r = scan
            .points
            .iter()
            .filter(|p| p.point_world[1] > 0.05)
            .map(|p| p.range)
            .fold(f64::INFINITY, f64::min);
        assert!(
            (min_box_r - 1.7).abs() < 0.15,
            "LiDAR should detect box front face at ~1.7m, got min_box_r={min_box_r}"
        );
    }

    #[test]
    fn physics_woodbury_inverts_hidden_chip_hotspot_from_coarse_ir_with_exact_pde_residual() {
        use crate::accel::{AmortizedDeflationCache, AxiomMask, ZeroModelAccelerator};
        use gauge_geom::dec::{CellComplex, HodgeStar};

        let (nx, ny) = (16usize, 16usize);
        let complex = CellComplex::from_grid_2d(nx, ny, 1.0, 1.0).expect("grid");
        let hs = HodgeStar::unit(&complex);
        let n = complex.n0;
        let k_mat = complex
            .assemble_laplacian_0(&hs.star1, Some(&vec![0.15; n]))
            .expect("K");
        let pde = GenericLinearProblem {
            k_mat,
            free_mask: vec![true; n],
            node_pos: complex
                .node_pos
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                .collect(),
            cochain_grade: 0,
            axiom_mask: AxiomMask::DIFFUSION,
        };

        let obs = GridDownsampleOperator::new(nx, ny, 4, ObservationModality::IrThermography);
        assert!(verify_operator_adjoint(&obs, 13).unwrap() < 1e-13);

        let f_nom = vec![0.5; n];
        let mut f_true = f_nom.clone();
        f_true[10 * nx + 10] += 18.0;

        let mut cache = AmortizedDeflationCache::default();
        let v_null = vec![vec![1.0; n]];
        let mut ctx = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut cache,
            v_null: &v_null,
            local_precond: None,
            tol: 1e-13,
            max_iters: 800,
        };
        let (mut u_nom, mut u_true) = (vec![0.0; n], vec![0.0; n]);
        pde.solve_amortized(&f_nom, &mut u_nom, &mut ctx).unwrap();
        pde.solve_amortized(&f_true, &mut u_true, &mut ctx).unwrap();

        let mut y_obs = vec![0.0; obs.obs_dim()];
        obs.apply(&u_true, &mut y_obs).unwrap();

        let cfg = PhysicsWoodburyConfig {
            sigma_obs: 0.02,
            sigma_q: 5.0,
            passivity_lower: Some(0.0),
            max_active_set_iters: 10,
            pde_tol: 1e-13,
            pde_max_iters: 800,
            ..Default::default()
        };
        let res = solve_physics_woodbury(
            &pde,
            (&f_nom, &u_nom),
            &obs,
            &y_obs,
            None,
            &mut ctx,
            cfg.clone(),
        )
        .expect("woodbury");

        let rmse_nom = (u_nom
            .iter()
            .zip(&u_true)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / n as f64)
            .sqrt();
        let rmse_post = (res
            .u_posterior
            .iter()
            .zip(&u_true)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / n as f64)
            .sqrt();
        assert!(rmse_post < 0.5 * rmse_nom);
        assert!(res.pde_rel_residual < 1e-10);
        assert!(res.q_posterior.iter().all(|&q| q >= 0.0));
        assert_eq!(ctx.cache.builds, 1);
        assert!(ctx.cache.hits > obs.obs_dim());

        // Verify ctx.tol and ctx.max_iters are restored even when solve_physics_woodbury errors.
        ctx.tol = 1e-7;
        ctx.max_iters = 77;
        let bad_y = vec![0.0; obs.obs_dim() + 1];
        assert!(
            solve_physics_woodbury(&pde, (&f_nom, &u_nom), &obs, &bad_y, None, &mut ctx, cfg)
                .is_err()
        );
        assert_eq!(ctx.tol, 1e-7);
        assert_eq!(ctx.max_iters, 77);
    }
}
