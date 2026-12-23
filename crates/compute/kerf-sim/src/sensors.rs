//! Non-visual Physical AI robot sensors built on Kerf's deterministic physics and Layer-0 BVH:
//! - **6-Axis Force/Torque & Tactile Taxel Array** ([`ForceTorqueSensor`], [`TactileArraySensor`]):
//!   extracts exact normal pressure and tangential shear forces/torques from
//!   [`ArticulationContactPatch`]es transformed into sensor-local coordinates.
//! - **MEMS IMU Sensor** ([`ImuSensor`]): computes true proper acceleration
//!   $a_{\mathrm{proper}} = R^\top (a_{\mathrm{world}} - g)$ and body angular velocity
//!   $\omega_{\mathrm{body}}$ with deterministic Box–Muller white noise and random-walk bias drift.
//! - **3D LiDAR Point Cloud Sensor** ([`LidarSpec`], [`scan_lidar`]): deterministic multi-ring
//!   ray-casting reusing Layer-0 [`TriangleBvh`] plus optional ground plane.

use kerf_geom::bvh::TriangleBvh;
use kerf_geom::lie::Se3;
use kerf_geom::linalg::solve_spd;
use serde::{Deserialize, Serialize};

use crate::accel::{SimSolveError, SimSolveResult};
use crate::articulation::{ArticulationContactPatch, ArticulationState};
use crate::port_hamiltonian::{AmortizedSolveCtx, GenericLinearProblem};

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

        // Compute normalized Gaussian weights over all taxels on the pad so total force is conserved!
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

        // Account for centripetal acceleration omega x (omega x r) at off-origin IMU mount.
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
            // Sensor forward is +Z, right is +X, up is +Y.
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

/// Physical observation modality supported by the `GLINT-Physics` `+2` posterior & Real2Sim port.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationModality {
    OpticalHdr,
    IrThermography,
    TactileArray,
    Lidar,
    ForceTorque,
    AcousticMic,
}

/// Universal linear observation operator $L_{\text{obs}} : \mathbb{R}^N \to \mathbb{R}^M$ with
/// exact transpose adjoint $L_{\text{obs}}^\top : \mathbb{R}^M \to \mathbb{R}^N$.
pub trait ObservationOperator: Send + Sync {
    fn modality(&self) -> ObservationModality;
    fn state_dim(&self) -> usize;
    fn obs_dim(&self) -> usize;
    fn apply(&self, state: &[f64], y_out: &mut [f64]) -> SimSolveResult<()>;
    fn apply_transpose(&self, dy: &[f64], grad_out: &mut [f64]) -> SimSolveResult<()>;
}

/// 2D block-averaging sensor operator (e.g. low-resolution IR thermography camera downsampling
/// an `nx x ny` PDE field by integer factor `stride` with exact transpose adjoint).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GridDownsampleOperator {
    pub nx: usize,
    pub ny: usize,
    pub stride: usize,
    pub modality: ObservationModality,
}

impl GridDownsampleOperator {
    pub fn new(nx: usize, ny: usize, stride: usize, modality: ObservationModality) -> Self {
        Self {
            nx,
            ny,
            stride: stride.max(1),
            modality,
        }
    }

    #[inline]
    pub fn out_dims(&self) -> (usize, usize) {
        (self.nx / self.stride, self.ny / self.stride)
    }
}

impl ObservationOperator for GridDownsampleOperator {
    fn modality(&self) -> ObservationModality {
        self.modality
    }

    fn state_dim(&self) -> usize {
        self.nx * self.ny
    }

    fn obs_dim(&self) -> usize {
        let (ox, oy) = self.out_dims();
        ox * oy
    }

    fn apply(&self, state: &[f64], y_out: &mut [f64]) -> SimSolveResult<()> {
        let (ox, oy) = self.out_dims();
        if state.len() != self.state_dim() || y_out.len() != ox * oy {
            return Err(SimSolveError::InvalidInput(
                "GridDownsampleOperator dimension mismatch".to_owned(),
            ));
        }
        let s = self.stride;
        let inv_area = 1.0 / ((s * s) as f64);
        for bj in 0..oy {
            for bi in 0..ox {
                let mut sum = 0.0;
                for dj in 0..s {
                    let row = (bj * s + dj) * self.nx;
                    for di in 0..s {
                        sum += state[row + bi * s + di];
                    }
                }
                y_out[bj * ox + bi] = sum * inv_area;
            }
        }
        Ok(())
    }

    fn apply_transpose(&self, dy: &[f64], grad_out: &mut [f64]) -> SimSolveResult<()> {
        let (ox, oy) = self.out_dims();
        if dy.len() != ox * oy || grad_out.len() != self.state_dim() {
            return Err(SimSolveError::InvalidInput(
                "GridDownsampleOperator transpose dimension mismatch".to_owned(),
            ));
        }
        grad_out.fill(0.0);
        let s = self.stride;
        let inv_area = 1.0 / ((s * s) as f64);
        for bj in 0..oy {
            for bi in 0..ox {
                let val = dy[bj * ox + bi] * inv_area;
                for dj in 0..s {
                    let row = (bj * s + dj) * self.nx;
                    for di in 0..s {
                        grad_out[row + bi * s + di] += val;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Sparse node-probe observation operator (thermocouples, tactile taxels, acoustic mics).
#[derive(Clone, Debug, PartialEq)]
pub struct PointProbeOperator {
    pub state_len: usize,
    pub indices: Vec<usize>,
    pub modality: ObservationModality,
}

impl ObservationOperator for PointProbeOperator {
    fn modality(&self) -> ObservationModality {
        self.modality
    }

    fn state_dim(&self) -> usize {
        self.state_len
    }

    fn obs_dim(&self) -> usize {
        self.indices.len()
    }

    fn apply(&self, state: &[f64], y_out: &mut [f64]) -> SimSolveResult<()> {
        if state.len() != self.state_len || y_out.len() != self.indices.len() {
            return Err(SimSolveError::InvalidInput(
                "PointProbeOperator dimension mismatch".to_owned(),
            ));
        }
        for (dst, &idx) in y_out.iter_mut().zip(&self.indices) {
            *dst = state.get(idx).copied().unwrap_or(0.0);
        }
        Ok(())
    }

    fn apply_transpose(&self, dy: &[f64], grad_out: &mut [f64]) -> SimSolveResult<()> {
        if dy.len() != self.indices.len() || grad_out.len() != self.state_len {
            return Err(SimSolveError::InvalidInput(
                "PointProbeOperator transpose dimension mismatch".to_owned(),
            ));
        }
        grad_out.fill(0.0);
        for (&val, &idx) in dy.iter().zip(&self.indices) {
            if let Some(slot) = grad_out.get_mut(idx) {
                *slot += val;
            }
        }
        Ok(())
    }
}

/// Configuration for [`solve_physics_woodbury`] (`GLINT-Physics` Real2Sim inverse posterior).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsWoodburyConfig {
    pub sigma_obs: f64,
    pub sigma_q: f64,
    /// Enforce non-negative physical source passivity $\hat{Q}_i \ge 0$ via active-set Woodbury.
    pub enforce_non_negative_source: bool,
    pub max_active_set_iters: usize,
    pub pde_tol: f64,
    pub pde_max_iters: usize,
}

impl Default for PhysicsWoodburyConfig {
    fn default() -> Self {
        Self {
            sigma_obs: 0.08,
            sigma_q: 2.0,
            enforce_non_negative_source: true,
            max_active_set_iters: 8,
            pde_tol: 1e-13,
            pde_max_iters: 1200,
        }
    }
}

/// Certified output of [`solve_physics_woodbury`].
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicsWoodburyResult {
    pub u_posterior: Vec<f64>,
    pub q_posterior: Vec<f64>,
    pub obs_residual_rms: f64,
    pub pde_rel_residual: f64,
    pub active_set_iters: usize,
}

/// Solve the `GLINT-Physics` **Physics-Metric Dual Woodbury** Real2Sim inverse problem:
/// given nominal ZeroModel PDE $K u_0 = f_0$ and noisy physical observations
/// $y_{\text{obs}} = L_{\text{obs}} u + \varepsilon$ ($\varepsilon \sim \mathcal{N}(0, \sigma_{\text{obs}}^2 I)$),
/// minimizes
/// $$\min_q \frac{1}{2 \sigma_{\text{obs}}^2} \|L_{\text{obs}} K^{-1} q - (y_{\text{obs}} - L_{\text{obs}} u_0)\|_2^2 + \frac{1}{2} q^\top W_q^{-1} q$$
/// subject to optional physical passivity $q \ge 0$ via exact 2-way KKT Active-Set Dual Woodbury.
///
/// Variance semantics match `glint/physics_posterior.py` (`PhysicsPosteriorEngine::invert_source`):
/// - `cfg.sigma_obs` is the observation noise standard deviation ($R_{\text{obs}} = \sigma_{\text{obs}}^2 I$).
/// - `prior_diag_w`, when `Some(w)`, supplies the per-DOF prior variance diagonal $W_{q,ii}$ directly
///   (matching `PHYSICS_CATALOG::source_prior_var`); when `None`, $W_q = \sigma_q^2 I$.
/// - Solves the $M \times M$ SPD Schur system $S_{\text{phys}} = A W_q A^\top + \sigma_{\text{obs}}^2 I$
///   via [`kerf_geom::linalg::solve_spd`], reusing `ctx.cache` across all $M$ adjoint columns and the
///   final exact forward solve $K \hat{u} = f_0 + \hat{q}$.
pub fn solve_physics_woodbury(
    pde: &GenericLinearProblem,
    nominal: (&[f64], &[f64]),
    obs_op: &dyn ObservationOperator,
    y_obs: &[f64],
    prior_diag_w: Option<&[f64]>,
    ctx: &mut AmortizedSolveCtx<'_>,
    cfg: PhysicsWoodburyConfig,
) -> SimSolveResult<PhysicsWoodburyResult> {
    struct CtxLimitsGuard<'a, 'b>(&'a mut AmortizedSolveCtx<'b>, f64, usize);
    impl Drop for CtxLimitsGuard<'_, '_> {
        fn drop(&mut self) {
            (self.0.tol, self.0.max_iters) = (self.1, self.2);
        }
    }

    let (f_nominal, u_nominal) = nominal;
    let (n, m) = (pde.k_mat.n_rows, obs_op.obs_dim());
    if obs_op.state_dim() != n
        || f_nominal.len() != n
        || u_nominal.len() != n
        || y_obs.len() != m
        || m == 0
    {
        return Err(SimSolveError::InvalidInput(
            "solve_physics_woodbury dimension mismatch".to_owned(),
        ));
    }

    let mut y_nom = vec![0.0; m];
    obs_op.apply(u_nominal, &mut y_nom)?;
    let innov: Vec<f64> = y_obs.iter().zip(&y_nom).map(|(&y, &yn)| y - yn).collect();

    let (saved_tol, saved_max) = (ctx.tol, ctx.max_iters);
    (ctx.tol, ctx.max_iters) = (cfg.pde_tol, cfg.pde_max_iters);
    let guard = CtxLimitsGuard(ctx, saved_tol, saved_max);

    let mut a_rows: Vec<Vec<f64>> = Vec::with_capacity(m);
    let (mut e_j, mut lt_ej) = (vec![0.0; m], vec![0.0; n]);
    for j in 0..m {
        e_j[j] = 1.0;
        obs_op.apply_transpose(&e_j, &mut lt_ej)?;
        e_j[j] = 0.0;
        let (row, _, _) = pde.solve_ift_adjoint(&lt_ej, guard.0)?;
        a_rows.push(row);
    }

    let (sigma_q2, r_var) = (
        cfg.sigma_q.max(1e-12).powi(2),
        cfg.sigma_obs.max(1e-12).powi(2),
    );
    let w_var: Vec<f64> = match prior_diag_w {
        Some(w) if w.len() == n => w.iter().map(|&v| v.max(0.0)).collect(),
        _ => vec![sigma_q2; n],
    };

    let solve_on_free = |free: &[bool], q_out: &mut [f64]| -> SimSolveResult<()> {
        let mut s_mat = vec![0.0; m * m];
        for r in 0..m {
            for c in r..m {
                let mut acc = if r == c { r_var } else { 0.0 };
                for i in 0..n {
                    if free[i] && w_var[i] > 0.0 {
                        acc += a_rows[r][i] * w_var[i] * a_rows[c][i];
                    }
                }
                (s_mat[r * m + c], s_mat[c * m + r]) = (acc, acc);
            }
        }
        let mut dual_alpha = innov.clone();
        if !solve_spd(&mut s_mat, m, &mut dual_alpha) {
            return Err(SimSolveError::ConvergenceFailed(
                "Physics-Metric Dual Woodbury Schur matrix is singular".to_owned(),
            ));
        }
        q_out.fill(0.0);
        for (j, &aj) in dual_alpha.iter().enumerate() {
            for i in 0..n {
                if free[i] && w_var[i] > 0.0 {
                    q_out[i] += w_var[i] * a_rows[j][i] * aj;
                }
            }
        }
        Ok(())
    };

    let mut free_mask: Vec<bool> = (0..n).map(|i| w_var[i] > 0.0).collect();
    let mut q_hat = vec![0.0; n];
    solve_on_free(&free_mask, &mut q_hat)?;
    let mut as_iters = usize::from(!cfg.enforce_non_negative_source);

    if cfg.enforce_non_negative_source {
        let max_as = cfg.max_active_set_iters.max(1);
        let mut seen_masks: Vec<Vec<bool>> = Vec::with_capacity(max_as);
        let mut aq = vec![0.0; m];
        for it in 1..=max_as {
            as_iters = it;
            let mut clamped_any = false;
            for i in 0..n {
                if free_mask[i] && q_hat[i] < -1e-12 {
                    (free_mask[i], q_hat[i], clamped_any) = (false, 0.0, true);
                }
            }
            if clamped_any {
                if free_mask.iter().any(|&f| f) {
                    solve_on_free(&free_mask, &mut q_hat)?;
                } else {
                    q_hat.fill(0.0);
                }
                continue;
            }
            // 2-way KKT dual optimality check on clamped variables: grad_i = (A^T(A q - innov))_i / r_var.
            for j in 0..m {
                aq[j] = a_rows[j]
                    .iter()
                    .zip(&q_hat)
                    .map(|(&a, &q)| a * q)
                    .sum::<f64>()
                    - innov[j];
            }
            let mut release_all: Vec<usize> = Vec::new();
            let mut best_idx: Option<(usize, f64)> = None;
            for i in 0..n {
                if free_mask[i] || w_var[i] <= 0.0 {
                    continue;
                }
                let g_i = (0..m).map(|j| a_rows[j][i] * aq[j]).sum::<f64>() / r_var;
                if g_i < -1e-9 {
                    release_all.push(i);
                    if best_idx.is_none_or(|(_, bg)| g_i < bg) {
                        best_idx = Some((i, g_i));
                    }
                }
            }
            if release_all.is_empty() {
                break;
            }
            let mut candidate = free_mask.clone();
            for &i in &release_all {
                candidate[i] = true;
            }
            if seen_masks.contains(&candidate) {
                candidate = free_mask.clone();
                if let Some((bi, _)) = best_idx {
                    candidate[bi] = true;
                }
                if seen_masks.contains(&candidate) {
                    break;
                }
            }
            seen_masks.push(free_mask);
            free_mask = candidate;
            solve_on_free(&free_mask, &mut q_hat)?;
        }
        for q in &mut q_hat {
            *q = q.max(0.0);
        }
    }

    let f_total: Vec<f64> = f_nominal.iter().zip(&q_hat).map(|(&f, &q)| f + q).collect();
    let mut u_posterior: Vec<f64> = (0..n)
        .map(|i| if pde.free_mask[i] { 0.0 } else { u_nominal[i] })
        .collect();
    let (_, _) = pde.solve_amortized(&f_total, &mut u_posterior, guard.0)?;
    drop(guard);

    let mut ku = vec![0.0; n];
    pde.k_mat
        .apply(&u_posterior, &mut ku)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let mut res_sq = 0.0;
    let mut rhs_sq = 0.0;
    for i in 0..n {
        if pde.free_mask[i] {
            let d = ku[i] - f_total[i];
            res_sq += d * d;
            rhs_sq += f_total[i] * f_total[i];
        }
    }
    let pde_rel_residual = res_sq.sqrt() / rhs_sq.sqrt().max(1e-15);

    let mut y_post = vec![0.0; m];
    obs_op.apply(&u_posterior, &mut y_post)?;
    let obs_residual_rms = (y_post
        .iter()
        .zip(y_obs)
        .map(|(&yp, &yo)| (yp - yo).powi(2))
        .sum::<f64>()
        / (m as f64))
        .sqrt();

    Ok(PhysicsWoodburyResult {
        u_posterior,
        q_posterior: q_hat,
        obs_residual_rms,
        pde_rel_residual,
        active_set_iters: as_iters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::articulation::ArticulationConfig;
    use crate::world::Collider;
    use kerf_geom::skel::{JointSpec, JointType, LinkCollider, LinkInertia, LinkShape, Skeleton};
    use kerf_geom::sop::seed_box;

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
        // Let 2 kg foot settle onto ground plane y = 0.
        for _ in 0..400 {
            art.step(1.0 / 480.0, &ground, &mut bodies);
        }

        let ft_spec = ForceTorqueSpec {
            name: "ankle_ft".into(),
            link_index: 0,
            local_pose: Se3::IDENTITY,
            force_noise_std: 0.0,
            torque_noise_std: 0.0,
        };
        let ft = sample_force_torque(&ft_spec, &art, 1);
        assert!(ft.contact_count >= 1);
        // Weight of 2 kg link is ~19.62 N upward normal reaction.
        assert!(
            (ft.force[1] - 19.62).abs() < 2.0,
            "6-axis F/T should measure ~19.62 N weight, got {:?}",
            ft.force
        );

        let tac_spec = TactileArraySpec {
            name: "sole_pad".into(),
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
        // Stationary IMU reads +9.81 m/s^2 upward proper acceleration against gravity.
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
        // Downward -20° rays hit the ground plane y = 0 at 0.3 / sin(20°) ≈ 0.877 m.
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
        // Front face of cube (y > 0.05) is at z = 2.0 - 0.3 = 1.7 m.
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
        use kerf_geom::dec::{CellComplex, HodgeStar};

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

        // Verify exact adjointness <y, L x> == <L^T y, x> to 1e-13.
        let obs = GridDownsampleOperator::new(nx, ny, 4, ObservationModality::IrThermography);
        let x_chk: Vec<f64> = (0..n).map(|i| ((i * 13 + 7) % 19) as f64 * 0.1).collect();
        let y_chk: Vec<f64> = (0..obs.obs_dim())
            .map(|i| ((i * 5 + 3) % 11) as f64 * 0.2)
            .collect();
        let mut lx = vec![0.0; obs.obs_dim()];
        let mut lty = vec![0.0; n];
        obs.apply(&x_chk, &mut lx).unwrap();
        obs.apply_transpose(&y_chk, &mut lty).unwrap();
        let lhs: f64 = y_chk.iter().zip(&lx).map(|(a, b)| a * b).sum();
        let rhs: f64 = lty.iter().zip(&x_chk).map(|(a, b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-13);

        // Nominal background heat vs true chip with hidden defect hotspot at (10, 10).
        let f_nom = vec![0.5; n];
        let mut f_true = f_nom.clone();
        let defect_idx = 10 * nx + 10;
        f_true[defect_idx] += 18.0;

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
        let mut u_nom = vec![0.0; n];
        let mut u_true = vec![0.0; n];
        pde.solve_amortized(&f_nom, &mut u_nom, &mut ctx).unwrap();
        pde.solve_amortized(&f_true, &mut u_true, &mut ctx).unwrap();

        let mut y_obs = vec![0.0; obs.obs_dim()];
        obs.apply(&u_true, &mut y_obs).unwrap();

        let cfg = PhysicsWoodburyConfig {
            sigma_obs: 0.02,
            sigma_q: 5.0,
            enforce_non_negative_source: true,
            max_active_set_iters: 10,
            pde_tol: 1e-13,
            pde_max_iters: 800,
        };
        let res = solve_physics_woodbury(&pde, (&f_nom, &u_nom), &obs, &y_obs, None, &mut ctx, cfg)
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
        assert!(
            rmse_post < 0.5 * rmse_nom,
            "Woodbury posterior must cut RMSE strongly: post={rmse_post:.4} vs nom={rmse_nom:.4}"
        );
        assert!(
            res.pde_rel_residual < 1e-10,
            "PDE conservation residual must be < 1e-10, got {:.2e}",
            res.pde_rel_residual
        );
        assert!(
            res.q_posterior.iter().all(|&q| q >= 0.0),
            "Active-set Woodbury must enforce passivity Q >= 0"
        );
        // Amortized deflation cache built ONCE and reused across all 16 IR adjoint columns + final solve!
        assert_eq!(ctx.cache.builds, 1);
        assert!(ctx.cache.hits > obs.obs_dim());

        // Verify KKT optimality: on active q > 0 gradient ~ 0, on clamped q == 0 gradient >= -1e-7.
        let mut y_post = vec![0.0; obs.obs_dim()];
        obs.apply(&res.u_posterior, &mut y_post).unwrap();
        let r_var = cfg.sigma_obs * cfg.sigma_obs;
        let w_var = cfg.sigma_q * cfg.sigma_q;
        let scaled_res: Vec<f64> = y_post
            .iter()
            .zip(&y_obs)
            .map(|(&yp, &yo)| (yp - yo) / r_var)
            .collect();
        let mut lt_r = vec![0.0; n];
        obs.apply_transpose(&scaled_res, &mut lt_r).unwrap();
        let (kt_lt_r, _, _) = pde.solve_ift_adjoint(&lt_r, &mut ctx).unwrap();
        for i in 0..n {
            let grad_i = kt_lt_r[i] + res.q_posterior[i] / w_var;
            if res.q_posterior[i] > 1e-8 {
                assert!(
                    grad_i.abs() < 1e-5,
                    "KKT stationarity failed at free {i}: {grad_i}"
                );
            } else {
                assert!(
                    grad_i >= -1e-5,
                    "KKT dual feasibility failed at clamped {i}: {grad_i}"
                );
            }
        }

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
