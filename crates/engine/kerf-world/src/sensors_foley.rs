//! Multimodal Physical AI Sensor Suite & Physics-Synchronized Modal Foley Audio Bridge.
//!
//! Connects [`kerf_sim::sensors`] (6-axis Force/Torque, Tactile taxel arrays, MEMS IMUs, and
//! `TriangleBvh` 3D LiDAR) and [`kerf_audio::foley`] (48 kHz stereo Modal Impact & Friction
//! synthesis) directly to [`crate::env::SimEnv`] and [`kerf_sim::fracture::BreakEvent`]s while
//! respecting `kerf-layers` domain isolation (`kerf-sim` and `kerf-audio` remain independent peer
//! compute domains orchestrated here at Layer 2).

use kerf_audio::foley::{
    encode_wav_stereo_48k, synthesize_custom_modal_foley, synthesize_foley, CustomModalImpact,
    FoleyEvent, FoleyListener, ModalMaterial, ModalMode,
};
use kerf_geom::bvh::TriangleBvh;
use kerf_geom::lie::Se3;
use kerf_model::time::FLICKS_PER_SECOND;
use kerf_model::Time;
use kerf_sim::articulation::ArticulationContactPatch;
use kerf_sim::fracture::BreakEvent;
use kerf_sim::sensors::{
    sample_force_torque, sample_tactile_array, scan_lidar, ForceTorqueReading, ForceTorqueSpec,
    ImuReading, ImuSpec, ImuState, LidarScan, LidarSpec, TactileArrayReading, TactileArraySpec,
};
use kerf_sim::surface::SurfaceModalBasis;
use serde::{Deserialize, Serialize};

use crate::env::{EnvCameraSpec, SimEnv};

/// Build a matched left/right stereo camera pair (either world-fixed or link-mounted) separated by
/// `baseline_m` along the camera's local `+X` axis.
pub fn stereo_camera_pair(
    name_prefix: &str,
    eye: [f64; 3],
    target: [f64; 3],
    baseline_m: f64,
    resolution: [u32; 2],
    fov_y_deg: f64,
    mount_link: Option<usize>,
) -> [EnvCameraSpec; 2] {
    let [width, height] = resolution;
    let half = 0.5 * baseline_m.abs();
    if mount_link.is_some() {
        [
            EnvCameraSpec {
                name: format!("{name_prefix}_left"),
                width,
                height,
                fov_y_deg,
                eye,
                target,
                mount_link,
                mount_offset: Se3::from_translation([-half, 0.0, 0.0]),
            },
            EnvCameraSpec {
                name: format!("{name_prefix}_right"),
                width,
                height,
                fov_y_deg,
                eye,
                target,
                mount_link,
                mount_offset: Se3::from_translation([half, 0.0, 0.0]),
            },
        ]
    } else {
        // Compute right axis perpendicular to forward and world +Y.
        let fwd = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
        let right_raw = [fwd[2], 0.0, -fwd[0]];
        let r_len = (right_raw[0] * right_raw[0] + right_raw[2] * right_raw[2]).sqrt();
        let right = if r_len > 1e-9 {
            [right_raw[0] / r_len, 0.0, right_raw[2] / r_len]
        } else {
            [1.0, 0.0, 0.0]
        };
        let shift = |s: f64, p: [f64; 3]| [p[0] + s * right[0], p[1], p[2] + s * right[2]];
        [
            EnvCameraSpec {
                name: format!("{name_prefix}_left"),
                width,
                height,
                fov_y_deg,
                eye: shift(-half, eye),
                target: shift(-half, target),
                mount_link: None,
                mount_offset: Se3::IDENTITY,
            },
            EnvCameraSpec {
                name: format!("{name_prefix}_right"),
                width,
                height,
                fov_y_deg,
                eye: shift(half, eye),
                target: shift(half, target),
                mount_link: None,
                mount_offset: Se3::IDENTITY,
            },
        ]
    }
}

/// Complete non-visual Physical AI sensor suite attached to a [`SimEnv`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SensorSuiteSpec {
    #[serde(default)]
    pub force_torque: Vec<ForceTorqueSpec>,
    #[serde(default)]
    pub tactile: Vec<TactileArraySpec>,
    #[serde(default)]
    pub imus: Vec<ImuSpec>,
    #[serde(default)]
    pub lidars: Vec<LidarSpec>,
}

impl SensorSuiteSpec {
    pub fn is_empty(&self) -> bool {
        self.force_torque.is_empty()
            && self.tactile.is_empty()
            && self.imus.is_empty()
            && self.lidars.is_empty()
    }
}

/// All multimodal non-visual sensor readings captured at a single simulation step.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SensorSuiteReading {
    pub time_sec: f64,
    pub force_torque: Vec<ForceTorqueReading>,
    pub tactile: Vec<TactileArrayReading>,
    pub imus: Vec<ImuReading>,
    pub lidars: Vec<LidarScan>,
}

/// Stateful runner sampling all configured non-visual sensors and recording synchronized foley
/// acoustic events across a [`SimEnv`] episode.
#[derive(Clone, Debug)]
pub struct MultimodalSensorRig {
    pub spec: SensorSuiteSpec,
    imu_states: Vec<ImuState>,
    seed: u64,
    step_counter: u64,
    foley_events: Vec<FoleyEvent>,
}

impl MultimodalSensorRig {
    pub fn new(spec: SensorSuiteSpec, seed: u64) -> Self {
        let imu_states = spec
            .imus
            .iter()
            .enumerate()
            .map(|(i, s)| {
                ImuState::new(
                    s.clone(),
                    seed.wrapping_add((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                )
            })
            .collect();
        Self {
            spec,
            imu_states,
            seed,
            step_counter: 0,
            foley_events: Vec::new(),
        }
    }

    /// Recorded physics-synchronized acoustic events accumulated over the episode.
    pub fn foley_events(&self) -> &[FoleyEvent] {
        &self.foley_events
    }

    /// Sample all Force/Torque, Tactile, IMU, and BVH LiDAR sensors from `env`, and record any
    /// contact impulses / friction scrapes as synchronized [`FoleyEvent`]s.
    pub fn sample(
        &mut self,
        env: &SimEnv,
        dt: f64,
        contact_material: ModalMaterial,
    ) -> SensorSuiteReading {
        self.step_counter = self.step_counter.wrapping_add(1);
        let step_seed = self
            .seed
            .wrapping_add(self.step_counter.wrapping_mul(0xbf58_476d_1ce4_e5b9));

        let force_torque = self
            .spec
            .force_torque
            .iter()
            .enumerate()
            .map(|(i, s)| {
                sample_force_torque(s, &env.articulation, step_seed.wrapping_add(i as u64))
            })
            .collect();

        let tactile = self
            .spec
            .tactile
            .iter()
            .map(|s| sample_tactile_array(s, &env.articulation))
            .collect();

        let imus = self
            .imu_states
            .iter_mut()
            .map(|imu| imu.sample(&env.articulation, dt))
            .collect();

        let lidars = if self.spec.lidars.is_empty() {
            Vec::new()
        } else {
            let mesh = collect_env_bvh_mesh(env);
            let bvh = TriangleBvh::build(&mesh.positions, &mesh.triangles);
            self.spec
                .lidars
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    let world_pose = match l
                        .mount_link
                        .and_then(|li| env.articulation.link_poses().get(li).copied())
                    {
                        Some(lp) => lp.compose(&l.pose),
                        None => l.pose,
                    };
                    scan_lidar(
                        l,
                        world_pose,
                        &bvh,
                        &mesh.normals,
                        Some(env.spec.ground_y),
                        step_seed.wrapping_add(100 + i as u64),
                    )
                })
                .collect()
        };

        // Record contact patches as synchronized foley audio events.
        let new_events = contact_patches_to_foley(
            env.time_sec,
            dt,
            env.articulation.contacts(),
            contact_material,
        );
        self.foley_events.extend(new_events);

        // Record coupled MPM / fluid turbulence and cloth rustle on the same Flicks stream.
        if let Some(mp) = env.multiphysics.as_ref() {
            self.foley_events
                .extend(multiphysics_to_foley(env.time_sec, dt, mp));
        }

        SensorSuiteReading {
            time_sec: env.time_sec,
            force_torque,
            tactile,
            imus,
            lidars,
        }
    }

    /// Synthesize the full episode's physics-synchronized 48 kHz stereo foley audio as WAV bytes.
    pub fn render_foley_wav(&self, duration_sec: f64, listener: FoleyListener) -> Vec<u8> {
        let pcm = synthesize_foley(&self.foley_events, duration_sec, listener);
        encode_wav_stereo_48k(&pcm)
    }

    /// Synthesize the episode's physics foley through the shared scene [`TriangleBvh`] acoustic
    /// transfer operator ($\mathcal{P}_{4\text{D}}$) from `camera_idx`'s `Se3` pose.
    pub fn render_spatial_foley_wav(
        &self,
        env: &SimEnv,
        camera_idx: usize,
        duration_sec: f64,
    ) -> Vec<u8> {
        let mesh = env.build_acoustic_bvh_mesh();
        let mut scene = kerf_geom::acoustics::AcousticScene::new(&mesh.bvh, &mesh.normals);
        if !mesh.materials.is_empty() {
            scene.tri_materials = Some(&mesh.materials);
        }
        scene.ground_y = Some(env.spec.ground_y);
        let listener_pose = env
            .resolved_camera_poses()
            .get(camera_idx)
            .copied()
            .unwrap_or(Se3::IDENTITY);
        let listener = kerf_geom::acoustics::AcousticListener::new(listener_pose, [0.0; 3]);
        let pcm = kerf_audio::synthesize_foley_spatial(
            &self.foley_events,
            duration_sec,
            &scene,
            listener,
        );
        encode_wav_stereo_48k(&pcm)
    }
}

/// Convert RBD fracture [`BreakEvent`]s into timestamp-exact [`FoleyEvent::Fracture`] cues.
pub fn break_events_to_foley(events: &[BreakEvent], material: ModalMaterial) -> Vec<FoleyEvent> {
    events
        .iter()
        .enumerate()
        .map(|(i, ev)| {
            // Subtle deterministic pitch variation per shard bond so multi-shard breaks sound rich.
            let pitch = 0.85 + ((i * 37) % 10) as f64 * 0.04;
            FoleyEvent::Fracture {
                time: ev.time,
                impulse: ev.impulse.abs(),
                shard_count: 3 + ((i as u32) % 4),
                position: ev.anchor,
                material,
                pitch_scale: pitch,
            }
        })
        .collect()
}

/// Extract fluid/MPM turbulence splashes and coupled cloth rustle excitations from a live
/// [`kerf_sim::coupling::CoupledMultiphysicsWorld`] onto the unified `Flicks` timeline.
pub fn multiphysics_to_foley(
    time_sec: f64,
    dt: f64,
    mp: &kerf_sim::coupling::CoupledMultiphysicsWorld,
) -> Vec<FoleyEvent> {
    let time = Time::from_flicks((time_sec * FLICKS_PER_SECOND as f64).round() as i64);
    let dur = dt.max(0.015);
    let mut out = Vec::new();

    if let Some(mpm) = mp.mpm.as_ref() {
        let particles = mpm.particles();
        if !particles.is_empty() {
            let mut ke = 0.0f64;
            let mut com = [0.0f64; 3];
            let mut mass_sum = 0.0f64;
            let mut fast_count = 0usize;
            for p in particles {
                let v2 = p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2];
                if v2.is_finite() {
                    ke += 0.5 * p.mass.max(1e-6) * v2;
                    if v2 > 0.25 {
                        fast_count += 1;
                    }
                }
                let m = p.mass.max(1e-6);
                com[0] += p.pos[0] * m;
                com[1] += p.pos[1] * m;
                com[2] += p.pos[2] * m;
                mass_sum += m;
            }
            if ke > 0.02 && mass_sum > 0.0 {
                let pos = [com[0] / mass_sum, com[1] / mass_sum, com[2] / mass_sum];
                let splash_rate =
                    (6.0 + 40.0 * (fast_count as f64 / particles.len() as f64)).clamp(4.0, 60.0);
                let viscosity = match mpm.config().material {
                    kerf_sim::mpm::MpmMaterial::Liquid { .. } => 0.15,
                    kerf_sim::mpm::MpmMaterial::Snow { .. } => 0.85,
                    _ => 0.65,
                };
                out.push(FoleyEvent::FluidTurbulence {
                    time,
                    duration_sec: dur,
                    kinetic_energy: ke * 10.0,
                    splash_rate,
                    position: pos,
                    viscosity,
                });
            }
        }
    }

    if let Some(fluid) = mp.fluid.as_ref() {
        let density = fluid.density_slice();
        let mut active_cells = 0usize;
        let mut density_sum = 0.0f64;
        for &d in density {
            if d > 0.05 && d.is_finite() {
                active_cells += 1;
                density_sum += f64::from(d);
            }
        }
        if active_cells > 8 {
            let [nx, ny, nz] = fluid.dims();
            let total = (nx * ny * nz).max(1) as f64;
            let energy = (density_sum / total.sqrt()).clamp(0.05, 10.0);
            out.push(FoleyEvent::FluidTurbulence {
                time,
                duration_sec: dur,
                kinetic_energy: energy,
                splash_rate: 18.0,
                position: [0.0, 0.5, 0.0],
                viscosity: 0.30,
            });
        }
    }

    if let Some((spec, state)) = mp.cloth.as_ref() {
        let mut v2_sum = 0.0f64;
        let mut free_n = 0usize;
        let mut center = [0.0f64; 3];
        for (i, v) in state.velocities.iter().enumerate() {
            if spec.pinned.get(i).copied().unwrap_or(false) {
                continue;
            }
            let s2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            if s2.is_finite() {
                v2_sum += s2;
                free_n += 1;
            }
            if let Some(&p) = state.positions.get(i) {
                center[0] += p[0];
                center[1] += p[1];
                center[2] += p[2];
            }
        }
        if free_n > 0 {
            let rms_speed = (v2_sum / free_n as f64).sqrt();
            if rms_speed > 0.15 {
                let inv = 1.0 / free_n as f64;
                out.push(FoleyEvent::ClothRustle {
                    time,
                    duration_sec: dur,
                    speed: rms_speed,
                    area_strain: (rms_speed * 0.05).clamp(0.0, 0.5),
                    position: [center[0] * inv, center[1] * inv, center[2] * inv],
                    softness: 0.45,
                });
            }
        }
    }

    out
}

/// Convert live [`ArticulationContactPatch`]es at `time_sec` into synchronized impact/friction
/// [`FoleyEvent`]s.
pub fn contact_patches_to_foley(
    time_sec: f64,
    dt: f64,
    patches: &[ArticulationContactPatch],
    material: ModalMaterial,
) -> Vec<FoleyEvent> {
    let time = Time::from_flicks((time_sec * FLICKS_PER_SECOND as f64).round() as i64);
    let mut out = Vec::new();
    for p in patches {
        let fn_mag =
            (p.normal_force[0].powi(2) + p.normal_force[1].powi(2) + p.normal_force[2].powi(2))
                .sqrt();
        let imp = fn_mag * dt;
        if imp > 0.05 {
            out.push(FoleyEvent::Impact {
                time,
                impulse: imp,
                position: p.world_point,
                material,
                pitch_scale: 1.0,
            });
        }
        if p.slip_speed > 0.05 && fn_mag > 1.0 {
            out.push(FoleyEvent::Friction {
                time,
                duration_sec: dt.max(0.01),
                normal_force: fn_mag,
                slip_speed: p.slip_speed,
                position: p.world_point,
                material,
            });
        }
    }
    out
}

struct EnvBvhMesh {
    positions: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    normals: Vec<[f64; 3]>,
}

/// Collect dynamic prop + articulation bounding meshes into a flat triangle soup for LiDAR BVH.
fn collect_env_bvh_mesh(env: &SimEnv) -> EnvBvhMesh {
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    let mut normals = Vec::new();

    for (bi, body) in env.props.iter().enumerate() {
        let half = match env.spec.props.get(bi).map(|p| p.shape) {
            Some(crate::env::PropShapeSpec::Box { half_extents }) => half_extents,
            Some(crate::env::PropShapeSpec::Sphere { radius }) => [radius; 3],
            None => continue,
        };
        if let Ok(mesh) =
            kerf_geom::sop::seed_box([2.0 * half[0], 2.0 * half[1], 2.0 * half[2]], [1, 1, 1])
        {
            let base = positions.len() as u32;
            for &p in &mesh.positions {
                positions.push(body.pose.apply_point(p));
            }
            for tri in mesh.triangulate_point_indices() {
                let p0 = positions[base as usize + tri[0] as usize];
                let p1 = positions[base as usize + tri[1] as usize];
                let p2 = positions[base as usize + tri[2] as usize];
                let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let n = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
                triangles.push([base + tri[0], base + tri[1], base + tri[2]]);
                normals.push([n[0] / l, n[1] / l, n[2] / l]);
            }
        }
    }
    EnvBvhMesh {
        positions,
        triangles,
        normals,
    }
}

/// Convert a physical impact on vertex `vertex_idx` of a DEC [`SurfaceModalBasis`] into a
/// geometry-exact [`CustomModalImpact`] cue for [`kerf_audio::foley::synthesize_custom_modal_foley`].
///
/// Respects `kerf-layers` domain isolation: `kerf-sim` extracts DEC eigenmodes $(L_+ \phi = \lambda M \phi)$,
/// `kerf-audio` synthesizes 2-pole damped modal banks, and `kerf-world` bridges them here.
pub fn surface_impact_to_custom_modal(
    basis: &SurfaceModalBasis,
    vertex_idx: usize,
    time: Time,
    impulse: f64,
    position: [f64; 3],
) -> CustomModalImpact {
    let modes = basis
        .modal_gains_at_vertex(vertex_idx)
        .into_iter()
        .map(|(freq_hz, decay_rate, gain)| ModalMode {
            freq_hz,
            decay_rate,
            gain,
        })
        .collect();
    CustomModalImpact {
        time,
        impulse: impulse.abs(),
        position,
        modes,
        pitch_scale: 1.0,
    }
}

/// Synthesize 48 kHz stereo physical foley audio directly from geometry-derived DEC modal impacts.
pub fn synthesize_surface_modal_foley(
    impacts: &[CustomModalImpact],
    duration_sec: f64,
    listener: FoleyListener,
) -> Vec<f32> {
    synthesize_custom_modal_foley(impacts, duration_sec, listener)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{
        ActionMode, DiffusionMetadata, EnvAction, EnvPropSpec, EnvSpec, PropShapeSpec,
    };

    const FOOT_URDF: &str = r#"<?xml version="1.0"?>
<robot name="foot_bot">
  <link name="base">
    <inertial><mass value="3.0"/><inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/></inertial>
    <collision><geometry><sphere radius="0.1"/></geometry></collision>
  </link>
  <link name="foot">
    <inertial><mass value="2.0"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
    <collision><geometry><sphere radius="0.1"/></geometry></collision>
  </link>
  <joint name="slide" type="prismatic">
    <parent link="base"/><child link="foot"/>
    <origin xyz="0 0.14 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.5" upper="0.5" effort="50" velocity="5"/>
  </joint>
</robot>"#;

    #[test]
    fn multimodal_sensor_rig_captures_ft_tactile_imu_lidar_stereo_and_synced_foley_wav() {
        let stereo = stereo_camera_pair(
            "head",
            [0.0, 0.6, 1.5],
            [0.0, 0.2, 0.0],
            0.12,
            [32, 24],
            50.0,
            None,
        );
        let spec = EnvSpec {
            name: "foot_bot".into(),
            skeleton: None,
            urdf_xml: Some(FOOT_URDF.into()),
            mesh_graph: None,
            base_pose: Se3::IDENTITY,
            initial_q: vec![0.0],
            props: vec![EnvPropSpec {
                name: "target_box".into(),
                entity_id: 1001,
                shape: PropShapeSpec::Box {
                    half_extents: [0.25, 0.25, 0.25],
                },
                mass: 1.0,
                initial_pos: [0.0, 0.25, 1.5],
                color: [0.8, 0.2, 0.2],
                friction: 0.5,
                restitution: 0.2,
                acoustic_material: "concrete".into(),
            }],
            ground_y: 0.0,
            gravity: [0.0, -9.81, 0.0],
            fps: 24.0,
            substeps: 8,
            max_steps: 20,
            action_mode: ActionMode::Torque { max_effort: 50.0 },
            cameras: stereo.to_vec(),
            light_dir: [0.4, 0.8, 0.4],
            light_color: [1.0, 1.0, 1.0],
            ambient: [0.15, 0.15, 0.18],
            goal_pos: None,
            diffusion: DiffusionMetadata::default(),
            sensors: SensorSuiteSpec::default(),
            record_foley: false,
            foley_material: "concrete".into(),
            mpm: None,
            fluid: None,
            rods: Vec::new(),
            field_wrangle: None,
            field_params: [0.0; 8],
            acoustic_emitters: Vec::new(),
        };

        let mut env = SimEnv::new(spec).unwrap();
        env.reset(7, None).unwrap();

        let rig_spec = SensorSuiteSpec {
            force_torque: vec![ForceTorqueSpec {
                name: "foot_ft".into(),
                link_index: 1,
                local_pose: Se3::IDENTITY,
                force_noise_std: 0.0,
                torque_noise_std: 0.0,
            }],
            tactile: vec![TactileArraySpec {
                name: "foot_pad".into(),
                link_index: 1,
                local_pose: Se3::IDENTITY,
                rows: 4,
                cols: 4,
                size: [0.16, 0.16],
                kernel_sigma: 0.03,
            }],
            imus: vec![ImuSpec {
                name: "foot_imu".into(),
                link_index: 1,
                local_pose: Se3::IDENTITY,
                accel_noise_std: 0.005,
                gyro_noise_std: 0.001,
                accel_bias_walk: 0.01,
                gyro_bias_walk: 0.002,
            }],
            lidars: vec![LidarSpec {
                name: "front_lidar".into(),
                mount_link: None,
                pose: Se3::from_translation([0.0, 0.25, 0.0]),
                h_beams: 24,
                v_beams: 4,
                h_fov_deg: 90.0,
                v_fov_deg: [-15.0, 15.0],
                min_range: 0.1,
                max_range: 10.0,
                range_noise_std: 0.0,
            }],
        };

        let mut rig = MultimodalSensorRig::new(rig_spec, 99);
        let mut last_read = SensorSuiteReading::default();
        for _ in 0..8 {
            env.step(&EnvAction { values: vec![0.0] }).unwrap();
            last_read = rig.sample(&env, 1.0 / 24.0, ModalMaterial::Metal);
        }

        assert_eq!(last_read.force_torque.len(), 1);
        assert!(last_read.force_torque[0].normal_force_norm > 5.0);
        assert!(last_read.tactile[0].total_normal_force > 5.0);
        assert_eq!(last_read.imus.len(), 1);
        assert!(last_read.lidars[0].points.len() > 20);
        assert!(
            !rig.foley_events().is_empty(),
            "foot contact must emit synchronized foley events"
        );
        let wav = rig.render_foley_wav(0.5, FoleyListener::default());
        assert_eq!(&wav[0..4], b"RIFF");
        assert!(wav.len() > 44);
    }

    #[test]
    fn fracture_break_events_synthesize_synced_modal_foley_audio() {
        let breaks = [
            BreakEvent {
                time: Time::from_flicks(FLICKS_PER_SECOND / 10),
                piece_a: 0,
                piece_b: 1,
                anchor: [-0.5, 0.5, 0.0],
                impulse: 120.0,
            },
            BreakEvent {
                time: Time::from_flicks(FLICKS_PER_SECOND / 5),
                piece_a: 1,
                piece_b: 2,
                anchor: [0.5, 0.6, 0.0],
                impulse: 80.0,
            },
        ];
        let events = break_events_to_foley(&breaks, ModalMaterial::Concrete);
        assert_eq!(events.len(), 2);
        let pcm = synthesize_foley(&events, 0.5, FoleyListener::default());
        let peak = pcm.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 0.1, "fracture foley peak too quiet: {peak}");
    }

    #[test]
    fn dec_surface_modal_eigenmodes_synthesize_geometry_dependent_stereo_foley() {
        use kerf_sim::surface::SurfaceMeshSpec;
        use kerf_sim::world::DEFAULT_STEP_FLICKS;

        let make_plate = |scale: f64| {
            let mut pos = Vec::new();
            for j in 0..6 {
                for i in 0..6 {
                    pos.push([
                        (i as f64 / 5.0 - 0.5) * scale,
                        0.0,
                        (j as f64 / 5.0 - 0.5) * scale,
                    ]);
                }
            }
            let mut tris = Vec::new();
            for j in 0..5 {
                for i in 0..5 {
                    let v00 = (j * 6 + i) as u32;
                    let v10 = v00 + 1;
                    let v01 = v00 + 6;
                    let v11 = v01 + 1;
                    tris.push([v00, v10, v11]);
                    tris.push([v00, v11, v01]);
                }
            }
            let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
            for j in 0..6 {
                for i in 0..6 {
                    if i == 0 || i == 5 || j == 0 || j == 5 {
                        spec.pinned[j * 6 + i] = true;
                    }
                }
            }
            spec
        };

        let small_plate = make_plate(0.4);
        let large_plate = make_plate(1.2);
        let small_basis = small_plate.extract_modal_frequencies(8, 2.0e5, 4.0, 2e-6);
        let large_basis = large_plate.extract_modal_frequencies(8, 2.0e5, 4.0, 2e-6);

        let small_hit = surface_impact_to_custom_modal(
            &small_basis,
            2 * 6 + 2,
            Time::from_flicks(FLICKS_PER_SECOND / 20),
            60.0,
            [0.0, 0.2, 0.0],
        );
        let large_hit = surface_impact_to_custom_modal(
            &large_basis,
            2 * 6 + 2,
            Time::from_flicks(FLICKS_PER_SECOND / 20),
            60.0,
            [0.0, 0.2, 0.0],
        );
        assert!(
            small_hit.modes[0].freq_hz > large_hit.modes[0].freq_hz * 2.5,
            "smaller plate must resonate at much higher fundamental frequency ({} vs {})",
            small_hit.modes[0].freq_hz,
            large_hit.modes[0].freq_hz
        );

        let pcm_small = synthesize_surface_modal_foley(&[small_hit], 0.4, FoleyListener::default());
        let pcm_large = synthesize_surface_modal_foley(&[large_hit], 0.4, FoleyListener::default());
        let fp_small = kerf_audio::atlas::extract_fingerprint(&pcm_small);
        let fp_large = kerf_audio::atlas::extract_fingerprint(&pcm_large);
        assert!(
            fp_small.brightness > fp_large.brightness,
            "smaller physical plate impact must sound brighter than larger plate ({} vs {})",
            fp_small.brightness,
            fp_large.brightness
        );
    }
}
