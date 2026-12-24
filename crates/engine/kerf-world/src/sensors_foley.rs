//! Multimodal Physical AI Sensor Suite & Physics-Synchronized Modal Foley Audio Bridge.
//!
//! Connects [`kerf_sim::sensors`] (6-axis Force/Torque, Tactile taxel arrays, MEMS IMUs, and
//! `TriangleBvh` 3D LiDAR) and [`kerf_sim::acoustics`] (48 kHz 5-Atom Exterior-GENERIC modal
//! foley & 3-Band Hybrid Room Acoustics) directly to [`crate::env::SimEnv`] and
//! [`kerf_sim::fracture::BreakEvent`]s.

use std::collections::BTreeMap;

use kerf_geom::lie::{Quat, Se3};
use kerf_model::time::FLICKS_PER_SECOND;
use kerf_model::world::{
    AnnotationInterpolation, AnnotationOrigin, AnnotationTable, AnnotationValue, ControlAnnotation,
};
use kerf_model::Time;
use kerf_sim::acoustics::{
    encode_wav_stereo_48k, synthesize_custom_modal_foley, synthesize_foley,
    synthesize_foley_spatial, CustomModalImpact, FoleyEvent, FoleyListener, ModalMaterial,
    ModalMode,
};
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
                mount_articulation: 0,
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
                mount_articulation: 0,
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
                mount_articulation: 0,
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
                mount_articulation: 0,
                mount_link: None,
                mount_offset: Se3::IDENTITY,
            },
        ]
    }
}

/// World-fixed or link-mounted physical 3D stereo microphone (`SensorKind::AcousticMic`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticMicSpec {
    pub name: String,
    #[serde(default)]
    pub articulation_index: usize,
    #[serde(default)]
    pub mount_link: Option<usize>,
    #[serde(default)]
    pub pose: Se3,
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
    #[serde(default)]
    pub acoustic_mics: Vec<AcousticMicSpec>,
}

impl SensorSuiteSpec {
    pub fn is_empty(&self) -> bool {
        self.force_torque.is_empty()
            && self.tactile.is_empty()
            && self.imus.is_empty()
            && self.lidars.is_empty()
            && self.acoustic_mics.is_empty()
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

/// Stateful runner sampling all configured non-visual sensors, recording synchronized foley
/// acoustic events, and auto-recording physical events into an [`AnnotationTable`].
#[derive(Clone, Debug)]
pub struct MultimodalSensorRig {
    pub spec: SensorSuiteSpec,
    imu_states: Vec<ImuState>,
    seed: u64,
    step_counter: u64,
    foley_events: Vec<FoleyEvent>,
    prev_prop_vels: Vec<[f64; 3]>,
    annotations: AnnotationTable,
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
            prev_prop_vels: Vec::new(),
            annotations: AnnotationTable::new(),
        }
    }

    /// Recorded physics-synchronized acoustic events accumulated over the episode.
    pub fn foley_events(&self) -> &[FoleyEvent] {
        &self.foley_events
    }

    /// Auto-recorded Layer-P physical events (impacts, fractures, acoustic peaks) in exact Flicks.
    pub fn recorded_annotations(&self) -> &AnnotationTable {
        &self.annotations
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
                let art = env
                    .articulation_at(s.articulation_index)
                    .unwrap_or(&env.articulation);
                sample_force_torque(s, art, step_seed.wrapping_add(i as u64))
            })
            .collect();

        let tactile = self
            .spec
            .tactile
            .iter()
            .map(|s| {
                let art = env
                    .articulation_at(s.articulation_index)
                    .unwrap_or(&env.articulation);
                sample_tactile_array(s, art)
            })
            .collect();

        let imus = self
            .imu_states
            .iter_mut()
            .map(|imu| {
                let art = env
                    .articulation_at(imu.spec.articulation_index)
                    .unwrap_or(&env.articulation);
                imu.sample(art, dt)
            })
            .collect();

        let lidars = if self.spec.lidars.is_empty() {
            Vec::new()
        } else {
            let mesh = env.cached_acoustic_bvh_mesh();
            self.spec
                .lidars
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    let world_pose = match l.mount_link.and_then(|li| {
                        env.articulation_at(l.articulation_index)
                            .and_then(|art| art.link_poses().get(li).copied())
                    }) {
                        Some(lp) => lp.compose(&l.pose),
                        None => l.pose,
                    };
                    scan_lidar(
                        l,
                        world_pose,
                        &mesh.bvh,
                        &mesh.normals,
                        Some(env.spec.ground_y),
                        step_seed.wrapping_add(100 + i as u64),
                    )
                })
                .collect()
        };

        // Record contact patches across ALL articulations as synchronized foley audio events.
        self.foley_events.extend(contact_patches_to_foley(
            env.time_sec,
            dt,
            env.articulation.contacts(),
            contact_material,
        ));
        for extra in &env.extra_articulations {
            self.foley_events.extend(contact_patches_to_foley(
                env.time_sec,
                dt,
                extra.domain.contacts(),
                contact_material,
            ));
        }

        // Record dynamic rigid-prop impact impulses (e.g. ground or prop-prop bounces).
        if env.step_index > 0 && self.prev_prop_vels.len() == env.props.len() {
            let g = env.spec.gravity;
            let time = Time::from_flicks((env.time_sec * FLICKS_PER_SECOND as f64).round() as i64);
            for (i, (body, prev_v)) in env.props.iter().zip(self.prev_prop_vels.iter()).enumerate()
            {
                if body.inv_mass <= 0.0 {
                    continue;
                }
                let free_v = [
                    prev_v[0] + g[0] * dt,
                    prev_v[1] + g[1] * dt,
                    prev_v[2] + g[2] * dt,
                ];
                let dv = [
                    body.twist.v[0] - free_v[0],
                    body.twist.v[1] - free_v[1],
                    body.twist.v[2] - free_v[2],
                ];
                let dv_mag = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
                let mass = 1.0 / body.inv_mass;
                let impulse = mass * dv_mag;
                if impulse > 0.15 && dv_mag > 0.25 && impulse.is_finite() {
                    let prop_spec = env.spec.props.get(i);
                    let mat = prop_spec
                        .map(
                            |p| match p.acoustic_material.trim().to_ascii_lowercase().as_str() {
                                "metal" => ModalMaterial::Metal,
                                "wood" => ModalMaterial::Wood,
                                "glass" => ModalMaterial::Glass,
                                "ceramic" => ModalMaterial::Ceramic,
                                _ => contact_material,
                            },
                        )
                        .unwrap_or(contact_material);
                    let clamped_imp = impulse.clamp(0.1, 60.0);
                    self.foley_events.push(FoleyEvent::Impact {
                        time,
                        impulse: clamped_imp,
                        position: body.pose.trans,
                        material: mat,
                        pitch_scale: 1.0,
                    });
                    let dom_name = prop_spec
                        .map(|p| p.name.clone())
                        .unwrap_or_else(|| format!("prop_{i}"));
                    let mut val = BTreeMap::new();
                    val.insert("impulse".to_owned(), clamped_imp);
                    val.insert("x".to_owned(), body.pose.trans[0]);
                    val.insert("y".to_owned(), body.pose.trans[1]);
                    val.insert("z".to_owned(), body.pose.trans[2]);
                    let mut tags = BTreeMap::new();
                    tags.insert("kind".to_owned(), "impact".to_owned());
                    self.annotations.push(ControlAnnotation {
                        id: format!("auto_impact_{}_{}", self.step_counter, i),
                        domain: dom_name,
                        port: "impact".to_owned(),
                        t_flicks: env.current_flicks,
                        duration_flicks: None,
                        value: AnnotationValue::Map(val),
                        interpolation: AnnotationInterpolation::Impulse,
                        origin: AnnotationOrigin::AutoRecordedEvent,
                        tags,
                    });
                }
            }
        }
        self.prev_prop_vels = env.props.iter().map(|b| b.twist.v).collect();

        // Record coupled MPM / fluid turbulence, cloth rustle, and 5-Atom acoustic energy peaks.
        if let Some(mp) = env.multiphysics.as_ref() {
            self.foley_events
                .extend(multiphysics_to_foley(env.time_sec, dt, mp));
            for ab in &mp.acoustic_bodies {
                if ab.domain.last_rms > 1e-3 && ab.domain.last_rms.is_finite() {
                    let mut tags = BTreeMap::new();
                    tags.insert("kind".to_owned(), "acoustic_energy_peak".to_owned());
                    self.annotations.push(ControlAnnotation {
                        id: format!("auto_peak_{}_{}", ab.id, self.step_counter),
                        domain: ab.id.clone(),
                        port: "acoustic_peak".to_owned(),
                        t_flicks: env.current_flicks,
                        duration_flicks: None,
                        value: AnnotationValue::Scalar(ab.domain.last_rms),
                        interpolation: AnnotationInterpolation::StepZoh,
                        origin: AnnotationOrigin::AutoRecordedEvent,
                        tags,
                    });
                }
            }
            for ac in &mp.analog_circuits {
                if ac.domain.last_rms > 1e-3 && ac.domain.last_rms.is_finite() {
                    let mut tags = BTreeMap::new();
                    tags.insert("kind".to_owned(), "circuit_energy_peak".to_owned());
                    self.annotations.push(ControlAnnotation {
                        id: format!("auto_peak_{}_{}", ac.id, self.step_counter),
                        domain: ac.id.clone(),
                        port: "circuit_peak".to_owned(),
                        t_flicks: env.current_flicks,
                        duration_flicks: None,
                        value: AnnotationValue::Scalar(ac.domain.last_rms),
                        interpolation: AnnotationInterpolation::StepZoh,
                        origin: AnnotationOrigin::AutoRecordedEvent,
                        tags,
                    });
                }
            }
        }

        SensorSuiteReading {
            time_sec: env.time_sec,
            force_torque,
            tactile,
            imus,
            lidars,
        }
    }

    /// Append newly emitted RBD fracture [`BreakEvent`]s to the synchronized foley timeline and
    /// auto-recorded [`AnnotationTable`].
    pub fn record_fracture_breaks(&mut self, events: &[BreakEvent], material: ModalMaterial) {
        if !events.is_empty() {
            self.foley_events
                .extend(break_events_to_foley(events, material));
            for (i, ev) in events.iter().enumerate() {
                let mut tags = BTreeMap::new();
                tags.insert("kind".to_owned(), "fracture".to_owned());
                self.annotations.push(ControlAnnotation {
                    id: format!("auto_fracture_{}_{}", self.step_counter, i),
                    domain: "fracture".to_owned(),
                    port: "break".to_owned(),
                    t_flicks: ev.time.flicks(),
                    duration_flicks: None,
                    value: AnnotationValue::Scalar(ev.impulse.abs()),
                    interpolation: AnnotationInterpolation::Impulse,
                    origin: AnnotationOrigin::AutoRecordedEvent,
                    tags,
                });
            }
        }
    }

    /// Synthesize the full episode's physics-synchronized 48 kHz stereo foley audio as WAV bytes.
    pub fn render_foley_wav(&self, duration_sec: f64, listener: FoleyListener) -> Vec<u8> {
        let pcm = synthesize_foley(&self.foley_events, duration_sec, listener);
        encode_wav_stereo_48k(&pcm)
    }

    /// Synthesize the episode's physics foley through the shared scene [`TriangleBvh`] acoustic
    /// transfer operator ($\mathcal{P}_{4\text{D}}$) from the active [`AcousticMicSpec`] (or
    /// `camera_idx`'s `Se3` pose when no mic is declared).
    pub fn render_spatial_foley_wav(
        &self,
        env: &SimEnv,
        camera_idx: usize,
        duration_sec: f64,
    ) -> Vec<u8> {
        let mesh = env.cached_acoustic_bvh_mesh();
        let mut scene = kerf_geom::acoustics::AcousticScene::new(&mesh.bvh, &mesh.normals);
        if !mesh.materials.is_empty() {
            scene.tri_materials = Some(&mesh.materials);
        }
        if !mesh.diffracting_edges.is_empty() {
            scene.diffracting_edges = Some(&mesh.diffracting_edges);
        }
        scene.ground_y = Some(env.spec.ground_y);
        let listener_pose = primary_listener_pose(env, camera_idx);
        let listener = kerf_geom::acoustics::AcousticListener::new(listener_pose, [0.0; 3]);
        let pcm = synthesize_foley_spatial(&self.foley_events, duration_sec, &scene, listener);
        encode_wav_stereo_48k(&pcm)
    }

    /// Synthesize the episode's Layer-P physics contacts, 5-Atom `AcousticBody` / `AnalogCircuit`
    /// boxes, and 3D DEC `AcousticCavity` radiation at the active [`AcousticMicSpec`] (or
    /// `camera_idx`) into interleaved 48 kHz stereo `f32` PCM samples.
    pub fn render_atomic_foley_pcm(
        &self,
        env: &SimEnv,
        camera_idx: usize,
        duration_sec: f64,
    ) -> Vec<f32> {
        let mesh = env.cached_acoustic_bvh_mesh();
        let mut scene = kerf_geom::acoustics::AcousticScene::new(&mesh.bvh, &mesh.normals);
        if !mesh.materials.is_empty() {
            scene.tri_materials = Some(&mesh.materials);
        }
        if !mesh.diffracting_edges.is_empty() {
            scene.diffracting_edges = Some(&mesh.diffracting_edges);
        }
        scene.ground_y = Some(env.spec.ground_y);
        let listener_pose = primary_listener_pose(env, camera_idx);
        let listener = kerf_geom::acoustics::AcousticListener::new(listener_pose, [0.0; 3]);
        let bodies = extract_collider_acoustic_bodies(env);
        let mut pcm = kerf_sim::acoustics::synthesize_atomic_foley_from_bodies(
            &self.foley_events,
            &bodies,
            duration_sec,
            &scene,
            listener,
        );
        // Unify ALL Layer-P sound sources (collider foley + 5-Atom AcousticBody + AnalogCircuit
        // + 3D DEC AcousticCavity) into the single episode PCM at `listener_pose`.
        if let Some(mp) = env.multiphysics.as_ref() {
            let min_samples = ((duration_sec.max(0.05) * 48_000.0).round() as usize) * 2;
            let max_box_samples = mp
                .acoustic_bodies
                .iter()
                .map(|b| b.domain.episode_stereo.len())
                .chain(
                    mp.analog_circuits
                        .iter()
                        .map(|c| c.domain.episode_stereo.len()),
                )
                .max()
                .unwrap_or(0);
            let target_len = pcm.len().max(min_samples).max(max_box_samples);
            if pcm.len() < target_len {
                pcm.resize(target_len, 0.0);
            }
            let total_frames = pcm.len() / 2;
            let mix_episode = |src_pos: [f64; 3], stereo: &[f32], out: &mut [f32]| {
                if stereo.is_empty() {
                    return;
                }
                let rel = listener_pose.inverse().apply_point(src_pos);
                let dist = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2])
                    .sqrt()
                    .max(0.25);
                let atten = (1.0 / (1.0 + 0.5 * dist)) as f32;
                let pan = (rel[0] / dist).clamp(-1.0, 1.0) as f32;
                let angle = (pan + 1.0) * 0.25 * std::f32::consts::PI;
                let gl = angle.cos() * atten;
                let gr = angle.sin() * atten;
                let frames = (stereo.len() / 2).min(out.len() / 2);
                for f in 0..frames {
                    let mono = 0.5 * (stereo[2 * f] + stereo[2 * f + 1]);
                    out[2 * f] += mono * gl;
                    out[2 * f + 1] += mono * gr;
                }
            };
            for ab in &mp.acoustic_bodies {
                let src = if !ab.domain.episode_stereo.is_empty() {
                    &ab.domain.episode_stereo
                } else {
                    &ab.domain.last_stereo
                };
                mix_episode(ab.domain.pose.trans, src, &mut pcm);
            }
            for ac in &mp.analog_circuits {
                let src = if !ac.domain.episode_stereo.is_empty() {
                    &ac.domain.episode_stereo
                } else {
                    &ac.domain.last_stereo
                };
                mix_episode(ac.domain.pose.trans, src, &mut pcm);
            }
            for cav in &mp.acoustic_cavities {
                if cav.domain.buffered_samples() > 0 {
                    let cav_pcm = cav
                        .domain
                        .sample_latest_at_mic(listener_pose.trans, total_frames);
                    for (dst, src) in pcm.iter_mut().zip(&cav_pcm) {
                        *dst += *src;
                    }
                }
            }
        }
        pcm
    }

    /// Synthesize the episode's physics contacts from **real colliding body meshes and masses**
    /// through the unified 5-Atom Exterior-GENERIC [`kerf_sim::acoustics`] multirate Dirac port
    /// (`240 Hz -> 48 kHz`) + bidirectional SPR air radiation + 3-Band Hybrid Room Acoustics
    /// captured by the active [`AcousticMicSpec`] (falling back to `camera_idx`'s `Se3` pose).
    pub fn render_atomic_foley_wav(
        &self,
        env: &SimEnv,
        camera_idx: usize,
        duration_sec: f64,
    ) -> Vec<u8> {
        encode_wav_stereo_48k(&self.render_atomic_foley_pcm(env, camera_idx, duration_sec))
    }
}

/// Extract real colliding body meshes & masses from [`SimEnv`] for 5-Atom DEC modal compilation,
/// honoring declared `acoustic_material` before name substring fallback.
fn extract_collider_acoustic_bodies(
    env: &SimEnv,
) -> Vec<kerf_sim::acoustics::ColliderAcousticBody> {
    let mut bodies: Vec<_> = env
        .props
        .iter()
        .enumerate()
        .filter_map(|(idx, body)| {
            let mat = env
                .spec
                .props
                .get(idx)
                .map(
                    |p| match p.acoustic_material.trim().to_ascii_lowercase().as_str() {
                        "metal" | "steel" | "bell" => ModalMaterial::Metal,
                        "glass" => ModalMaterial::Glass,
                        "ceramic" => ModalMaterial::Ceramic,
                        "wood" => ModalMaterial::Wood,
                        "concrete" => match p.name.to_ascii_lowercase().as_str() {
                            s if s.contains("metal")
                                || s.contains("steel")
                                || s.contains("bell") =>
                            {
                                ModalMaterial::Metal
                            }
                            s if s.contains("glass") => ModalMaterial::Glass,
                            s if s.contains("ceramic") => ModalMaterial::Ceramic,
                            s if s.contains("wood") => ModalMaterial::Wood,
                            _ => ModalMaterial::Concrete,
                        },
                        _ => match p.name.to_ascii_lowercase().as_str() {
                            s if s.contains("metal")
                                || s.contains("steel")
                                || s.contains("bell") =>
                            {
                                ModalMaterial::Metal
                            }
                            s if s.contains("glass") => ModalMaterial::Glass,
                            s if s.contains("ceramic") => ModalMaterial::Ceramic,
                            s if s.contains("wood") => ModalMaterial::Wood,
                            _ => ModalMaterial::Concrete,
                        },
                    },
                )
                .unwrap_or(ModalMaterial::Metal);
            kerf_sim::acoustics::collider_body_from_rigid(body, mat)
        })
        .collect();
    if let Some(mp) = env.multiphysics.as_ref() {
        for c in &mp.cloths {
            if let Some(cb) = kerf_sim::acoustics::collider_body_from_surface(
                &c.domain.spec,
                &c.domain.state,
                ModalMaterial::Wood,
            ) {
                bodies.push(cb);
            }
        }
    }
    bodies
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

    for mpm_named in &mp.mpms {
        let mpm = &mpm_named.domain;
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

    for fluid_named in &mp.fluids {
        let fluid = &fluid_named.domain.grid;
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
                position: [
                    f64::from(fluid.cfg.origin[0])
                        + 0.5 * nx as f64 * f64::from(fluid.cfg.voxel_size),
                    f64::from(fluid.cfg.origin[1])
                        + 0.5 * ny as f64 * f64::from(fluid.cfg.voxel_size),
                    f64::from(fluid.cfg.origin[2])
                        + 0.5 * nz as f64 * f64::from(fluid.cfg.voxel_size),
                ],
                viscosity: 0.30,
            });
        }
    }

    for cloth_named in &mp.cloths {
        let (spec, state) = (&cloth_named.domain.spec, &cloth_named.domain.state);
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

/// Step-indexed shared [`crate::env::AcousticBvhMesh`] cache shared across LiDAR, CPU AOV
/// raycasting, spatial foley, and 4D acoustics so ONE BVH build serves all observers per step.
#[derive(Default, Debug)]
pub(crate) struct StepBvhCache {
    slot: std::sync::Mutex<Option<(usize, std::sync::Arc<crate::env::AcousticBvhMesh>)>>,
    builds: std::sync::atomic::AtomicU64,
}

impl Clone for StepBvhCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl StepBvhCache {
    pub(crate) fn get_or_build(
        &self,
        step_index: usize,
        build: impl FnOnce() -> crate::env::AcousticBvhMesh,
    ) -> std::sync::Arc<crate::env::AcousticBvhMesh> {
        let mut guard = self
            .slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((cached_step, ref mesh)) = *guard
            && cached_step == step_index
        {
            return std::sync::Arc::clone(mesh);
        }
        let mesh = std::sync::Arc::new(build());
        self.builds
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        *guard = Some((step_index, std::sync::Arc::clone(&mesh)));
        mesh
    }

    pub(crate) fn invalidate(&self) {
        let mut guard = self
            .slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = None;
    }

    pub(crate) fn build_count(&self) -> u64 {
        self.builds.load(std::sync::atomic::Ordering::Relaxed)
    }
}

fn build_env_dynamic_solids(env: &SimEnv) -> Vec<kerf_sim::DynamicSolid> {
    use kerf_geom::skel::LinkShape;
    use kerf_sim::coupling::{DynamicSolid, SolidGeometry, SolidOwner};
    use kerf_sim::world::Collider;

    let mut solids = Vec::new();
    let push_art =
        |solids: &mut Vec<DynamicSolid>, ai: usize, art: &kerf_sim::ArticulationState| {
            for (li, j) in art.skeleton.joints.iter().enumerate() {
                let pose = art.link_poses()[li];
                let twist = art.link_twists()[li];
                for col in j.all_colliders() {
                    let geometry = match col.shape {
                        LinkShape::Sphere { radius } => SolidGeometry::Sphere { radius },
                        LinkShape::Box { half_extents } => SolidGeometry::Box { half_extents },
                        LinkShape::Capsule { radius, length } => {
                            SolidGeometry::Capsule { radius, length }
                        }
                    };
                    solids.push(DynamicSolid {
                        owner: SolidOwner::ArticulationLink {
                            articulation: ai,
                            link: li,
                        },
                        geometry,
                        pose: pose.compose(&col.local_pose),
                        twist,
                        friction: col.friction,
                        drag_coeff: 1.0,
                    });
                }
            }
        };
    push_art(&mut solids, 0, &env.articulation);
    for (ei, extra) in env.extra_articulations.iter().enumerate() {
        push_art(&mut solids, ei + 1, &extra.domain);
    }
    for (pi, body) in env.props.iter().enumerate() {
        let geom = match body.collider {
            Collider::Sphere { radius } => Some(SolidGeometry::Sphere { radius }),
            Collider::Box { half_extents } => Some(SolidGeometry::Box { half_extents }),
            Collider::Capsule { radius, length } => Some(SolidGeometry::Capsule { radius, length }),
            Collider::Cup {
                outer_radius,
                inner_radius,
                height,
                bottom_thickness,
            } => Some(SolidGeometry::Cup {
                outer_radius,
                inner_radius,
                height,
                bottom_thickness,
            }),
            _ => None,
        };
        if let Some(geometry) = geom {
            solids.push(DynamicSolid {
                owner: SolidOwner::RigidBody(pi),
                geometry,
                pose: body.pose,
                twist: body.twist,
                friction: body.friction,
                drag_coeff: 1.0,
            });
        }
    }
    solids
}

fn inject_solid_reactions_into_env(
    env: &mut SimEnv,
    solids: &[kerf_sim::DynamicSolid],
    reactions: &[kerf_sim::SolidReaction],
    dt: f64,
) {
    use kerf_sim::coupling::SolidOwner;
    if dt <= 0.0 {
        return;
    }
    for (solid, r) in solids.iter().zip(reactions.iter()) {
        if r.contact_samples == 0 {
            continue;
        }
        let m_added = r.added_mass.max(0.0);
        match solid.owner {
            SolidOwner::ArticulationLink { articulation, link } => {
                let art_opt = if articulation == 0 {
                    Some(&mut env.articulation)
                } else {
                    env.extra_articulations
                        .get_mut(articulation - 1)
                        .map(|n| &mut n.domain)
                };
                if let Some(art) = art_opt
                    && let Some(j) = art.skeleton.joints.get(link)
                {
                    let m_link = j.inertia.mass.max(1e-3);
                    let alpha = m_link / (m_link + m_added);
                    let f = [0, 1, 2].map(|k| r.linear_impulse[k] * alpha / dt);
                    let t = [0, 1, 2].map(|k| r.angular_impulse[k] * alpha / dt);
                    art.add_external_wrench_world(link, [t[0], t[1], t[2], f[0], f[1], f[2]]);
                }
            }
            SolidOwner::RigidBody(bi) => {
                if let Some(b) = env.props.get_mut(bi)
                    && b.is_dynamic()
                {
                    let inv_m_eff = 1.0 / (1.0 / b.inv_mass + m_added);
                    for k in 0..3 {
                        b.twist.v[k] += r.linear_impulse[k] * inv_m_eff;
                    }
                }
            }
            SolidOwner::Kinematic(_) => {}
        }
    }
}

/// Dispatch two-way solid-coupled batched GPU MPM across all $B$ environments in ONE GPU batch
/// submission, injecting Robin-stabilized reaction wrenches back into each env's articulation/props.
pub(crate) fn step_vec_env_mpm_coupled_batch(
    envs: &mut [SimEnv],
    actions: &[crate::env::EnvAction],
    mut step_coupled: impl FnMut(
        &mut [kerf_sim::mpm::MpmSolver],
        f64,
        &[Vec<kerf_sim::DynamicSolid>],
    ) -> Option<Vec<Vec<kerf_sim::SolidReaction>>>,
    mut step_solvers: impl FnMut(&mut [kerf_sim::mpm::MpmSolver], f64) -> bool,
) -> Option<kerf_media::error::Result<Vec<crate::env::EnvStepResult>>> {
    use rayon::prelude::*;

    if envs.len() <= 1 {
        return None;
    }
    let can_batch = envs.iter().all(|e| {
        e.field_kernel.is_none()
            && e.mpm_field_kernels.iter().all(Option::is_none)
            && e.multiphysics.as_ref().is_some_and(|w| {
                w.mpms.len() == 1
                    && w.fluids.is_empty()
                    && w.cloths.is_empty()
                    && w.rods.is_empty()
                    && w.tet_bodies.is_empty()
                    && w.fractures.is_empty()
                    && w.chip_fields.is_empty()
                    && w.acoustic_cavities.is_empty()
                    && w.acoustic_bodies.is_empty()
                    && w.analog_circuits.is_empty()
                    && w.dirac_ports.is_empty()
            })
    });
    if !can_batch {
        return None;
    }
    let fps = if envs[0].spec.fps.is_finite() && envs[0].spec.fps > 0.0 {
        envs[0].spec.fps
    } else {
        24.0
    };
    let substeps = envs[0].spec.substeps.max(1);
    let same_clock = envs.iter().all(|e| {
        (e.spec.fps - envs[0].spec.fps).abs() < 1e-9 && e.spec.substeps == envs[0].spec.substeps
    });
    if !same_clock {
        return None;
    }
    let dt = (1.0 / fps) / (substeps as f64);
    let mut mpm_ids: Vec<String> = Vec::with_capacity(envs.len());
    let mut mpm_batch: Vec<kerf_sim::mpm::MpmSolver> = Vec::with_capacity(envs.len());
    for e in envs.iter_mut() {
        if let Some(w) = e.multiphysics.as_mut()
            && w.mpms.len() == 1
        {
            let named = w.mpms.remove(0);
            mpm_ids.push(named.id);
            mpm_batch.push(named.domain);
        }
    }
    if mpm_batch.len() != envs.len() {
        for ((env, id), mpm) in envs.iter_mut().zip(mpm_ids).zip(mpm_batch) {
            if let Some(ref mut w) = env.multiphysics {
                w.mpms.push(kerf_sim::NamedDomain::new(id, mpm));
            }
        }
        return None;
    }

    let solids_per_env: Vec<Vec<kerf_sim::DynamicSolid>> =
        envs.iter().map(build_env_dynamic_solids).collect();
    let any_solids = solids_per_env.iter().any(|s| !s.is_empty());
    let mut accum_reactions: Vec<Vec<kerf_sim::SolidReaction>> = solids_per_env
        .iter()
        .map(|s| vec![kerf_sim::SolidReaction::default(); s.len()])
        .collect();
    let mut all_ok = true;
    for _ in 0..substeps {
        if any_solids {
            if let Some(per_env_r) = step_coupled(&mut mpm_batch, dt, &solids_per_env) {
                for (acc_env, r_env) in accum_reactions.iter_mut().zip(per_env_r.iter()) {
                    for (a, r) in acc_env.iter_mut().zip(r_env.iter()) {
                        for k in 0..3 {
                            a.linear_impulse[k] += r.linear_impulse[k];
                            a.angular_impulse[k] += r.angular_impulse[k];
                        }
                        a.contact_samples += r.contact_samples;
                        a.added_mass += r.added_mass;
                    }
                }
            } else {
                all_ok = false;
                break;
            }
        } else if !step_solvers(&mut mpm_batch, dt) {
            all_ok = false;
            break;
        }
    }
    if !all_ok {
        for ((env, id), mpm) in envs.iter_mut().zip(mpm_ids).zip(mpm_batch) {
            if let Some(ref mut w) = env.multiphysics {
                w.mpms.push(kerf_sim::NamedDomain::new(id, mpm));
            }
        }
        return None;
    }

    let dt_frame = 1.0 / fps;
    for ((env, solids), reactions) in envs
        .iter_mut()
        .zip(solids_per_env.iter())
        .zip(accum_reactions.iter())
    {
        inject_solid_reactions_into_env(env, solids, reactions, dt_frame);
    }

    let default_action = crate::env::EnvAction::default();
    let results: kerf_media::error::Result<Vec<crate::env::EnvStepResult>> = envs
        .par_iter_mut()
        .enumerate()
        .map(|(i, env)| env.step(actions.get(i).unwrap_or(&default_action)))
        .collect();
    for ((env, id), mpm) in envs.iter_mut().zip(mpm_ids).zip(mpm_batch) {
        if let Some(ref mut w) = env.multiphysics {
            w.mpms.push(kerf_sim::NamedDomain::new(id, mpm));
        }
    }
    match results {
        Ok(mut res) => {
            for (env, r) in envs.iter().zip(res.iter_mut()) {
                r.obs = env.build_observation(None);
            }
            Some(Ok(res))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Synchronize one [`SimEnv`] snapshot into a unified 6-buffer [`kerf_sim::WorldArena`].
pub fn sync_env_arena_snapshot(env: &SimEnv) -> kerf_sim::WorldArena {
    let mut arena = kerf_sim::WorldArena::new();
    let dt = if env.spec.fps.is_finite() && env.spec.fps > 0.0 {
        1.0 / env.spec.fps
    } else {
        1.0 / 24.0
    };
    let mut coupled = env.multiphysics.clone().unwrap_or_default();
    coupled.gravity = env.spec.gravity;
    coupled.articulations.clear();
    coupled.articulations.push(kerf_sim::NamedDomain::new(
        env.primary_articulation_id.clone(),
        env.articulation.clone(),
    ));
    coupled
        .articulations
        .extend(env.extra_articulations.iter().cloned());
    coupled.rigid_bodies = env.props.clone();
    coupled.rigid_body_ids = env.spec.props.iter().map(|p| p.name.clone()).collect();
    arena.sync_from_coupled(&coupled, dt, env.step_index as u32, env.time_sec);
    arena
}

/// Resolve world-space `Se3` poses of all declared [`AcousticMicSpec`] sensors (supporting both
/// world-fixed mics and link-mounted mics on primary or extra articulations).
pub fn resolved_mic_poses(env: &SimEnv) -> Vec<Se3> {
    env.spec
        .sensors
        .acoustic_mics
        .iter()
        .map(|m| {
            if let Some(link_idx) = m.mount_link
                && let Some(link_pose) = env
                    .articulation_at(m.articulation_index)
                    .and_then(|art| art.link_poses().get(link_idx))
            {
                link_pose.compose(&m.pose)
            } else {
                m.pose
            }
        })
        .collect()
}

/// Active acoustic listener `Se3` pose: selects declared [`AcousticMicSpec`] `mic_idx` (or mic 0)
/// when any `AcousticMic` is configured on `env`, falling back to `camera_idx`'s pose otherwise.
pub fn primary_listener_pose(env: &SimEnv, camera_idx: usize) -> Se3 {
    let mics = resolved_mic_poses(env);
    if !mics.is_empty() {
        return mics
            .get(camera_idx)
            .or_else(|| mics.first())
            .copied()
            .unwrap_or(Se3::IDENTITY);
    }
    env.resolved_camera_poses()
        .get(camera_idx)
        .copied()
        .unwrap_or(Se3::IDENTITY)
}

/// Apply Flicks-indexed [`ControlAnnotation`] streams targeting `Articulation` actuators
/// (`joint_torque`, `joint_target`, `action`) and `Camera` sensors (`se3_pose`).
pub(crate) fn apply_annotation_controls(
    env: &mut SimEnv,
    frame_start_flicks: i64,
    frame_span: i64,
) {
    use kerf_sim::port_hamiltonian::{evaluate_annotation_at_flicks, EvaluatedAnnotation};

    env.camera_pose_overrides
        .resize(env.spec.cameras.len(), None);
    env.camera_pose_overrides.fill(None);
    if env.spec.annotations.is_empty() {
        return;
    }
    for ann in &env.spec.annotations {
        let Some(ev) = evaluate_annotation_at_flicks(ann, frame_start_flicks, frame_span) else {
            continue;
        };
        if ann.domain == env.primary_articulation_id {
            apply_articulation_annotation(&mut env.articulation, &ann.port, &ev);
        } else if let Some(extra) = env
            .extra_articulations
            .iter_mut()
            .find(|a| a.id == ann.domain)
        {
            apply_articulation_annotation(&mut extra.domain, &ann.port, &ev);
        } else if let Some(ci) = env.spec.cameras.iter().position(|c| c.name == ann.domain)
            && matches!(ann.port.as_str(), "se3_pose" | "pose")
            && let EvaluatedAnnotation::Se3 { pose, .. } = ev
        {
            env.camera_pose_overrides[ci] = Some(pose);
        }
    }
}

fn apply_articulation_annotation(
    art: &mut kerf_sim::articulation::ArticulationState,
    port: &str,
    ev: &kerf_sim::port_hamiltonian::EvaluatedAnnotation,
) {
    let vs = ev.to_vec();
    match port {
        "joint_torque" | "torque" => {
            for (i, act) in art.actuators.iter_mut().enumerate() {
                if let Some(&tau) = vs.get(i).or_else(|| vs.first()) {
                    act.kp = 0.0;
                    act.kd = 0.0;
                    act.feedforward_tau += tau;
                    if act.max_effort <= 0.0 {
                        act.max_effort = 150.0;
                    }
                }
            }
        }
        "joint_target" | "q_target" | "action" => {
            for (i, act) in art.actuators.iter_mut().enumerate() {
                if let Some(&q) = vs.get(i).or_else(|| vs.first()) {
                    act.target_q = q;
                    if act.kp <= 0.0 {
                        act.kp = 120.0;
                        act.kd = 18.0;
                        act.max_effort = 150.0;
                    }
                }
            }
        }
        _ => {}
    }
}

/// Mix active Layer-P 5-Atom `AcousticBody` & `AnalogCircuit` stereo radiation into `out_interleaved`
/// using physical inverse-distance attenuation and equal-power stereo panning from `listener_pose`.
pub(crate) fn append_atomic_box_audio(
    mp: &kerf_sim::coupling::CoupledMultiphysicsWorld,
    listener_pose: Se3,
    num_samples: usize,
    out_interleaved: &mut [f32],
) {
    let mix_stereo = |src_pos: [f64; 3], stereo: &[f32], out: &mut [f32]| {
        if stereo.is_empty() {
            return;
        }
        let rel = listener_pose.inverse().apply_point(src_pos);
        let dist = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2])
            .sqrt()
            .max(0.25);
        let atten = (1.0 / (1.0 + 0.5 * dist)) as f32;
        let pan = (rel[0] / dist).clamp(-1.0, 1.0) as f32;
        let angle = (pan + 1.0) * 0.25 * std::f32::consts::PI;
        let gl = angle.cos() * atten;
        let gr = angle.sin() * atten;
        let frames = num_samples.min(stereo.len() / 2).min(out.len() / 2);
        for f in 0..frames {
            let mono = 0.5 * (stereo[2 * f] + stereo[2 * f + 1]);
            out[2 * f] += mono * gl;
            out[2 * f + 1] += mono * gr;
        }
    };
    for ab in &mp.acoustic_bodies {
        mix_stereo(
            ab.domain.pose.trans,
            ab.domain.recent_stereo(num_samples),
            out_interleaved,
        );
    }
    for ac in &mp.analog_circuits {
        mix_stereo(
            ac.domain.pose.trans,
            ac.domain.recent_stereo(num_samples),
            out_interleaved,
        );
    }
}

pub(crate) fn serialize_annotations<S: serde::Serializer>(
    anns: &[ControlAnnotation],
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    let vals: Vec<serde_json::Value> = anns
        .iter()
        .map(|a| serde_json::from_str(&a.to_json()).unwrap_or(serde_json::Value::Null))
        .collect();
    vals.serialize(s)
}

pub(crate) fn deserialize_annotations<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Vec<ControlAnnotation>, D::Error> {
    let vals = Vec::<serde_json::Value>::deserialize(d)?;
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        let id = v
            .get("id")
            .and_then(|x| x.as_str())
            .unwrap_or("ann")
            .to_owned();
        let domain = v
            .get("domain")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_owned();
        let port = v
            .get("port")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_owned();
        let t_flicks = v.get("t_flicks").and_then(|x| x.as_i64()).unwrap_or(0);
        let duration_flicks = v.get("duration_flicks").and_then(|x| x.as_i64());
        let interpolation = v
            .get("interpolation")
            .and_then(|x| x.as_str())
            .and_then(AnnotationInterpolation::from_id)
            .unwrap_or_default();
        let origin = v
            .get("origin")
            .and_then(|x| x.as_str())
            .and_then(AnnotationOrigin::from_id)
            .unwrap_or_default();
        let mut tags = BTreeMap::new();
        if let Some(obj) = v.get("tags").and_then(|x| x.as_object()) {
            for (k, val) in obj {
                if let Some(s) = val.as_str() {
                    tags.insert(k.clone(), s.to_owned());
                }
            }
        }
        let value = parse_annotation_value_from_json(v.get("value"))
            .unwrap_or(AnnotationValue::Scalar(0.0));
        out.push(ControlAnnotation {
            id,
            domain,
            port,
            t_flicks,
            duration_flicks,
            value,
            interpolation,
            origin,
            tags,
        });
    }
    Ok(out)
}

fn parse_annotation_value_from_json(val: Option<&serde_json::Value>) -> Option<AnnotationValue> {
    let v = val?;
    let kind = v.get("kind")?.as_str()?;
    let data = v.get("data")?;
    let f64_vec = |a: &serde_json::Value| -> Option<Vec<f64>> {
        a.as_array()?
            .iter()
            .map(|x| x.as_f64().filter(|n| n.is_finite()))
            .collect()
    };
    match kind {
        "scalar" => Some(AnnotationValue::Scalar(data.as_f64()?)),
        "vec" => Some(AnnotationValue::Vec(f64_vec(data)?)),
        "map" => {
            let mut m = BTreeMap::new();
            for (k, val) in data.as_object()? {
                m.insert(k.clone(), val.as_f64()?);
            }
            Some(AnnotationValue::Map(m))
        }
        "curve" => {
            let mut pts = Vec::new();
            for item in data.as_array()? {
                let pair = item.as_array()?;
                if pair.len() == 2 {
                    pts.push((pair[0].as_i64()?, f64_vec(&pair[1])?));
                }
            }
            Some(AnnotationValue::Curve(pts))
        }
        "se3_spline" => {
            let mut pts = Vec::new();
            for item in data.as_array()? {
                let pair = item.as_array()?;
                if pair.len() == 2 {
                    let t = pair[0].as_i64()?;
                    let pos = f64_vec(pair[1].get("pos").or_else(|| pair[1].get("trans"))?)?;
                    let q = f64_vec(pair[1].get("q_wxyz").or_else(|| pair[1].get("q"))?)?;
                    if pos.len() == 3 && q.len() == 4 {
                        pts.push((
                            t,
                            Se3::new(Quat::new(q[0], q[1], q[2], q[3]), [pos[0], pos[1], pos[2]]),
                        ));
                    }
                }
            }
            Some(AnnotationValue::Se3Spline(pts))
        }
        _ => None,
    }
}

pub(crate) fn summarize_multiphysics(
    world: &kerf_sim::coupling::CoupledMultiphysicsWorld,
    last_momentum_residual: f64,
    current_flicks: i64,
    tel: (Option<f64>, f64, f64, usize, f64, bool, usize),
) -> crate::env::MultiphysicsSummary {
    let (
        tel_peak_temp,
        chip_joule_heat_w,
        chip_maxwell_residual,
        multirate_audit_count,
        multirate_max_balance_residual,
        multirate_all_passive,
        tel_etg_islands,
    ) = tel;
    let mut mpm_particle_count = 0usize;
    let mut com_sum = [0.0f64; 3];
    for mpm_named in &world.mpms {
        let n = mpm_named.domain.particles().len();
        if n > 0 {
            let st = mpm_named.domain.stats(0);
            mpm_particle_count += st.particle_count;
            for k in 0..3 {
                com_sum[k] += st.center_of_mass[k] * st.particle_count as f64;
            }
        }
    }
    let mpm_center_of_mass =
        (mpm_particle_count > 0).then(|| com_sum.map(|v| v / mpm_particle_count as f64));
    let fluid_active_blocks = world
        .fluids
        .iter()
        .map(|f| {
            f.domain
                .grid
                .extract_sparse_volumes(1e-3)
                .0
                .active_block_count()
        })
        .sum();
    let rod_tip_positions = world
        .rods
        .iter()
        .filter_map(|r| r.domain.positions.last().copied())
        .collect();
    let chip_peak_temp_k = tel_peak_temp.or_else(|| {
        world.chip_fields.iter().fold(None, |acc: Option<f64>, c| {
            let t = c
                .domain
                .temperature_field()
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            t.is_finite()
                .then(|| acc.map_or(t, |prev| prev.max(t)))
                .or(acc)
        })
    });
    let etg_island_count = if tel_etg_islands > 0 {
        tel_etg_islands
    } else {
        world.etg_plan().0.islands.len()
    };
    crate::env::MultiphysicsSummary {
        mpm_particle_count,
        mpm_center_of_mass,
        fluid_active_blocks,
        rod_tip_positions,
        last_momentum_residual,
        current_flicks,
        chip_peak_temp_k,
        chip_joule_heat_w,
        chip_maxwell_residual,
        acoustic_cavity_count: world.acoustic_cavities.len(),
        multirate_audit_count,
        multirate_max_balance_residual,
        multirate_all_passive,
        etg_island_count,
    }
}

pub(crate) fn resolved_acoustic_sources_and_listener(
    env: &SimEnv,
    camera_idx: usize,
) -> (
    kerf_geom::acoustics::AcousticListener,
    Vec<(kerf_sim::acoustics::SpatialAudioSource, Option<u32>)>,
) {
    let sub3 = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let mul3 = |a: [f64; 3], s: f64| [a[0] * s, a[1] * s, a[2] * s];
    let len3 = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();

    let mic_poses = resolved_mic_poses(env);
    let (listener_pose, listener_vel) = if let Some(&mic_pose) = mic_poses.first() {
        // Compute true velocity for an AcousticMic: if mounted on a link of an articulation,
        // derive velocity from that link's twist; otherwise a static world mic has zero velocity
        // (never subtract `prev_cam_poses` from a mic pose!).
        let mic_vel = env
            .spec
            .sensors
            .acoustic_mics
            .first()
            .and_then(|m| {
                let link_idx = m.mount_link?;
                let art = env.articulation_at(m.articulation_index)?;
                art.link_twists().get(link_idx).map(|tw| tw.v)
            })
            .unwrap_or([0.0; 3]);
        (mic_pose, mic_vel)
    } else {
        let lp = primary_listener_pose(env, camera_idx);
        let prev_cam_pose = env.prev_cam_poses.get(camera_idx).copied().unwrap_or(lp);
        let fps_v = if env.spec.fps.is_finite() && env.spec.fps > 0.0 {
            env.spec.fps
        } else {
            24.0
        };
        (lp, mul3(sub3(lp.trans, prev_cam_pose.trans), fps_v))
    };
    let fps = if env.spec.fps.is_finite() && env.spec.fps > 0.0 {
        env.spec.fps
    } else {
        24.0
    };
    let listener = kerf_geom::acoustics::AcousticListener::new(listener_pose, listener_vel);

    let mut raw_sources: Vec<(kerf_sim::acoustics::SpatialAudioSource, Option<u32>)> =
        Vec::with_capacity(
            env.spec.acoustic_emitters.len() + env.props.len() + 1 + env.extra_articulations.len(),
        );
    for em in &env.spec.acoustic_emitters {
        raw_sources.push((
            kerf_sim::acoustics::SpatialAudioSource {
                id: em.id.clone(),
                position: em.position,
                velocity: em.velocity,
                gain: em.gain.clamp(0.0, 4.0) as f32,
                directivity: em.directivity.clamp(0.0, 1.0) as f32,
                freq_hz: em.freq_hz,
            },
            None,
        ));
    }
    for (i, body) in env.props.iter().enumerate() {
        if body.inv_mass <= 0.0 {
            continue;
        }
        let speed = len3(body.twist.v);
        let name = env
            .spec
            .props
            .get(i)
            .map_or_else(|| format!("prop_{i}"), |p| p.name.clone());
        let eid = env.prop_ids.get(i).copied().unwrap_or(1000 + i as u32);
        raw_sources.push((
            kerf_sim::acoustics::SpatialAudioSource {
                id: name,
                position: body.pose.trans,
                velocity: body.twist.v,
                gain: (0.15 + 0.35 * speed).min(1.0) as f32,
                directivity: 0.25,
                freq_hz: None,
            },
            Some(eid),
        ));
    }
    if let Some(ee) = env.articulation.link_poses().last() {
        let prev = env.prev_link_poses.last().copied().unwrap_or(*ee);
        let vel = mul3(sub3(ee.trans, prev.trans), fps);
        let speed = len3(vel);
        let ee_eid = 2 + env.articulation.link_poses().len().saturating_sub(1) as u32;
        raw_sources.push((
            kerf_sim::acoustics::SpatialAudioSource {
                id: format!("{}_ee", env.spec.name),
                position: ee.trans,
                velocity: vel,
                gain: (0.1 + 0.3 * speed).min(1.0) as f32,
                directivity: 0.2,
                freq_hz: None,
            },
            Some(ee_eid),
        ));
    }
    for (ei, extra) in env.extra_articulations.iter().enumerate() {
        if let Some(ee) = extra.domain.link_poses().last() {
            let vel = extra
                .domain
                .link_twists()
                .last()
                .map_or([0.0; 3], |tw| tw.v);
            let speed = len3(vel);
            let ee_eid =
                200 + (ei as u32) * 64 + extra.domain.link_poses().len().saturating_sub(1) as u32;
            raw_sources.push((
                kerf_sim::acoustics::SpatialAudioSource {
                    id: format!("{}_ee", extra.id),
                    position: ee.trans,
                    velocity: vel,
                    gain: (0.1 + 0.3 * speed).min(1.0) as f32,
                    directivity: 0.2,
                    freq_hz: None,
                },
                Some(ee_eid),
            ));
        }
    }
    (listener, raw_sources)
}

pub(crate) fn solve_acoustic_frame_transfers(
    env: &SimEnv,
    camera_idx: usize,
) -> (
    kerf_geom::acoustics::AcousticListener,
    Vec<kerf_sim::acoustics::SpatialAudioSource>,
    Vec<kerf_geom::acoustics::AcousticTransfer>,
) {
    let mesh = env.cached_acoustic_bvh_mesh();
    let mut scene = kerf_geom::acoustics::AcousticScene::new(&mesh.bvh, &mesh.normals);
    if !mesh.materials.is_empty() {
        scene.tri_materials = Some(&mesh.materials);
    }
    if !mesh.entity_ids.is_empty() {
        scene.tri_entity_ids = Some(&mesh.entity_ids);
    }
    if !mesh.diffracting_edges.is_empty() {
        scene.diffracting_edges = Some(&mesh.diffracting_edges);
    }
    scene.ground_y = Some(env.spec.ground_y);

    let (listener, raw_sources) = resolved_acoustic_sources_and_listener(env, camera_idx);
    let mut sources = Vec::with_capacity(raw_sources.len());
    let mut transfers = Vec::with_capacity(raw_sources.len());
    for (src, ignore_eid) in raw_sources {
        let emitter = kerf_geom::acoustics::AcousticEmitter {
            id: src.id.clone(),
            position: src.position,
            velocity: src.velocity,
            forward: [0.0, 0.0, 1.0],
            directivity: f64::from(src.directivity),
            gain: f64::from(src.gain),
            entity_id: ignore_eid,
        };
        transfers.push(kerf_sim::accel::solve_scene_transfer(
            &scene, &emitter, &listener,
        ));
        sources.push(src);
    }
    (listener, sources, transfers)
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
            articulations: vec![kerf_sim::NamedDomain::new(
                "foot_bot",
                crate::env::EnvArticulationSpec {
                    urdf_xml: Some(FOOT_URDF.into()),
                    initial_q: vec![0.0],
                    ..Default::default()
                },
            )],
            props: vec![EnvPropSpec {
                name: "target_box".into(),
                entity_id: 1001,
                shape: PropShapeSpec::Box {
                    half_extents: [0.25, 0.25, 0.25],
                },
                mass: 1.0,
                initial_pos: [0.0, 0.25, 1.5],
                initial_rot: kerf_geom::lie::Quat::IDENTITY,
                initial_linear_vel: [0.0; 3],
                initial_angular_vel: [0.0; 3],
                color: [0.8, 0.2, 0.2],
                friction: 0.5,
                restitution: 0.2,
                acoustic_material: "concrete".into(),
                roughness: 0.45,
                metallic: 0.0,
                transmission: 0.0,
                ior: 1.5,
                sss_mfp: [0.0; 3],
            }],
            static_planes: Vec::new(),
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
            mpms: Vec::new(),
            fluids: Vec::new(),
            cloths: Vec::new(),
            rods: Vec::new(),
            fractures: Vec::new(),
            tet_fems: Vec::new(),
            chip_fields: Vec::new(),
            acoustic_cavities: Vec::new(),
            acoustic_bodies: Vec::new(),
            analog_circuits: Vec::new(),
            annotations: Vec::new(),
            dirac_ports: Vec::new(),
            clock_strata: Default::default(),
            field_wrangle: None,
            field_params: [0.0; 8],
            acoustic_emitters: Vec::new(),
            transport: crate::transport::TransportConfig::default(),
        };

        let mut env = SimEnv::new(spec).unwrap();
        env.reset(7, None).unwrap();

        let rig_spec = SensorSuiteSpec {
            force_torque: vec![ForceTorqueSpec {
                name: "foot_ft".into(),
                articulation_index: 0,
                link_index: 1,
                local_pose: Se3::IDENTITY,
                force_noise_std: 0.0,
                torque_noise_std: 0.0,
            }],
            tactile: vec![TactileArraySpec {
                name: "foot_pad".into(),
                articulation_index: 0,
                link_index: 1,
                local_pose: Se3::IDENTITY,
                rows: 4,
                cols: 4,
                size: [0.16, 0.16],
                kernel_sigma: 0.03,
            }],
            imus: vec![ImuSpec {
                name: "foot_imu".into(),
                articulation_index: 0,
                link_index: 1,
                local_pose: Se3::IDENTITY,
                accel_noise_std: 0.005,
                gyro_noise_std: 0.001,
                accel_bias_walk: 0.01,
                gyro_bias_walk: 0.002,
            }],
            lidars: vec![LidarSpec {
                name: "front_lidar".into(),
                articulation_index: 0,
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
            acoustic_mics: Vec::new(),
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

    #[test]
    fn sim_env_3band_hybrid_room_acoustics_executes_dec_cavity_arc_btm_and_geode_diffusion() {
        use crate::env::{EnvAcousticEmitterSpec, EnvPropSpec, EnvSpec, PropShapeSpec, SimEnv};

        let make_box =
            |name: &str, half: [f64; 3], pos: [f64; 3], mass: f64, mat: &str| EnvPropSpec {
                name: name.to_owned(),
                entity_id: 0,
                shape: PropShapeSpec::Box { half_extents: half },
                mass,
                initial_pos: pos,
                initial_rot: kerf_geom::lie::Quat::IDENTITY,
                initial_linear_vel: [0.0; 3],
                initial_angular_vel: [0.0; 3],
                color: [0.6, 0.6, 0.6],
                friction: 0.5,
                restitution: 0.2,
                acoustic_material: mat.to_owned(),
                roughness: 0.45,
                metallic: 0.0,
                transmission: 0.0,
                ior: 1.5,
                sss_mfp: [0.0; 3],
            };

        // Build an enclosed 3D room inside SimEnv (walls + metal prop + emitter + camera mic).
        let mut spec = EnvSpec::from_world("enclosed_room", &kerf_model::World::default(), 1.0);
        spec.cameras = vec![EnvCameraSpec {
            name: "room_mic_cam".to_owned(),
            width: 32,
            height: 24,
            fov_y_deg: 55.0,
            eye: [-0.8, 1.2, 1.4],
            target: [0.2, 0.6, -0.4],
            mount_articulation: 0,
            mount_link: None,
            mount_offset: Se3::IDENTITY,
        }];
        spec.props = vec![
            make_box(
                "wall_left",
                [0.1, 1.5, 3.0],
                [-3.0, 1.5, 0.0],
                0.0,
                "concrete",
            ),
            make_box(
                "wall_right",
                [0.1, 1.5, 3.0],
                [3.0, 1.5, 0.0],
                0.0,
                "concrete",
            ),
            make_box(
                "wall_back",
                [3.0, 1.5, 0.1],
                [0.0, 1.5, -3.0],
                0.0,
                "concrete",
            ),
            make_box(
                "wall_front",
                [3.0, 1.5, 0.1],
                [0.0, 1.5, 3.0],
                0.0,
                "concrete",
            ),
            make_box("ceiling", [3.0, 0.1, 3.0], [0.0, 3.0, 0.0], 0.0, "concrete"),
            make_box(
                "metal_bell_prop",
                [0.15, 0.11, 0.08],
                [0.2, 0.6, -0.4],
                1.4,
                "metal",
            ),
        ];
        spec.acoustic_emitters = vec![EnvAcousticEmitterSpec {
            id: "bell_source".to_owned(),
            position: [0.2, 0.6, -0.4],
            velocity: [0.0; 3],
            gain: 0.9,
            directivity: 0.2,
            freq_hz: Some(440.0),
        }];
        let mut env = SimEnv::new(spec).expect("enclosed room SimEnv");
        let _ = env.reset(7, None);

        // Verify Band 1 (DEC cavity modes) + Band 2 (BVH/ARC/BTM) + Band 3 (GEODE CoupledRoomModel)
        // construct and execute directly from SimEnv's enclosed BVH scene.
        let mesh = env.cached_acoustic_bvh_mesh();
        let mut scene = kerf_geom::acoustics::AcousticScene::new(&mesh.bvh, &mesh.normals);
        if !mesh.materials.is_empty() {
            scene.tri_materials = Some(&mesh.materials);
        }
        if !mesh.diffracting_edges.is_empty() {
            scene.diffracting_edges = Some(&mesh.diffracting_edges);
        }
        scene.ground_y = Some(env.spec.ground_y);
        let emitter =
            kerf_geom::acoustics::AcousticEmitter::new("bell_source", [0.2, 0.6, -0.4], [0.0; 3]);
        let listener_pose = env
            .resolved_camera_poses()
            .first()
            .copied()
            .unwrap_or(Se3::IDENTITY);
        let listener = kerf_geom::acoustics::AcousticListener::new(listener_pose, [0.0; 3]);
        let room = kerf_sim::acoustics::HybridRoomAcoustics::from_scene_enclosure(
            &scene, &emitter, &listener, 280.0, 12,
        )
        .expect("SimEnv enclosed room must compile Band 1 DEC cavity + Band 2 + Band 3");
        assert!(
            !room.cavity_freqs_hz.is_empty(),
            "Band 1 DEC volumetric cavity must yield resonant modes below crossover"
        );
        assert!(
            room.arc_transfer.late_reverb.rt60_sec > 0.05,
            "Band 3 coupled diffusive room reverb must report positive RT60"
        );

        // Production render_atomic_foley_wav routes real collider body + 3-Band HybridRoomAcoustics.
        let mut rig = MultimodalSensorRig::new(SensorSuiteSpec::default(), 7);
        rig.foley_events.push(FoleyEvent::Impact {
            time: Time::from_flicks(FLICKS_PER_SECOND / 50),
            impulse: 14.0,
            position: [0.2, 0.6, -0.4],
            material: ModalMaterial::Metal,
            pitch_scale: 1.0,
        });
        let wav = rig.render_atomic_foley_wav(&env, 0, 0.12);
        assert!(wav.len() > 44 && &wav[..4] == b"RIFF");
        let peak_i16 = wav[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes([b[0], b[1]]).unsigned_abs())
            .max()
            .unwrap_or(0);
        assert!(
            peak_i16 > 50,
            "SimEnv 3-Band HybridRoomAcoustics atomic foley WAV must contain non-zero signal, peak={peak_i16}"
        );

        // Production SimEnv::render_spatial_audio uses unified AtomicSpatialAudioOracle + 3-Band transfers.
        let frame = env
            .render_spatial_audio(0, 48_000, 1024, None)
            .expect("SimEnv render_spatial_audio");
        assert_eq!(frame.source.id, "kerf.sim.acoustics.spatial_4d");
        assert!(frame.interleaved_f32.iter().any(|s| s.abs() > 1e-5));
    }
}
