//! Multimodal Physical AI Sensor Suite & Physics-Synchronized Modal Foley Audio Bridge.
//!
//! Connects [`gauge_sim::sensors`] (6-axis Force/Torque, Tactile taxel arrays, MEMS IMUs, and
//! `TriangleBvh` 3D LiDAR) and [`gauge_sim::acoustics`] (48 kHz 5-Atom Exterior-GENERIC modal
//! foley & 3-Band Hybrid Room Acoustics) directly to [`crate::env::SimEnv`] and
//! [`gauge_sim::fracture::BreakEvent`]s.

use std::collections::BTreeMap;

use gauge_geom::lie::{Quat, Se3};
#[cfg(test)]
use gauge_model::time::FLICKS_PER_SECOND;
use gauge_model::world::{
    AnnotationInterpolation, AnnotationOrigin, AnnotationTable, AnnotationValue, ControlAnnotation,
};
use gauge_model::Time;
use gauge_sim::acoustics::{
    encode_wav_stereo_48k, synthesize_custom_modal_foley, synthesize_foley,
    synthesize_foley_spatial, CustomModalImpact, FoleyEvent, FoleyListener, ModalMaterial,
    ModalMode,
};
use gauge_sim::articulation::ArticulationContactPatch;
use gauge_sim::fracture::BreakEvent;
use gauge_sim::sensors::{
    sample_force_torque, sample_tactile_array, scan_lidar, ForceTorqueReading, ForceTorqueSpec,
    ImuReading, ImuSpec, ImuState, LidarScan, LidarSpec, TactileArrayReading, TactileArraySpec,
};
use gauge_sim::surface::SurfaceModalBasis;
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
    pub(crate) sensor_pose_overrides: BTreeMap<String, Se3>,
    seed: u64,
    step_counter: u64,
    foley_events: Vec<FoleyEvent>,
    prev_rms: BTreeMap<String, (f64, f64)>,
    prev_visible_entities: BTreeMap<String, std::collections::BTreeSet<String>>,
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
            sensor_pose_overrides: BTreeMap::new(),
            seed,
            step_counter: 0,
            foley_events: Vec::new(),
            prev_rms: BTreeMap::new(),
            prev_visible_entities: BTreeMap::new(),
            annotations: AnnotationTable::new(),
        }
    }

    /// Recorded physics-synchronized acoustic events accumulated over the episode.
    pub fn foley_events(&self) -> &[FoleyEvent] {
        &self.foley_events
    }

    /// Auto-recorded Layer-P physical events (impacts, fractures, acoustic peaks, sightlines) in exact Flicks.
    pub fn recorded_annotations(&self) -> &AnnotationTable {
        &self.annotations
    }

    fn push_spatial_event(
        annotations: &mut AnnotationTable,
        id: String,
        domain: String,
        (port, kind): (&str, &str),
        impulse: f64,
        pos: [f64; 3],
        t_flicks: i64,
    ) {
        let val = BTreeMap::from([
            ("impulse".to_owned(), impulse),
            ("x".to_owned(), pos[0]),
            ("y".to_owned(), pos[1]),
            ("z".to_owned(), pos[2]),
        ]);
        let tags = BTreeMap::from([("kind".to_owned(), kind.to_owned())]);
        annotations.push(ControlAnnotation {
            id,
            domain,
            port: port.to_owned(),
            t_flicks,
            duration_flicks: None,
            value: AnnotationValue::Map(val),
            interpolation: AnnotationInterpolation::Impulse,
            origin: AnnotationOrigin::AutoRecordedEvent,
            tags,
        });
    }

    /// Sample all Force/Torque, Tactile, IMU, and BVH LiDAR sensors from `env`, and record any
    /// contact impulses / friction scrapes / acoustic peaks / sightline transitions.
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
                let saved = self
                    .sensor_pose_overrides
                    .get(&imu.spec.name)
                    .copied()
                    .map(|ov| std::mem::replace(&mut imu.spec.local_pose, ov));
                let reading = imu.sample(art, dt);
                if let Some(orig) = saved {
                    imu.spec.local_pose = orig;
                }
                reading
            })
            .collect();

        let needs_sightlines =
            env.step_index > 0 && !env.spec.cameras.is_empty() && !env.props.is_empty();
        let needs_bvh = !self.spec.lidars.is_empty() || needs_sightlines;
        let shared_mesh = needs_bvh.then(|| env.cached_acoustic_bvh_mesh());

        let lidars = if self.spec.lidars.is_empty() {
            Vec::new()
        } else {
            let mesh = shared_mesh
                .as_ref()
                .expect("shared mesh built when lidars non-empty");
            self.spec
                .lidars
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    let world_pose = self
                        .sensor_pose_overrides
                        .get(&l.name)
                        .copied()
                        .unwrap_or_else(|| {
                            l.mount_link
                                .and_then(|li| {
                                    env.articulation_at(l.articulation_index)
                                        .and_then(|art| art.link_poses().get(li).copied())
                                })
                                .map_or(l.pose, |lp| lp.compose(&l.pose))
                        });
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

        // Category 1a: Articulation contact patches -> synchronized foley & auto-annotations.
        let art_list: Vec<(&str, &[ArticulationContactPatch])> = std::iter::once((
            env.primary_articulation_id.as_str(),
            env.articulation.contacts(),
        ))
        .chain(
            env.extra_articulations
                .iter()
                .map(|e| (e.id.as_str(), e.domain.contacts())),
        )
        .collect();
        for (dom_id, patches) in art_list {
            self.foley_events.extend(contact_patches_to_foley(
                env.time_sec,
                dt,
                patches,
                contact_material,
            ));
            for (ci, p) in patches.iter().enumerate() {
                let imp = (p.normal_force[0].powi(2)
                    + p.normal_force[1].powi(2)
                    + p.normal_force[2].powi(2))
                .sqrt()
                    * dt;
                if imp > 0.05 && imp.is_finite() {
                    Self::push_spatial_event(
                        &mut self.annotations,
                        format!("auto_art_contact_{}_{}_{}", dom_id, self.step_counter, ci),
                        dom_id.to_owned(),
                        ("contact", "articulation_contact"),
                        imp,
                        p.world_point,
                        env.current_flicks,
                    );
                }
            }
        }

        // Category 1b: Real XPBD solver rigid-body contact impulses (no finite-difference false positives!).
        if env.step_index > 0 && !env.last_impulse_events.is_empty() {
            let dyn_mask: Vec<bool> = env.props.iter().map(|b| b.inv_mass > 0.0).collect();
            let agg = gauge_sim::sensors::aggregate_rigid_impulse_events(
                &env.last_impulse_events,
                &dyn_mask,
            );
            let time = Time::from_flicks(env.current_flicks);
            let prop_mat = |pi: usize| {
                env.spec.props.get(pi).map_or(contact_material, |p| {
                    match p.acoustic_material.trim().to_ascii_lowercase().as_str() {
                        "metal" => ModalMaterial::Metal,
                        "wood" => ModalMaterial::Wood,
                        "glass" => ModalMaterial::Glass,
                        "ceramic" => ModalMaterial::Ceramic,
                        _ => contact_material,
                    }
                })
            };
            for (pi, imp, pos) in agg.impacts {
                let imp = imp.clamp(0.1, 60.0);
                self.foley_events.push(FoleyEvent::Impact {
                    time,
                    impulse: imp,
                    position: pos,
                    material: prop_mat(pi),
                    pitch_scale: 1.0,
                });
                let dom = env
                    .spec
                    .props
                    .get(pi)
                    .map_or_else(|| format!("prop_{pi}"), |p| p.name.clone());
                Self::push_spatial_event(
                    &mut self.annotations,
                    format!("auto_impact_{}_{}", self.step_counter, pi),
                    dom,
                    ("impact", "impact"),
                    imp,
                    pos,
                    env.current_flicks,
                );
            }
            for (pi, imp, pos, spd) in agg.scrapes {
                if imp > 0.1 {
                    self.foley_events.push(FoleyEvent::Friction {
                        time,
                        duration_sec: dt.clamp(0.005, 0.25),
                        normal_force: (imp / dt.max(1e-4)).clamp(0.2, 80.0),
                        slip_speed: spd.clamp(0.1, 10.0),
                        position: pos,
                        material: prop_mat(pi),
                    });
                }
            }
        }

        // Category 3: Coupled MPM / fluid / cloth foley & true local-peak acoustic energy events.
        if let Some(mp) = env.multiphysics.as_ref() {
            self.foley_events
                .extend(multiphysics_to_foley(env.time_sec, dt, mp));
            let peaks = mp
                .acoustic_bodies
                .iter()
                .map(|ab| {
                    (
                        ab.id.as_str(),
                        ab.domain.last_rms,
                        "acoustic_peak",
                        "acoustic_energy_peak",
                    )
                })
                .chain(mp.analog_circuits.iter().map(|ac| {
                    (
                        ac.id.as_str(),
                        ac.domain.last_rms,
                        "circuit_peak",
                        "circuit_energy_peak",
                    )
                }))
                .chain(mp.acoustic_cavities.iter().map(|c| {
                    (
                        c.id.as_str(),
                        c.domain.last_rms,
                        "acoustic_peak",
                        "cavity_energy_peak",
                    )
                }));
            for (id, rms, port, kind) in peaks {
                let cur = if rms.is_finite() { rms.max(0.0) } else { 0.0 };
                let (pp, prev) = self.prev_rms.get(id).copied().unwrap_or((0.0, 0.0));
                if let Some(peak) = gauge_sim::sensors::detect_rms_peak(pp, prev, cur) {
                    self.annotations.push(ControlAnnotation {
                        id: format!("auto_peak_{}_{}", id, self.step_counter),
                        domain: id.to_owned(),
                        port: port.to_owned(),
                        t_flicks: env.current_flicks,
                        duration_flicks: None,
                        value: AnnotationValue::Scalar(peak),
                        interpolation: AnnotationInterpolation::StepZoh,
                        origin: AnnotationOrigin::AutoRecordedEvent,
                        tags: BTreeMap::from([("kind".to_owned(), kind.to_owned())]),
                    });
                }
                self.prev_rms.insert(id.to_owned(), (prev, cur));
            }
        }

        // Category 4: Optical sightline / visibility transitions (camera frustum + BVH occlusion).
        if needs_sightlines && let Some(mesh) = shared_mesh.as_ref() {
            self.record_optical_sightlines(env, mesh);
        }

        SensorSuiteReading {
            time_sec: env.time_sec,
            force_torque,
            tactile,
            imus,
            lidars,
        }
    }

    fn record_optical_sightlines(&mut self, env: &SimEnv, mesh: &crate::env::AcousticBvhMesh) {
        let cam_poses = env.resolved_camera_poses();
        let targets: Vec<([f64; 3], u32)> = env
            .props
            .iter()
            .enumerate()
            .map(|(pi, b)| {
                (
                    b.pose.trans,
                    env.prop_ids.get(pi).copied().unwrap_or(1000 + pi as u32),
                )
            })
            .collect();
        let names: Vec<String> = (0..env.props.len())
            .map(|pi| {
                env.spec
                    .props
                    .get(pi)
                    .map_or_else(|| format!("prop_{pi}"), |p| p.name.clone())
            })
            .collect();
        for (ci, cam) in env.spec.cameras.iter().enumerate() {
            let Some(&cam_pose) = cam_poses.get(ci) else {
                continue;
            };
            let fov = env.annotation_overrides.camera_fov(ci, cam.fov_y_deg);
            let vis = gauge_sim::sensors::visible_targets_in_camera_frustum(
                cam_pose,
                fov,
                (cam.width, cam.height),
                &targets,
                &mesh.bvh,
                &mesh.entity_ids,
            );
            let now: std::collections::BTreeSet<String> =
                vis.into_iter().map(|i| names[i].clone()).collect();
            if let Some(prev) = self.prev_visible_entities.get(&cam.name)
                && env.step_index > 0
            {
                let events = now
                    .difference(prev)
                    .map(|d| (d, "sightline_enter", 1.0))
                    .chain(prev.difference(&now).map(|d| (d, "sightline_exit", 0.0)));
                for (dom, kind, v) in events {
                    let pos = names
                        .iter()
                        .position(|n| n == dom)
                        .map_or([0.0; 3], |pi| targets[pi].0);
                    self.annotations.push(ControlAnnotation {
                        id: format!("auto_{kind}_{}_{}_{}", cam.name, dom, self.step_counter),
                        domain: dom.to_owned(),
                        port: "sightline".to_owned(),
                        t_flicks: env.current_flicks,
                        duration_flicks: None,
                        value: AnnotationValue::Map(BTreeMap::from([
                            ("visible".to_owned(), v),
                            ("x".to_owned(), pos[0]),
                            ("y".to_owned(), pos[1]),
                            ("z".to_owned(), pos[2]),
                        ])),
                        interpolation: AnnotationInterpolation::StepZoh,
                        origin: AnnotationOrigin::AutoRecordedEvent,
                        tags: BTreeMap::from([
                            ("kind".to_owned(), kind.to_owned()),
                            ("camera".to_owned(), cam.name.clone()),
                        ]),
                    });
                }
            }
            self.prev_visible_entities.insert(cam.name.clone(), now);
        }
    }

    /// Append newly emitted RBD fracture [`BreakEvent`]s (default `"fracture"` domain id).
    pub fn record_fracture_breaks(&mut self, events: &[BreakEvent], material: ModalMaterial) {
        let named: Vec<(String, BreakEvent)> = events
            .iter()
            .map(|&ev| ("fracture".to_owned(), ev))
            .collect();
        self.record_fracture_breaks_named(&named, material);
    }

    /// Category 2: Append named RBD fracture [`BreakEvent`]s preserving domain ID & 3D anchor.
    pub fn record_fracture_breaks_named(
        &mut self,
        events: &[(String, BreakEvent)],
        material: ModalMaterial,
    ) {
        if events.is_empty() {
            return;
        }
        let raw: Vec<BreakEvent> = events.iter().map(|(_, ev)| *ev).collect();
        self.foley_events
            .extend(break_events_to_foley(&raw, material));
        for (i, (dom_id, ev)) in events.iter().enumerate() {
            Self::push_spatial_event(
                &mut self.annotations,
                format!("auto_fracture_{}_{}_{}", dom_id, self.step_counter, i),
                dom_id.clone(),
                ("break", "fracture"),
                ev.impulse.abs(),
                ev.anchor,
                ev.time.flicks(),
            );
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
        let mut scene = gauge_geom::acoustics::AcousticScene::new(&mesh.bvh, &mesh.normals);
        if !mesh.materials.is_empty() {
            scene.tri_materials = Some(&mesh.materials);
        }
        if !mesh.diffracting_edges.is_empty() {
            scene.diffracting_edges = Some(&mesh.diffracting_edges);
        }
        scene.ground_y = Some(env.spec.ground_y);
        let listener_pose = primary_listener_pose(env, camera_idx);
        let listener = gauge_geom::acoustics::AcousticListener::new(listener_pose, [0.0; 3]);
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
        let mut scene = gauge_geom::acoustics::AcousticScene::new(&mesh.bvh, &mesh.normals);
        if !mesh.materials.is_empty() {
            scene.tri_materials = Some(&mesh.materials);
        }
        if !mesh.diffracting_edges.is_empty() {
            scene.diffracting_edges = Some(&mesh.diffracting_edges);
        }
        scene.ground_y = Some(env.spec.ground_y);
        let listener_pose = primary_listener_pose(env, camera_idx);
        let listener = gauge_geom::acoustics::AcousticListener::new(listener_pose, [0.0; 3]);
        let bodies = extract_collider_acoustic_bodies(env);
        let mut pcm = gauge_sim::acoustics::synthesize_atomic_foley_from_bodies(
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
            mix_unrouted_atomic_boxes(mp, listener_pose, None, &mut pcm);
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
            for s in &mut pcm {
                if s.abs() > 0.95 {
                    *s = s.signum() * (0.95 + 0.05 * ((s.abs() - 0.95) / 0.05).tanh());
                }
            }
        }
        pcm
    }

    /// Synthesize the episode's physics contacts from **real colliding body meshes and masses**
    /// through the unified 5-Atom Exterior-GENERIC [`gauge_sim::acoustics`] multirate Dirac port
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
) -> Vec<gauge_sim::acoustics::ColliderAcousticBody> {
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
            gauge_sim::acoustics::collider_body_from_rigid(body, mat)
        })
        .collect();
    if let Some(mp) = env.multiphysics.as_ref() {
        for c in &mp.cloths {
            if let Some(cb) = gauge_sim::acoustics::collider_body_from_surface(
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

pub use gauge_sim::acoustics::{
    break_events_to_foley, contact_patches_to_foley, multiphysics_to_foley,
};

impl SimEnv {
    /// Effective directional light direction (after randomization and active `light` annotations).
    pub fn active_light_dir(&self) -> [f64; 3] {
        self.annotation_overrides
            .light_dir
            .unwrap_or(self.light_dir)
    }

    /// Effective directional light intensity scale (after randomization and active `light` annotations).
    pub fn active_light_intensity(&self) -> f64 {
        self.annotation_overrides
            .light_intensity
            .unwrap_or(self.light_intensity)
    }

    /// Effective directional light RGB color (after active `light` annotations).
    pub fn active_light_color(&self) -> [f64; 3] {
        self.annotation_overrides
            .light_color
            .unwrap_or(self.spec.light_color)
    }

    /// Effective vertical FoV (degrees) of camera `ci` after active `fov`/`optics` annotations.
    pub fn active_camera_fov(&self, ci: usize) -> f64 {
        let base = self.spec.cameras.get(ci).map_or(50.0, |c| c.fov_y_deg);
        self.annotation_overrides.camera_fov(ci, base)
    }

    /// Execute a declarative JSON Real2Sim request (`mode: "source" | "conductivity"`) reusing
    /// this [`SimEnv`]'s resident `deflation_cache` and per-env GEODE override (`env.real2sim`).
    ///
    /// When `spec["domain"]` names a live `ChipCochainField` in `self.multiphysics`, missing fields
    /// are inherited from that live solver and (unless `spec["apply"] == false`) the posterior is
    /// written directly back into the live domain.
    pub fn run_real2sim_json(
        &mut self,
        spec: &serde_json::Value,
    ) -> gauge_media::error::Result<serde_json::Value> {
        let Some(dom) = spec
            .get("domain")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return self.run_real2sim_standalone_cached(spec);
        };
        let apply = spec.get("apply").and_then(|v| v.as_bool()).unwrap_or(true);
        let inherit_dx = spec.get("dx").is_none();
        let inherit_t_ambient = spec.get("t_ambient").is_none();
        let parsed: gauge_sim::sensors::Real2SimSpec = serde_json::from_value(spec.clone())
            .map_err(|e| {
                gauge_media::error::EngineError::msg(format!("invalid real2sim spec: {e}"))
            })?;
        let accel = self.effective_physics_accelerator();
        let chip = self
            .multiphysics
            .as_mut()
            .and_then(|mp| mp.chip_fields.iter_mut().find(|c| c.id == dom))
            .ok_or_else(|| {
                gauge_media::error::EngineError::msg(format!(
                    "Real2Sim domain `{dom}` not found in active SimEnv chip_fields"
                ))
            })?;
        let out = gauge_sim::sensors::run_real2sim_on_chip_domain(
            &mut chip.domain,
            parsed,
            apply,
            inherit_dx,
            inherit_t_ambient,
            accel.as_ref(),
            &mut self.deflation_cache,
        )
        .map_err(|e| gauge_media::error::EngineError::msg(format!("Real2Sim solve failed: {e}")))?;
        let mut val = serde_json::to_value(&out)
            .map_err(|e| gauge_media::error::EngineError::msg(e.to_string()))?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("applied_to_domain".to_owned(), serde_json::json!(dom));
            obj.insert("applied".to_owned(), serde_json::json!(apply));
        }
        Ok(val)
    }
}

/// Convert a physical impact on vertex `vertex_idx` of a DEC [`SurfaceModalBasis`] into a
/// geometry-exact [`CustomModalImpact`] cue for [`gauge_audio::foley::synthesize_custom_modal_foley`].
///
/// Respects `gauge-layers` domain isolation: `gauge-sim` extracts DEC eigenmodes $(L_+ \phi = \lambda M \phi)$,
/// `gauge-audio` synthesizes 2-pole damped modal banks, and `gauge-world` bridges them here.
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

fn build_env_dynamic_solids(env: &SimEnv) -> Vec<gauge_sim::DynamicSolid> {
    use gauge_geom::skel::LinkShape;
    use gauge_sim::coupling::{DynamicSolid, SolidGeometry, SolidOwner};
    use gauge_sim::world::Collider;

    let mut solids = Vec::new();
    let push_art =
        |solids: &mut Vec<DynamicSolid>, ai: usize, art: &gauge_sim::ArticulationState| {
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
    solids: &[gauge_sim::DynamicSolid],
    reactions: &[gauge_sim::SolidReaction],
    dt: f64,
) {
    use gauge_sim::coupling::SolidOwner;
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
                    let r_c = solid.geometry.characteristic_radius();
                    let i_add = 0.4 * m_added * r_c * r_c;
                    let ang = b.pose.rot.inverse().rotate_vec(r.angular_impulse);
                    let dw = b.pose.rot.rotate_vec(std::array::from_fn(|k| {
                        let ii = b.inv_inertia[k];
                        if ii > 0.0 {
                            ang[k] / (1.0 / ii + i_add)
                        } else {
                            0.0
                        }
                    }));
                    for k in 0..3 {
                        b.twist.v[k] += r.linear_impulse[k] * inv_m_eff;
                        b.twist.omega[k] += dw[k];
                    }
                }
            }
            SolidOwner::Kinematic(_) => {}
        }
    }
}

fn restore_mpm_batch(envs: &mut [SimEnv], ids: Vec<String>, batch: Vec<gauge_sim::mpm::MpmSolver>) {
    for ((env, id), mpm) in envs.iter_mut().zip(ids).zip(batch) {
        if let Some(ref mut w) = env.multiphysics {
            w.mpms.push(gauge_sim::NamedDomain::new(id, mpm));
        }
    }
}

/// Dispatch two-way solid-coupled batched GPU MPM across all $B$ environments in ONE GPU batch
/// submission, injecting Robin-stabilized reaction wrenches back into each env's articulation/props.
pub(crate) fn step_vec_env_mpm_coupled_batch(
    envs: &mut [SimEnv],
    actions: &[crate::env::EnvAction],
    mut step_coupled: impl FnMut(
        &mut [gauge_sim::mpm::MpmSolver],
        f64,
        &[Vec<gauge_sim::DynamicSolid>],
    ) -> Option<Vec<Vec<gauge_sim::SolidReaction>>>,
    mut step_solvers: impl FnMut(&mut [gauge_sim::mpm::MpmSolver], f64) -> bool,
) -> Option<gauge_media::error::Result<Vec<crate::env::EnvStepResult>>> {
    use rayon::prelude::*;

    if envs.len() <= 1
        || !envs.iter().all(|e| {
            e.field_kernel.is_none()
                && e.mpm_field_kernels.iter().all(Option::is_none)
                && e.spec.annotations.is_empty()
                && e.spec.static_planes.is_empty()
                && !e.spec.record_foley
                && (e.spec.fps - envs[0].spec.fps).abs() < 1e-9
                && e.spec.substeps == envs[0].spec.substeps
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
        })
    {
        return None;
    }
    let fps = if envs[0].spec.fps.is_finite() && envs[0].spec.fps > 0.0 {
        envs[0].spec.fps
    } else {
        24.0
    };
    let substeps = envs[0].spec.substeps.max(1);
    let dt = (1.0 / fps) / (substeps as f64);
    let (mut mpm_ids, mut mpm_batch) = (
        Vec::with_capacity(envs.len()),
        Vec::with_capacity(envs.len()),
    );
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
        restore_mpm_batch(envs, mpm_ids, mpm_batch);
        return None;
    }
    let solids_per_env: Vec<Vec<gauge_sim::DynamicSolid>> =
        envs.iter().map(build_env_dynamic_solids).collect();
    let any_solids = solids_per_env.iter().any(|s| !s.is_empty());
    let mut accum_reactions: Vec<Vec<gauge_sim::SolidReaction>> = solids_per_env
        .iter()
        .map(|s| vec![gauge_sim::SolidReaction::default(); s.len()])
        .collect();
    for _ in 0..substeps {
        if any_solids {
            let Some(per_env_r) = step_coupled(&mut mpm_batch, dt, &solids_per_env) else {
                restore_mpm_batch(envs, mpm_ids, mpm_batch);
                return None;
            };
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
        } else if !step_solvers(&mut mpm_batch, dt) {
            restore_mpm_batch(envs, mpm_ids, mpm_batch);
            return None;
        }
    }
    let inv_sub = 1.0 / (substeps as f64);
    for ((env, solids), reactions) in envs
        .iter_mut()
        .zip(solids_per_env.iter())
        .zip(accum_reactions.iter_mut())
    {
        for r in reactions.iter_mut() {
            r.added_mass *= inv_sub;
        }
        inject_solid_reactions_into_env(env, solids, reactions, dt);
    }
    let default_action = crate::env::EnvAction::default();
    let results: gauge_media::error::Result<Vec<crate::env::EnvStepResult>> = envs
        .par_iter_mut()
        .enumerate()
        .map(|(i, env)| env.step(actions.get(i).unwrap_or(&default_action)))
        .collect();
    restore_mpm_batch(envs, mpm_ids, mpm_batch);
    Some(results.map(|mut res| {
        for (env, r) in envs.iter().zip(res.iter_mut()) {
            r.obs = env.build_observation(None);
        }
        res
    }))
}

/// Synchronize one [`SimEnv`] snapshot into a unified 6-buffer [`gauge_sim::WorldArena`].
pub fn sync_env_arena_snapshot(env: &SimEnv) -> gauge_sim::WorldArena {
    let mut arena = gauge_sim::WorldArena::new();
    let dt = if env.spec.fps.is_finite() && env.spec.fps > 0.0 {
        1.0 / env.spec.fps
    } else {
        1.0 / 24.0
    };
    let mut coupled = env.multiphysics.clone().unwrap_or_default();
    coupled.gravity = env.spec.gravity;
    coupled.articulations.clear();
    coupled.articulations.push(gauge_sim::NamedDomain::new(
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
            if let Some(ov) = env
                .sensor_rig
                .as_ref()
                .and_then(|r| r.sensor_pose_overrides.get(&m.name).copied())
            {
                return ov;
            }
            m.mount_link
                .and_then(|li| {
                    env.articulation_at(m.articulation_index)
                        .and_then(|art| art.link_poses().get(li).copied())
                })
                .map_or(m.pose, |lp| lp.compose(&m.pose))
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

fn is_circuit_routed_to_cavity(
    mp: &gauge_sim::coupling::CoupledMultiphysicsWorld,
    ci: usize,
) -> bool {
    !mp.acoustic_cavities.is_empty()
        && mp.dirac_ports.iter().any(|p| {
            p.kind == gauge_model::world::DiracCouplingKind::VibroAcoustic
                && matches!(
                    (p.domain_a, p.domain_b),
                    (
                        gauge_sim::coupling::DiracDomainRef::AnalogCircuit(a),
                        gauge_sim::coupling::DiracDomainRef::AcousticCavity(_)
                    ) | (
                        gauge_sim::coupling::DiracDomainRef::AcousticCavity(_),
                        gauge_sim::coupling::DiracDomainRef::AnalogCircuit(a)
                    ) if a == ci
                )
        })
}

fn mix_unrouted_atomic_boxes(
    mp: &gauge_sim::coupling::CoupledMultiphysicsWorld,
    listener_pose: Se3,
    limit_frames: Option<usize>,
    out_interleaved: &mut [f32],
) {
    let mix = |src_pos: [f64; 3], stereo: &[f32], out: &mut [f32]| {
        if stereo.is_empty() {
            return;
        }
        let rel = listener_pose.inverse().apply_point(src_pos);
        let dist = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2])
            .sqrt()
            .max(0.25);
        let atten = (1.0 / (1.0 + 0.5 * dist)) as f32;
        let angle = ((rel[0] / dist).clamp(-1.0, 1.0) as f32 + 1.0) * 0.25 * std::f32::consts::PI;
        let (gl, gr) = (angle.cos() * atten, angle.sin() * atten);
        let max_f = limit_frames.unwrap_or(usize::MAX);
        let frames = max_f.min(stereo.len() / 2).min(out.len() / 2);
        for f in 0..frames {
            let mono = 0.5 * (stereo[2 * f] + stereo[2 * f + 1]);
            out[2 * f] += mono * gl;
            out[2 * f + 1] += mono * gr;
        }
    };
    fn slice_of<'a>(ep: &'a [f32], last: &'a [f32], limit_frames: Option<usize>) -> &'a [f32] {
        let base = if !ep.is_empty() { ep } else { last };
        match limit_frames {
            Some(n) => &base[base.len().saturating_sub(n * 2)..],
            None => base,
        }
    }
    if mp.acoustic_cavities.is_empty() {
        for ab in &mp.acoustic_bodies {
            let src = slice_of(
                &ab.domain.episode_stereo,
                &ab.domain.last_stereo,
                limit_frames,
            );
            mix(ab.domain.pose.trans, src, out_interleaved);
        }
    }
    for (ci, ac) in mp.analog_circuits.iter().enumerate() {
        if !is_circuit_routed_to_cavity(mp, ci) {
            let src = slice_of(
                &ac.domain.episode_stereo,
                &ac.domain.last_stereo,
                limit_frames,
            );
            mix(ac.domain.pose.trans, src, out_interleaved);
        }
    }
}

/// Mix active Layer-P 5-Atom `AcousticBody` & `AnalogCircuit` stereo radiation into `out_interleaved`
/// using physical inverse-distance attenuation and equal-power stereo panning from `listener_pose`.
pub(crate) fn append_atomic_box_audio(
    mp: &gauge_sim::coupling::CoupledMultiphysicsWorld,
    listener_pose: Se3,
    num_samples: usize,
    out_interleaved: &mut [f32],
) {
    mix_unrouted_atomic_boxes(mp, listener_pose, Some(num_samples), out_interleaved);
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
    let (kind, data) = (val?.get("kind")?.as_str()?, val?.get("data")?);
    let f64_vec = |a: &serde_json::Value| -> Option<Vec<f64>> {
        a.as_array()?
            .iter()
            .map(|x| x.as_f64().filter(|n| n.is_finite()))
            .collect()
    };
    match kind {
        "scalar" => Some(AnnotationValue::Scalar(data.as_f64()?)),
        "vec" => Some(AnnotationValue::Vec(f64_vec(data)?)),
        "bool" => Some(AnnotationValue::Bool(data.as_bool()?)),
        "symbol" => Some(AnnotationValue::Symbol(data.as_str()?.to_owned())),
        "color" => <[f64; 4]>::try_from(f64_vec(data)?)
            .ok()
            .map(AnnotationValue::Color),
        "map" => Some(AnnotationValue::Map(
            data.as_object()?
                .iter()
                .map(|(k, val)| Some((k.clone(), val.as_f64()?)))
                .collect::<Option<_>>()?,
        )),
        "curve" => Some(AnnotationValue::Curve(
            data.as_array()?
                .iter()
                .filter_map(|it| it.as_array().filter(|p| p.len() == 2))
                .map(|p| Some((p[0].as_i64()?, f64_vec(&p[1])?)))
                .collect::<Option<_>>()?,
        )),
        "se3_spline" => Some(AnnotationValue::Se3Spline(
            data.as_array()?
                .iter()
                .filter_map(|it| it.as_array().filter(|p| p.len() == 2))
                .filter_map(|p| {
                    let pos: [f64; 3] = f64_vec(p[1].get("pos").or_else(|| p[1].get("trans"))?)?
                        .try_into()
                        .ok()?;
                    let q: [f64; 4] = f64_vec(p[1].get("q_wxyz").or_else(|| p[1].get("q"))?)?
                        .try_into()
                        .ok()?;
                    Some((
                        p[0].as_i64()?,
                        Se3::new(Quat::new(q[0], q[1], q[2], q[3]), pos),
                    ))
                })
                .collect(),
        )),
        "bezier_curve" => Some(AnnotationValue::BezierCurve(
            data.as_array()?
                .iter()
                .filter_map(|it| it.as_array().filter(|q| q.len() == 4))
                .filter_map(|q| {
                    Some(gauge_model::world::BezierAnnotationKey {
                        t_flicks: q[0].as_i64()?,
                        values: f64_vec(&q[1])?,
                        out_tangent: f64_vec(&q[2])?.try_into().ok()?,
                        in_tangent: f64_vec(&q[3])?.try_into().ok()?,
                    })
                })
                .collect(),
        )),
        _ => None,
    }
}

pub(crate) fn summarize_multiphysics(
    world: &gauge_sim::coupling::CoupledMultiphysicsWorld,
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
    gauge_geom::acoustics::AcousticListener,
    Vec<(gauge_sim::acoustics::SpatialAudioSource, Option<u32>)>,
) {
    let sub3 = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let mul3 = |a: [f64; 3], s: f64| [a[0] * s, a[1] * s, a[2] * s];
    let len3 = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();

    let fps = if env.spec.fps.is_finite() && env.spec.fps > 0.0 {
        env.spec.fps
    } else {
        24.0
    };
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
                env.articulation_at(m.articulation_index)?
                    .link_twists()
                    .get(m.mount_link?)
                    .map(|tw| tw.v)
            })
            .unwrap_or([0.0; 3]);
        (mic_pose, mic_vel)
    } else {
        let lp = primary_listener_pose(env, camera_idx);
        let prev_cam_pose = env.prev_cam_poses.get(camera_idx).copied().unwrap_or(lp);
        (lp, mul3(sub3(lp.trans, prev_cam_pose.trans), fps))
    };
    let listener = gauge_geom::acoustics::AcousticListener::new(listener_pose, listener_vel);

    let mut raw_sources: Vec<(gauge_sim::acoustics::SpatialAudioSource, Option<u32>)> =
        Vec::with_capacity(
            env.spec.acoustic_emitters.len() + env.props.len() + 1 + env.extra_articulations.len(),
        );
    for em in &env.spec.acoustic_emitters {
        raw_sources.push((
            gauge_sim::acoustics::SpatialAudioSource {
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
            gauge_sim::acoustics::SpatialAudioSource {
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
            gauge_sim::acoustics::SpatialAudioSource {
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
                gauge_sim::acoustics::SpatialAudioSource {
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
    gauge_geom::acoustics::AcousticListener,
    Vec<gauge_sim::acoustics::SpatialAudioSource>,
    Vec<gauge_geom::acoustics::AcousticTransfer>,
) {
    let mesh = env.cached_acoustic_bvh_mesh();
    let mut scene = gauge_geom::acoustics::AcousticScene::new(&mesh.bvh, &mesh.normals);
    scene.tri_materials = (!mesh.materials.is_empty()).then_some(&mesh.materials);
    scene.tri_entity_ids = (!mesh.entity_ids.is_empty()).then_some(&mesh.entity_ids);
    scene.diffracting_edges =
        (!mesh.diffracting_edges.is_empty()).then_some(&mesh.diffracting_edges);
    scene.ground_y = Some(env.spec.ground_y);

    let (listener, raw_sources) = resolved_acoustic_sources_and_listener(env, camera_idx);
    let mut sources = Vec::with_capacity(raw_sources.len());
    let mut transfers = Vec::with_capacity(raw_sources.len());
    for (src, ignore_eid) in raw_sources {
        let emitter = gauge_geom::acoustics::AcousticEmitter {
            id: src.id.clone(),
            position: src.position,
            velocity: src.velocity,
            forward: [0.0, 0.0, 1.0],
            directivity: f64::from(src.directivity),
            gain: f64::from(src.gain),
            entity_id: ignore_eid,
        };
        transfers.push(gauge_sim::accel::solve_scene_transfer(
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
            articulations: vec![gauge_sim::NamedDomain::new(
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
                initial_rot: gauge_geom::lie::Quat::IDENTITY,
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
        use gauge_sim::surface::SurfaceMeshSpec;
        use gauge_sim::world::DEFAULT_STEP_FLICKS;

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
        let fp_small = gauge_audio::atlas::extract_fingerprint(&pcm_small);
        let fp_large = gauge_audio::atlas::extract_fingerprint(&pcm_large);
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
                initial_rot: gauge_geom::lie::Quat::IDENTITY,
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
        let mut spec = EnvSpec::from_world("enclosed_room", &gauge_model::World::default(), 1.0);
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
        let mut scene = gauge_geom::acoustics::AcousticScene::new(&mesh.bvh, &mesh.normals);
        if !mesh.materials.is_empty() {
            scene.tri_materials = Some(&mesh.materials);
        }
        if !mesh.diffracting_edges.is_empty() {
            scene.diffracting_edges = Some(&mesh.diffracting_edges);
        }
        scene.ground_y = Some(env.spec.ground_y);
        let emitter =
            gauge_geom::acoustics::AcousticEmitter::new("bell_source", [0.2, 0.6, -0.4], [0.0; 3]);
        let listener_pose = env
            .resolved_camera_poses()
            .first()
            .copied()
            .unwrap_or(Se3::IDENTITY);
        let listener = gauge_geom::acoustics::AcousticListener::new(listener_pose, [0.0; 3]);
        let room = gauge_sim::acoustics::HybridRoomAcoustics::from_scene_enclosure(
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
        assert_eq!(frame.source.id, "gauge.sim.acoustics.spatial_4d");
        assert!(frame.interleaved_f32.iter().any(|s| s.abs() > 1e-5));
    }

    #[test]
    fn pr4_multiphase_fluid_anechoic_cavity_live_real2sim_camera_light_and_sightline() {
        use crate::env::{EnvAction, EnvSpec, SimEnv};
        use gauge_model::world::{
            AnnotationInterpolation, AnnotationOrigin, AnnotationValue, ColliderDecl,
            ControlAnnotation, FluidAdvectionDecl, FluidMultiphaseDecl, FluidTurbulenceDecl,
            PhysicsDomainSpec, PhysicsSystem, SensorDecl, SensorKind, World,
        };

        let mut world = World::metric_y_up();
        world.fps = Some(24.0);
        world.seconds = Some(1.0);
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, 0.0, 0.0],
            ground_y: Some(-5.0),
            substeps: 1,
            domains: vec![
                PhysicsDomainSpec::RigidBody {
                    id: "target_box".to_owned(),
                    pose: Se3::from_translation([0.0, 0.5, -1.5]),
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 1.0,
                    restitution: 0.2,
                    friction: 0.5,
                    collider: ColliderDecl::Box {
                        half_extents: [0.2, 0.2, 0.2],
                    },
                    color: [0.8, 0.2, 0.2],
                    is_static: false,
                },
                PhysicsDomainSpec::Fluid {
                    id: "tank".to_owned(),
                    dims: [6, 6, 6],
                    voxel_size: 0.12,
                    origin: [-0.36, 0.0, -0.36],
                    buoyancy_beta: 1.0,
                    vorticity_confinement: 0.1,
                    field_wrangle: None,
                    advection: FluidAdvectionDecl::MacCormack,
                    turbulence: FluidTurbulenceDecl::LegacyVorticity,
                    open_top: true,
                    use_mgpcg: true,
                    density_dissipation: None,
                    temperature_cooling: None,
                    multiphase: Some(FluidMultiphaseDecl {
                        rho_heavy: 1000.0,
                        rho_light: 1.2,
                        surface_tension_sigma: 0.072,
                        interface_y: 0.35,
                    }),
                },
                PhysicsDomainSpec::AcousticCavity {
                    id: "anechoic_box".to_owned(),
                    dims: [4, 4, 4],
                    voxel_size: 0.6,
                    origin: [0.0; 3],
                    speed_of_sound: 343.0,
                    air_density: 1.225,
                    absorption: Some(1.0),
                    material: Some("anechoic".to_owned()),
                },
                PhysicsDomainSpec::AcousticCavity {
                    id: "concrete_box".to_owned(),
                    dims: [4, 4, 4],
                    voxel_size: 0.6,
                    origin: [0.0; 3],
                    speed_of_sound: 343.0,
                    air_density: 1.225,
                    absorption: Some(0.05),
                    material: Some("concrete".to_owned()),
                },
                PhysicsDomainSpec::ChipCochainField {
                    id: "die".to_owned(),
                    axiom_mask: 0x06,
                    dims: [4, 4, 2],
                    voxel_size: 1e-3,
                    origin: [0.0; 3],
                },
            ],
            ports: Vec::new(),
            sensors: vec![SensorDecl {
                id: "cam0".to_owned(),
                kind: SensorKind::Camera,
                pose: Se3::from_translation([0.0, 0.5, 1.0]),
                mount_domain: None,
                width: Some(32),
                height: Some(24),
                fov_y_deg: Some(50.0),
            }],
            emitters: Vec::new(),
            lights: Vec::new(),
            media_sources: Vec::new(),
            annotations: vec![
                ControlAnnotation {
                    id: "cam_fov".to_owned(),
                    domain: "cam0".to_owned(),
                    port: "fov".to_owned(),
                    t_flicks: 0,
                    duration_flicks: None,
                    value: AnnotationValue::Scalar(72.0),
                    interpolation: AnnotationInterpolation::StepZoh,
                    origin: AnnotationOrigin::default(),
                    tags: BTreeMap::new(),
                },
                ControlAnnotation {
                    id: "light_int".to_owned(),
                    domain: "light".to_owned(),
                    port: "intensity".to_owned(),
                    t_flicks: 0,
                    duration_flicks: None,
                    value: AnnotationValue::Scalar(3.5),
                    interpolation: AnnotationInterpolation::StepZoh,
                    origin: AnnotationOrigin::default(),
                    tags: BTreeMap::new(),
                },
                ControlAnnotation {
                    id: "light_col".to_owned(),
                    domain: "light".to_owned(),
                    port: "color".to_owned(),
                    t_flicks: 0,
                    duration_flicks: None,
                    value: AnnotationValue::Vec(vec![1.0, 0.4, 0.2]),
                    interpolation: AnnotationInterpolation::StepZoh,
                    origin: AnnotationOrigin::default(),
                    tags: BTreeMap::new(),
                },
            ],
        }));

        let spec = EnvSpec::from_world("pr4_e2e", &world, 1.0);
        let mut env = SimEnv::new(spec).expect("SimEnv::new");
        let _ = env.reset(11, None);

        // 1. Multiphase fluid is enabled on the live FluidGrid.
        {
            let mp = env.multiphysics.as_ref().expect("multiphysics");
            let tank = mp.fluids.iter().find(|f| f.id == "tank").expect("tank");
            assert!(
                tank.domain.grid.multiphase().is_some(),
                "Layer-1 Fluid::multiphase must activate FluidGrid::multiphase"
            );
        }

        // 2. Anechoic vs concrete cavity late reverb tail comparison.
        {
            let mp = env.multiphysics.as_mut().expect("multiphysics");
            let mut impulse = vec![0.0f32; 2048];
            impulse[0] = 1.0;
            let anechoic = mp
                .acoustic_cavities
                .iter_mut()
                .find(|c| c.id == "anechoic_box")
                .expect("anechoic");
            anechoic.domain.excite_at([0.8, 1.0, 1.0], &impulse);
            let an_buf = anechoic.domain.render_at_mic([1.6, 1.0, 1.0], 2048);
            let anechoic_tail: f64 = an_buf
                .iter()
                .skip(512)
                .map(|&s| (s as f64) * (s as f64))
                .sum();
            let concrete = mp
                .acoustic_cavities
                .iter_mut()
                .find(|c| c.id == "concrete_box")
                .expect("concrete");
            concrete.domain.excite_at([0.8, 1.0, 1.0], &impulse);
            let co_buf = concrete.domain.render_at_mic([1.6, 1.0, 1.0], 2048);
            let concrete_tail: f64 = co_buf
                .iter()
                .skip(512)
                .map(|&s| (s as f64) * (s as f64))
                .sum();
            assert!(
                concrete_tail > 1e-6 && anechoic_tail < concrete_tail * 0.1,
                "anechoic cavity must suppress reverb tail vs concrete: {anechoic_tail} vs {concrete_tail}"
            );
        }

        // 3. Live Real2Sim on ChipCochainField `"die"` inherits grid and writes posterior back.
        let r2s = env
            .run_real2sim_json(&serde_json::json!({
                "mode": "source",
                "domain": "die",
                "sensor": "point_probe",
                "indices": [0, 5, 10],
                "y_obs": [325.0, 345.0, 320.0],
                "sigma_obs": 0.2,
                "sigma_q": 2.0,
                "apply": true
            }))
            .expect("live Real2Sim on chip domain");
        assert_eq!(r2s["applied"], serde_json::json!(true));
        assert_eq!(r2s["applied_to_domain"], serde_json::json!("die"));
        let die_peak = env
            .multiphysics
            .as_ref()
            .unwrap()
            .chip_fields
            .iter()
            .find(|c| c.id == "die")
            .unwrap()
            .domain
            .temperature_field()
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            die_peak > 315.0,
            "Real2Sim source posterior must update live chip temperature field, peak={die_peak}"
        );

        // 4. Camera/Light ControlAnnotation ports + Cat 4 BVH sightline exit/enter transitions.
        let _ = env.step(&EnvAction::default()).expect("step 1 (visible)");
        assert!(
            (env.active_camera_fov(0) - 72.0).abs() < 1e-6,
            "camera fov annotation must override active_camera_fov, got {}",
            env.active_camera_fov(0)
        );
        assert!(
            (env.active_light_intensity() - 3.5).abs() < 1e-6,
            "light intensity annotation must override active_light_intensity"
        );
        assert!(
            (env.active_light_color()[1] - 0.4).abs() < 1e-6,
            "light color annotation must override active_light_color"
        );

        // Move target_box behind the camera -> triggers sightline_exit, then back in front -> sightline_enter.
        env.props[0].pose.trans = [0.0, 0.5, 5.0];
        let _ = env
            .step(&EnvAction::default())
            .expect("step 2 (behind cam)");
        env.props[0].pose.trans = [0.0, 0.5, -1.5];
        let _ = env.step(&EnvAction::default()).expect("step 3 (re-enter)");
        let rig = env.sensor_rig.as_ref().expect("sensor rig");
        let has_exit = rig.annotations.records.iter().any(|a| {
            a.domain == "target_box"
                && a.port == "sightline"
                && a.tags.get("kind").map(String::as_str) == Some("sightline_exit")
        });
        let has_enter = rig.annotations.records.iter().any(|a| {
            a.domain == "target_box"
                && a.port == "sightline"
                && a.tags.get("kind").map(String::as_str) == Some("sightline_enter")
        });
        assert!(
            has_exit && has_enter,
            "Cat 4 BVH sightline must auto-record both exit and enter transitions: exit={has_exit}, enter={has_enter}"
        );
    }
}
