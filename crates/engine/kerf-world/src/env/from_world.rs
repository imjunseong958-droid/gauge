//! Layer-1 [`kerf_model::World`] → Layer-3 [`SimEnv`] execution-surface lowering.
//!
//! Bridges the canonical Right-Handed Y-up SI meter [`kerf_model::World`] + [`PhysicsSystem`]
//! IR directly into [`EnvSpec`] and [`SimEnv`] across all declared [`PhysicsDomainSpec`] variants
//! without duplicating scene definitions.

use kerf_geom::lie::Se3;
use kerf_media::error::Result;
use kerf_model::world::{
    ColliderDecl, DiracCouplingKind, EmitterKind, MpmMaterialDecl, PhysicsDomainSpec, SensorKind,
    SpatialFrame, World,
};

use super::{
    eval_geo_graph, sync_env_arena_snapshot, ActionMode, CoupledClothSpec, CoupledFluidSpec,
    CoupledMpmSpec, CoupledRodSpec, DiffusionMetadata, EnvAcousticEmitterSpec, EnvCameraSpec,
    EnvPropSpec, EnvSpec, PropShapeSpec, SensorSuiteSpec, SimEnv,
};
use crate::sim_graph::{
    FluidAdvectionSpec, FluidEmitterSpec, FluidTurbulenceSpec, MpmIntegratorSpec, MpmMaterialSpec,
};

fn lower_mpm_material(mat: MpmMaterialDecl) -> MpmMaterialSpec {
    match mat {
        MpmMaterialDecl::Liquid {
            bulk_modulus,
            gamma,
            viscosity,
        } => MpmMaterialSpec::Liquid {
            bulk_modulus,
            gamma,
            viscosity,
        },
        MpmMaterialDecl::NeoHookean {
            youngs_modulus,
            poisson_ratio,
        } => MpmMaterialSpec::NeoHookean {
            youngs_modulus,
            poisson_ratio,
        },
        MpmMaterialDecl::Snow {
            youngs_modulus,
            poisson_ratio,
            critical_compression,
            critical_stretch,
            hardening,
        } => MpmMaterialSpec::Snow {
            youngs_modulus,
            poisson_ratio,
            critical_compression,
            critical_stretch,
            hardening,
        },
        MpmMaterialDecl::Sand {
            youngs_modulus,
            poisson_ratio,
            friction_angle_deg,
            cohesion,
        } => MpmMaterialSpec::Sand {
            youngs_modulus,
            poisson_ratio,
            friction_angle_deg,
            cohesion,
        },
        MpmMaterialDecl::Metal {
            youngs_modulus,
            poisson_ratio,
            yield_stress,
            hardening,
        } => MpmMaterialSpec::Metal {
            youngs_modulus,
            poisson_ratio,
            yield_stress,
            hardening_modulus: hardening,
        },
    }
}

impl EnvSpec {
    /// Lower a Layer-1 [`kerf_model::World`] (and its optional [`PhysicsSystem`] +
    /// [`MultirateClockStrata`]) into a Y-up SI meter [`EnvSpec`] ready for [`SimEnv`].
    ///
    /// Legacy Y-down frame-height worlds (`SpatialFrame::LegacyFrameHeightsYDown`) are lifted
    /// cleanly using `metres_per_frame_height` via [`kerf_geom::space::legacy_world_to_metric_se3`].
    pub fn from_world(
        name: impl Into<String>,
        world: &World,
        metres_per_frame_height: f64,
    ) -> Self {
        let is_metric = world.frame == SpatialFrame::MetricYUp;
        let lift_pt = |p: [f64; 3]| {
            if is_metric {
                p
            } else {
                kerf_geom::place::legacy_world_to_metric(p, metres_per_frame_height)
            }
        };
        let lift_se3 = |t: Se3| {
            if is_metric {
                t
            } else {
                kerf_geom::space::legacy_world_to_metric_se3(t, metres_per_frame_height)
            }
        };

        let fps = world
            .fps
            .or_else(|| {
                world
                    .clock_strata
                    .as_deref()
                    .map(|s| f64::from(s.optical_hz))
            })
            .unwrap_or(24.0);
        let mut gravity = [0.0, -9.81, 0.0];
        let mut ground_y = 0.0;
        let mut substeps = world
            .clock_strata
            .as_deref()
            .map(|s| ((s.macro_hz as f64) / fps.max(1.0)).round().max(1.0) as usize)
            .unwrap_or(6);
        let max_steps = world
            .seconds
            .map(|s| (s * fps).round().max(1.0) as usize)
            .unwrap_or(120);

        let mut urdf_xml = None;
        let mut mesh_graph = None;
        let mut base_pose = Se3::IDENTITY;
        let mut initial_q = Vec::new();
        let mut props = Vec::new();
        let mut cameras = Vec::new();
        let mut sensors = SensorSuiteSpec::default();
        let mut acoustic_emitters = Vec::new();
        let mut fluid_emitters = Vec::new();
        let mut mpm = None;
        let mut fluid = None;
        let mut cloth = None;
        let mut rods = Vec::new();
        let mut field_wrangle = None;
        let mut record_foley = false;

        if let Some(phys) = &world.physics {
            gravity = phys.gravity;
            if let Some(gy) = phys.ground_y {
                ground_y = gy;
            }
            substeps = phys.substeps.max(1) as usize;

            for emitter in &phys.emitters {
                let pos = lift_pt(emitter.position);
                match emitter.kind {
                    EmitterKind::AcousticSource => {
                        record_foley = true;
                        acoustic_emitters.push(EnvAcousticEmitterSpec {
                            id: emitter.id.clone(),
                            position: pos,
                            velocity: emitter.velocity,
                            gain: emitter.intensity,
                            directivity: 0.0,
                            freq_hz: emitter.freq_hz,
                        });
                    }
                    EmitterKind::FluidSmoke => {
                        fluid_emitters.push(FluidEmitterSpec {
                            center: [pos[0] as f32, pos[1] as f32, pos[2] as f32],
                            radius: emitter.radius.unwrap_or(0.12) as f32,
                            density_rate: emitter.intensity.max(0.0) as f32,
                            temperature: 650.0,
                            fuel_rate: 0.0,
                            velocity: [
                                emitter.velocity[0] as f32,
                                emitter.velocity[1] as f32,
                                emitter.velocity[2] as f32,
                            ],
                        });
                    }
                }
            }

            if phys
                .ports
                .iter()
                .any(|p| p.kind == DiracCouplingKind::VibroAcoustic)
            {
                record_foley = true;
            }

            for (idx, domain) in phys.domains.iter().enumerate() {
                match domain {
                    PhysicsDomainSpec::RigidBody {
                        id,
                        pose,
                        mass,
                        restitution,
                        friction,
                        collider,
                        color,
                        is_static,
                        ..
                    } => {
                        if let ColliderDecl::Plane { normal, offset } = *collider {
                            if *is_static && normal[1].abs() > 0.85 {
                                ground_y = offset / normal[1];
                            }
                            continue;
                        }
                        let shape = match *collider {
                            ColliderDecl::Box { half_extents } => {
                                PropShapeSpec::Box { half_extents }
                            }
                            ColliderDecl::Sphere { radius } => PropShapeSpec::Sphere { radius },
                            ColliderDecl::Capsule { radius, length } => PropShapeSpec::Box {
                                half_extents: [radius, radius, 0.5 * length + radius],
                            },
                            ColliderDecl::Cup {
                                outer_radius,
                                height,
                                ..
                            } => PropShapeSpec::Box {
                                half_extents: [outer_radius, 0.5 * height, outer_radius],
                            },
                            ColliderDecl::Plane { .. } => unreachable!(),
                        };
                        let lifted = lift_se3(*pose);
                        props.push(EnvPropSpec {
                            name: id.clone(),
                            entity_id: 1000 + idx as u32,
                            shape,
                            mass: if *is_static { 0.0 } else { (*mass).max(1e-3) },
                            initial_pos: lifted.trans,
                            color: [
                                f64::from(color[0]),
                                f64::from(color[1]),
                                f64::from(color[2]),
                            ],
                            friction: *friction,
                            restitution: *restitution,
                            acoustic_material: "concrete".to_owned(),
                            roughness: 0.45,
                            metallic: 0.0,
                            transmission: 0.0,
                            ior: 1.5,
                            sss_mfp: [0.0; 3],
                        });
                    }
                    PhysicsDomainSpec::Articulation {
                        urdf_xml: u,
                        base_pose: bp,
                        initial_q: iq,
                        ..
                    } => {
                        if urdf_xml.is_none() {
                            urdf_xml = u.clone();
                            base_pose = lift_se3(*bp);
                            initial_q = iq.clone();
                        }
                    }
                    PhysicsDomainSpec::Mpm {
                        graph,
                        material,
                        dims,
                        voxel_size,
                        origin,
                        density,
                        field_wrangle: fw,
                        ..
                    } => {
                        if mpm.is_none() {
                            let h = (*voxel_size).max(1e-3);
                            mpm = Some(CoupledMpmSpec {
                                graph: graph.clone(),
                                material: lower_mpm_material(*material),
                                dims: *dims,
                                voxel_size: h,
                                origin: lift_pt(*origin),
                                particle_spacing: (h * 0.65).max(1e-3),
                                density: (*density).max(1.0),
                                initial_velocity: [0.0; 3],
                                integrator: MpmIntegratorSpec::ExplicitApic,
                                flip_ratio: 0.0,
                            });
                        }
                        if field_wrangle.is_none() && fw.is_some() {
                            field_wrangle = fw.clone();
                        }
                    }
                    PhysicsDomainSpec::Fluid {
                        dims,
                        voxel_size,
                        origin,
                        buoyancy_beta,
                        vorticity_confinement,
                        field_wrangle: fw,
                        ..
                    } => {
                        if fluid.is_none() {
                            let o = lift_pt(*origin);
                            fluid = Some(CoupledFluidSpec {
                                dims: *dims,
                                voxel_size: (*voxel_size).max(1e-3) as f32,
                                origin: [o[0] as f32, o[1] as f32, o[2] as f32],
                                buoyancy_beta: *buoyancy_beta as f32,
                                emitters: fluid_emitters.clone(),
                                advection: FluidAdvectionSpec::default(),
                                turbulence: if *vorticity_confinement > 0.0 {
                                    FluidTurbulenceSpec::LegacyVorticity
                                } else {
                                    FluidTurbulenceSpec::None
                                },
                            });
                        }
                        if field_wrangle.is_none() && fw.is_some() {
                            field_wrangle = fw.clone();
                        }
                    }
                    PhysicsDomainSpec::Cloth {
                        graph,
                        stretch_stiffness,
                        bending_stiffness,
                        damping,
                        pinned_vertices,
                        ..
                    } => {
                        if cloth.is_none() {
                            cloth = Some(CoupledClothSpec {
                                graph: graph.clone(),
                                stretch_stiffness: *stretch_stiffness,
                                bending_stiffness: *bending_stiffness,
                                area_density: 1.0,
                                linear_damping: *damping,
                                pinned_vertices: pinned_vertices.clone(),
                                contact_margin: 0.015,
                            });
                        }
                    }
                    PhysicsDomainSpec::CosseratRod { points, radius, .. } => {
                        let lifted_pts: Vec<[f64; 3]> =
                            points.iter().map(|&p| lift_pt(p)).collect();
                        let start = lifted_pts.first().copied().unwrap_or([0.0, 1.0, 0.0]);
                        let end = lifted_pts.last().copied().unwrap_or([1.0, 1.0, 0.0]);
                        let segments = lifted_pts.len().saturating_sub(1).max(4);
                        rods.push(CoupledRodSpec {
                            start,
                            end,
                            segments,
                            radius: (*radius).max(1e-4),
                            pinned_nodes: vec![0],
                        });
                    }
                    PhysicsDomainSpec::Fracture {
                        id,
                        graph,
                        density,
                        restitution,
                        friction,
                        ..
                    } => {
                        if mesh_graph.is_none() {
                            mesh_graph = Some(graph.clone());
                        }
                        record_foley = true;
                        let (center, half_extents) = eval_geo_graph(graph)
                            .ok()
                            .and_then(|res| {
                                let pts = &res.geo.positions;
                                if pts.is_empty() {
                                    return None;
                                }
                                let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                                for &p in pts {
                                    for a in 0..3 {
                                        lo[a] = lo[a].min(p[a]);
                                        hi[a] = hi[a].max(p[a]);
                                    }
                                }
                                let c = [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a]));
                                let he = [0, 1, 2].map(|a| (0.5 * (hi[a] - lo[a])).max(0.02));
                                Some((c, he))
                            })
                            .unwrap_or(([0.0, ground_y + 0.5, 0.0], [0.15, 0.15, 0.15]));
                        let vol =
                            (8.0 * half_extents[0] * half_extents[1] * half_extents[2]).max(1e-4);
                        props.push(EnvPropSpec {
                            name: id.clone(),
                            entity_id: 1000 + idx as u32,
                            shape: PropShapeSpec::Box { half_extents },
                            mass: (*density * vol).max(0.1),
                            initial_pos: [
                                center[0],
                                center[1].max(ground_y + half_extents[1]),
                                center[2],
                            ],
                            color: [0.65, 0.62, 0.58],
                            friction: *friction,
                            restitution: *restitution,
                            acoustic_material: "concrete".to_owned(),
                            roughness: 0.65,
                            metallic: 0.0,
                            transmission: 0.0,
                            ior: 1.5,
                            sss_mfp: [0.0; 3],
                        });
                    }
                    PhysicsDomainSpec::TetFem {
                        graph,
                        youngs_modulus,
                        ..
                    } => {
                        if mesh_graph.is_none() {
                            mesh_graph = Some(graph.clone());
                        }
                        if cloth.is_none() {
                            cloth = Some(CoupledClothSpec {
                                graph: graph.clone(),
                                stretch_stiffness: (*youngs_modulus * 0.01).clamp(1.0, 500.0),
                                bending_stiffness: 0.25,
                                area_density: 1.0,
                                linear_damping: 0.05,
                                pinned_vertices: Vec::new(),
                                contact_margin: 0.015,
                            });
                        }
                    }
                    PhysicsDomainSpec::AcousticCavity { .. } => {
                        record_foley = true;
                    }
                    PhysicsDomainSpec::ChipCochainField { .. } => {
                        record_foley = true;
                    }
                }
            }

            // Resolve optional URDF joint names so mounted sensors bind to the right link index.
            let joint_names: Vec<String> = urdf_xml
                .as_deref()
                .and_then(|xml| kerf_interchange::urdf::read_urdf(xml).ok())
                .map(|r| r.skeleton.joints.into_iter().map(|j| j.name).collect())
                .unwrap_or_default();
            let resolve_mount_link = |mount: Option<&str>| -> Option<usize> {
                let name = mount?;
                joint_names
                    .iter()
                    .position(|jn| jn == name)
                    .or_else(|| name.parse::<usize>().ok())
                    .or_else(|| (!joint_names.is_empty()).then_some(joint_names.len() - 1))
            };

            for sensor in &phys.sensors {
                let pose = lift_se3(sensor.pose);
                let mount_link = resolve_mount_link(sensor.mount_domain.as_deref());
                match sensor.kind {
                    SensorKind::Camera => {
                        let fwd = pose.rot.rotate_vec([0.0, 0.0, -1.0]);
                        cameras.push(EnvCameraSpec {
                            name: sensor.id.clone(),
                            width: sensor.width.unwrap_or(64),
                            height: sensor.height.unwrap_or(64),
                            fov_y_deg: sensor.fov_y_deg.unwrap_or(50.0),
                            eye: pose.trans,
                            target: [
                                pose.trans[0] + fwd[0],
                                pose.trans[1] + fwd[1],
                                pose.trans[2] + fwd[2],
                            ],
                            mount_link,
                            mount_offset: if mount_link.is_some() {
                                pose
                            } else {
                                Se3::IDENTITY
                            },
                        });
                    }
                    SensorKind::Lidar => {
                        sensors.lidars.push(kerf_sim::sensors::LidarSpec {
                            name: sensor.id.clone(),
                            mount_link,
                            pose,
                            h_beams: sensor.width.unwrap_or(64).max(1) as usize,
                            v_beams: sensor.height.unwrap_or(16).max(1) as usize,
                            h_fov_deg: sensor.fov_y_deg.unwrap_or(120.0),
                            v_fov_deg: [-15.0, 15.0],
                            min_range: 0.05,
                            max_range: 20.0,
                            range_noise_std: 0.0,
                        });
                    }
                    SensorKind::ForceTorque => {
                        sensors
                            .force_torque
                            .push(kerf_sim::sensors::ForceTorqueSpec {
                                name: sensor.id.clone(),
                                link_index: mount_link.unwrap_or(0),
                                local_pose: pose,
                                force_noise_std: 0.0,
                                torque_noise_std: 0.0,
                            });
                    }
                    SensorKind::Tactile => {
                        sensors.tactile.push(kerf_sim::sensors::TactileArraySpec {
                            name: sensor.id.clone(),
                            link_index: mount_link.unwrap_or(0),
                            local_pose: pose,
                            rows: sensor.height.unwrap_or(4).max(1) as usize,
                            cols: sensor.width.unwrap_or(4).max(1) as usize,
                            size: [0.04, 0.04],
                            kernel_sigma: 0.02,
                        });
                    }
                    SensorKind::Imu => {
                        sensors.imus.push(kerf_sim::sensors::ImuSpec {
                            name: sensor.id.clone(),
                            link_index: mount_link.unwrap_or(0),
                            local_pose: pose,
                            accel_noise_std: 0.0,
                            gyro_noise_std: 0.0,
                            accel_bias_walk: 0.0,
                            gyro_bias_walk: 0.0,
                        });
                    }
                    SensorKind::AcousticMic => {
                        record_foley = true;
                    }
                }
            }
        }

        if cameras.is_empty() {
            cameras.push(EnvCameraSpec {
                name: "main".to_owned(),
                width: 64,
                height: 64,
                fov_y_deg: 50.0,
                eye: [0.0, 1.2, 2.5],
                target: [0.0, 0.5, 0.0],
                mount_link: None,
                mount_offset: Se3::IDENTITY,
            });
        }

        let skeleton = urdf_xml.is_none().then(|| kerf_geom::skel::Skeleton {
            name: "world_root".to_owned(),
            joints: vec![kerf_geom::skel::JointSpec {
                name: "root".to_owned(),
                parent: None,
                rest_local: Se3::IDENTITY,
                joint_type: kerf_geom::skel::JointType::Fixed,
                limits: None,
                inertia: kerf_geom::skel::LinkInertia::default(),
                collider: None,
                extra_colliders: Vec::new(),
            }],
        });

        EnvSpec {
            name: name.into(),
            skeleton,
            urdf_xml,
            mesh_graph,
            base_pose,
            initial_q,
            props,
            ground_y,
            gravity,
            fps,
            substeps,
            max_steps,
            action_mode: ActionMode::default(),
            cameras,
            light_dir: [0.45, 0.82, 0.35],
            light_color: [1.0, 0.98, 0.94],
            ambient: [0.14, 0.16, 0.20],
            goal_pos: None,
            diffusion: DiffusionMetadata::default(),
            sensors,
            record_foley,
            foley_material: "concrete".to_owned(),
            mpm,
            fluid,
            cloth,
            rods,
            field_wrangle,
            field_params: [0.0; 8],
            acoustic_emitters,
            use_hydroelastic: false,
            loop_constraints: Vec::new(),
            transport: Default::default(),
        }
    }

    /// Deterministic 64-bit FNV-1a content digest of this [`EnvSpec`] for timeline cache keying.
    pub fn content_digest(&self) -> u64 {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }
}

impl SimEnv {
    /// Construct a closed-loop [`SimEnv`] directly from a Layer-1 [`kerf_model::World`] IR,
    /// unifying the Physical AI and Cinema/NLE execution surfaces on one Y-up SI meter world.
    pub fn from_world(
        name: impl Into<String>,
        world: &World,
        metres_per_frame_height: f64,
        seed: u64,
    ) -> Result<Self> {
        let spec = EnvSpec::from_world(name, world, metres_per_frame_height);
        let mut env = Self::new(spec)?;
        let _ = env.reset(seed, None)?;
        Ok(env)
    }

    /// Extract active sparse volumetric fields from coupled fluid `(density, temperature)` and
    /// MPM continuum `density` for unified volumetric raymarching in `kerf-compose`.
    pub fn extract_volume_fields(
        &self,
    ) -> (
        Option<(kerf_geom::vdb::SparseVolume, kerf_geom::vdb::SparseVolume)>,
        Option<kerf_geom::vdb::SparseVolume>,
    ) {
        let Some(mp) = self.multiphysics.as_ref() else {
            return (None, None);
        };
        let fluid = mp.fluid.as_ref().and_then(|f| {
            let (rho, temp) = f.extract_sparse_volumes(1e-3);
            (rho.active_block_count() > 0 || temp.active_block_count() > 0).then_some((rho, temp))
        });
        let mpm = mp.mpm.as_ref().and_then(|m| {
            let rho = m.extract_density_volume();
            (rho.active_block_count() > 0).then_some(rho)
        });
        (fluid, mpm)
    }

    /// Snapshot this environment into a unified 6-buffer [`kerf_sim::WorldArena`].
    pub fn arena_snapshot(&self) -> kerf_sim::WorldArena {
        sync_env_arena_snapshot(self)
    }

    /// Effective directional light direction (after any domain randomization draw).
    pub fn active_light_dir(&self) -> [f64; 3] {
        self.light_dir
    }

    /// Effective directional light intensity scale (after any domain randomization draw).
    pub fn active_light_intensity(&self) -> f64 {
        self.light_intensity
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::EnvAction;
    use kerf_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
    use kerf_model::world::{DiracPortDecl, EmitterDecl, PhysicsSystem, SensorDecl};

    #[test]
    fn sim_env_lowers_from_layer1_metric_world_with_all_continuum_domains() {
        let box_graph = GeoGraphSpec {
            nodes: vec![GeoNode {
                id: "box".to_owned(),
                op: GeoOp::SeedBox {
                    size: [0.2, 0.2, 0.2],
                    divs: [1, 1, 1],
                },
            }],
            output: "box".to_owned(),
        };
        let cloth_graph = GeoGraphSpec {
            nodes: vec![GeoNode {
                id: "cloth".to_owned(),
                op: GeoOp::SeedGrid {
                    width: 0.4,
                    depth: 0.4,
                    rows: 3,
                    cols: 3,
                },
            }],
            output: "cloth".to_owned(),
        };
        let mut world = World::metric_y_up();
        world.fps = Some(30.0);
        world.seconds = Some(2.0);
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, -9.81, 0.0],
            ground_y: Some(0.0),
            substeps: 4,
            domains: vec![
                PhysicsDomainSpec::RigidBody {
                    id: "crate_01".to_owned(),
                    pose: Se3::from_translation([0.0, 0.6, 0.0]),
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 2.0,
                    restitution: 0.2,
                    friction: 0.5,
                    collider: ColliderDecl::Box {
                        half_extents: [0.15, 0.15, 0.15],
                    },
                    color: [0.8, 0.3, 0.2],
                    is_static: false,
                },
                PhysicsDomainSpec::Mpm {
                    id: "water".to_owned(),
                    graph: box_graph,
                    material: MpmMaterialDecl::Liquid {
                        bulk_modulus: 300.0,
                        gamma: 3.0,
                        viscosity: 0.04,
                    },
                    dims: [10, 10, 10],
                    voxel_size: 0.1,
                    origin: [-0.5, 0.0, -0.5],
                    density: 1000.0,
                    field_wrangle: None,
                },
                PhysicsDomainSpec::Fluid {
                    id: "plume".to_owned(),
                    dims: [8, 8, 8],
                    voxel_size: 0.1,
                    origin: [-0.4, 0.0, -0.4],
                    buoyancy_beta: 1.5,
                    vorticity_confinement: 0.2,
                    field_wrangle: None,
                },
                PhysicsDomainSpec::Cloth {
                    id: "flag".to_owned(),
                    graph: cloth_graph,
                    stretch_stiffness: 12.0,
                    bending_stiffness: 0.2,
                    damping: 0.02,
                    use_ipc: false,
                    pinned_vertices: vec![0, 3],
                },
                PhysicsDomainSpec::CosseratRod {
                    id: "cable".to_owned(),
                    points: vec![[0.0, 0.8, 0.0], [0.4, 0.8, 0.0]],
                    radius: 0.01,
                    density: 1200.0,
                    stretch_compliance: 1e-4,
                    bend_compliance: 1e-3,
                    twist_compliance: 1e-3,
                },
                PhysicsDomainSpec::AcousticCavity {
                    id: "room".to_owned(),
                    dims: [8, 8, 8],
                    voxel_size: 0.25,
                    origin: [-1.0, 0.0, -1.0],
                    speed_of_sound: 343.0,
                    air_density: 1.225,
                },
            ],
            ports: vec![DiracPortDecl {
                id: "p0".to_owned(),
                endpoint_a: "crate_01".to_owned(),
                endpoint_b: "room".to_owned(),
                kind: DiracCouplingKind::VibroAcoustic,
                z0_impedance: 413.0,
                multirate_substeps: Some(200),
            }],
            sensors: vec![SensorDecl {
                id: "cam0".to_owned(),
                kind: SensorKind::Camera,
                pose: Se3::from_translation([0.0, 0.8, 2.0]),
                mount_domain: None,
                width: Some(32),
                height: Some(24),
                fov_y_deg: Some(48.0),
            }],
            emitters: vec![
                EmitterDecl {
                    id: "hum".to_owned(),
                    kind: EmitterKind::AcousticSource,
                    position: [0.5, 0.4, -0.3],
                    velocity: [0.0; 3],
                    intensity: 0.9,
                    radius: None,
                    freq_hz: Some(220.0),
                },
                EmitterDecl {
                    id: "smoke".to_owned(),
                    kind: EmitterKind::FluidSmoke,
                    position: [0.0, 0.2, 0.0],
                    velocity: [0.0, 0.8, 0.0],
                    intensity: 6.0,
                    radius: Some(0.12),
                    freq_hz: None,
                },
            ],
        }));

        let mut env =
            SimEnv::from_world("layer1_world", &world, 1.0, 7).expect("SimEnv from_world");
        assert_eq!(env.spec.gravity, [0.0, -9.81, 0.0]);
        assert_eq!(env.spec.props.len(), 1);
        assert!(env.spec.mpm.is_some());
        assert!(env.spec.fluid.is_some());
        assert_eq!(env.spec.fluid.as_ref().unwrap().emitters.len(), 1);
        assert!(env.spec.cloth.is_some());
        assert_eq!(env.spec.rods.len(), 1);
        assert!(env.spec.record_foley);
        assert_eq!(env.spec.cameras.len(), 1);
        assert_eq!(env.spec.acoustic_emitters.len(), 1);
        let res = env
            .step(&EnvAction { values: Vec::new() })
            .expect("step SimEnv built from Layer-1 World");
        assert!(res.obs.time_sec > 0.0);
    }
}
