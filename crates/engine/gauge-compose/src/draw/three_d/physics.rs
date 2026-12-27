pub(in crate::draw) mod env_cache;

use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use gauge_geom::lie::Twist;
use gauge_geom::space::metric_to_legacy_world_se3;
use gauge_model::world::{ColliderDecl, PhysicsDomainSpec, SpatialFrame};
use gauge_model::{Catalog, Id, Project, Rate, Time};
use gauge_sim::{
    MultiphysicsTimeline, RigidBody, SurfaceElasticModel, SurfaceMeshSpec, SurfaceState,
    SurfaceTimeline, WorldSpec, DEFAULT_STEP_FLICKS,
};

use crate::ComposeError;

/// Layer-P rigid-body physics specification compiled for a sequence, in Gauge frame heights
/// (`+X` right, `+Y` down, `+Z` away) matching `gauge-sim`'s inverse director & STL solvers.
#[derive(Clone, Debug)]
pub struct SequenceWorldSpec {
    pub spec: WorldSpec,
    pub body_by_clip: HashMap<Id, usize>,
    pub dynamic_clips: Vec<(Id, usize)>,
    pub aspect: f64,
    pub size: (u32, u32),
    pub rate: Rate,
    pub digest: u64,
}

impl SequenceWorldSpec {
    #[must_use]
    pub fn body_index(&self, id: &str) -> Option<usize> {
        self.body_by_clip
            .iter()
            .find(|(k, _)| k.as_str() == id)
            .map(|(_, &idx)| idx)
    }

    #[must_use]
    pub fn timeline(&self) -> Arc<Mutex<MultiphysicsTimeline>> {
        let spec = self.spec.clone();
        let digest = self.digest;
        MultiphysicsTimeline::shared_or_insert(digest, move || {
            MultiphysicsTimeline::new(digest).with_rigid(spec, 12, 128)
        })
    }
}

/// Summary reading of a Layer-P simulated cloth domain at a single moment, in Gauge frame heights.
#[derive(Clone, Debug, PartialEq)]
pub struct ClothReading {
    pub vertices: usize,
    pub pinned: usize,
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub center: [f64; 3],
    pub drop: f64,
    pub speed: f64,
    pub fastest: f64,
    pub stretch: f64,
    pub obstacles: usize,
    pub touching: usize,
}

/// Compile a Layer-P sequence's `PhysicsDomainSpec::RigidBody` declarations into a
/// [`SequenceWorldSpec`] for `gauge-sim` launch/STL/tracking solvers.
pub fn sequence_world_spec(
    project: &Project,
    _catalog: &Catalog,
    sequence_id: Option<&str>,
) -> Result<Option<SequenceWorldSpec>, ComposeError> {
    let seq = match sequence_id {
        Some(id) => project
            .sequence(id)
            .ok_or_else(|| ComposeError::Invalid(format!("sequence `{id}` not found")))?,
        None => project
            .sequences
            .first()
            .ok_or_else(|| ComposeError::Invalid("project has no sequences".to_owned()))?,
    };
    let Some(world) = seq.world.as_ref() else {
        return Ok(None);
    };
    let Some(phys) = world.physics.as_deref() else {
        return Ok(None);
    };
    let metric = world.frame == SpatialFrame::MetricYUp;
    let m = seq.metres_per_frame_height().max(1e-6);
    let to_gauge_vec = |v: [f64; 3]| {
        if metric {
            [v[0] / m, -v[1] / m, -v[2] / m]
        } else {
            v
        }
    };
    let to_gauge_len = |l: f64| if metric { l / m } else { l };

    let mut bodies = Vec::new();
    let mut body_by_clip = HashMap::new();
    let mut dynamic_clips = Vec::new();
    let mut hasher = DefaultHasher::new();
    seq.id.as_str().hash(&mut hasher);
    metric.hash(&mut hasher);
    m.to_bits().hash(&mut hasher);

    for domain in &phys.domains {
        let PhysicsDomainSpec::RigidBody {
            id,
            pose,
            linear_vel,
            angular_vel,
            mass,
            restitution,
            friction,
            collider,
            is_static,
            ..
        } = domain
        else {
            continue;
        };
        let gpose = if metric {
            metric_to_legacy_world_se3(*pose, m)
        } else {
            *pose
        };
        let gvel = to_gauge_vec(*linear_vel);
        let gomega = if metric {
            [angular_vel[0], -angular_vel[1], -angular_vel[2]]
        } else {
            *angular_vel
        };
        let mut body = match *collider {
            ColliderDecl::Sphere { radius } => {
                RigidBody::dynamic_sphere(gpose.trans, gvel, to_gauge_len(radius), *mass)
            }
            ColliderDecl::Box { half_extents } => {
                RigidBody::dynamic_box(gpose.trans, gvel, half_extents.map(to_gauge_len), *mass)
            }
            ColliderDecl::Capsule { radius, length } => RigidBody::dynamic_capsule(
                gpose.trans,
                gvel,
                to_gauge_len(radius),
                to_gauge_len(length),
                *mass,
            ),
            ColliderDecl::Cup {
                outer_radius,
                inner_radius,
                height,
                bottom_thickness,
            } => RigidBody::dynamic_cup(
                gpose.trans,
                gvel,
                to_gauge_len(outer_radius),
                to_gauge_len(inner_radius),
                to_gauge_len(height),
                to_gauge_len(bottom_thickness),
                *mass,
            ),
            ColliderDecl::Plane { normal, offset } => {
                let gn = if metric {
                    [normal[0], -normal[1], -normal[2]]
                } else {
                    normal
                };
                RigidBody::static_plane(gn, to_gauge_len(offset))
            }
        };
        body.pose = gpose;
        body.twist = Twist::new(gomega, gvel);
        body.restitution = *restitution;
        body.friction = *friction;
        if *is_static {
            body.inv_mass = 0.0;
            body.inv_inertia = [0.0; 3];
        }
        let idx = bodies.len();
        bodies.push(body);
        if let Ok(key) = Id::new(id) {
            body_by_clip.insert(key.clone(), idx);
            if !*is_static {
                dynamic_clips.push((key, idx));
            }
        }
        id.hash(&mut hasher);
        is_static.hash(&mut hasher);
        for v in [
            gpose.trans[0],
            gpose.trans[1],
            gpose.trans[2],
            gvel[0],
            gvel[1],
            gvel[2],
            *mass,
            *restitution,
            *friction,
        ] {
            v.to_bits().hash(&mut hasher);
        }
    }

    if bodies.is_empty() {
        return Ok(None);
    }

    if let Some(gy) = phys.ground_y {
        let g_offset = if metric { -gy / m } else { gy };
        let normal = [0.0, -1.0, 0.0];
        bodies.push(RigidBody::static_plane(normal, -g_offset));
        gy.to_bits().hash(&mut hasher);
    }

    let gravity = to_gauge_vec(phys.gravity);
    for v in gravity {
        v.to_bits().hash(&mut hasher);
    }
    let substeps = phys.substeps.max(1);
    substeps.hash(&mut hasher);
    let spec = WorldSpec {
        gravity,
        substeps,
        step_flicks: DEFAULT_STEP_FLICKS,
        bodies,
        constraints: Vec::new(),
        particles: None,
    };
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    Ok(Some(SequenceWorldSpec {
        spec,
        body_by_clip,
        dynamic_clips,
        aspect,
        size: (seq.width, seq.height),
        rate: seq.rate,
        digest: hasher.finish(),
    }))
}

/// Evaluate a Layer-P `PhysicsDomainSpec::Cloth` domain across `times`, returning Gauge-frame
/// [`ClothReading`] summaries at each requested time.
pub fn sequence_cloth_readings(
    project: &Project,
    _catalog: &Catalog,
    sequence_id: Option<&str>,
    cloth_id: &str,
    times: &[Time],
) -> Result<Option<Vec<ClothReading>>, ComposeError> {
    let seq = match sequence_id {
        Some(id) => project
            .sequence(id)
            .ok_or_else(|| ComposeError::Invalid(format!("sequence `{id}` not found")))?,
        None => project
            .sequences
            .first()
            .ok_or_else(|| ComposeError::Invalid("project has no sequences".to_owned()))?,
    };
    let Some(world) = seq.world.as_ref() else {
        return Ok(None);
    };
    let Some(phys) = world.physics.as_deref() else {
        return Ok(None);
    };
    let Some(PhysicsDomainSpec::Cloth {
        graph,
        stretch_stiffness,
        bending_stiffness,
        damping,
        pinned_vertices,
        area_density,
        ..
    }) = phys
        .domains
        .iter()
        .find(|d| matches!(d, PhysicsDomainSpec::Cloth { id, .. } if id == cloth_id))
    else {
        return Ok(None);
    };
    let Ok(eval) = gauge_world::geo_graph::eval_geo_graph(graph) else {
        return Ok(None);
    };
    let tris = eval.geo.triangulate_point_indices();
    if eval.geo.positions.is_empty() || tris.is_empty() || eval.geo.positions.len() > 16_384 {
        return Ok(None);
    }
    let metric = world.frame == SpatialFrame::MetricYUp;
    let m = seq.metres_per_frame_height().max(1e-6);
    let to_gauge_pt = |p: [f64; 3]| {
        if metric {
            [p[0] / m, -p[1] / m, -p[2] / m]
        } else {
            p
        }
    };
    let rest_positions: Vec<[f64; 3]> = eval
        .geo
        .positions
        .iter()
        .copied()
        .map(to_gauge_pt)
        .collect();
    let n = rest_positions.len();
    let Ok(mut spec) =
        SurfaceMeshSpec::try_new(rest_positions.clone(), tris.clone(), DEFAULT_STEP_FLICKS)
    else {
        return Ok(None);
    };
    spec.elastic = SurfaceElasticModel::Corotational {
        iterations: gauge_sim::DEFAULT_COROTATIONAL_ITERATIONS,
    };
    spec.stretch_stiffness = *stretch_stiffness;
    spec.bending_stiffness = *bending_stiffness;
    spec.linear_damping = *damping;
    spec.area_density = area_density.unwrap_or(1.0).max(1e-6);
    spec.gravity = to_gauge_pt(phys.gravity);
    for &idx in pinned_vertices {
        if let Some(slot) = spec.pinned.get_mut(idx) {
            *slot = true;
        }
    }
    let pinned_count = spec.pinned.iter().filter(|&&p| p).count();
    let initial = SurfaceState {
        time: Time::ZERO,
        step: 0,
        positions: rest_positions,
        velocities: vec![[0.0; 3]; n],
    };
    let Ok(mut timeline) = SurfaceTimeline::try_new(spec.clone(), initial, 0, 12, 64) else {
        return Ok(None);
    };
    let rest = spec.rest_positions();
    let mass = spec.operator().mass();
    let mut readings = Vec::with_capacity(times.len());
    for &at in times {
        let state = timeline.state_at(at);
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        let mut sum = [0.0; 3];
        let mut drop = 0.0f64;
        let mut squares = 0.0f64;
        let mut fastest = 0.0f64;
        let mut moving = 0usize;
        for (i, p) in state.positions.iter().enumerate() {
            for axis in 0..3 {
                min[axis] = min[axis].min(p[axis]);
                max[axis] = max[axis].max(p[axis]);
                sum[axis] += p[axis];
            }
            drop = drop.max(p[1] - rest[i][1]);
            if !spec.pinned[i] && mass[i] > 0.0 {
                let v = state.velocities[i];
                let s2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                squares += s2;
                fastest = fastest.max(s2.sqrt());
                moving += 1;
            }
        }
        let mut stretch = 0.0f64;
        for &[a, b, c] in &tris {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let (u, v) = (u as usize, v as usize);
                let dist = |pts: &[[f64; 3]]| {
                    let dx = pts[u][0] - pts[v][0];
                    let dy = pts[u][1] - pts[v][1];
                    let dz = pts[u][2] - pts[v][2];
                    (dx * dx + dy * dy + dz * dz).sqrt()
                };
                let l0 = dist(rest);
                if l0 > 1e-12 {
                    stretch = stretch.max((dist(&state.positions) - l0).abs() / l0);
                }
            }
        }
        let inv_n = 1.0 / (n.max(1) as f64);
        readings.push(ClothReading {
            vertices: n,
            pinned: pinned_count,
            min,
            max,
            center: [sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n],
            drop,
            speed: if moving > 0 {
                (squares / moving as f64).sqrt()
            } else {
                0.0
            },
            fastest,
            stretch,
            obstacles: 0,
            touching: 0,
        });
    }
    Ok(Some(readings))
}
