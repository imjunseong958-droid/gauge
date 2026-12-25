//! World specification and state types for deterministic rigid-body, constraint, and particle
//! simulation on $SE(3)$.

use gauge_geom::bvh::UnifiedLBVH;
use gauge_geom::lie::{Quat, Se3, Twist};
use gauge_spacetime::time::FLICKS_PER_SECOND;
use gauge_spacetime::Time;
use std::sync::Arc;

/// Exact 120 Hz fixed-step quantum in Gauge flicks (`705_600_000 / 120 = 5_880_000`), dividing
/// 24, 30, 60, and 120 fps cleanly with zero rounding drift.
pub const DEFAULT_STEP_FLICKS: i64 = FLICKS_PER_SECOND / 120;

/// Safety cap on concurrently alive simulated particles per field.
pub const MAX_SIM_PARTICLES: usize = 10_000;

/// Immutable static triangle-mesh collider accelerated by the unified Karras (2012) Linear BVH
/// ([`UnifiedLBVH`]) for $O(\log T)$ broadphase triangle culling with zero duplicate BVH code.
#[derive(Clone, Debug, PartialEq)]
pub struct TriangleMeshCollider {
    triangles: Vec<[[f64; 3]; 3]>,
    normals: Vec<[f64; 3]>,
    aabb: ([f64; 3], [f64; 3]),
    bvh: UnifiedLBVH,
}

impl TriangleMeshCollider {
    /// Build a static triangle-mesh collider with precomputed unit face normals and a unified LBVH.
    pub fn new(triangles: Vec<[[f64; 3]; 3]>) -> Self {
        if triangles.is_empty() {
            return Self {
                triangles,
                normals: Vec::new(),
                aabb: ([0.0; 3], [0.0; 3]),
                bvh: UnifiedLBVH::default(),
            };
        }

        let n = triangles.len();
        let mut normals = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n * 3);
        let mut tri_indices = Vec::with_capacity(n);
        let mut global_min = [f64::INFINITY; 3];
        let mut global_max = [f64::NEG_INFINITY; 3];

        for tri in &triangles {
            let [v0, v1, v2] = *tri;
            let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
            let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
            let cr = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            let unit = if len > 1e-15 {
                [cr[0] / len, cr[1] / len, cr[2] / len]
            } else {
                [0.0, -1.0, 0.0]
            };
            normals.push(unit);

            let base = positions.len() as u32;
            positions.push(v0);
            positions.push(v1);
            positions.push(v2);
            tri_indices.push([base, base + 1, base + 2]);

            for k in 0..3 {
                global_min[k] = global_min[k].min(v0[k]).min(v1[k]).min(v2[k]);
                global_max[k] = global_max[k].max(v0[k]).max(v1[k]).max(v2[k]);
            }
        }

        let bvh = UnifiedLBVH::build_lbvh(&positions, &tri_indices);
        Self {
            triangles,
            normals,
            aabb: (global_min, global_max),
            bvh,
        }
    }

    #[inline]
    pub fn triangles(&self) -> &[[[f64; 3]; 3]] {
        &self.triangles
    }

    #[inline]
    pub fn normals(&self) -> &[[f64; 3]] {
        &self.normals
    }

    #[inline]
    pub fn aabb(&self) -> ([f64; 3], [f64; 3]) {
        self.aabb
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.triangles.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }

    /// Visit every triangle index whose BVH leaf AABB overlaps `[min, max]` in $O(\log T + k)$
    /// time with zero heap allocation via [`UnifiedLBVH::query_aabb`].
    pub fn query_aabb(&self, min: [f64; 3], max: [f64; 3], mut visit: impl FnMut(usize)) {
        self.bvh.query_aabb(min, max, |ti| visit(ti as usize));
    }
}

/// Collision shape of a [`RigidBody`].
#[derive(Clone, Debug, PartialEq)]
pub enum Collider {
    Sphere {
        radius: f64,
    },
    /// Static half-space `{ p : dot(p, normal) >= offset }` (normal should be unit length).
    Plane {
        normal: [f64; 3],
        offset: f64,
    },
    /// Oriented box centered at `pose.trans` with local half-extents.
    Box {
        half_extents: [f64; 3],
    },
    /// Capsule aligned with local `+Z` axis (segment `[0, 0, -length/2]..[0, 0, +length/2]`
    /// swept by `radius`), matching `SolidGeometry::Capsule` and `LinkShape::Capsule`.
    Capsule {
        radius: f64,
        length: f64,
    },
    /// Open-top hollow cylindrical cup aligned with local `+Y` axis (base at `y = 0`, rim at
    /// `y = height`), matching `SolidGeometry::Cup`.
    Cup {
        outer_radius: f64,
        inner_radius: f64,
        height: f64,
        bottom_thickness: f64,
    },
    /// Static triangle mesh collider shared cheaply via `Arc` (local coordinates transformed by
    /// `pose`; identity pose treats vertices directly as world coordinates).
    TriangleMesh(Arc<TriangleMeshCollider>),
    /// Arbitrary convex polyhedron defined by COM-local vertices (`>= 4` points for 3D GJK+EPA).
    ConvexHull {
        vertices: Arc<[[f64; 3]]>,
        bounding_radius: f64,
    },
    /// Hierarchical compound collider of child shapes placed at local `Se3` offsets.
    Compound(Arc<[(Se3, Collider)]>),
    /// Sparse $8^3$ narrow-band Signed Distance Field collider ([`gauge_geom::vdb::SparseSdf`])
    /// supporting $O(1)$ trilinear distance + gradient contact queries against concave shapes.
    SignedDistanceField(Arc<gauge_geom::vdb::SparseSdf>),
}

/// A rigid body evolving on $SE(3)$.
#[derive(Clone, Debug, PartialEq)]
pub struct RigidBody {
    pub pose: Se3,
    /// Center-of-mass angular (`omega`, rad/s) and linear (`v`, world units/s) velocity.
    pub twist: Twist,
    /// Inverse mass (`0.0` for static/immovable bodies).
    pub inv_mass: f64,
    /// Body-frame diagonal principal inverse inertia (`[0.0; 3]` for static bodies).
    pub inv_inertia: [f64; 3],
    pub collider: Collider,
    pub restitution: f64,
    pub friction: f64,
    pub linear_damping: f64,
    pub angular_damping: f64,
    /// Earliest sequence time (in flicks) when this body becomes active in the simulation.
    /// Before `spawn_flicks`, dynamic bodies stay frozen at their initial pose and participate
    /// in neither integration nor collisions.
    pub spawn_flicks: i64,
}

impl RigidBody {
    /// Dynamic solid sphere of uniform density (`I = 2/5 m r^2`).
    pub fn dynamic_sphere(pos: [f64; 3], vel: [f64; 3], radius: f64, mass: f64) -> Self {
        let r = radius.max(1e-6);
        let m = mass.max(1e-6);
        let inv_i = 1.0 / (0.4 * m * r * r);
        Self {
            pose: Se3::from_translation(pos),
            twist: Twist::linear(vel),
            inv_mass: 1.0 / m,
            inv_inertia: [inv_i; 3],
            collider: Collider::Sphere { radius: r },
            restitution: 0.4,
            friction: 0.3,
            linear_damping: 0.0,
            angular_damping: 0.0,
            spawn_flicks: 0,
        }
    }

    /// Dynamic solid box of uniform density (`I_x = m (h_y^2 + h_z^2) / 3` for half-extents `h`).
    pub fn dynamic_box(pos: [f64; 3], vel: [f64; 3], half_extents: [f64; 3], mass: f64) -> Self {
        let h = half_extents.map(|e| e.max(1e-6));
        let m = mass.max(1e-6);
        let ix = m * (h[1] * h[1] + h[2] * h[2]) / 3.0;
        let iy = m * (h[0] * h[0] + h[2] * h[2]) / 3.0;
        let iz = m * (h[0] * h[0] + h[1] * h[1]) / 3.0;
        Self {
            pose: Se3::from_translation(pos),
            twist: Twist::linear(vel),
            inv_mass: 1.0 / m,
            inv_inertia: [1.0 / ix, 1.0 / iy, 1.0 / iz],
            collider: Collider::Box { half_extents: h },
            restitution: 0.35,
            friction: 0.4,
            linear_damping: 0.0,
            angular_damping: 0.0,
            spawn_flicks: 0,
        }
    }

    /// Dynamic solid capsule aligned along local `+Z` (`[-length/2, +length/2]` swept by `radius`).
    pub fn dynamic_capsule(
        pos: [f64; 3],
        vel: [f64; 3],
        radius: f64,
        length: f64,
        mass: f64,
    ) -> Self {
        let r = radius.max(1e-6);
        let l = length.max(0.0);
        let m = mass.max(1e-6);
        let v_cyl = std::f64::consts::PI * r * r * l;
        let v_sph = (4.0 / 3.0) * std::f64::consts::PI * r * r * r;
        let v_tot = (v_cyl + v_sph).max(1e-18);
        let m_cyl = m * (v_cyl / v_tot);
        let m_sph = m * (v_sph / v_tot);
        let iz = (0.5 * m_cyl * r * r + 0.4 * m_sph * r * r).max(1e-12);
        let ixy = (m_cyl * (0.25 * r * r + l * l / 12.0)
            + m_sph * (0.4 * r * r + 0.25 * l * l + 0.375 * r * l))
            .max(1e-12);
        Self {
            pose: Se3::from_translation(pos),
            twist: Twist::linear(vel),
            inv_mass: 1.0 / m,
            inv_inertia: [1.0 / ixy, 1.0 / ixy, 1.0 / iz],
            collider: Collider::Capsule {
                radius: r,
                length: l,
            },
            restitution: 0.35,
            friction: 0.4,
            linear_damping: 0.0,
            angular_damping: 0.0,
            spawn_flicks: 0,
        }
    }

    /// Dynamic hollow cylindrical cup aligned along local `+Y` (`base y = 0..height`).
    pub fn dynamic_cup(
        pos: [f64; 3],
        vel: [f64; 3],
        outer_radius: f64,
        inner_radius: f64,
        height: f64,
        bottom_thickness: f64,
        mass: f64,
    ) -> Self {
        let ro = outer_radius.max(1e-4);
        let ri = inner_radius.clamp(0.0, ro * 0.99);
        let h = height.max(1e-4);
        let b = bottom_thickness.clamp(1e-5, h);
        let m = mass.max(1e-6);
        let v_bot = std::f64::consts::PI * ro * ro * b;
        let v_wall = std::f64::consts::PI * (ro * ro - ri * ri) * (h - b).max(0.0);
        let v_tot = (v_bot + v_wall).max(1e-18);
        let m_bot = m * (v_bot / v_tot);
        let m_wall = m * (v_wall / v_tot);
        let y_bot = 0.5 * b;
        let y_wall = b + 0.5 * (h - b).max(0.0);
        let y_cm = (m_bot * y_bot + m_wall * y_wall) / m;
        let iy = (0.5 * m_bot * ro * ro + 0.5 * m_wall * (ro * ro + ri * ri)).max(1e-12);
        let ixz = (m_bot * (0.25 * ro * ro + b * b / 12.0 + (y_bot - y_cm).powi(2))
            + m_wall
                * (0.25 * (ro * ro + ri * ri)
                    + (h - b).max(0.0).powi(2) / 12.0
                    + (y_wall - y_cm).powi(2)))
        .max(1e-12);
        Self {
            pose: Se3::from_translation(pos),
            twist: Twist::linear(vel),
            inv_mass: 1.0 / m,
            inv_inertia: [1.0 / ixz, 1.0 / iy, 1.0 / ixz],
            collider: Collider::Cup {
                outer_radius: ro,
                inner_radius: ri,
                height: h,
                bottom_thickness: b,
            },
            restitution: 0.3,
            friction: 0.45,
            linear_damping: 0.0,
            angular_damping: 0.0,
            spawn_flicks: 0,
        }
    }

    /// Dynamic convex polyhedron collider using exact 3D GJK + EPA narrowphase.
    pub fn dynamic_convex_hull(
        pos: [f64; 3],
        vel: [f64; 3],
        vertices: Vec<[f64; 3]>,
        mass: f64,
    ) -> Self {
        let m = mass.max(1e-6);
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut max_r2 = 0.0_f64;
        for &v in &vertices {
            max_r2 = max_r2.max(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
        let bounding_radius = max_r2.sqrt().max(1e-4);
        let h = if vertices.is_empty() {
            [bounding_radius; 3]
        } else {
            [0, 1, 2].map(|k| (0.5 * (hi[k] - lo[k])).max(1e-4))
        };
        let ix = m * (h[1] * h[1] + h[2] * h[2]) / 3.0;
        let iy = m * (h[0] * h[0] + h[2] * h[2]) / 3.0;
        let iz = m * (h[0] * h[0] + h[1] * h[1]) / 3.0;
        Self {
            pose: Se3::from_translation(pos),
            twist: Twist::linear(vel),
            inv_mass: 1.0 / m,
            inv_inertia: [1.0 / ix, 1.0 / iy, 1.0 / iz],
            collider: Collider::ConvexHull {
                vertices: Arc::from(vertices),
                bounding_radius,
            },
            restitution: 0.35,
            friction: 0.4,
            linear_damping: 0.0,
            angular_damping: 0.0,
            spawn_flicks: 0,
        }
    }

    /// Dynamic compound rigid body assembled from child colliders at local `Se3` offsets.
    pub fn dynamic_compound(
        pos: [f64; 3],
        vel: [f64; 3],
        parts: Vec<(Se3, Collider)>,
        mass: f64,
    ) -> Self {
        let m = mass.max(1e-6);
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for (se3, col) in &parts {
            let r = match col {
                Collider::Sphere { radius } => *radius,
                Collider::Box { half_extents } => (half_extents[0] * half_extents[0]
                    + half_extents[1] * half_extents[1]
                    + half_extents[2] * half_extents[2])
                    .sqrt(),
                Collider::Capsule { radius, length } => 0.5 * length + radius,
                Collider::Cup {
                    outer_radius,
                    height,
                    ..
                } => (outer_radius * outer_radius + height * height).sqrt(),
                Collider::ConvexHull {
                    bounding_radius, ..
                } => *bounding_radius,
                _ => 0.25,
            };
            for k in 0..3 {
                lo[k] = lo[k].min(se3.trans[k] - r);
                hi[k] = hi[k].max(se3.trans[k] + r);
            }
        }
        let h = if parts.is_empty() {
            [0.25; 3]
        } else {
            [0, 1, 2].map(|k| (0.5 * (hi[k] - lo[k])).max(1e-4))
        };
        let ix = m * (h[1] * h[1] + h[2] * h[2]) / 3.0;
        let iy = m * (h[0] * h[0] + h[2] * h[2]) / 3.0;
        let iz = m * (h[0] * h[0] + h[1] * h[1]) / 3.0;
        Self {
            pose: Se3::from_translation(pos),
            twist: Twist::linear(vel),
            inv_mass: 1.0 / m,
            inv_inertia: [1.0 / ix, 1.0 / iy, 1.0 / iz],
            collider: Collider::Compound(Arc::from(parts)),
            restitution: 0.35,
            friction: 0.4,
            linear_damping: 0.0,
            angular_damping: 0.0,
            spawn_flicks: 0,
        }
    }

    /// Immovable half-space plane `{ p : dot(p, normal) >= offset }`.
    pub fn static_plane(normal: [f64; 3], offset: f64) -> Self {
        let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
            .sqrt()
            .max(1e-12);
        let unit = [normal[0] / len, normal[1] / len, normal[2] / len];
        Self {
            pose: Se3::new(
                Quat::IDENTITY,
                [unit[0] * offset, unit[1] * offset, unit[2] * offset],
            ),
            twist: Twist::ZERO,
            inv_mass: 0.0,
            inv_inertia: [0.0; 3],
            collider: Collider::Plane {
                normal: unit,
                offset,
            },
            restitution: 0.5,
            friction: 0.35,
            linear_damping: 0.0,
            angular_damping: 0.0,
            spawn_flicks: 0,
        }
    }

    /// Immovable static triangle-mesh collider accelerated by a spatial BVH.
    pub fn static_mesh(triangles: Vec<[[f64; 3]; 3]>, restitution: f64, friction: f64) -> Self {
        Self {
            pose: Se3::IDENTITY,
            twist: Twist::ZERO,
            inv_mass: 0.0,
            inv_inertia: [0.0; 3],
            collider: Collider::TriangleMesh(Arc::new(TriangleMeshCollider::new(triangles))),
            restitution,
            friction,
            linear_damping: 0.0,
            angular_damping: 0.0,
            spawn_flicks: 0,
        }
    }

    /// Immovable static narrow-band sparse SDF collider (arbitrary concave geometry).
    pub fn static_sdf(
        sdf: Arc<gauge_geom::vdb::SparseSdf>,
        restitution: f64,
        friction: f64,
    ) -> Self {
        Self {
            pose: Se3::IDENTITY,
            twist: Twist::ZERO,
            inv_mass: 0.0,
            inv_inertia: [0.0; 3],
            collider: Collider::SignedDistanceField(sdf),
            restitution,
            friction,
            linear_damping: 0.0,
            angular_damping: 0.0,
            spawn_flicks: 0,
        }
    }

    #[inline]
    pub fn is_dynamic(&self) -> bool {
        self.inv_mass > 0.0
    }

    #[inline]
    pub fn is_active_at(&self, time_flicks: i64) -> bool {
        time_flicks >= self.spawn_flicks
    }
}

/// Variational XPBD constraint with inverse stiffness (`compliance >= 0`; `0` = infinitely stiff).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Constraint {
    /// Maintains distance `rest_length` between body `a` and body `b`.
    Distance {
        a: usize,
        b: usize,
        rest_length: f64,
        compliance: f64,
    },
    /// Keeps `body` within `max_distance` of a world-space `anchor` (exact rod when
    /// `bilateral == true`, tether when `false`).
    Pin {
        body: usize,
        anchor: [f64; 3],
        distance: f64,
        bilateral: bool,
        compliance: f64,
    },
}

/// A simulated particle with deterministic birth ID and state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimParticle {
    pub id: u64,
    pub pos: [f64; 3],
    pub vel: [f64; 3],
    pub age: f64,
    pub life: f64,
}

/// Specification for a deterministic physics-driven particle field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleFieldSpec {
    pub rate: f64,
    pub life: f64,
    pub velocity: f64,
    pub vary: f64,
    pub direction_deg: f64,
    pub spread_deg: f64,
    pub gravity: f64,
    pub drag: f64,
    pub bounce: f64,
    /// Optional 2D horizontal floor plane in pixel y-coordinates (Gauge y grows downward: particles
    /// with `pos[1] > floor_y` reflect upward with restitution `bounce`).
    pub floor_y: Option<f64>,
    pub turbulence: f64,
    pub turbulence_scale: f64,
    pub origin: [f64; 2],
    pub area: [f64; 2],
    pub seed: u64,
}

/// Immutable declarative specification of a simulated world at `t = 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldSpec {
    /// World gravity acceleration vector (in Gauge coordinates, `+y` is downward).
    pub gravity: [f64; 3],
    /// XPBD substeps per tick (higher improves stiff-constraint convergence).
    pub substeps: u32,
    /// Exact fixed-step quantum in flicks.
    pub step_flicks: i64,
    /// Initial rigid bodies at `t = 0`.
    pub bodies: Vec<RigidBody>,
    /// Variational constraints acting on `bodies`.
    pub constraints: Vec<Constraint>,
    /// Optional physics-driven particle emitter coupled to the world's colliders.
    pub particles: Option<ParticleFieldSpec>,
}

impl Default for WorldSpec {
    fn default() -> Self {
        Self {
            gravity: [0.0, 9.81, 0.0],
            substeps: 4,
            step_flicks: DEFAULT_STEP_FLICKS,
            bodies: Vec::new(),
            constraints: Vec::new(),
            particles: None,
        }
    }
}

impl WorldSpec {
    /// Construct the initial [`WorldState`] at `step = 0` (`Time::ZERO`).
    pub fn initial_state(&self) -> WorldState {
        WorldState {
            step: 0,
            time: Time::ZERO,
            bodies: self.bodies.clone(),
            particles: Vec::new(),
            next_particle_id: 0,
            contact_impulses: Vec::new(),
        }
    }

    /// Exact step duration in seconds.
    #[inline]
    pub fn dt_seconds(&self) -> f64 {
        self.step_flicks.max(1) as f64 / FLICKS_PER_SECOND as f64
    }
}

/// Complete deterministic snapshot of a simulated world at a discrete tick.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldState {
    pub step: u64,
    pub time: Time,
    pub bodies: Vec<RigidBody>,
    pub particles: Vec<SimParticle>,
    pub next_particle_id: u64,
    /// Contact impact and sliding-friction impulses emitted directly by the XPBD solver on this tick.
    pub contact_impulses: Vec<crate::arena::ArenaImpulseEvent>,
}

impl WorldState {
    /// Total translational + rotational kinetic energy of all dynamic bodies.
    pub fn kinetic_energy(&self) -> f64 {
        self.bodies
            .iter()
            .filter(|b| b.is_dynamic())
            .map(|b| {
                let m = 1.0 / b.inv_mass;
                let v = b.twist.v;
                let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                let w_local = b.pose.rot.inverse().rotate_vec(b.twist.omega);
                let rot_e = (0..3)
                    .map(|k| {
                        if b.inv_inertia[k] > 0.0 {
                            0.5 * (1.0 / b.inv_inertia[k]) * w_local[k] * w_local[k]
                        } else {
                            0.0
                        }
                    })
                    .sum::<f64>();
                0.5 * m * v2 + rot_e
            })
            .sum()
    }

    /// Total linear momentum of all dynamic bodies.
    pub fn total_momentum(&self) -> [f64; 3] {
        let mut p = [0.0; 3];
        for b in self.bodies.iter().filter(|b| b.is_dynamic()) {
            let m = 1.0 / b.inv_mass;
            for (slot, v) in p.iter_mut().zip(b.twist.v) {
                *slot += m * v;
            }
        }
        p
    }
}

/// Analytic signed distance and outward unit normal for a local-`+Z` capsule (`[-length/2, +length/2]`
/// swept by `radius`).
pub(crate) fn capsule_sdf_and_normal(p: [f64; 3], radius: f64, length: f64) -> (f64, [f64; 3]) {
    let half = 0.5 * length.max(0.0);
    let q = [p[0], p[1], p[2] - p[2].clamp(-half, half)];
    let d = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
    let n = if d > 1e-12 {
        [q[0] / d, q[1] / d, q[2] / d]
    } else {
        [1.0, 0.0, 0.0]
    };
    (d - radius, n)
}

/// Analytic signed distance for an open-top hollow cylindrical cup aligned with local `+Y`
/// (outer cylinder `[0, height]` of radius `r_out`, minus open-top cavity `r < r_in && y > bottom`).
pub(crate) fn cup_sdf(p: [f64; 3], r_out: f64, r_in: f64, height: f64, bottom: f64) -> f64 {
    let r = (p[0] * p[0] + p[2] * p[2]).sqrt();
    let half_h = 0.5 * height;
    let dy_out = (p[1] - half_h).abs() - half_h;
    let dr_out = r - r_out;
    let d_out =
        (dr_out.max(0.0).powi(2) + dy_out.max(0.0).powi(2)).sqrt() + dr_out.max(dy_out).min(0.0);

    let dr_in = r - r_in;
    let dy_in = bottom - p[1];
    let d_cav =
        (dr_in.max(0.0).powi(2) + dy_in.max(0.0).powi(2)).sqrt() + dr_in.max(dy_in).min(0.0);

    d_out.max(-d_cav)
}

/// Analytic signed distance and central-difference outward unit normal for a hollow cylindrical cup.
pub(crate) fn cup_sdf_and_normal(
    p: [f64; 3],
    r_out: f64,
    r_in: f64,
    height: f64,
    bottom: f64,
) -> (f64, [f64; 3]) {
    let d = cup_sdf(p, r_out, r_in, height, bottom);
    let eps = 1e-4;
    let g = [
        cup_sdf([p[0] + eps, p[1], p[2]], r_out, r_in, height, bottom)
            - cup_sdf([p[0] - eps, p[1], p[2]], r_out, r_in, height, bottom),
        cup_sdf([p[0], p[1] + eps, p[2]], r_out, r_in, height, bottom)
            - cup_sdf([p[0], p[1] - eps, p[2]], r_out, r_in, height, bottom),
        cup_sdf([p[0], p[1], p[2] + eps], r_out, r_in, height, bottom)
            - cup_sdf([p[0], p[1], p[2] - eps], r_out, r_in, height, bottom),
    ];
    let gl = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
    let n = if gl > 1e-12 {
        [g[0] / gl, g[1] / gl, g[2] / gl]
    } else {
        [0.0, 1.0, 0.0]
    };
    (d, n)
}
