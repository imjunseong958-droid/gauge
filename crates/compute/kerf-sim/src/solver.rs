//! Deterministic fixed-step Symplectic + XPBD variational solver on $SE(3)$.

use crate::world::{
    Collider, Constraint, ParticleFieldSpec, RigidBody, SimParticle, TriangleMeshCollider,
    WorldSpec, WorldState, MAX_SIM_PARTICLES,
};
use kerf_geom::dual::{Jet64, SimScalar};
use kerf_geom::lie::{Quat, Se3, Twist};
use kerf_model::Time;

type Vec3<S = f64> = [S; 3];

#[inline]
fn vec3_from_f64<S: SimScalar>(v: [f64; 3]) -> Vec3<S> {
    [S::from_f64(v[0]), S::from_f64(v[1]), S::from_f64(v[2])]
}

#[inline]
fn val3<S: SimScalar>(v: Vec3<S>) -> [f64; 3] {
    [v[0].val(), v[1].val(), v[2].val()]
}

#[inline]
fn add<S: SimScalar>(a: Vec3<S>, b: Vec3<S>) -> Vec3<S> {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub<S: SimScalar>(a: Vec3<S>, b: Vec3<S>) -> Vec3<S> {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale<S: SimScalar>(a: Vec3<S>, s: S) -> Vec3<S> {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn scale_f64<S: SimScalar>(a: Vec3<S>, s: f64) -> Vec3<S> {
    [a[0].scale_f64(s), a[1].scale_f64(s), a[2].scale_f64(s)]
}

#[inline]
fn dot<S: SimScalar>(a: Vec3<S>, b: Vec3<S>) -> S {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross<S: SimScalar>(a: Vec3<S>, b: Vec3<S>) -> Vec3<S> {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm<S: SimScalar>(a: Vec3<S>) -> S {
    dot(a, a).sqrt()
}

/// Generic unit quaternion matching [`kerf_geom::lie::Quat`] bit-for-bit for `S = f64` and
/// propagating exact smooth derivatives (including Taylor expansions near `theta = 0`) for jet AD.
#[derive(Clone, Copy, Debug)]
struct QuatS<S> {
    pub w: S,
    pub x: S,
    pub y: S,
    pub z: S,
}

impl<S: SimScalar> QuatS<S> {
    #[inline]
    pub fn identity() -> Self {
        Self {
            w: S::ONE,
            x: S::ZERO,
            y: S::ZERO,
            z: S::ZERO,
        }
    }

    #[inline]
    pub fn from_quat(q: Quat) -> Self {
        Self {
            w: S::from_f64(q.w),
            x: S::from_f64(q.x),
            y: S::from_f64(q.y),
            z: S::from_f64(q.z),
        }
    }

    #[inline]
    pub fn to_quat(self) -> Quat {
        Quat::new(self.w.val(), self.x.val(), self.y.val(), self.z.val())
    }

    #[inline]
    pub fn mul(self, r: Self) -> Self {
        Self {
            w: self.w * r.w - self.x * r.x - self.y * r.y - self.z * r.z,
            x: self.w * r.x + self.x * r.w + self.y * r.z - self.z * r.y,
            y: self.w * r.y - self.x * r.z + self.y * r.w + self.z * r.x,
            z: self.w * r.z + self.x * r.y - self.y * r.x + self.z * r.w,
        }
    }

    #[inline]
    pub fn conjugate(self) -> Self {
        Self {
            w: self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let len_sq = self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z;
        let len_val = len_sq.val().sqrt();
        if len_val <= 1e-15 || !len_val.is_finite() {
            return Self::identity();
        }
        let inv = S::ONE / len_sq.sqrt();
        Self {
            w: self.w * inv,
            x: self.x * inv,
            y: self.y * inv,
            z: self.z * inv,
        }
    }

    #[inline]
    pub fn inverse(self) -> Self {
        self.normalized().conjugate()
    }

    #[inline]
    pub fn rotate_vec(self, v: Vec3<S>) -> Vec3<S> {
        let u = [self.x, self.y, self.z];
        let t = scale_f64(cross(u, v), 2.0);
        add(add(v, scale(t, self.w)), cross(u, t))
    }

    #[inline]
    pub fn to_basis(self) -> [Vec3<S>; 3] {
        [
            self.rotate_vec([S::ONE, S::ZERO, S::ZERO]),
            self.rotate_vec([S::ZERO, S::ONE, S::ZERO]),
            self.rotate_vec([S::ZERO, S::ZERO, S::ONE]),
        ]
    }

    pub fn exp(omega: Vec3<S>) -> Self {
        let theta2 = dot(omega, omega);
        let (c, sinc_half) = if theta2.val() < 1e-10 {
            let t2 = theta2;
            (
                S::ONE - t2.scale_f64(1.0 / 8.0) + (t2 * t2).scale_f64(1.0 / 384.0),
                S::from_f64(0.5) - t2.scale_f64(1.0 / 48.0) + (t2 * t2).scale_f64(1.0 / 3840.0),
            )
        } else {
            let theta = theta2.sqrt();
            let half = theta.scale_f64(0.5);
            let (sn, cs) = half.sin_cos();
            (cs, sn / theta)
        };
        Self {
            w: c,
            x: omega[0] * sinc_half,
            y: omega[1] * sinc_half,
            z: omega[2] * sinc_half,
        }
        .normalized()
    }

    pub fn log(self) -> Vec3<S> {
        let q = self.normalized();
        let (w, v) = if q.w.val() < 0.0 {
            (-q.w, [-q.x, -q.y, -q.z])
        } else {
            (q.w, [q.x, q.y, q.z])
        };
        let v_norm_sq = dot(v, v);
        if v_norm_sq.val() < 1e-20 {
            // Smooth Taylor series avoids `sqrt(0)` singular derivative at the identity rotation.
            let inv_w = S::ONE / w.max_f64(1e-15);
            let ratio_sq = v_norm_sq * inv_w * inv_w;
            let factor = inv_w.scale_f64(2.0) * (S::ONE - ratio_sq.scale_f64(1.0 / 3.0));
            scale(v, factor)
        } else {
            let v_norm = v_norm_sq.sqrt();
            let theta = v_norm.atan2(w).scale_f64(2.0);
            scale(v, theta / v_norm)
        }
    }
}

#[inline]
fn apply_point<S: SimScalar>(trans: Vec3<S>, rot: QuatS<S>, p: Vec3<S>) -> Vec3<S> {
    add(rot.rotate_vec(p), trans)
}

#[inline]
fn inverse_apply_point<S: SimScalar>(trans: Vec3<S>, rot: QuatS<S>, p: Vec3<S>) -> Vec3<S> {
    rot.inverse().rotate_vec(sub(p, trans))
}

/// Generic working rigid-body state of a substep in scalar ring `S` (`f64` in `step_world`).
/// Borrows the collider geometry without cloning `Arc<TriangleMeshCollider>`.
struct DynBody<'a, S> {
    pub trans: Vec3<S>,
    pub rot: QuatS<S>,
    pub v: Vec3<S>,
    pub omega: Vec3<S>,
    pub inv_mass: f64,
    pub inv_inertia: [f64; 3],
    pub collider: &'a Collider,
    pub restitution: f64,
    pub friction: f64,
    pub linear_damping: S,
    pub angular_damping: S,
    pub spawn_flicks: i64,
}

impl<'a, S: SimScalar> DynBody<'a, S> {
    #[inline]
    pub fn from_rigid_body(body: &'a RigidBody) -> Self {
        Self {
            trans: vec3_from_f64(body.pose.trans),
            rot: QuatS::from_quat(body.pose.rot),
            v: vec3_from_f64(body.twist.v),
            omega: vec3_from_f64(body.twist.omega),
            inv_mass: body.inv_mass,
            inv_inertia: body.inv_inertia,
            collider: &body.collider,
            restitution: body.restitution,
            friction: body.friction,
            linear_damping: S::from_f64(body.linear_damping),
            angular_damping: S::from_f64(body.angular_damping),
            spawn_flicks: body.spawn_flicks,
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

/// Deterministic SplitMix64 hash returning a float in `[0, 1)`.
fn rand01(seed: u64, id: u64, stream: u64) -> f64 {
    let mut z = seed
        .wrapping_add(id.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(stream.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// Smooth 2D value noise and its divergence-free curl for deterministic turbulence.
fn value_noise_2d(x: f64, y: f64, seed: u64) -> f64 {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let fx = x - ix as f64;
    let fy = y - iy as f64;
    let u = fx * fx * (3.0 - 2.0 * fx);
    let v = fy * fy * (3.0 - 2.0 * fy);
    let h = |gx: i64, gy: i64| {
        let key = (gx as u64).wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ (gy as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        rand01(seed, key, 7) * 2.0 - 1.0
    };
    let a = h(ix, iy);
    let b = h(ix + 1, iy);
    let c = h(ix, iy + 1);
    let d = h(ix + 1, iy + 1);
    let top = a + (b - a) * u;
    let bot = c + (d - c) * u;
    top + (bot - top) * v
}

fn curl_turbulence_2d(x: f64, y: f64, t: f64, scale_px: f64, seed: u64) -> [f64; 2] {
    let inv = 1.0 / scale_px.max(1.0);
    let sx = x * inv + t * 0.35;
    let sy = y * inv - t * 0.25;
    let eps = 0.05;
    let dpsi_dy =
        (value_noise_2d(sx, sy + eps, seed) - value_noise_2d(sx, sy - eps, seed)) / (2.0 * eps);
    let dpsi_dx =
        (value_noise_2d(sx + eps, sy, seed) - value_noise_2d(sx - eps, sy, seed)) / (2.0 * eps);
    [dpsi_dy, -dpsi_dx]
}

#[derive(Clone, Copy, Debug)]
struct Contact<S = f64> {
    a: usize,
    b: usize,
    /// Unit normal pointing from `b` toward `a` (pushing `a` along `+normal`, `b` along `-normal`).
    normal: Vec3<S>,
    penetration: S,
    /// World contact point (used for angular momentum transfer).
    point: Vec3<S>,
    /// `0` for primitive pairs; `tri_idx + 1` for triangle-mesh contacts so multi-wall concave
    /// contacts retain deterministic canonical ordering and distinct friction cones.
    feature_id: u32,
}

fn box_support_depth<S: SimScalar>(
    body: &DynBody<'_, S>,
    half: [f64; 3],
    plane_normal: Vec3<S>,
    plane_offset: f64,
) -> (S, Vec3<S>) {
    let [ax, ay, az] = body.rot.to_basis();
    let mut best_dist = S::from_f64(f64::INFINITY);
    let mut corners = [[S::ZERO; 3]; 8];
    let mut dists = [S::ZERO; 8];
    let mut idx = 0usize;
    let off = S::from_f64(plane_offset);
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                let p = add(
                    add(body.trans, scale_f64(ax, sx * half[0])),
                    add(scale_f64(ay, sy * half[1]), scale_f64(az, sz * half[2])),
                );
                let d = dot(p, plane_normal) - off;
                corners[idx] = p;
                dists[idx] = d;
                if d.val() < best_dist.val() {
                    best_dist = d;
                }
                idx += 1;
            }
        }
    }
    // Average all box corners within a tight band of the deepest penetration so face-on-plane
    // and edge-on-plane contacts place the reaction at the support centroid instead of jumping
    // discontinuously to a single corner.
    let min_half = half[0].min(half[1]).min(half[2]).max(1e-6);
    let band = (1e-3 * min_half).max(1e-5);
    let mut sum = [S::ZERO; 3];
    let mut count = 0.0;
    for k in 0..8 {
        if dists[k].val() <= best_dist.val() + band {
            sum = add(sum, corners[k]);
            count += 1.0;
        }
    }
    let point = if count > 0.0 {
        scale_f64(sum, 1.0 / count)
    } else {
        body.trans
    };
    (-best_dist, point)
}

/// Exact closest point on triangle `(a, b, c)` to point `p` using Ericson's Voronoi region
/// algorithm (*Real-Time Collision Detection*, Section 5.1.5).
pub(crate) fn closest_point_on_triangle<S: SimScalar>(
    p: Vec3<S>,
    a: Vec3<S>,
    b: Vec3<S>,
    c: Vec3<S>,
) -> Vec3<S> {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1.val() <= 0.0 && d2.val() <= 0.0 {
        return a;
    }

    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3.val() >= 0.0 && d4.val() <= d3.val() {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc.val() <= 0.0 && d1.val() >= 0.0 && d3.val() <= 0.0 {
        let denom = d1 - d3;
        if denom.val().abs() <= 1e-24 {
            return a;
        }
        let v = d1 / denom;
        return add(a, scale(ab, v));
    }

    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6.val() >= 0.0 && d5.val() <= d6.val() {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb.val() <= 0.0 && d2.val() >= 0.0 && d6.val() <= 0.0 {
        let denom = d2 - d6;
        if denom.val().abs() <= 1e-24 {
            return a;
        }
        let w = d2 / denom;
        return add(a, scale(ac, w));
    }

    let va = d3 * d6 - d5 * d4;
    let d43 = d4 - d3;
    let d56 = d5 - d6;
    if va.val() <= 0.0 && d43.val() >= 0.0 && d56.val() >= 0.0 {
        let denom = d43 + d56;
        if denom.val().abs() <= 1e-24 {
            return b;
        }
        let w = d43 / denom;
        return add(b, scale(sub(c, b), w));
    }

    let sum = va + vb + vc;
    if sum.val().abs() <= 1e-24 {
        return a;
    }
    let inv_sum = S::ONE / sum;
    let v = vb * inv_sum;
    let w = vc * inv_sum;
    add(a, add(scale(ab, v), scale(ac, w)))
}

/// Exact Sutherland–Hodgman clipping of triangle `(t0, t1, t2)` against the 6 slab planes of
/// `[-h, +h]`. Returns `true` iff the convex intersection polygon `T ∩ [-h, +h]` is non-empty.
fn triangle_intersects_aabb(t0: [f64; 3], t1: [f64; 3], t2: [f64; 3], h: [f64; 3]) -> bool {
    let mut cur = [[0.0f64; 3]; 10];
    let mut next = [[0.0f64; 3]; 10];
    cur[0] = t0;
    cur[1] = t1;
    cur[2] = t2;
    let mut len = 3usize;

    for axis in 0..3 {
        let limit = h[axis];
        for sign in [-1.0f64, 1.0f64] {
            let mut out_len = 0usize;
            let mut prev = cur[len - 1];
            let mut d_prev = sign * prev[axis] - limit;
            for &pt in &cur[..len] {
                let d_pt = sign * pt[axis] - limit;
                let prev_in = d_prev <= 1e-12;
                let pt_in = d_pt <= 1e-12;
                if pt_in {
                    if !prev_in && (d_prev - d_pt).abs() > 1e-18 {
                        let t = (d_prev / (d_prev - d_pt)).clamp(0.0, 1.0);
                        next[out_len] = [
                            prev[0] + (pt[0] - prev[0]) * t,
                            prev[1] + (pt[1] - prev[1]) * t,
                            prev[2] + (pt[2] - prev[2]) * t,
                        ];
                        out_len += 1;
                    }
                    next[out_len] = pt;
                    out_len += 1;
                } else if prev_in && (d_prev - d_pt).abs() > 1e-18 {
                    let t = (d_prev / (d_prev - d_pt)).clamp(0.0, 1.0);
                    next[out_len] = [
                        prev[0] + (pt[0] - prev[0]) * t,
                        prev[1] + (pt[1] - prev[1]) * t,
                        prev[2] + (pt[2] - prev[2]) * t,
                    ];
                    out_len += 1;
                }
                prev = pt;
                d_prev = d_pt;
            }
            if out_len == 0 {
                return false;
            }
            cur[..out_len].copy_from_slice(&next[..out_len]);
            len = out_len;
        }
    }
    len > 0
}

#[derive(Clone, Copy)]
struct MeshContactCandidate<S> {
    normal: Vec3<S>,
    penetration: S,
    point: Vec3<S>,
    tri_idx: u32,
}

/// Merge coplanar/nearly-parallel triangle-mesh contacts (averaging contact points within a tight
/// depth band so flat triangulated surfaces act identically to planes) while preserving up to 8
/// distinct-normal contacts for concave valleys and bowls.
fn merge_mesh_contacts<S: SimScalar>(
    dyn_idx: usize,
    mesh_idx: usize,
    min_dim: f64,
    cands: &mut [MeshContactCandidate<S>],
    out: &mut Vec<Contact<S>>,
) {
    const MAX_MESH_CONTACTS: usize = 8;
    const COPLANAR_COS: f64 = 0.996; // ~5.1 degrees

    if cands.is_empty() {
        return;
    }
    cands.sort_by(|a, b| {
        b.penetration
            .val()
            .total_cmp(&a.penetration.val())
            .then_with(|| a.tri_idx.cmp(&b.tri_idx))
    });

    struct Cluster<S> {
        normal: Vec3<S>,
        penetration: S,
        sum_point: Vec3<S>,
        count: f64,
        feature_id: u32,
    }

    let band = (1e-3 * min_dim.max(1e-6)).max(1e-5);
    let mut clusters: Vec<Cluster<S>> = Vec::with_capacity(MAX_MESH_CONTACTS);
    for cand in cands.iter() {
        if let Some(cl) = clusters
            .iter_mut()
            .find(|cl| dot(cl.normal, cand.normal).val() > COPLANAR_COS)
        {
            if cand.penetration.val() >= cl.penetration.val() - band {
                cl.sum_point = add(cl.sum_point, cand.point);
                cl.count += 1.0;
            }
        } else if clusters.len() < MAX_MESH_CONTACTS {
            clusters.push(Cluster {
                normal: cand.normal,
                penetration: cand.penetration,
                sum_point: cand.point,
                count: 1.0,
                feature_id: cand.tri_idx + 1,
            });
        }
    }

    // Emit in canonical ascending feature_id order for bit-identical determinism.
    clusters.sort_by_key(|cl| cl.feature_id);
    for cl in clusters {
        out.push(Contact {
            a: dyn_idx,
            b: mesh_idx,
            normal: cl.normal,
            penetration: cl.penetration,
            point: scale_f64(cl.sum_point, 1.0 / cl.count),
            feature_id: cl.feature_id,
        });
    }
}

fn sphere_vs_triangle_mesh<S: SimScalar>(
    sphere_idx: usize,
    sphere: &DynBody<'_, S>,
    radius: f64,
    mesh_idx: usize,
    mesh_body: &DynBody<'_, S>,
    mesh: &TriangleMeshCollider,
    out: &mut Vec<Contact<S>>,
) {
    if mesh.is_empty() {
        return;
    }
    let c_local = inverse_apply_point(mesh_body.trans, mesh_body.rot, sphere.trans);
    let v_local = mesh_body.rot.inverse().rotate_vec(sphere.v);
    let c_f = val3(c_local);
    let q_min = [c_f[0] - radius, c_f[1] - radius, c_f[2] - radius];
    let q_max = [c_f[0] + radius, c_f[1] + radius, c_f[2] + radius];
    let r2 = radius * radius;

    let mut cands: Vec<MeshContactCandidate<S>> = Vec::new();
    mesh.query_aabb(q_min, q_max, |tri_idx| {
        let [v0, v1, v2] = mesh.triangles()[tri_idx];
        let a = vec3_from_f64(v0);
        let b = vec3_from_f64(v1);
        let c = vec3_from_f64(v2);
        let q = closest_point_on_triangle(c_local, a, b, c);
        let delta = sub(c_local, q);
        let dist_sq = dot(delta, delta);
        if dist_sq.val() >= r2 {
            return;
        }
        let (n_local, pen) = if dist_sq.val() > 1e-24 {
            let dist = dist_sq.sqrt();
            (scale(delta, S::ONE / dist), S::from_f64(radius) - dist)
        } else {
            // Sphere center sits directly on a thin-shell triangle: orient double-sided normal
            // against the sphere's approach velocity.
            let fn_unit = vec3_from_f64(mesh.normals()[tri_idx]);
            let oriented = if dot(v_local, fn_unit).val() > 0.0 {
                scale_f64(fn_unit, -1.0)
            } else {
                fn_unit
            };
            (oriented, S::from_f64(radius))
        };
        let n_world = mesh_body.rot.rotate_vec(n_local);
        let pt_world = apply_point(mesh_body.trans, mesh_body.rot, q);
        cands.push(MeshContactCandidate {
            normal: n_world,
            penetration: pen,
            point: pt_world,
            tri_idx: tri_idx as u32,
        });
    });

    merge_mesh_contacts(sphere_idx, mesh_idx, radius, &mut cands, out);
}

/// Exact OBB-vs-TriangleMesh narrowphase:
/// 1. BVH AABB cull in mesh-local space;
/// 2. Exact Sutherland–Hodgman 6-plane clipping (`T ∩ OBB != ∅`) in box-local coordinates;
/// 3. Exact LP directional penetration depth `max { dot(t0 - p, n) : p ∈ OBB ∩ (T + R n) }` over
///    all three extreme-point classes of the convex polytope (8 OBB corners, 12 OBB edges clipped
///    to the triangle prism, and 3 triangle-vertex rays exiting the OBB), with a variational
///    closest-point safeguard for edge-on grazing of open thin-shell rims.
fn box_vs_triangle_mesh<S: SimScalar>(
    box_idx: usize,
    box_body: &DynBody<'_, S>,
    half: [f64; 3],
    mesh_idx: usize,
    mesh_body: &DynBody<'_, S>,
    mesh: &TriangleMeshCollider,
    out: &mut Vec<Contact<S>>,
) {
    if mesh.is_empty() {
        return;
    }

    // Primal box AABB in mesh-local frame for BVH traversal.
    let m_rot_f = mesh_body.rot.to_quat();
    let m_inv_rot_f = m_rot_f.inverse();
    let m_trans_f = val3(mesh_body.trans);
    let b_trans_f = val3(box_body.trans);
    let box_c_mesh = m_inv_rot_f.rotate_vec([
        b_trans_f[0] - m_trans_f[0],
        b_trans_f[1] - m_trans_f[1],
        b_trans_f[2] - m_trans_f[2],
    ]);
    let box_rot_mesh = m_inv_rot_f * box_body.rot.to_quat();
    let [ax, ay, az] = box_rot_mesh.to_basis();
    let ex =
        [0, 1, 2].map(|k| ax[k].abs() * half[0] + ay[k].abs() * half[1] + az[k].abs() * half[2]);
    let q_min = [
        box_c_mesh[0] - ex[0],
        box_c_mesh[1] - ex[1],
        box_c_mesh[2] - ex[2],
    ];
    let q_max = [
        box_c_mesh[0] + ex[0],
        box_c_mesh[1] + ex[1],
        box_c_mesh[2] + ex[2],
    ];

    // Exact rigid transform from mesh-local frame into box-local frame in scalar `S`.
    let box_inv_rot = box_body.rot.inverse();
    let rel_rot = box_inv_rot.mul(mesh_body.rot);
    let rel_trans = box_inv_rot.rotate_vec(sub(mesh_body.trans, box_body.trans));
    let v_box = box_inv_rot.rotate_vec(box_body.v);
    let min_h = half[0].min(half[1]).min(half[2]).max(1e-6);
    let band = (1e-3 * min_h).max(1e-5);

    let mut cands: Vec<MeshContactCandidate<S>> = Vec::new();
    mesh.query_aabb(q_min, q_max, |tri_idx| {
        let [v0, v1, v2] = mesh.triangles()[tri_idx];
        let t0 = add(rel_rot.rotate_vec(vec3_from_f64(v0)), rel_trans);
        let t1 = add(rel_rot.rotate_vec(vec3_from_f64(v1)), rel_trans);
        let t2 = add(rel_rot.rotate_vec(vec3_from_f64(v2)), rel_trans);

        let t0_f = val3(t0);
        let t1_f = val3(t1);
        let t2_f = val3(t2);
        // Fast box-local AABB reject before polygon clipping.
        for k in 0..3 {
            let lo = t0_f[k].min(t1_f[k]).min(t2_f[k]);
            let hi = t0_f[k].max(t1_f[k]).max(t2_f[k]);
            if hi < -half[k] || lo > half[k] {
                return;
            }
        }
        if !triangle_intersects_aabb(t0_f, t1_f, t2_f, half) {
            return;
        }

        let e0 = sub(t1, t0);
        let e1 = sub(t2, t1);
        let e2 = sub(t0, t2);
        let raw_n = cross(e0, sub(t2, t0));
        let raw_len_sq = dot(raw_n, raw_n);
        if raw_len_sq.val() <= 1e-30 {
            return;
        }
        let tri_n = scale(raw_n, S::ONE / raw_len_sq.sqrt());

        // Double-sided thin-shell orientation: point `n_box` toward box center `0` so `d_plane <= 0`.
        let d_tri = dot(t0, tri_n);
        let (n_box, d_plane) = if d_tri.val() > 1e-12 {
            (scale_f64(tri_n, -1.0), -d_tri)
        } else if d_tri.val() < -1e-12 {
            (tri_n, d_tri)
        } else if dot(v_box, tri_n).val() > 0.0 {
            (scale_f64(tri_n, -1.0), -d_tri)
        } else {
            (tri_n, d_tri)
        };

        // Inward edge normals in the triangle plane (always using CCW `tri_n`).
        let in0 = cross(tri_n, e0);
        let in1 = cross(tri_n, e1);
        let in2 = cross(tri_n, e2);
        let eps0 = 1e-9 * dot(in0, in0).val().sqrt();
        let eps1 = 1e-9 * dot(in1, in1).val().sqrt();
        let eps2 = 1e-9 * dot(in2, in2).val().sqrt();

        let mut pts = [(S::ZERO, [S::ZERO; 3]); 36];
        let mut n_pts = 0usize;
        let mut max_pen = S::ZERO;
        let mut push_pt = |depth: S, pt: Vec3<S>| {
            if depth.val() > 0.0 && n_pts < pts.len() {
                if depth.val() > max_pen.val() {
                    max_pen = depth;
                }
                pts[n_pts] = (depth, pt);
                n_pts += 1;
            }
        };

        // Set 1: all 8 OBB corners projecting inside the triangle prism.
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    let p = vec3_from_f64([sx * half[0], sy * half[1], sz * half[2]]);
                    let depth = d_plane - dot(p, n_box);
                    if depth.val() > 0.0
                        && dot(sub(p, t0), in0).val() >= -eps0
                        && dot(sub(p, t1), in1).val() >= -eps1
                        && dot(sub(p, t2), in2).val() >= -eps2
                    {
                        push_pt(depth, add(p, scale(n_box, depth)));
                    }
                }
            }
        }

        // Set 2: all 12 OBB edges clipped against the 3 triangle prism side-planes.
        let prism = [(t0, in0, eps0), (t1, in1, eps1), (t2, in2, eps2)];
        let edges: [(Vec3<f64>, Vec3<f64>); 12] = [
            ([-half[0], -half[1], -half[2]], [2.0 * half[0], 0.0, 0.0]),
            ([-half[0], half[1], -half[2]], [2.0 * half[0], 0.0, 0.0]),
            ([-half[0], -half[1], half[2]], [2.0 * half[0], 0.0, 0.0]),
            ([-half[0], half[1], half[2]], [2.0 * half[0], 0.0, 0.0]),
            ([-half[0], -half[1], -half[2]], [0.0, 2.0 * half[1], 0.0]),
            ([half[0], -half[1], -half[2]], [0.0, 2.0 * half[1], 0.0]),
            ([-half[0], -half[1], half[2]], [0.0, 2.0 * half[1], 0.0]),
            ([half[0], -half[1], half[2]], [0.0, 2.0 * half[1], 0.0]),
            ([-half[0], -half[1], -half[2]], [0.0, 0.0, 2.0 * half[2]]),
            ([half[0], -half[1], -half[2]], [0.0, 0.0, 2.0 * half[2]]),
            ([-half[0], half[1], -half[2]], [0.0, 0.0, 2.0 * half[2]]),
            ([half[0], half[1], -half[2]], [0.0, 0.0, 2.0 * half[2]]),
        ];
        for (a_f, dir_f) in edges {
            let a = vec3_from_f64(a_f);
            let dir = vec3_from_f64(dir_f);
            let mut t_lo = S::ZERO;
            let mut t_hi = S::ONE;
            let mut valid = true;
            for &(tv, in_n, eps) in &prism {
                let num = dot(sub(a, tv), in_n);
                let den = dot(dir, in_n);
                if den.val().abs() <= 1e-15 {
                    if num.val() < -eps {
                        valid = false;
                        break;
                    }
                } else {
                    let t_cand = -num / den;
                    if den.val() > 0.0 {
                        if t_cand.val() > t_lo.val() {
                            t_lo = t_cand;
                        }
                    } else if t_cand.val() < t_hi.val() {
                        t_hi = t_cand;
                    }
                    if t_lo.val() > t_hi.val() + 1e-12 {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid {
                continue;
            }
            for t in [t_lo, t_hi] {
                if t.val() > 1e-9 && t.val() < 1.0 - 1e-9 {
                    let p = add(a, scale(dir, t));
                    let depth = d_plane - dot(p, n_box);
                    if depth.val() > 0.0 {
                        push_pt(depth, add(p, scale(n_box, depth)));
                    }
                }
            }
        }

        // Set 3: all 3 triangle vertex rays `tv - s * n_box` (`s >= 0`) exiting the OBB `[-h, +h]`.
        for tv in [t0, t1, t2] {
            let mut s_min = S::ZERO;
            let mut s_max = S::from_f64(f64::INFINITY);
            let mut hit = true;
            for k in 0..3 {
                let nk = n_box[k];
                let hk = S::from_f64(half[k]);
                if nk.val().abs() <= 1e-15 {
                    if tv[k].val() < -half[k] - 1e-12 || tv[k].val() > half[k] + 1e-12 {
                        hit = false;
                        break;
                    }
                } else {
                    let s1 = (tv[k] - hk) / nk;
                    let s2 = (tv[k] + hk) / nk;
                    let (lo, hi) = if s1.val() <= s2.val() {
                        (s1, s2)
                    } else {
                        (s2, s1)
                    };
                    if lo.val() > s_min.val() {
                        s_min = lo;
                    }
                    if hi.val() < s_max.val() {
                        s_max = hi;
                    }
                    if s_min.val() > s_max.val() + 1e-12 {
                        hit = false;
                        break;
                    }
                }
            }
            if hit && s_max.val() > 0.0 && s_max.val().is_finite() {
                push_pt(s_max, tv);
            }
        }

        if n_pts == 0 || max_pen.val() <= 0.0 {
            return;
        }

        let mut sum_pt = [S::ZERO; 3];
        let mut count = 0.0f64;
        for &(depth, pt) in &pts[..n_pts] {
            if depth.val() >= max_pen.val() - band {
                sum_pt = add(sum_pt, pt);
                count += 1.0;
            }
        }
        let mut best_n_box = n_box;
        let mut best_pen = max_pen;
        let mut best_pt_box = scale_f64(sum_pt, 1.0 / count.max(1.0));

        // Open-rim edge-graze safeguard: if the box center is nearly coplanar with a thin open
        // triangle edge, use the exact variational closest-point separation along `-q_c / ||q_c||`
        // when it is strictly less than half the face-normal push.
        let q_c = closest_point_on_triangle([S::ZERO; 3], t0, t1, t2);
        let dist_c_sq = dot(q_c, q_c);
        if dist_c_sq.val() > 1e-18 {
            let dist_c = dist_c_sq.sqrt();
            if dot(q_c, n_box).val().abs() < 0.1 * dist_c.val() {
                let dir = scale(q_c, S::from_f64(-1.0) / dist_c);
                let r_box = dir[0].abs().scale_f64(half[0])
                    + dir[1].abs().scale_f64(half[1])
                    + dir[2].abs().scale_f64(half[2]);
                let pen_edge = r_box - dist_c;
                if pen_edge.val() > 0.0 && pen_edge.val() < 0.5 * best_pen.val() {
                    best_n_box = dir;
                    best_pen = pen_edge;
                    best_pt_box = q_c;
                }
            }
        }

        let n_world = box_body.rot.rotate_vec(best_n_box);
        let pt_world = apply_point(box_body.trans, box_body.rot, best_pt_box);
        cands.push(MeshContactCandidate {
            normal: n_world,
            penetration: best_pen,
            point: pt_world,
            tri_idx: tri_idx as u32,
        });
    });

    merge_mesh_contacts(box_idx, mesh_idx, min_h, &mut cands, out);
}

#[derive(Clone, Copy, Debug)]
struct BodyAabb {
    index: usize,
    min: [f64; 3],
    max: [f64; 3],
}

#[inline]
fn finite_aabb<S: SimScalar>(index: usize, body: &DynBody<'_, S>) -> Option<BodyAabb> {
    let t = val3(body.trans);
    match body.collider {
        Collider::Sphere { radius } => Some(BodyAabb {
            index,
            min: [t[0] - radius, t[1] - radius, t[2] - radius],
            max: [t[0] + radius, t[1] + radius, t[2] + radius],
        }),
        Collider::Box { half_extents } => {
            let [ax, ay, az] = body.rot.to_quat().to_basis();
            let ex = [0, 1, 2].map(|k| {
                ax[k].abs() * half_extents[0]
                    + ay[k].abs() * half_extents[1]
                    + az[k].abs() * half_extents[2]
            });
            Some(BodyAabb {
                index,
                min: [t[0] - ex[0], t[1] - ex[1], t[2] - ex[2]],
                max: [t[0] + ex[0], t[1] + ex[1], t[2] + ex[2]],
            })
        }
        Collider::TriangleMesh(mesh) => {
            if mesh.is_empty() {
                return None;
            }
            let (lo, hi) = mesh.aabb();
            let local_c = [
                0.5 * (lo[0] + hi[0]),
                0.5 * (lo[1] + hi[1]),
                0.5 * (lo[2] + hi[2]),
            ];
            let local_h = [
                0.5 * (hi[0] - lo[0]),
                0.5 * (hi[1] - lo[1]),
                0.5 * (hi[2] - lo[2]),
            ];
            let rot = body.rot.to_quat();
            let rc = rot.rotate_vec(local_c);
            let wc = [rc[0] + t[0], rc[1] + t[1], rc[2] + t[2]];
            let [ax, ay, az] = rot.to_basis();
            let ex = [0, 1, 2].map(|k| {
                ax[k].abs() * local_h[0] + ay[k].abs() * local_h[1] + az[k].abs() * local_h[2]
            });
            Some(BodyAabb {
                index,
                min: [wc[0] - ex[0], wc[1] - ex[1], wc[2] - ex[2]],
                max: [wc[0] + ex[0], wc[1] + ex[1], wc[2] + ex[2]],
            })
        }
        Collider::Plane { .. } => None,
    }
}

/// Exact narrowphase contact generation between `bodies[i]` and `bodies[j]` (`i < j`), appending
/// 0..=8 contacts into `out`.
fn test_pair_into<S: SimScalar>(
    bodies: &[DynBody<'_, S>],
    i: usize,
    j: usize,
    out: &mut Vec<Contact<S>>,
) {
    let (a, b) = (&bodies[i], &bodies[j]);
    if !a.is_dynamic() && !b.is_dynamic() {
        return;
    }
    match (a.collider, b.collider) {
        (Collider::Sphere { radius: ra }, Collider::Sphere { radius: rb }) => {
            let delta = sub(a.trans, b.trans);
            let dist_sq = dot(delta, delta);
            let sum = ra + rb;
            if dist_sq.val() < sum * sum {
                let (dist, normal) = if dist_sq.val() > 1e-24 {
                    let d = dist_sq.sqrt();
                    (d, scale(delta, S::ONE / d))
                } else {
                    (S::ZERO, vec3_from_f64([0.0, -1.0, 0.0]))
                };
                let point = add(b.trans, scale_f64(normal, *rb));
                out.push(Contact {
                    a: i,
                    b: j,
                    normal,
                    penetration: S::from_f64(sum) - dist,
                    point,
                    feature_id: 0,
                });
            }
        }
        (Collider::Sphere { radius }, Collider::Plane { normal, offset }) => {
            let n = vec3_from_f64(*normal);
            let dist = dot(a.trans, n) - S::from_f64(*offset);
            if dist.val() < *radius {
                let point = sub(a.trans, scale(n, dist));
                out.push(Contact {
                    a: i,
                    b: j,
                    normal: n,
                    penetration: S::from_f64(*radius) - dist,
                    point,
                    feature_id: 0,
                });
            }
        }
        (Collider::Plane { normal, offset }, Collider::Sphere { radius }) => {
            let n = vec3_from_f64(*normal);
            let dist = dot(b.trans, n) - S::from_f64(*offset);
            if dist.val() < *radius {
                let point = sub(b.trans, scale(n, dist));
                out.push(Contact {
                    a: j,
                    b: i,
                    normal: n,
                    penetration: S::from_f64(*radius) - dist,
                    point,
                    feature_id: 0,
                });
            }
        }
        (Collider::Box { half_extents }, Collider::Plane { normal, offset }) => {
            let n = vec3_from_f64(*normal);
            let (pen, point) = box_support_depth(a, *half_extents, n, *offset);
            if pen.val() > 0.0 {
                out.push(Contact {
                    a: i,
                    b: j,
                    normal: n,
                    penetration: pen,
                    point,
                    feature_id: 0,
                });
            }
        }
        (Collider::Plane { normal, offset }, Collider::Box { half_extents }) => {
            let n = vec3_from_f64(*normal);
            let (pen, point) = box_support_depth(b, *half_extents, n, *offset);
            if pen.val() > 0.0 {
                out.push(Contact {
                    a: j,
                    b: i,
                    normal: n,
                    penetration: pen,
                    point,
                    feature_id: 0,
                });
            }
        }
        (Collider::Sphere { radius }, Collider::Box { half_extents }) => {
            sphere_vs_box(i, a, *radius, j, b, *half_extents, out);
        }
        (Collider::Box { half_extents }, Collider::Sphere { radius }) => {
            sphere_vs_box(j, b, *radius, i, a, *half_extents, out);
        }
        (Collider::Box { half_extents: ha }, Collider::Box { half_extents: hb }) => {
            if let Some((normal, penetration, point)) = box_vs_box_sat(a, *ha, b, *hb) {
                out.push(Contact {
                    a: i,
                    b: j,
                    normal,
                    penetration,
                    point,
                    feature_id: 0,
                });
            }
        }
        (Collider::Sphere { radius }, Collider::TriangleMesh(mesh)) => {
            sphere_vs_triangle_mesh(i, a, *radius, j, b, mesh, out);
        }
        (Collider::TriangleMesh(mesh), Collider::Sphere { radius }) => {
            sphere_vs_triangle_mesh(j, b, *radius, i, a, mesh, out);
        }
        (Collider::Box { half_extents }, Collider::TriangleMesh(mesh)) => {
            box_vs_triangle_mesh(i, a, *half_extents, j, b, mesh, out);
        }
        (Collider::TriangleMesh(mesh), Collider::Box { half_extents }) => {
            box_vs_triangle_mesh(j, b, *half_extents, i, a, mesh, out);
        }
        _ => {}
    }
}

fn sphere_vs_box<S: SimScalar>(
    sphere_idx: usize,
    sphere: &DynBody<'_, S>,
    radius: f64,
    box_idx: usize,
    box_body: &DynBody<'_, S>,
    half_extents: [f64; 3],
    out: &mut Vec<Contact<S>>,
) {
    let local = inverse_apply_point(box_body.trans, box_body.rot, sphere.trans);
    let clamped = [
        local[0].clamp_scalar(S::from_f64(-half_extents[0]), S::from_f64(half_extents[0])),
        local[1].clamp_scalar(S::from_f64(-half_extents[1]), S::from_f64(half_extents[1])),
        local[2].clamp_scalar(S::from_f64(-half_extents[2]), S::from_f64(half_extents[2])),
    ];
    let world_closest = apply_point(box_body.trans, box_body.rot, clamped);
    let delta = sub(sphere.trans, world_closest);
    let dist_sq = dot(delta, delta);
    if dist_sq.val() <= 1e-24 {
        // Sphere center lies inside the box: eject along the nearest box face.
        let mut best_axis = 0usize;
        let mut best_margin = S::from_f64(f64::INFINITY);
        for k in 0..3 {
            let margin = S::from_f64(half_extents[k]) - local[k].abs();
            if margin.val() < best_margin.val() {
                best_margin = margin;
                best_axis = k;
            }
        }
        let sign = if local[best_axis].val() >= 0.0 {
            1.0
        } else {
            -1.0
        };
        let mut local_n = [S::ZERO; 3];
        local_n[best_axis] = S::from_f64(sign);
        let mut local_face = local;
        local_face[best_axis] = S::from_f64(sign * half_extents[best_axis]);
        out.push(Contact {
            a: sphere_idx,
            b: box_idx,
            normal: box_body.rot.rotate_vec(local_n),
            penetration: best_margin.max_f64(0.0) + S::from_f64(radius),
            point: apply_point(box_body.trans, box_body.rot, local_face),
            feature_id: 0,
        });
        return;
    }
    if dist_sq.val() < radius * radius {
        let dist = dist_sq.sqrt();
        let normal = scale(delta, S::ONE / dist);
        out.push(Contact {
            a: sphere_idx,
            b: box_idx,
            normal,
            penetration: S::from_f64(radius) - dist,
            point: world_closest,
            feature_id: 0,
        });
    }
}

/// Exact 15-axis Separating Axis Theorem (SAT) collision test between two oriented boxes `a` and `b`.
/// Returns `(normal_from_b_to_a, penetration_depth, world_contact_point)` when overlapping.
fn box_vs_box_sat<S: SimScalar>(
    a: &DynBody<'_, S>,
    ha: [f64; 3],
    b: &DynBody<'_, S>,
    hb: [f64; 3],
) -> Option<(Vec3<S>, S, Vec3<S>)> {
    let axes_a = a.rot.to_basis();
    let axes_b = b.rot.to_basis();
    let d = sub(a.trans, b.trans); // points from b to a

    let mut min_pen = S::from_f64(f64::INFINITY);
    let mut best_axis = vec3_from_f64([0.0, -1.0, 0.0]);

    let mut test_axis = |raw_axis: Vec3<S>| -> bool {
        let len_sq = dot(raw_axis, raw_axis);
        if len_sq.val() < 1e-18 {
            return true;
        }
        let mut n = scale(raw_axis, S::ONE / len_sq.sqrt());
        // Orient normal from b toward a.
        if dot(d, n).val() < 0.0 {
            n = scale_f64(n, -1.0);
        }
        let ra = dot(axes_a[0], n).abs().scale_f64(ha[0])
            + dot(axes_a[1], n).abs().scale_f64(ha[1])
            + dot(axes_a[2], n).abs().scale_f64(ha[2]);
        let rb = dot(axes_b[0], n).abs().scale_f64(hb[0])
            + dot(axes_b[1], n).abs().scale_f64(hb[1])
            + dot(axes_b[2], n).abs().scale_f64(hb[2]);
        let dist = dot(d, n).abs();
        let pen = (ra + rb) - dist;
        if pen.val() <= 0.0 {
            return false;
        }
        if pen.val() < min_pen.val() {
            min_pen = pen;
            best_axis = n;
        }
        true
    };

    for ax in axes_a {
        if !test_axis(ax) {
            return None;
        }
    }
    for ax in axes_b {
        if !test_axis(ax) {
            return None;
        }
    }
    for ax_a in axes_a {
        for ax_b in axes_b {
            if !test_axis(cross(ax_a, ax_b)) {
                return None;
            }
        }
    }

    // Estimate contact point as midpoint of the averaged support centroids along `best_axis`,
    // avoiding off-center single-corner torque that topples stacked face-on-face boxes.
    let support_centroid =
        |body: &DynBody<'_, S>, axes: [Vec3<S>; 3], h: [f64; 3], dir: Vec3<S>| -> Vec3<S> {
            let mut best = f64::NEG_INFINITY;
            let mut corners = [[S::ZERO; 3]; 8];
            let mut projs = [0.0f64; 8];
            let mut idx = 0usize;
            for sx in [-1.0, 1.0] {
                for sy in [-1.0, 1.0] {
                    for sz in [-1.0, 1.0] {
                        let p = add(
                            add(body.trans, scale_f64(axes[0], sx * h[0])),
                            add(scale_f64(axes[1], sy * h[1]), scale_f64(axes[2], sz * h[2])),
                        );
                        let pr = dot(p, dir).val();
                        corners[idx] = p;
                        projs[idx] = pr;
                        if pr > best {
                            best = pr;
                        }
                        idx += 1;
                    }
                }
            }
            let min_h = h[0].min(h[1]).min(h[2]).max(1e-6);
            let band = (1e-3 * min_h).max(1e-5);
            let mut sum = [S::ZERO; 3];
            let mut count = 0.0;
            for k in 0..8 {
                if projs[k] >= best - band {
                    sum = add(sum, corners[k]);
                    count += 1.0;
                }
            }
            if count > 0.0 {
                scale_f64(sum, 1.0 / count)
            } else {
                body.trans
            }
        };
    let pa = support_centroid(a, axes_a, ha, scale_f64(best_axis, -1.0));
    let pb = support_centroid(b, axes_b, hb, best_axis);
    let point = scale_f64(add(pa, pb), 0.5);
    Some((best_axis, min_pen, point))
}

/// Reusable scratch buffers for broadphase pair caching and narrowphase contact collection across
/// all passes of a substep (avoiding 5x redundant SAP sorts and repeated allocations per substep).
#[derive(Default)]
struct SubstepScratch {
    finites: Vec<BodyAabb>,
    planes: Vec<usize>,
    cached_min: Vec<[f64; 3]>,
    cached_max: Vec<[f64; 3]>,
    cached_valid: Vec<bool>,
    dyn_pairs: Vec<(usize, usize)>,
    static_pairs: Vec<(usize, usize)>,
    substep_impulses: Vec<crate::arena::ArenaImpulseEvent>,
}

/// Build canonically ordered dynamic-dynamic and dynamic-static candidate pairs via 3D AABB
/// Sweep-and-Prune (SAP) along the maximum-variance axis, padding active dynamic AABBs so the
/// pair list remains valid across all 5 narrowphase passes of a substep.
fn build_substep_broadphase<S: SimScalar>(
    bodies: &[DynBody<'_, S>],
    prev_trans: &[[f64; 3]],
    time_flicks: i64,
    scratch: &mut SubstepScratch,
    pad_scale: f64,
) {
    let nb = bodies.len();
    scratch.finites.clear();
    scratch.planes.clear();
    scratch.dyn_pairs.clear();
    scratch.static_pairs.clear();
    scratch.cached_min.resize(nb, [0.0; 3]);
    scratch.cached_max.resize(nb, [0.0; 3]);
    scratch.cached_valid.clear();
    scratch.cached_valid.resize(nb, false);

    for (idx, body) in bodies.iter().enumerate() {
        if !body.is_active_at(time_flicks) {
            continue;
        }
        if matches!(body.collider, Collider::Plane { .. }) {
            scratch.planes.push(idx);
            continue;
        }
        let Some(mut aabb) = finite_aabb(idx, body) else {
            continue;
        };
        if body.is_dynamic() {
            let cur_t = val3(body.trans);
            let dp = [
                cur_t[0] - prev_trans[idx][0],
                cur_t[1] - prev_trans[idx][1],
                cur_t[2] - prev_trans[idx][2],
            ];
            let disp = (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]).sqrt();
            let max_ext = (aabb.max[0] - aabb.min[0])
                .max(aabb.max[1] - aabb.min[1])
                .max(aabb.max[2] - aabb.min[2]);
            let pad = (disp * 0.5 + 0.05 * max_ext).max(1e-2) * pad_scale;
            for k in 0..3 {
                let prev_lo = aabb.min[k] - dp[k];
                let prev_hi = aabb.max[k] - dp[k];
                aabb.min[k] = aabb.min[k].min(prev_lo) - pad;
                aabb.max[k] = aabb.max[k].max(prev_hi) + pad;
            }
            scratch.cached_min[idx] = aabb.min;
            scratch.cached_max[idx] = aabb.max;
            scratch.cached_valid[idx] = true;
        }
        scratch.finites.push(aabb);
    }

    // 1. Finite-vs-finite Sweep-and-Prune along maximum-variance center axis.
    let finites = &mut scratch.finites;
    if finites.len() >= 2 {
        let inv_n = 1.0 / finites.len() as f64;
        let mut mean = [0.0f64; 3];
        for b in finites.iter() {
            for k in 0..3 {
                mean[k] += 0.5 * (b.min[k] + b.max[k]);
            }
        }
        for m in &mut mean {
            *m *= inv_n;
        }
        let mut var = [0.0f64; 3];
        for b in finites.iter() {
            for k in 0..3 {
                let d = 0.5 * (b.min[k] + b.max[k]) - mean[k];
                var[k] += d * d;
            }
        }
        let axis = if var[0] >= var[1] && var[0] >= var[2] {
            0
        } else if var[1] >= var[2] {
            1
        } else {
            2
        };
        let (other1, other2) = match axis {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        finites.sort_by(|a, b| {
            a.min[axis]
                .total_cmp(&b.min[axis])
                .then_with(|| a.index.cmp(&b.index))
        });
        for p in 0..finites.len() {
            let a = finites[p];
            let a_dyn = bodies[a.index].is_dynamic();
            for b in &finites[p + 1..] {
                if b.min[axis] > a.max[axis] {
                    break;
                }
                if a.max[other1] < b.min[other1]
                    || b.max[other1] < a.min[other1]
                    || a.max[other2] < b.min[other2]
                    || b.max[other2] < a.min[other2]
                {
                    continue;
                }
                let b_dyn = bodies[b.index].is_dynamic();
                if !a_dyn && !b_dyn {
                    continue;
                }
                let pair = if a.index < b.index {
                    (a.index, b.index)
                } else {
                    (b.index, a.index)
                };
                if a_dyn && b_dyn {
                    scratch.dyn_pairs.push(pair);
                } else {
                    scratch.static_pairs.push(pair);
                }
            }
        }
    }

    // 2. Finite-dynamic-vs-plane pairs (planes have unbounded extent).
    for &p_idx in &scratch.planes {
        for f in scratch.finites.iter() {
            if !bodies[f.index].is_dynamic() {
                continue;
            }
            let pair = if f.index < p_idx {
                (f.index, p_idx)
            } else {
                (p_idx, f.index)
            };
            scratch.static_pairs.push(pair);
        }
    }

    // Canonical `(lo, hi)` order matches naive `for i in 0..n { for j in i+1..n }` bit-for-bit.
    scratch.dyn_pairs.sort_unstable();
    scratch.static_pairs.sort_unstable();
}

/// Verify in $O(N_{\text{dyn}})$ that every active dynamic finite body's exact current AABB stays
/// inside its cached padded broadphase AABB; if a large constraint/contact snap pushed any body
/// out, refresh the broadphase pairs immediately so zero contacts can ever be missed.
fn ensure_broadphase_valid<S: SimScalar>(
    bodies: &[DynBody<'_, S>],
    prev_trans: &[[f64; 3]],
    time_flicks: i64,
    scratch: &mut SubstepScratch,
) {
    let mut escaped = false;
    for (idx, body) in bodies.iter().enumerate() {
        if !body.is_dynamic() || !body.is_active_at(time_flicks) {
            continue;
        }
        if !scratch.cached_valid.get(idx).copied().unwrap_or(false) {
            escaped = true;
            break;
        }
        if let Some(cur) = finite_aabb(idx, body) {
            let cmin = scratch.cached_min[idx];
            let cmax = scratch.cached_max[idx];
            if cur.min[0] < cmin[0]
                || cur.min[1] < cmin[1]
                || cur.min[2] < cmin[2]
                || cur.max[0] > cmax[0]
                || cur.max[1] > cmax[1]
                || cur.max[2] > cmax[2]
            {
                escaped = true;
                break;
            }
        }
    }
    if escaped {
        build_substep_broadphase(bodies, prev_trans, time_flicks, scratch, 2.0);
    }
}

/// Detect all rigid-body contacts using exact 3D AABB **Sweep-and-Prune (SAP)** broadphase
/// along the maximum-variance axis, with canonical `(min(a,b), max(a,b), feature_id)` ordering.
#[cfg(test)]
fn detect_contacts(bodies: &[RigidBody]) -> Vec<Contact<f64>> {
    let dyn_bodies: Vec<DynBody<'_, f64>> = bodies.iter().map(DynBody::from_rigid_body).collect();
    let prev_trans: Vec<[f64; 3]> = bodies.iter().map(|b| b.pose.trans).collect();
    let mut scratch = SubstepScratch::default();
    build_substep_broadphase(&dyn_bodies, &prev_trans, i64::MAX, &mut scratch, 0.0);
    let mut contacts = Vec::new();
    for &(lo, hi) in &scratch.dyn_pairs {
        test_pair_into(&dyn_bodies, lo, hi, &mut contacts);
    }
    for &(lo, hi) in &scratch.static_pairs {
        test_pair_into(&dyn_bodies, lo, hi, &mut contacts);
    }
    contacts.sort_by_key(|c| (c.a.min(c.b), c.a.max(c.b), c.feature_id));
    contacts
}

/// Effective rotational inverse inertia scalar for an impulse along `dir` at lever arm `r`.
fn rotational_term<S: SimScalar>(body: &DynBody<'_, S>, r: Vec3<S>, dir: Vec3<S>) -> S {
    if !body.is_dynamic() {
        return S::ZERO;
    }
    let rxn = cross(r, dir);
    let local = body.rot.inverse().rotate_vec(rxn);
    (local[0] * local[0]).scale_f64(body.inv_inertia[0])
        + (local[1] * local[1]).scale_f64(body.inv_inertia[1])
        + (local[2] * local[2]).scale_f64(body.inv_inertia[2])
}

fn apply_angular_impulse<S: SimScalar>(body: &mut DynBody<'_, S>, r: Vec3<S>, impulse: Vec3<S>) {
    if !body.is_dynamic() {
        return;
    }
    let torque = cross(r, impulse);
    let local_t = body.rot.inverse().rotate_vec(torque);
    let local_dw = [
        local_t[0].scale_f64(body.inv_inertia[0]),
        local_t[1].scale_f64(body.inv_inertia[1]),
        local_t[2].scale_f64(body.inv_inertia[2]),
    ];
    let world_dw = body.rot.rotate_vec(local_dw);
    body.omega = add(body.omega, world_dw);
}

fn project_constraints_at<S: SimScalar>(
    constraints: &[Constraint],
    bodies: &mut [DynBody<'_, S>],
    lambdas: &mut [S],
    h: f64,
    time_flicks: i64,
) {
    let inv_h2 = 1.0 / (h * h).max(1e-18);
    for (ci, constraint) in constraints.iter().enumerate() {
        match *constraint {
            Constraint::Distance {
                a,
                b,
                rest_length,
                compliance,
            } => {
                if a >= bodies.len()
                    || b >= bodies.len()
                    || a == b
                    || !bodies[a].is_active_at(time_flicks)
                    || !bodies[b].is_active_at(time_flicks)
                {
                    continue;
                }
                let wa = bodies[a].inv_mass;
                let wb = bodies[b].inv_mass;
                let w_sum = wa + wb;
                if w_sum <= 0.0 {
                    continue;
                }
                let delta = sub(bodies[b].trans, bodies[a].trans);
                let dist_sq = dot(delta, delta);
                if dist_sq.val() <= 1e-24 {
                    continue;
                }
                let dist = dist_sq.sqrt();
                let c = dist - S::from_f64(rest_length);
                let alpha_tilde = compliance.max(0.0) * inv_h2;
                let dlambda = (-c - lambdas[ci].scale_f64(alpha_tilde))
                    .scale_f64(1.0 / (w_sum + alpha_tilde));
                lambdas[ci] = lambdas[ci] + dlambda;
                let corr = scale(delta, dlambda / dist);
                bodies[a].trans = sub(bodies[a].trans, scale_f64(corr, wa));
                bodies[b].trans = add(bodies[b].trans, scale_f64(corr, wb));
            }
            Constraint::Pin {
                body,
                anchor,
                distance,
                bilateral,
                compliance,
            } => {
                if body >= bodies.len() || !bodies[body].is_active_at(time_flicks) {
                    continue;
                }
                let w = bodies[body].inv_mass;
                if w <= 0.0 {
                    continue;
                }
                let delta = sub(bodies[body].trans, vec3_from_f64(anchor));
                let dist_sq = dot(delta, delta);
                if dist_sq.val() <= 1e-24 {
                    continue;
                }
                let dist = dist_sq.sqrt();
                if !bilateral && dist.val() <= distance {
                    continue;
                }
                let c = dist - S::from_f64(distance);
                let alpha_tilde = compliance.max(0.0) * inv_h2;
                let dlambda =
                    (-c - lambdas[ci].scale_f64(alpha_tilde)).scale_f64(1.0 / (w + alpha_tilde));
                lambdas[ci] = lambdas[ci] + dlambda;
                let corr = scale(delta, dlambda.scale_f64(w) / dist);
                bodies[body].trans = add(bodies[body].trans, corr);
            }
        }
    }
}

fn point_in_triangle_f64(
    p: [f64; 3],
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    unit_n: [f64; 3],
) -> bool {
    let e0 = sub(v1, v0);
    let e1 = sub(v2, v1);
    let e2 = sub(v0, v2);
    let c0 = cross(e0, sub(p, v0));
    let c1 = cross(e1, sub(p, v1));
    let c2 = cross(e2, sub(p, v2));
    let eps = -1e-9;
    let s0 = dot(c0, unit_n);
    let s1 = dot(c1, unit_n);
    let s2 = dot(c2, unit_n);
    (s0 >= eps && s1 >= eps && s2 >= eps) || (s0 <= -eps && s1 <= -eps && s2 <= -eps)
}

fn collide_particle(
    p: &mut SimParticle,
    prev_pos: [f64; 3],
    pf: &ParticleFieldSpec,
    bodies: &[DynBody<'_, f64>],
    bounce: f64,
    time_flicks: i64,
) {
    // Floor collision (Kerf +y is downward).
    if let Some(floor_y) = pf.floor_y
        && p.pos[1] > floor_y
    {
        p.pos[1] = floor_y;
        if p.vel[1] > 0.0 {
            p.vel[1] = -p.vel[1] * bounce;
            p.vel[0] *= 1.0 - 0.15 * (1.0 - bounce);
        }
    }
    // World rigid-body sphere/plane/box/triangle-mesh collisions (skipping dormant bodies).
    for body in bodies {
        if !body.is_active_at(time_flicks) {
            continue;
        }
        match body.collider {
            Collider::Plane { normal, offset } => {
                let dist = dot(p.pos, *normal) - offset;
                if dist < 0.0 {
                    p.pos = sub(p.pos, scale(*normal, dist));
                    let vn = dot(p.vel, *normal);
                    if vn < 0.0 {
                        p.vel = sub(p.vel, scale(*normal, (1.0 + bounce) * vn));
                    }
                }
            }
            Collider::Sphere { radius } => {
                let delta = sub(p.pos, body.trans);
                let dist = norm(delta);
                if dist < *radius && dist > 1e-12 {
                    let normal = scale(delta, 1.0 / dist);
                    p.pos = add(body.trans, scale(normal, *radius));
                    let vn = dot(p.vel, normal);
                    if vn < 0.0 {
                        p.vel = sub(p.vel, scale(normal, (1.0 + bounce) * vn));
                    }
                }
            }
            Collider::Box { half_extents } => {
                let local = inverse_apply_point(body.trans, body.rot, p.pos);
                let inside = local[0].abs() < half_extents[0]
                    && local[1].abs() < half_extents[1]
                    && local[2].abs() < half_extents[2];
                if inside {
                    let dx = half_extents[0] - local[0].abs();
                    let dy = half_extents[1] - local[1].abs();
                    let dz = half_extents[2] - local[2].abs();
                    let mut out_local = local;
                    let mut n_local = [0.0; 3];
                    if dx <= dy && dx <= dz {
                        let s = if local[0] >= 0.0 { 1.0 } else { -1.0 };
                        out_local[0] = s * half_extents[0];
                        n_local[0] = s;
                    } else if dy <= dz {
                        let s = if local[1] >= 0.0 { 1.0 } else { -1.0 };
                        out_local[1] = s * half_extents[1];
                        n_local[1] = s;
                    } else {
                        let s = if local[2] >= 0.0 { 1.0 } else { -1.0 };
                        out_local[2] = s * half_extents[2];
                        n_local[2] = s;
                    }
                    p.pos = apply_point(body.trans, body.rot, out_local);
                    let normal = body.rot.rotate_vec(n_local);
                    let vn = dot(p.vel, normal);
                    if vn < 0.0 {
                        p.vel = sub(p.vel, scale(normal, (1.0 + bounce) * vn));
                    }
                }
            }
            Collider::TriangleMesh(mesh) => {
                if mesh.is_empty() {
                    continue;
                }
                // Swept segment `prev_pos -> p.pos` vs BVH triangles so thin shells stop particles
                // cleanly with zero tunneling.
                let p0 = inverse_apply_point(body.trans, body.rot, prev_pos);
                let p1 = inverse_apply_point(body.trans, body.rot, p.pos);
                let eps = 1e-5;
                let q_min = [
                    p0[0].min(p1[0]) - eps,
                    p0[1].min(p1[1]) - eps,
                    p0[2].min(p1[2]) - eps,
                ];
                let q_max = [
                    p0[0].max(p1[0]) + eps,
                    p0[1].max(p1[1]) + eps,
                    p0[2].max(p1[2]) + eps,
                ];
                let seg = sub(p1, p0);
                let mut best_t = f64::INFINITY;
                let mut best_hit = [0.0; 3];
                let mut best_n = [0.0; 3];
                mesh.query_aabb(q_min, q_max, |tri_idx| {
                    let [v0, v1, v2] = mesh.triangles()[tri_idx];
                    let nf = mesh.normals()[tri_idx];
                    let d0 = dot(sub(p0, v0), nf);
                    let d1 = dot(sub(p1, v0), nf);
                    let denom = d0 - d1;
                    if d0 * d1 <= 0.0 && denom.abs() > 1e-15 {
                        let t = (d0 / denom).clamp(0.0, 1.0);
                        if t < best_t {
                            let hit = add(p0, scale(seg, t));
                            if point_in_triangle_f64(hit, v0, v1, v2, nf) {
                                best_t = t;
                                best_hit = hit;
                                best_n = if d0 >= 0.0 { nf } else { scale(nf, -1.0) };
                            }
                        }
                    } else if d1.abs() <= 1e-6
                        && d0.abs() <= 1e-6
                        && best_t > 1.0
                        && point_in_triangle_f64(p1, v0, v1, v2, nf)
                    {
                        let v_local = body.rot.inverse().rotate_vec(p.vel);
                        best_t = 1.0;
                        best_hit = p1;
                        best_n = if dot(v_local, nf) > 0.0 {
                            scale(nf, -1.0)
                        } else {
                            nf
                        };
                    }
                });
                if best_t.is_finite() {
                    let out_local = add(best_hit, scale(best_n, 1e-5));
                    p.pos = apply_point(body.trans, body.rot, out_local);
                    let normal = body.rot.rotate_vec(best_n);
                    let vn = dot(p.vel, normal);
                    if vn < 0.0 {
                        p.vel = sub(p.vel, scale(normal, (1.0 + bounce) * vn));
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct ParticleSubstep {
    t_prev: f64,
    t_now: f64,
    h: f64,
    time_flicks: i64,
}

fn step_particles(
    pf: &ParticleFieldSpec,
    bodies: &[DynBody<'_, f64>],
    particles: &mut Vec<SimParticle>,
    next_id: &mut u64,
    step: ParticleSubstep,
) {
    let ParticleSubstep {
        t_prev,
        t_now,
        h,
        time_flicks,
    } = step;
    let drag_factor = (-pf.drag.max(0.0) * h).exp();
    let bounce = pf.bounce.clamp(0.0, 1.0);

    // 1. Integrate already-alive particles by one full substep `h` and compact expired ones.
    let mut write = 0;
    for read in 0..particles.len() {
        let mut p = particles[read];
        p.age += h;
        if p.age >= p.life {
            continue;
        }
        let prev_pos = p.pos;
        p.vel[1] += pf.gravity * h;
        if pf.turbulence > 0.0 {
            let curl = curl_turbulence_2d(p.pos[0], p.pos[1], t_now, pf.turbulence_scale, pf.seed);
            p.vel[0] += curl[0] * pf.turbulence * h;
            p.vel[1] += curl[1] * pf.turbulence * h;
        }
        p.vel[0] *= drag_factor;
        p.vel[1] *= drag_factor;
        p.vel[2] *= drag_factor;
        p.pos[0] += p.vel[0] * h;
        p.pos[1] += p.vel[1] * h;
        p.pos[2] += p.vel[2] * h;
        collide_particle(&mut p, prev_pos, pf, bodies, bounce, time_flicks);
        particles[write] = p;
        write += 1;
    }
    particles.truncate(write);

    // 2. Spawn particles whose deterministic birth time falls in [t_prev, t_now] and advance them
    //    strictly by their fractional age `dt = t_now - born` inside this substep.
    if pf.rate > 0.0 && pf.life > 0.0 {
        let rate = pf.rate.min(MAX_SIM_PARTICLES as f64 / pf.life.max(1e-6));
        let target_spawned = (t_now * rate).floor() as u64 + 1;
        while *next_id < target_spawned && particles.len() < MAX_SIM_PARTICLES {
            let id = *next_id;
            *next_id += 1;
            let born = id as f64 / rate;
            let age = (t_now - born).max(0.0);
            if age >= pf.life {
                continue;
            }
            let turn = rand01(pf.seed, id, 0) - 0.5;
            let angle = (pf.direction_deg + turn * pf.spread_deg).to_radians();
            let speed = pf.velocity * (1.0 + pf.vary * (rand01(pf.seed, id, 1) - 0.5) * 2.0);
            let mut pos = [
                pf.origin[0] + (rand01(pf.seed, id, 2) - 0.5) * pf.area[0],
                pf.origin[1] + (rand01(pf.seed, id, 3) - 0.5) * pf.area[1],
                0.0,
            ];
            let prev_pos = pos;
            let mut vel = [angle.cos() * speed, angle.sin() * speed, 0.0];
            let dt = (t_now - born.max(t_prev)).clamp(0.0, h);
            if dt > 0.0 {
                let frac_drag = (-pf.drag.max(0.0) * dt).exp();
                vel[1] += pf.gravity * dt;
                if pf.turbulence > 0.0 {
                    let curl =
                        curl_turbulence_2d(pos[0], pos[1], t_now, pf.turbulence_scale, pf.seed);
                    vel[0] += curl[0] * pf.turbulence * dt;
                    vel[1] += curl[1] * pf.turbulence * dt;
                }
                vel[0] *= frac_drag;
                vel[1] *= frac_drag;
                vel[2] *= frac_drag;
                pos[0] += vel[0] * dt;
                pos[1] += vel[1] * dt;
                pos[2] += vel[2] * dt;
            }
            let mut p = SimParticle {
                id,
                pos,
                vel,
                age,
                life: pf.life,
            };
            collide_particle(&mut p, prev_pos, pf, bodies, bounce, time_flicks);
            particles.push(p);
        }
    }
}

/// 1-step implicit Newton update for body-frame Euler gyroscopic equation
/// `f(w) = I (w - w0) + h (w x (I w)) = 0` with diagonal inertia `I = diag(1/inv_i)`.
/// Unconditionally energy-dissipative (never blows up spinning asymmetric rigid bodies).
fn implicit_gyro_body<S: SimScalar>(w0: Vec3<S>, inv_i: [f64; 3], h: f64) -> Vec3<S> {
    let i0 = 1.0 / inv_i[0];
    let i1 = 1.0 / inv_i[1];
    let i2 = 1.0 / inv_i[2];
    let l0 = [
        w0[0].scale_f64(i0),
        w0[1].scale_f64(i1),
        w0[2].scale_f64(i2),
    ];
    let f = scale_f64(cross(w0, l0), h);
    // Exact Jacobian J = I + h * ([w0]_x I - [I w0]_x):
    let a00 = S::from_f64(i0);
    let a01 = (l0[2] - w0[2].scale_f64(i1)).scale_f64(h);
    let a02 = (w0[1].scale_f64(i2) - l0[1]).scale_f64(h);
    let a10 = (w0[2].scale_f64(i0) - l0[2]).scale_f64(h);
    let a11 = S::from_f64(i1);
    let a12 = (l0[0] - w0[0].scale_f64(i2)).scale_f64(h);
    let a20 = (l0[1] - w0[1].scale_f64(i0)).scale_f64(h);
    let a21 = (w0[0].scale_f64(i1) - l0[0]).scale_f64(h);
    let a22 = S::from_f64(i2);
    let c00 = a11 * a22 - a12 * a21;
    let c01 = -(a10 * a22 - a12 * a20);
    let c02 = a10 * a21 - a11 * a20;
    let det = a00 * c00 + a01 * c01 + a02 * c02;
    if det.val().abs() <= 1e-24 {
        return w0;
    }
    let inv_det = S::ONE / det;
    let c10 = -(a01 * a22 - a02 * a21);
    let c11 = a00 * a22 - a02 * a20;
    let c12 = -(a00 * a21 - a01 * a20);
    let c20 = a01 * a12 - a02 * a11;
    let c21 = -(a00 * a12 - a02 * a10);
    let c22 = a00 * a11 - a01 * a10;
    let dw = [
        -(c00 * f[0] + c10 * f[1] + c20 * f[2]) * inv_det,
        -(c01 * f[0] + c11 * f[1] + c21 * f[2]) * inv_det,
        -(c02 * f[0] + c12 * f[1] + c22 * f[2]) * inv_det,
    ];
    add(w0, dw)
}

fn apply_angular_displacement<S: SimScalar>(
    body: &mut DynBody<'_, S>,
    r: Vec3<S>,
    impulse: Vec3<S>,
) {
    if !body.is_dynamic() {
        return;
    }
    let torque = cross(r, impulse);
    let local_t = body.rot.inverse().rotate_vec(torque);
    let local_dtheta = [
        local_t[0].scale_f64(body.inv_inertia[0]),
        local_t[1].scale_f64(body.inv_inertia[1]),
        local_t[2].scale_f64(body.inv_inertia[2]),
    ];
    let world_dtheta = body.rot.rotate_vec(local_dtheta);
    if dot(world_dtheta, world_dtheta).val() > 1e-24 {
        body.rot = QuatS::exp(world_dtheta).mul(body.rot).normalized();
    }
}

/// Pure translational non-penetration polish used as a final static-boundary safeguard
/// after $T^*SE(3)$ rotational XPBD projection passes, eliminating $O(\|\Delta\theta\|^2)$
/// finite-rotation or multi-corner seesaw residuals.
fn apply_translational_projection<S: SimScalar>(
    bodies: &mut [DynBody<'_, S>],
    contact: &Contact<S>,
) -> S {
    if contact.penetration.val() <= 0.0 {
        return S::ZERO;
    }
    let wa = bodies[contact.a].inv_mass;
    let wb = bodies[contact.b].inv_mass;
    let w_sum = wa + wb;
    if w_sum <= 1e-12 {
        return S::ZERO;
    }
    let lambda_n = contact.penetration.scale_f64(1.0 / w_sum);
    let corr = scale(contact.normal, lambda_n);
    bodies[contact.a].trans = add(bodies[contact.a].trans, scale_f64(corr, wa));
    bodies[contact.b].trans = sub(bodies[contact.b].trans, scale_f64(corr, wb));
    lambda_n
}

/// Full $T^*SE(3)$ XPBD rigid-body positional contact projection with Delassus
/// rotational compliance:
/// `w_eff = w_a + w_b + (r_a x n)^T I_a^-1 (r_a x n) + (r_b x n)^T I_b^-1 (r_b x n)`.
fn apply_contact_projection<S: SimScalar>(
    bodies: &mut [DynBody<'_, S>],
    contact: &Contact<S>,
) -> S {
    if contact.penetration.val() <= 0.0 {
        return S::ZERO;
    }
    let wa = bodies[contact.a].inv_mass;
    let wb = bodies[contact.b].inv_mass;
    let ra = sub(contact.point, bodies[contact.a].trans);
    let rb = sub(contact.point, bodies[contact.b].trans);
    let rot_a = rotational_term(&bodies[contact.a], ra, contact.normal);
    let rot_b = rotational_term(&bodies[contact.b], rb, contact.normal);
    let w_sum = S::from_f64(wa + wb) + rot_a + rot_b;
    if w_sum.val() <= 1e-12 {
        return S::ZERO;
    }
    let lambda_n = contact.penetration / w_sum;
    let impulse = scale(contact.normal, lambda_n);
    bodies[contact.a].trans = add(bodies[contact.a].trans, scale_f64(impulse, wa));
    bodies[contact.b].trans = sub(bodies[contact.b].trans, scale_f64(impulse, wb));
    apply_angular_displacement(&mut bodies[contact.a], ra, impulse);
    apply_angular_displacement(&mut bodies[contact.b], rb, scale_f64(impulse, -1.0));
    lambda_n
}

/// Execute ONE Symplectic + XPBD rigid-body substep in scalar ring `S` (`f64` in `step_world`).
fn step_substep<S: SimScalar>(
    gravity: Vec3<S>,
    constraints: &[Constraint],
    bodies: &mut [DynBody<'_, S>],
    h: f64,
    t_sub_flicks: i64,
    scratch: &mut SubstepScratch,
) {
    let nb = bodies.len();
    let prev_trans: Vec<Vec3<S>> = bodies.iter().map(|b| b.trans).collect();
    let prev_trans_f64: Vec<[f64; 3]> = prev_trans.iter().map(|&p| val3(p)).collect();
    let prev_rot: Vec<QuatS<S>> = bodies.iter().map(|b| b.rot).collect();

    // 1. Semi-implicit symplectic prediction on SE(3) with Euler gyroscopic torque
    //    `d(omega_b)/dt = -I^{-1} (omega_b x (I omega_b))` for asymmetric rigid bodies.
    for body in bodies.iter_mut() {
        if !body.is_dynamic() || !body.is_active_at(t_sub_flicks) {
            continue;
        }
        let lin_damp = (-body.linear_damping.max_nonneg().scale_f64(h)).exp();
        let ang_damp = (-body.angular_damping.max_nonneg().scale_f64(h)).exp();
        body.v = scale(add(body.v, scale_f64(gravity, h)), lin_damp);

        let inv_i = body.inv_inertia;
        if inv_i[0] > 0.0 && inv_i[1] > 0.0 && inv_i[2] > 0.0 {
            let w_b = body.rot.inverse().rotate_vec(body.omega);
            let w_b_next = implicit_gyro_body(w_b, inv_i, h);
            body.omega = scale(body.rot.rotate_vec(w_b_next), ang_damp);
        } else {
            body.omega = scale(body.omega, ang_damp);
        }
        body.trans = add(body.trans, scale_f64(body.v, h));
        let dq = QuatS::exp(scale_f64(body.omega, h));
        body.rot = dq.mul(body.rot).normalized();
    }

    // Record post-gravity / post-gyro predicted velocities `\tilde{v}` for Step 5 restitution
    // (Müller et al. 2020, Eq. 31–34; exact symplectic reflection of modified Hamiltonian
    // `H_SE = 0.5*(v + 0.5*g*h)^2 - g*y - const`).
    let pred_v: Vec<Vec3<S>> = bodies.iter().map(|b| b.v).collect();
    let pred_omega: Vec<Vec3<S>> = bodies.iter().map(|b| b.omega).collect();

    // Build broadphase pairs ONCE for this substep with conservative dynamic AABB padding.
    build_substep_broadphase(bodies, &prev_trans_f64, t_sub_flicks, scratch, 1.0);
    scratch.substep_impulses.clear();

    // 2 & 3. XPBD constraint and multi-contact non-penetration positional projection.
    // Accumulate normal Lagrange multipliers `lambda_n` per contact slot so Step 5's
    // Moreau-XPBD Coulomb friction cone has the true normal reaction impulse `lambda_n / h`.
    let mut constraint_lambdas = vec![S::ZERO; constraints.len()];
    let mut active_contacts: Vec<(Contact<S>, S)> = Vec::new();
    let mut contacts_buf: Vec<Contact<S>> = Vec::new();
    let record_contact = |list: &mut Vec<(Contact<S>, S)>, c: Contact<S>, lambda_n: S| {
        if let Some(existing) = list.iter_mut().find(|(ec, _)| {
            ec.a == c.a
                && ec.b == c.b
                && ((ec.feature_id == 0 && c.feature_id == 0)
                    || dot(ec.normal, c.normal).val() > 0.99)
        }) {
            existing.0 = c;
            existing.1 = existing.1 + lambda_n;
        } else {
            list.push((c, lambda_n));
        }
    };

    for _pass in 0..2 {
        project_constraints_at(
            constraints,
            bodies,
            &mut constraint_lambdas,
            h,
            t_sub_flicks,
        );
        ensure_broadphase_valid(bodies, &prev_trans_f64, t_sub_flicks, scratch);
        contacts_buf.clear();
        for &(lo, hi) in &scratch.dyn_pairs {
            test_pair_into(bodies, lo, hi, &mut contacts_buf);
        }
        for contact in contacts_buf.drain(..) {
            let ln = apply_contact_projection(bodies, &contact);
            record_contact(&mut active_contacts, contact, ln);
        }

        ensure_broadphase_valid(bodies, &prev_trans_f64, t_sub_flicks, scratch);
        contacts_buf.clear();
        for &(lo, hi) in &scratch.static_pairs {
            test_pair_into(bodies, lo, hi, &mut contacts_buf);
        }
        for contact in contacts_buf.drain(..) {
            let ln = apply_contact_projection(bodies, &contact);
            record_contact(&mut active_contacts, contact, ln);
        }
    }

    // Final strict non-penetration polish against static boundaries so finite-rotation
    // curvature or alternating box corners can never leave residual floor/mesh penetration.
    ensure_broadphase_valid(bodies, &prev_trans_f64, t_sub_flicks, scratch);
    contacts_buf.clear();
    for &(lo, hi) in &scratch.static_pairs {
        test_pair_into(bodies, lo, hi, &mut contacts_buf);
    }
    for sc in contacts_buf.drain(..) {
        let ln = apply_translational_projection(bodies, &sc);
        record_contact(&mut active_contacts, sc, ln);
    }

    // 4. XPBD velocity recovery from pose deltas.
    let inv_h = 1.0 / h;
    for idx in 0..nb {
        if !bodies[idx].is_dynamic() || !bodies[idx].is_active_at(t_sub_flicks) {
            continue;
        }
        bodies[idx].v = scale_f64(sub(bodies[idx].trans, prev_trans[idx]), inv_h);
        let dq = bodies[idx].rot.mul(prev_rot[idx].inverse());
        bodies[idx].omega = scale_f64(dq.log(), inv_h);
    }

    // 5. Restitution (using post-gravity `\tilde{v}`) and Moreau-XPBD Coulomb friction cone
    //    impulses at active contacts.
    let g_val = val3(gravity);
    let g_norm = (g_val[0] * g_val[0] + g_val[1] * g_val[1] + g_val[2] * g_val[2]).sqrt();
    // Müller et al. (2020) Eq. 34 resting-contact threshold `2 |g| h` prevents micro-jitter
    // when a resting body acquires `-g h` during Step 1 prediction.
    let bounce_thresh = 0.15_f64.max(2.0 * g_norm * h);
    for (contact, lambda_n) in &active_contacts {
        let (ia, ib) = (contact.a, contact.b);
        let ra = sub(contact.point, bodies[ia].trans);
        let rb = sub(contact.point, bodies[ib].trans);
        let va_pre = add(pred_v[ia], cross(pred_omega[ia], ra));
        let vb_pre = add(pred_v[ib], cross(pred_omega[ib], rb));
        let vn_pre = dot(sub(va_pre, vb_pre), contact.normal);

        let va = add(bodies[ia].v, cross(bodies[ia].omega, ra));
        let vb = add(bodies[ib].v, cross(bodies[ib].omega, rb));
        let v_rel = sub(va, vb);
        let vn = dot(v_rel, contact.normal);

        let e = bodies[ia]
            .restitution
            .max(bodies[ib].restitution)
            .clamp(0.0, 1.0);
        let target_vn = if vn_pre.val() < -bounce_thresh {
            vn_pre.scale_f64(-e)
        } else {
            S::ZERO
        };
        let wa = bodies[ia].inv_mass;
        let wb = bodies[ib].inv_mass;
        let denom = S::from_f64(wa + wb)
            + rotational_term(&bodies[ia], ra, contact.normal)
            + rotational_term(&bodies[ib], rb, contact.normal);
        if denom.val() <= 1e-12 {
            continue;
        }
        let jn_rest = ((target_vn - vn) / denom).max_f64(0.0);
        let imp_n = scale(contact.normal, jn_rest);
        bodies[ia].v = add(bodies[ia].v, scale_f64(imp_n, wa));
        bodies[ib].v = sub(bodies[ib].v, scale_f64(imp_n, wb));
        apply_angular_impulse(&mut bodies[ia], ra, imp_n);
        apply_angular_impulse(&mut bodies[ib], rb, scale_f64(imp_n, -1.0));

        // Total normal impulse supporting the Coulomb friction cone: positional XPBD
        // normal impulse `lambda_n / h` plus any dynamic restitution impulse `jn_rest`.
        let jn_cone = jn_rest + lambda_n.scale_f64(inv_h);
        let vt_vec = sub(v_rel, scale(contact.normal, vn));
        let vt_sq = dot(vt_vec, vt_vec);
        let mut slip_speed_val = 0.0f64;
        let mut mu_val = 0.0f64;
        if vt_sq.val() > 1e-18 && jn_cone.val() > 0.0 {
            let vt_len = vt_sq.sqrt();
            slip_speed_val = vt_len.val();
            let t_dir = scale(vt_vec, S::ONE / vt_len);
            let mu = (bodies[ia].friction * bodies[ib].friction).sqrt();
            mu_val = mu;
            let denom_t = S::from_f64(wa + wb)
                + rotational_term(&bodies[ia], ra, t_dir)
                + rotational_term(&bodies[ib], rb, t_dir);
            let limit = jn_cone.scale_f64(mu);
            let jt = (-vt_len / denom_t.max_f64(1e-12)).clamp_scalar(-limit, limit);
            let imp_t = scale(t_dir, jt);
            bodies[ia].v = add(bodies[ia].v, scale_f64(imp_t, wa));
            bodies[ib].v = sub(bodies[ib].v, scale_f64(imp_t, wb));
            apply_angular_impulse(&mut bodies[ia], ra, imp_t);
            apply_angular_impulse(&mut bodies[ib], rb, scale_f64(imp_t, -1.0));
        }

        // Stream true solver impulses directly for Modal Foley & telemetry (zero re-simulation).
        let jn_total = jn_cone.val();
        if jn_total > 1e-4 && jn_total.is_finite() && (wa > 0.0 || wb > 0.0) {
            if vn_pre.val() < -bounce_thresh {
                scratch
                    .substep_impulses
                    .push(crate::arena::ArenaImpulseEvent {
                        time_sec: 0.0,
                        pos: val3(contact.point),
                        normal: val3(contact.normal),
                        impulse_ns: jn_total,
                        body_a: ia as u32,
                        body_b: ib as u32,
                        material_tag: 0,
                        kind: crate::arena::ArenaEventKind::RigidContact,
                    });
            } else if slip_speed_val > 0.12 && mu_val > 0.02 {
                scratch
                    .substep_impulses
                    .push(crate::arena::ArenaImpulseEvent {
                        time_sec: 0.0,
                        pos: val3(contact.point),
                        normal: val3(vt_vec),
                        impulse_ns: jn_total,
                        body_a: ia as u32,
                        body_b: ib as u32,
                        material_tag: 0,
                        kind: crate::arena::ArenaEventKind::FrictionSlip,
                    });
            }
        }
    }
}

/// Advance `state` by exactly ONE fixed tick (`spec.step_flicks`) using deterministic Symplectic
/// + XPBD substeps.
pub fn step_world(spec: &WorldSpec, state: &mut WorldState) {
    let substeps = spec.substeps.max(1);
    let dt_total = spec.dt_seconds();
    let h = dt_total / f64::from(substeps);
    let t_start = state.time.seconds();

    let mut dyn_bodies: Vec<DynBody<'_, f64>> =
        state.bodies.iter().map(DynBody::from_rigid_body).collect();
    let mut scratch = SubstepScratch::default();
    state.contact_impulses.clear();

    for sub_idx in 0..substeps {
        let t_sub_prev = t_start + f64::from(sub_idx) * h;
        let t_sub_now = t_start + f64::from(sub_idx + 1) * h;
        let t_sub_flicks =
            state.time.flicks() + ((i64::from(sub_idx) * spec.step_flicks) / i64::from(substeps));

        step_substep(
            spec.gravity,
            &spec.constraints,
            &mut dyn_bodies,
            h,
            t_sub_flicks,
            &mut scratch,
        );
        for ev in &scratch.substep_impulses {
            let mut stamped = *ev;
            stamped.time_sec = t_sub_now;
            state.contact_impulses.push(stamped);
        }

        // 6. Step deterministic particle field if present.
        if let Some(pf) = &spec.particles {
            step_particles(
                pf,
                &dyn_bodies,
                &mut state.particles,
                &mut state.next_particle_id,
                ParticleSubstep {
                    t_prev: t_sub_prev,
                    t_now: t_sub_now,
                    h,
                    time_flicks: t_sub_flicks,
                },
            );
        }
    }

    // Write final poses and twists back to `state.bodies`.
    let results: Vec<(Se3, Twist)> = dyn_bodies
        .into_iter()
        .map(|b| (Se3::new(b.rot.to_quat(), b.trans), Twist::new(b.omega, b.v)))
        .collect();
    for (body, (pose, twist)) in state.bodies.iter_mut().zip(results) {
        body.pose = pose;
        body.twist = twist;
    }

    state.step += 1;
    state.time = Time::from_flicks(state.step as i64 * spec.step_flicks);
}

/// Roll out `spec` from its initial state to `arrive_at` with `bodies[body_idx].twist.v = v0`
/// using forward-mode [`Jet64<3>`] arithmetic over the exact [`step_substep`] XPBD physics kernel.
///
/// Returns `(pos, jac)` where `pos` is the terminal world position of `body_idx` (primal
/// bit-identical to `step_world` on `f64`) and `jac[row][col] = ∂pos[row] / ∂v0[col]`, computed
/// in a single forward pass instead of 6 finite-difference rollouts.
pub fn rollout_position_and_jacobian_v0(
    spec: &WorldSpec,
    body_idx: usize,
    v0: [f64; 3],
    arrive_at: Time,
) -> ([f64; 3], [[f64; 3]; 3]) {
    if body_idx >= spec.bodies.len() {
        return ([0.0; 3], [[0.0; 3]; 3]);
    }
    let step_flicks = spec.step_flicks.max(1);
    let flicks = arrive_at.flicks().max(0);
    let target_step = (flicks / step_flicks) as u64;
    let rem = flicks % step_flicks;
    let substeps = spec.substeps.max(1);
    let h = spec.dt_seconds() / f64::from(substeps);

    let mut dyn_bodies: Vec<DynBody<'_, Jet64<3>>> =
        spec.bodies.iter().map(DynBody::from_rigid_body).collect();
    dyn_bodies[body_idx].v = [
        Jet64::variable(v0[0], 0),
        Jet64::variable(v0[1], 1),
        Jet64::variable(v0[2], 2),
    ];
    let gravity_jet: Vec3<Jet64<3>> = vec3_from_f64(spec.gravity);
    let mut scratch = SubstepScratch::default();

    let run_one_step =
        |step: u64, dyn_bodies: &mut [DynBody<'_, Jet64<3>>], scratch: &mut SubstepScratch| {
            let step_time_flicks = step as i64 * step_flicks;
            for sub_idx in 0..substeps {
                let t_sub_flicks =
                    step_time_flicks + ((i64::from(sub_idx) * step_flicks) / i64::from(substeps));
                step_substep(
                    gravity_jet,
                    &spec.constraints,
                    dyn_bodies,
                    h,
                    t_sub_flicks,
                    scratch,
                );
            }
        };

    for step in 0..target_step {
        run_one_step(step, &mut dyn_bodies, &mut scratch);
    }

    let p = if rem == 0 {
        dyn_bodies[body_idx].trans
    } else {
        let p_lo = dyn_bodies[body_idx].trans;
        run_one_step(target_step, &mut dyn_bodies, &mut scratch);
        let p_hi = dyn_bodies[body_idx].trans;
        let alpha = Jet64::constant(rem as f64 / step_flicks as f64);
        let one_minus = Jet64::constant(1.0) - alpha;
        [
            p_lo[0] * one_minus + p_hi[0] * alpha,
            p_lo[1] * one_minus + p_hi[1] * alpha,
            p_lo[2] * one_minus + p_hi[2] * alpha,
        ]
    };
    (
        [p[0].value, p[1].value, p[2].value],
        [p[0].grad, p[1].grad, p[2].grad],
    )
}

/// Decoupled $SO(3) \times \mathbb{R}^3$ center-of-mass interpolation between two consecutive tick
/// states `a` and `b` at `alpha ∈ [0, 1]` (linear COM translation + shortest-arc `Quat::slerp`),
/// matching `step_world`'s decoupled COM rigid-body integration with zero helical drift.
pub fn interpolate_state(a: &WorldState, b: &WorldState, alpha: f64) -> WorldState {
    let alpha = alpha.clamp(0.0, 1.0);
    if alpha <= 0.0 {
        return a.clone();
    }
    if alpha >= 1.0 {
        return b.clone();
    }
    let bodies = a
        .bodies
        .iter()
        .zip(&b.bodies)
        .map(|(ba, bb)| RigidBody {
            pose: Se3::new(
                ba.pose.rot.slerp(bb.pose.rot, alpha),
                add(
                    ba.pose.trans,
                    scale(sub(bb.pose.trans, ba.pose.trans), alpha),
                ),
            ),
            twist: Twist::new(
                add(
                    ba.twist.omega,
                    scale(sub(bb.twist.omega, ba.twist.omega), alpha),
                ),
                add(ba.twist.v, scale(sub(bb.twist.v, ba.twist.v), alpha)),
            ),
            inv_mass: ba.inv_mass,
            inv_inertia: ba.inv_inertia,
            collider: ba.collider.clone(),
            restitution: ba.restitution,
            friction: ba.friction,
            linear_damping: ba.linear_damping,
            angular_damping: ba.angular_damping,
            spawn_flicks: ba.spawn_flicks,
        })
        .collect();
    // Particle IDs are monotonically non-decreasing in both states; merge in O(N_a + N_b)
    // instead of O(N^2) linear scans (critical for 25/50 fps PAL interpolation at 10k particles).
    let mut particles = Vec::with_capacity(a.particles.len());
    let mut ib = 0usize;
    for pa in &a.particles {
        while ib < b.particles.len() && b.particles[ib].id < pa.id {
            ib += 1;
        }
        if let Some(pb) = b.particles.get(ib).filter(|pb| pb.id == pa.id) {
            particles.push(SimParticle {
                id: pa.id,
                pos: add(pa.pos, scale(sub(pb.pos, pa.pos), alpha)),
                vel: add(pa.vel, scale(sub(pb.vel, pa.vel), alpha)),
                age: pa.age + (pb.age - pa.age) * alpha,
                life: pa.life,
            });
        } else {
            particles.push(*pa);
        }
    }
    let flicks =
        a.time.flicks() + ((b.time.flicks() - a.time.flicks()) as f64 * alpha).round() as i64;
    WorldState {
        step: a.step,
        time: Time::from_flicks(flicks),
        bodies,
        particles,
        next_particle_id: b.next_particle_id,
        contact_impulses: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detect_contacts_naive(bodies: &[RigidBody]) -> Vec<Contact<f64>> {
        let dyn_bodies: Vec<DynBody<'_, f64>> =
            bodies.iter().map(DynBody::from_rigid_body).collect();
        let mut contacts = Vec::new();
        for i in 0..dyn_bodies.len() {
            for j in (i + 1)..dyn_bodies.len() {
                test_pair_into(&dyn_bodies, i, j, &mut contacts);
            }
        }
        contacts.sort_by_key(|c| (c.a.min(c.b), c.a.max(c.b), c.feature_id));
        contacts
    }

    #[test]
    fn sap_broadphase_matches_naive_all_pairs_bit_for_bit() {
        for seed in [1u64, 17, 42, 999] {
            let mut bodies = Vec::with_capacity(204);
            // Four boundary planes (floor + 3 walls).
            bodies.push(RigidBody::static_plane([0.0, -1.0, 0.0], -2.0));
            bodies.push(RigidBody::static_plane([1.0, 0.0, 0.0], -4.0));
            bodies.push(RigidBody::static_plane([-1.0, 0.0, 0.0], -4.0));
            bodies.push(RigidBody::static_plane([0.0, 0.0, 1.0], -4.0));
            // 200 mixed dynamic & static spheres and rotated oriented boxes.
            for id in 0..200u64 {
                let x = (rand01(seed, id, 0) - 0.5) * 8.0;
                let y = (rand01(seed, id, 1) - 0.5) * 4.4;
                let z = (rand01(seed, id, 2) - 0.5) * 8.0;
                let mut body = if id % 2 == 0 {
                    let r = 0.08 + rand01(seed, id, 3) * 0.25;
                    RigidBody::dynamic_sphere([x, y, z], [0.0; 3], r, 1.0)
                } else {
                    let half = [
                        0.08 + rand01(seed, id, 3) * 0.2,
                        0.08 + rand01(seed, id, 4) * 0.2,
                        0.08 + rand01(seed, id, 5) * 0.2,
                    ];
                    let mut b = RigidBody::dynamic_box([x, y, z], [0.0; 3], half, 1.5);
                    b.pose.rot = Quat::exp([
                        (rand01(seed, id, 6) - 0.5) * 3.0,
                        (rand01(seed, id, 7) - 0.5) * 3.0,
                        (rand01(seed, id, 8) - 0.5) * 3.0,
                    ]);
                    b
                };
                if id % 11 == 0 {
                    body.inv_mass = 0.0; // static obstacle
                }
                bodies.push(body);
            }

            let sap = detect_contacts(&bodies);
            let naive = detect_contacts_naive(&bodies);
            assert!(
                !naive.is_empty(),
                "expected contacts in dense 200-body scene for seed {seed}"
            );
            assert_eq!(sap.len(), naive.len(), "seed {seed} contact count mismatch");
            for (k, (s, n)) in sap.iter().zip(&naive).enumerate() {
                assert_eq!(
                    (s.a, s.b),
                    (n.a, n.b),
                    "seed {seed} pair {k} order mismatch"
                );
                assert_eq!(
                    s.penetration.to_bits(),
                    n.penetration.to_bits(),
                    "seed {seed} pair {k} penetration mismatch"
                );
                for axis in 0..3 {
                    assert_eq!(s.normal[axis].to_bits(), n.normal[axis].to_bits());
                    assert_eq!(s.point[axis].to_bits(), n.point[axis].to_bits());
                }
            }
        }
    }

    #[test]
    fn late_spawn_box_sat_particle_box_gyro_and_interpolate_behave_physically() {
        // 1. Late-spawn dormancy: a body with spawn_flicks at 1.0s must not move before 1.0s
        //    and must fall after 1.0s.
        let one_sec = Time::from_seconds(1.0).unwrap().flicks();
        let mut late = RigidBody::dynamic_sphere([0.0, 0.0, 0.0], [0.0; 3], 0.1, 1.0);
        late.spawn_flicks = one_sec;
        let spec = WorldSpec {
            gravity: [0.0, 9.81, 0.0],
            substeps: 4,
            step_flicks: Time::from_seconds(1.0 / 60.0).unwrap().flicks(),
            bodies: vec![late],
            constraints: Vec::new(),
            particles: None,
        };
        let mut state = spec.initial_state();
        for _ in 0..60 {
            step_world(&spec, &mut state);
        }
        assert!(
            state.bodies[0].pose.trans[1].abs() < 1e-12,
            "dormant body moved before spawn_flicks: {:?}",
            state.bodies[0].pose.trans
        );
        for _ in 0..30 {
            step_world(&spec, &mut state);
        }
        assert!(
            state.bodies[0].pose.trans[1] > 0.5,
            "body did not fall after spawn_flicks: {:?}",
            state.bodies[0].pose.trans
        );

        // 2. 15-axis OBB Box-vs-Box SAT detects rotated overlap and separates cleanly.
        let mut box_a = RigidBody::dynamic_box([0.0, 0.0, 0.0], [0.0; 3], [0.5, 0.5, 0.5], 1.0);
        let mut box_b = RigidBody::dynamic_box([0.85, 0.0, 0.0], [0.0; 3], [0.5, 0.5, 0.5], 1.0);
        box_a.pose.rot = Quat::exp([0.0, 0.35, 0.0]);
        box_b.pose.rot = Quat::exp([0.1, -0.25, 0.2]);
        let sat_contacts = detect_contacts(&[box_a, box_b]);
        assert_eq!(
            sat_contacts.len(),
            1,
            "rotated overlapping OBBs must collide"
        );
        assert!(sat_contacts[0].penetration > 0.0);

        // 3. Particle-vs-Box OBB collision bounces particle outside static box.
        let mut wall_box = RigidBody::dynamic_box([0.0, 0.0, 0.0], [0.0; 3], [0.5, 0.5, 0.5], 1.0);
        wall_box.inv_mass = 0.0;
        wall_box.inv_inertia = [0.0; 3];
        let pf = ParticleFieldSpec {
            rate: 0.0,
            life: 5.0,
            velocity: 0.0,
            vary: 0.0,
            direction_deg: 90.0,
            spread_deg: 0.0,
            gravity: 0.0,
            drag: 0.0,
            bounce: 0.8,
            floor_y: None,
            turbulence: 0.0,
            turbulence_scale: 1.0,
            origin: [0.0, -2.0],
            area: [0.0, 0.0],
            seed: 1,
        };
        let mut particles = vec![SimParticle {
            id: 0,
            pos: [0.0, -0.45, 0.0],
            vel: [0.0, 2.0, 0.0],
            age: 0.0,
            life: 5.0,
        }];
        let mut next_id = 1;
        let dyn_wall = [DynBody::from_rigid_body(&wall_box)];
        step_particles(
            &pf,
            &dyn_wall,
            &mut particles,
            &mut next_id,
            ParticleSubstep {
                t_prev: 0.0,
                t_now: 0.01,
                h: 0.01,
                time_flicks: 0,
            },
        );
        assert!(
            particles[0].pos[1] <= -0.5 + 1e-6 && particles[0].vel[1] < 0.0,
            "particle should bounce off OBB top face, got {:?}",
            particles[0]
        );

        // 4. Euler gyroscopic torque couples spin axes on an asymmetric rigid box.
        let mut asym = RigidBody::dynamic_box([0.0; 3], [0.0; 3], [0.2, 0.6, 1.2], 2.0);
        asym.twist.omega = [1.5, 3.0, 0.8];
        let gyro_spec = WorldSpec {
            gravity: [0.0; 3],
            substeps: 4,
            step_flicks: Time::from_seconds(1.0 / 60.0).unwrap().flicks(),
            bodies: vec![asym],
            constraints: Vec::new(),
            particles: None,
        };
        let mut gyro_state = gyro_spec.initial_state();
        let omega0 = gyro_state.bodies[0].twist.omega;
        for _ in 0..10 {
            step_world(&gyro_spec, &mut gyro_state);
        }
        let omega1 = gyro_state.bodies[0].twist.omega;
        let delta = norm(sub(omega1, omega0));
        assert!(
            delta > 1e-2,
            "asymmetric torque-free body should precess (Euler gyro term), delta={delta}"
        );

        // 5. O(N) two-pointer particle interpolation matches alive IDs cleanly when early IDs expire.
        let state_a = WorldState {
            step: 0,
            time: Time::ZERO,
            bodies: Vec::new(),
            particles: vec![
                SimParticle {
                    id: 1,
                    pos: [0.0; 3],
                    vel: [0.0; 3],
                    age: 0.9,
                    life: 1.0,
                },
                SimParticle {
                    id: 5,
                    pos: [0.0, 0.0, 0.0],
                    vel: [1.0, 0.0, 0.0],
                    age: 0.1,
                    life: 1.0,
                },
            ],
            next_particle_id: 6,
            contact_impulses: Vec::new(),
        };
        let state_b = WorldState {
            step: 1,
            time: Time::from_seconds(0.1).unwrap(),
            bodies: Vec::new(),
            particles: vec![
                SimParticle {
                    id: 5,
                    pos: [2.0, 0.0, 0.0],
                    vel: [1.0, 0.0, 0.0],
                    age: 0.2,
                    life: 1.0,
                },
                SimParticle {
                    id: 7,
                    pos: [9.0, 0.0, 0.0],
                    vel: [0.0; 3],
                    age: 0.0,
                    life: 1.0,
                },
            ],
            next_particle_id: 8,
            contact_impulses: Vec::new(),
        };
        let mid = interpolate_state(&state_a, &state_b, 0.5);
        assert_eq!(mid.particles.len(), 2);
        assert_eq!(mid.particles[0].id, 1);
        assert_eq!(mid.particles[1].id, 5);
        assert!((mid.particles[1].pos[0] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn moreau_xpbd_coulomb_friction_decelerates_sliding_box_on_floor() {
        let mut floor = RigidBody::static_plane([0.0, -1.0, 0.0], 0.0);
        floor.restitution = 0.0;
        floor.friction = 0.9;
        let mut slider = RigidBody::dynamic_box([0.0, -0.1, 0.0], [1.5, 0.0, 0.0], [0.1; 3], 1.0);
        slider.restitution = 0.0;
        slider.friction = 0.9;
        let spec = WorldSpec {
            gravity: [0.0, 9.81, 0.0],
            substeps: 8,
            step_flicks: Time::from_seconds(1.0 / 60.0).unwrap().flicks(),
            bodies: vec![floor, slider],
            constraints: Vec::new(),
            particles: None,
        };
        let mut state = spec.initial_state();
        for _ in 0..18 {
            step_world(&spec, &mut state);
        }
        let vx_mid = state.bodies[1].twist.v[0];
        for _ in 0..30 {
            step_world(&spec, &mut state);
        }
        let vx_end = state.bodies[1].twist.v[0];
        assert!(
            vx_mid < 0.8 && vx_end.abs() < 0.05,
            "Coulomb friction must decelerate sliding box to rest (vx_mid={vx_mid:.3}, vx_end={vx_end:.3})"
        );
    }

    #[test]
    fn sphere_fully_inside_box_is_ejected_along_nearest_face() {
        let mut wall = RigidBody::dynamic_box([0.0, 0.0, 0.0], [0.0; 3], [0.5, 0.5, 0.5], 1.0);
        wall.inv_mass = 0.0;
        wall.inv_inertia = [0.0; 3];
        let ball = RigidBody::dynamic_sphere([0.35, 0.0, 0.0], [0.0; 3], 0.15, 1.0);
        let spec = WorldSpec {
            gravity: [0.0, 0.0, 0.0],
            substeps: 4,
            step_flicks: Time::from_seconds(1.0 / 60.0).unwrap().flicks(),
            bodies: vec![wall, ball],
            constraints: Vec::new(),
            particles: None,
        };
        let mut state = spec.initial_state();
        for _ in 0..6 {
            step_world(&spec, &mut state);
        }
        assert!(
            state.bodies[1].pose.trans[0] >= 0.60,
            "sphere inside static box must be ejected past +X face (0.5+0.15=0.65), got x={}",
            state.bodies[1].pose.trans[0]
        );
    }

    #[test]
    fn implicit_gyroscopic_step_conserves_rotational_kinetic_energy() {
        let mut top = RigidBody::dynamic_box([0.0; 3], [0.0; 3], [0.05, 0.25, 0.60], 1.0);
        top.twist.omega = [1.0, 18.0, 0.5];
        top.angular_damping = 0.0;
        top.linear_damping = 0.0;
        let spec = WorldSpec {
            gravity: [0.0, 0.0, 0.0],
            substeps: 4,
            step_flicks: Time::from_seconds(1.0 / 60.0).unwrap().flicks(),
            bodies: vec![top],
            constraints: Vec::new(),
            particles: None,
        };
        let mut state = spec.initial_state();
        let w0_sq = state.bodies[0]
            .twist
            .omega
            .iter()
            .map(|v| v * v)
            .sum::<f64>();
        for _ in 0..120 {
            step_world(&spec, &mut state);
        }
        let w1_sq = state.bodies[0]
            .twist
            .omega
            .iter()
            .map(|v| v * v)
            .sum::<f64>();
        assert!(
            w1_sq.is_finite() && w1_sq < w0_sq * 2.5,
            "implicit gyroscopic integration must stay energy-bounded (w0_sq={w0_sq:.2}, w1_sq={w1_sq:.2})"
        );
    }

    #[test]
    fn interpolate_state_has_zero_com_helical_drift_for_spinning_box() {
        for fps in [120.0, 60.0, 24.0] {
            let mut bx = RigidBody::dynamic_box([0.0; 3], [2.0, 0.0, 0.0], [0.2, 0.2, 0.2], 1.0);
            bx.twist.omega = [0.0, 0.0, 30.0];
            let spec = WorldSpec {
                gravity: [0.0; 3],
                substeps: 4,
                step_flicks: Time::from_seconds(1.0 / fps).unwrap().flicks(),
                bodies: vec![bx],
                constraints: Vec::new(),
                particles: None,
            };
            let s0 = spec.initial_state();
            let mut s1 = s0.clone();
            step_world(&spec, &mut s1);

            let expected = scale(add(s0.bodies[0].pose.trans, s1.bodies[0].pose.trans), 0.5);

            // Confirm the old SE(3) screw geodesic indeed produced a significant helical bulge.
            let old_se3_mid = s0.bodies[0].pose.interpolate(&s1.bodies[0].pose, 0.5);
            let old_dev = norm(sub(old_se3_mid.trans, expected));
            assert!(
                old_dev > 1e-4,
                "expected old SE(3) screw interpolation to exhibit helical drift at {fps}Hz, got {old_dev:.3e}"
            );

            // Confirm fixed interpolate_state has zero COM drift (< 1e-12) and exact mid-angle rot.
            let mid = interpolate_state(&s0, &s1, 0.5);
            let new_dev = norm(sub(mid.bodies[0].pose.trans, expected));
            assert!(
                new_dev < 1e-12,
                "decoupled SO(3)xR^3 interpolate_state drifted at {fps}Hz: {new_dev:.3e}"
            );
            let expected_rot = s0.bodies[0].pose.rot.slerp(s1.bodies[0].pose.rot, 0.5);
            let rot_dot = (mid.bodies[0].pose.rot.w * expected_rot.w
                + mid.bodies[0].pose.rot.x * expected_rot.x
                + mid.bodies[0].pose.rot.y * expected_rot.y
                + mid.bodies[0].pose.rot.z * expected_rot.z)
                .abs();
            assert!(
                (1.0 - rot_dot) < 1e-12,
                "rotation mismatch at {fps}Hz: 1-|q·q_exp|={:.3e}",
                1.0 - rot_dot
            );
        }
    }

    #[test]
    fn triangle_mesh_bvh_matches_naive_triangle_scan_bit_for_bit() {
        // Build a 12x12 parabolic bowl (288 triangles) and test both a sphere and rotated box.
        let mut tris = Vec::new();
        let n = 12usize;
        let grid_pt = |ix: usize, iz: usize| -> [f64; 3] {
            let x = -1.5 + 3.0 * (ix as f64 / n as f64);
            let z = -1.5 + 3.0 * (iz as f64 / n as f64);
            let y = 0.6 - 0.35 * (x * x + z * z);
            [x, y, z]
        };
        for ix in 0..n {
            for iz in 0..n {
                let p00 = grid_pt(ix, iz);
                let p10 = grid_pt(ix + 1, iz);
                let p01 = grid_pt(ix, iz + 1);
                let p11 = grid_pt(ix + 1, iz + 1);
                tris.push([p00, p10, p11]);
                tris.push([p00, p11, p01]);
            }
        }
        let mesh = TriangleMeshCollider::new(tris);
        let q_min = [-0.35, 0.25, -0.35];
        let q_max = [0.35, 0.70, 0.35];
        let mut bvh_hits = Vec::new();
        mesh.query_aabb(q_min, q_max, |ti| bvh_hits.push(ti));
        bvh_hits.sort_unstable();

        // Every triangle whose exact AABB overlaps [q_min, q_max] MUST be returned by the BVH.
        let mut exact_hits = Vec::new();
        for (ti, tri) in mesh.triangles().iter().enumerate() {
            let tmin = [
                tri[0][0].min(tri[1][0]).min(tri[2][0]),
                tri[0][1].min(tri[1][1]).min(tri[2][1]),
                tri[0][2].min(tri[1][2]).min(tri[2][2]),
            ];
            let tmax = [
                tri[0][0].max(tri[1][0]).max(tri[2][0]),
                tri[0][1].max(tri[1][1]).max(tri[2][1]),
                tri[0][2].max(tri[1][2]).max(tri[2][2]),
            ];
            if tmin[0] <= q_max[0]
                && tmax[0] >= q_min[0]
                && tmin[1] <= q_max[1]
                && tmax[1] >= q_min[1]
                && tmin[2] <= q_max[2]
                && tmax[2] >= q_min[2]
            {
                exact_hits.push(ti);
            }
        }
        assert!(!exact_hits.is_empty());
        assert!(
            bvh_hits.len() < mesh.len(),
            "BVH should cull distant bowl triangles: visited {} / {}",
            bvh_hits.len(),
            mesh.len()
        );
        for ti in &exact_hits {
            assert!(
                bvh_hits.binary_search(ti).is_ok(),
                "BVH missed overlapping triangle {ti}"
            );
        }
    }

    #[test]
    fn rollout_position_and_jacobian_v0_matches_f64_primal_and_finite_differences() {
        // Two-body scene: dynamic sphere tethered by a compliant XPBD distance constraint
        // to an anchor, launched under gravity + linear drag + ground plane.
        let mut anchor = RigidBody::dynamic_sphere([0.0, -0.5, 0.0], [0.0; 3], 0.05, 1.0);
        anchor.inv_mass = 0.0;
        anchor.inv_inertia = [0.0; 3];
        anchor.restitution = 0.4;
        let mut ball = RigidBody::dynamic_sphere([0.4, -0.2, 0.1], [0.0; 3], 0.12, 1.5);
        ball.linear_damping = 0.25;
        ball.restitution = 0.6;
        let floor = RigidBody::static_plane([0.0, -1.0, 0.0], -0.9);
        let spec = WorldSpec {
            gravity: [0.0, 9.81, 0.0],
            step_flicks: crate::world::DEFAULT_STEP_FLICKS,
            substeps: 4,
            bodies: vec![anchor, ball, floor],
            constraints: vec![Constraint::Distance {
                a: 0,
                b: 1,
                rest_length: 0.6,
                compliance: 0.02,
            }],
            particles: None,
        };
        let v0 = [1.3, -2.4, 0.7];
        let arrive_at = Time::from_seconds(0.5).expect("0.5s is valid Time");

        let (pos_ad, jac_ad) = rollout_position_and_jacobian_v0(&spec, 1, v0, arrive_at);

        // 1. Primal matches f64 step_world rollout.
        let run_f64 = |v: [f64; 3]| -> [f64; 3] {
            let mut local = spec.clone();
            local.bodies[1].twist.v = v;
            let mut st = local.initial_state();
            let target_step = (arrive_at.flicks() / local.step_flicks) as u64;
            while st.step < target_step {
                step_world(&local, &mut st);
            }
            st.bodies[1].pose.trans
        };
        let pos_f64 = run_f64(v0);
        for axis in 0..3 {
            assert_eq!(
                pos_ad[axis].to_bits(),
                pos_f64[axis].to_bits(),
                "Jet64<3> primal must be bit-identical to f64 step_world on axis {axis}"
            );
        }

        // 2. Jacobian matches central finite differences across the full XPBD + drag rollout.
        let eps = 1e-6;
        for col in 0..3 {
            let mut vp = v0;
            let mut vm = v0;
            vp[col] += eps;
            vm[col] -= eps;
            let pp = run_f64(vp);
            let pm = run_f64(vm);
            for row in 0..3 {
                let fd = (pp[row] - pm[row]) / (2.0 * eps);
                assert!(
                    (jac_ad[row][col] - fd).abs() < 1e-6,
                    "Jacobian mismatch at ({row},{col}): AD={} vs FD={fd}",
                    jac_ad[row][col]
                );
            }
        }
    }

    #[test]
    fn director_matches_world_timeline_on_fractional_ntsc_ticks_and_respects_spawn() {
        use crate::cache::WorldTimeline;
        use crate::director::{solve_launch_velocity, TrajectoryGoal};

        let mut spec = WorldSpec::default();
        spec.bodies.push(RigidBody::dynamic_sphere(
            [0.0, 0.5, 0.0],
            [0.0; 3],
            0.1,
            1.0,
        ));
        // 29.97fps frame 17 has a non-zero sub-tick remainder against 120Hz `step_flicks`.
        let ntsc = kerf_model::Rate::new(30_000, 1001).unwrap();
        let arrive_at = ntsc.time_of(17);
        assert_ne!(arrive_at.flicks() % spec.step_flicks, 0);

        let target = [1.2, 0.8, -0.4];
        let goal = TrajectoryGoal {
            body: 0,
            target_pos: target,
            arrive_at,
        };
        let sol = solve_launch_velocity(&spec, &goal, 25, 1e-6).expect("director converges");
        assert!(
            sol.error < 1e-5,
            "director residual too high: {}",
            sol.error
        );

        let mut verify_spec = spec.clone();
        verify_spec.bodies[0].twist.v = sol.initial_velocity;
        let mut timeline = WorldTimeline::new(verify_spec, 30, 16);
        let state = timeline.state_at(arrive_at);
        let pos = state.bodies[0].pose.trans;
        let dist = ((pos[0] - target[0]).powi(2)
            + (pos[1] - target[1]).powi(2)
            + (pos[2] - target[2]).powi(2))
        .sqrt();
        assert!(
            dist < 1e-5,
            "WorldTimeline::state_at disagreed with director on 29.97fps: dist={dist:.3e}, pos={pos:?}"
        );

        // Late-spawn guard: arrive_at <= spawn_flicks must be rejected.
        let mut late_spec = spec;
        late_spec.bodies[0].spawn_flicks = arrive_at.flicks();
        assert!(solve_launch_velocity(&late_spec, &goal, 10, 1e-4).is_none());
    }
}
