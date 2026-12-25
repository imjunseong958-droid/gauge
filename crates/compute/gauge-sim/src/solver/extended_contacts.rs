//! Extended rigid-body collision detection (`ConvexHull` GJK+EPA, `Compound`, `SignedDistanceField`)
//! and Conservative-Advancement Rigid Body Continuous Collision Detection (CCD).

use super::{
    add, apply_point, closest_point_on_triangle, cross, dot, inverse_apply_point, scale, scale_f64,
    sub, test_dyn_pair_into, val3, vec3_from_f64, BodyAabb, Contact, DynBody, QuatS,
};
use crate::fracture::{compute_convex_aabb, gjk_epa_convex};
use crate::world::{Collider, SimParticle};
use gauge_geom::dual::SimScalar;
use gauge_geom::lie::Se3;
use gauge_geom::vdb::SparseSdf;

/// Maximum nesting depth when recursively expanding `Collider::Compound`.
pub(super) const MAX_COMPOUND_DEPTH: usize = 4;

/// Compute world-space AABB for extended collider variants (`ConvexHull`, `Compound`,
/// `SignedDistanceField`).
pub(super) fn extended_finite_aabb<S: SimScalar>(
    index: usize,
    body: &DynBody<'_, S>,
    depth: usize,
) -> Option<BodyAabb> {
    let pose = Se3::new(body.rot.to_quat(), val3(body.trans));
    match body.collider {
        Collider::ConvexHull {
            vertices,
            bounding_radius,
        } => {
            let (min, max) = compute_convex_aabb(pose, vertices, *bounding_radius, 0.0);
            Some(BodyAabb { index, min, max })
        }
        Collider::SignedDistanceField(sdf) => {
            let (lo, hi) = sdf.world_bounds()?;
            Some(obb_aabb(index, pose, lo, hi))
        }
        Collider::Compound(parts) => {
            if depth >= MAX_COMPOUND_DEPTH || parts.is_empty() {
                return None;
            }
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            let mut any = false;
            for (local_se3, child_col) in parts.iter() {
                let child = child_dyn_body(body, *local_se3, child_col);
                if let Some(sub_aabb) = super::finite_aabb_depth(index, &child, depth + 1) {
                    any = true;
                    for k in 0..3 {
                        lo[k] = lo[k].min(sub_aabb.min[k]);
                        hi[k] = hi[k].max(sub_aabb.max[k]);
                    }
                }
            }
            any.then_some(BodyAabb {
                index,
                min: lo,
                max: hi,
            })
        }
        Collider::Capsule { radius, length } => {
            let r = radius.max(1e-5);
            let hz = 0.5 * length.max(0.0) + r;
            Some(obb_aabb(index, pose, [-r, -r, -hz], [r, r, hz]))
        }
        Collider::Cup {
            outer_radius,
            height,
            ..
        } => {
            let ro = outer_radius.max(1e-4);
            let h = height.max(1e-4);
            Some(obb_aabb(index, pose, [-ro, 0.0, -ro], [ro, h, ro]))
        }
        _ => None,
    }
}

#[inline]
fn obb_aabb(index: usize, pose: Se3, lo: [f64; 3], hi: [f64; 3]) -> BodyAabb {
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
    let rc = pose.rot.rotate_vec(local_c);
    let wc = [
        rc[0] + pose.trans[0],
        rc[1] + pose.trans[1],
        rc[2] + pose.trans[2],
    ];
    let [ax, ay, az] = pose.rot.to_basis();
    let ex = [0, 1, 2]
        .map(|k| ax[k].abs() * local_h[0] + ay[k].abs() * local_h[1] + az[k].abs() * local_h[2]);
    BodyAabb {
        index,
        min: [wc[0] - ex[0], wc[1] - ex[1], wc[2] - ex[2]],
        max: [wc[0] + ex[0], wc[1] + ex[1], wc[2] + ex[2]],
    }
}

#[inline]
pub(super) fn child_dyn_body<'a, S: SimScalar>(
    parent: &DynBody<'a, S>,
    local_se3: Se3,
    child_col: &'a Collider,
) -> DynBody<'a, S> {
    let trans = apply_point(parent.trans, parent.rot, vec3_from_f64(local_se3.trans));
    let rot = parent.rot.mul(QuatS::from_quat(local_se3.rot)).normalized();
    DynBody {
        trans,
        rot,
        v: parent.v,
        omega: parent.omega,
        inv_mass: parent.inv_mass,
        inv_inertia: parent.inv_inertia,
        collider: child_col,
        restitution: parent.restitution,
        friction: parent.friction,
        linear_damping: parent.linear_damping,
        angular_damping: parent.angular_damping,
        spawn_flicks: parent.spawn_flicks,
    }
}

#[inline]
fn box_corners(h: [f64; 3]) -> [[f64; 3]; 8] {
    [
        [-h[0], -h[1], -h[2]],
        [h[0], -h[1], -h[2]],
        [-h[0], h[1], -h[2]],
        [h[0], h[1], -h[2]],
        [-h[0], -h[1], h[2]],
        [h[0], -h[1], h[2]],
        [-h[0], h[1], h[2]],
        [h[0], h[1], h[2]],
    ]
}

#[inline]
fn unit_or_fallback(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if l2 > 1e-20 && l2.is_finite() {
        let inv = 1.0 / l2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

/// Exact narrowphase dispatch for pairs involving `ConvexHull`, `Compound`, or
/// `SignedDistanceField`.
pub(super) fn test_extended_pair_into<S: SimScalar>(
    a: &DynBody<'_, S>,
    i: usize,
    b: &DynBody<'_, S>,
    j: usize,
    depth: usize,
    out: &mut Vec<Contact<S>>,
) {
    if depth >= MAX_COMPOUND_DEPTH {
        return;
    }

    // 1. Expand Compound hierarchies first while preserving parent body indices `i`, `j`.
    if let Collider::Compound(parts_a) = a.collider {
        for (local_se3, child_col) in parts_a.iter() {
            let ca = child_dyn_body(a, *local_se3, child_col);
            test_dyn_pair_into(&ca, i, b, j, depth + 1, out);
        }
        return;
    }
    if let Collider::Compound(parts_b) = b.collider {
        for (local_se3, child_col) in parts_b.iter() {
            let cb = child_dyn_body(b, *local_se3, child_col);
            test_dyn_pair_into(a, i, &cb, j, depth + 1, out);
        }
        return;
    }

    // 2. SignedDistanceField contacts (symmetric).
    if let Collider::SignedDistanceField(sdf) = b.collider {
        body_vs_sdf(a, i, b, j, sdf, out);
        return;
    }
    if let Collider::SignedDistanceField(sdf) = a.collider {
        body_vs_sdf(b, j, a, i, sdf, out);
        return;
    }

    // 2b. Analytic hollow Cup contacts (symmetric, exact cup_sdf + ring-vs-plane).
    if let Collider::Cup {
        outer_radius,
        inner_radius,
        height,
        bottom_thickness,
    } = *b.collider
    {
        body_vs_cup(
            a,
            i,
            b,
            j,
            (outer_radius, inner_radius, height, bottom_thickness),
            out,
        );
        return;
    }
    if let Collider::Cup {
        outer_radius,
        inner_radius,
        height,
        bottom_thickness,
    } = *a.collider
    {
        body_vs_cup(
            b,
            j,
            a,
            i,
            (outer_radius, inner_radius, height, bottom_thickness),
            out,
        );
        return;
    }

    // 2c. Exact Capsule contacts (segment along local +Z swept by radius).
    if let Collider::Capsule { radius, length } = *a.collider {
        capsule_vs_body(a, i, radius, length, b, j, out);
        return;
    }
    if let Collider::Capsule { radius, length } = *b.collider {
        capsule_vs_body(b, j, radius, length, a, i, out);
        return;
    }

    // 3. ConvexHull contacts (reusing exact 3D GJK+EPA from `fracture::narrowphase`).
    match (a.collider, b.collider) {
        (Collider::ConvexHull { vertices, .. }, Collider::Plane { normal, offset }) => {
            convex_vs_plane(a, i, vertices, j, *normal, *offset, out);
        }
        (Collider::Plane { normal, offset }, Collider::ConvexHull { vertices, .. }) => {
            convex_vs_plane(b, j, vertices, i, *normal, *offset, out);
        }
        (Collider::ConvexHull { vertices: va, .. }, Collider::ConvexHull { vertices: vb, .. }) => {
            convex_vs_convex_gjk(a, i, va, b, j, vb, out);
        }
        (Collider::ConvexHull { vertices, .. }, Collider::Box { half_extents }) => {
            let corners = box_corners(*half_extents);
            convex_vs_convex_gjk(a, i, vertices, b, j, &corners, out);
        }
        (Collider::Box { half_extents }, Collider::ConvexHull { vertices, .. }) => {
            let corners = box_corners(*half_extents);
            convex_vs_convex_gjk(b, j, vertices, a, i, &corners, out);
        }
        (Collider::Sphere { radius }, Collider::ConvexHull { vertices, .. }) => {
            sphere_vs_convex(a, i, *radius, b, j, vertices, out);
        }
        (Collider::ConvexHull { vertices, .. }, Collider::Sphere { radius }) => {
            sphere_vs_convex(b, j, *radius, a, i, vertices, out);
        }
        (Collider::ConvexHull { .. }, Collider::TriangleMesh(mesh)) => {
            convex_vs_mesh(a, i, b, j, mesh, out);
        }
        (Collider::TriangleMesh(mesh), Collider::ConvexHull { .. }) => {
            convex_vs_mesh(b, j, a, i, mesh, out);
        }
        _ => {}
    }
}

fn convex_vs_plane<S: SimScalar>(
    hull: &DynBody<'_, S>,
    hull_idx: usize,
    vertices: &[[f64; 3]],
    plane_idx: usize,
    normal: [f64; 3],
    offset: f64,
    out: &mut Vec<Contact<S>>,
) {
    if vertices.is_empty() {
        return;
    }
    let n = vec3_from_f64(normal);
    let off = S::from_f64(offset);
    let mut best_dist = S::from_f64(f64::INFINITY);
    let mut world_pts = Vec::with_capacity(vertices.len());
    let mut dists = Vec::with_capacity(vertices.len());
    for &lv in vertices {
        let wp = apply_point(hull.trans, hull.rot, vec3_from_f64(lv));
        let d = dot(wp, n) - off;
        if d.val() < best_dist.val() {
            best_dist = d;
        }
        world_pts.push(wp);
        dists.push(d);
    }
    if best_dist.val() >= 0.0 {
        return;
    }
    // Average all vertices within a tight support band of the deepest penetration for stable
    // flat-face resting (matching `box_support_depth`).
    let band = 1e-4;
    let mut sum = [S::ZERO; 3];
    let mut count = 0.0;
    for (wp, d) in world_pts.iter().zip(dists.iter()) {
        if d.val() <= best_dist.val() + band {
            sum = add(sum, *wp);
            count += 1.0;
        }
    }
    let point = if count > 0.0 {
        scale_f64(sum, 1.0 / count)
    } else {
        hull.trans
    };
    out.push(Contact {
        a: hull_idx,
        b: plane_idx,
        normal: n,
        penetration: -best_dist,
        point,
        feature_id: 0,
    });
}

fn convex_vs_convex_gjk<S: SimScalar>(
    a: &DynBody<'_, S>,
    i: usize,
    va: &[[f64; 3]],
    b: &DynBody<'_, S>,
    j: usize,
    vb: &[[f64; 3]],
    out: &mut Vec<Contact<S>>,
) {
    let pose_a = Se3::new(a.rot.to_quat(), val3(a.trans));
    let pose_b = Se3::new(b.rot.to_quat(), val3(b.trans));
    let Some(cc) = gjk_epa_convex(pose_a, va, pose_b, vb) else {
        return;
    };
    if cc.depth <= 0.0 || !cc.depth.is_finite() {
        return;
    }
    // `gjk_epa_convex` returns `normal` pointing A -> B; `solver::Contact` requires B -> A.
    let n = [-cc.normal[0], -cc.normal[1], -cc.normal[2]];
    let mid = [
        0.5 * (cc.point_a[0] + cc.point_b[0]),
        0.5 * (cc.point_a[1] + cc.point_b[1]),
        0.5 * (cc.point_a[2] + cc.point_b[2]),
    ];
    let contact_pt = convex_overlap_patch_centroid(pose_a, va, pose_b, vb, n, mid);
    out.push(Contact {
        a: i,
        b: j,
        normal: vec3_from_f64(n),
        penetration: S::from_f64(cc.depth),
        point: vec3_from_f64(contact_pt),
        feature_id: 0,
    });
}

/// For face-on-face or face-on-edge convex hull contacts, place the contact point at the
/// centroid of the overlapping supporting vertex projections along the contact tangent plane so
/// stacked convex hulls do not experience arbitrary corner-witness tipping torque.
fn convex_overlap_patch_centroid(
    pose_a: Se3,
    va: &[[f64; 3]],
    pose_b: Se3,
    vb: &[[f64; 3]],
    n_b_to_a: [f64; 3],
    fallback: [f64; 3],
) -> [f64; 3] {
    let seed = if n_b_to_a[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t1 = unit_or_fallback(cross(n_b_to_a, seed), [0.0, 0.0, 1.0]);
    let t2 = cross(n_b_to_a, t1);
    let band = 2e-3;

    let patch_bounds =
        |pose: Se3, verts: &[[f64; 3]], dir: [f64; 3]| -> (usize, f64, f64, f64, f64, f64) {
            let mut best = f64::NEG_INFINITY;
            let mut wpts = Vec::with_capacity(verts.len());
            let mut projs = Vec::with_capacity(verts.len());
            for &lv in verts {
                let wp = pose.apply_point(lv);
                let pr = dot(wp, dir);
                best = best.max(pr);
                wpts.push(wp);
                projs.push(pr);
            }
            let mut lo1 = f64::INFINITY;
            let mut hi1 = f64::NEG_INFINITY;
            let mut lo2 = f64::INFINITY;
            let mut hi2 = f64::NEG_INFINITY;
            let mut sum_n = 0.0;
            let mut count = 0usize;
            for (wp, pr) in wpts.iter().zip(projs.iter()) {
                if *pr >= best - band {
                    let u1 = dot(*wp, t1);
                    let u2 = dot(*wp, t2);
                    lo1 = lo1.min(u1);
                    hi1 = hi1.max(u1);
                    lo2 = lo2.min(u2);
                    hi2 = hi2.max(u2);
                    sum_n += dot(*wp, n_b_to_a);
                    count += 1;
                }
            }
            if count == 0 {
                (0, 0.0, 0.0, 0.0, 0.0, 0.0)
            } else {
                (count, sum_n / count as f64, lo1, hi1, lo2, hi2)
            }
        };

    let (ca, na, alo1, ahi1, alo2, ahi2) =
        patch_bounds(pose_a, va, [-n_b_to_a[0], -n_b_to_a[1], -n_b_to_a[2]]);
    let (cb, nb, blo1, bhi1, blo2, bhi2) = patch_bounds(pose_b, vb, n_b_to_a);
    if ca < 2 || cb < 2 {
        return fallback;
    }
    let lo1 = alo1.max(blo1);
    let hi1 = ahi1.min(bhi1);
    let lo2 = alo2.max(blo2);
    let hi2 = ahi2.min(bhi2);
    if lo1 > hi1 || lo2 > hi2 {
        return fallback;
    }
    let cn = 0.5 * (na + nb);
    let c1 = 0.5 * (lo1 + hi1);
    let c2 = 0.5 * (lo2 + hi2);
    add(add(scale(n_b_to_a, cn), scale(t1, c1)), scale(t2, c2))
}

/// Exact sphere-vs-convex-hull narrowphase via Minkowski-inflated GJK+EPA: approximates the sphere
/// by an 18-vertex rhombicuboctahedron inscribed at radius `r`? Even better: compute the exact
/// closest point on the hull to the sphere center via GJK distance when outside, and fall back to
/// exact EPA against a tiny micro-cube when the sphere center lies inside the hull.
fn sphere_vs_convex<S: SimScalar>(
    sphere: &DynBody<'_, S>,
    sphere_idx: usize,
    radius: f64,
    hull: &DynBody<'_, S>,
    hull_idx: usize,
    vertices: &[[f64; 3]],
    out: &mut Vec<Contact<S>>,
) {
    if vertices.len() < 4 {
        return;
    }
    let hull_pose = Se3::new(hull.rot.to_quat(), val3(hull.trans));
    let c_local = hull_pose.inverse().apply_point(val3(sphere.trans));

    if let Some((closest_local, dist)) = closest_point_on_convex_hull(c_local, vertices) {
        if dist >= radius {
            return;
        }
        if dist > 1e-9 {
            let diff = [
                c_local[0] - closest_local[0],
                c_local[1] - closest_local[1],
                c_local[2] - closest_local[2],
            ];
            let n_local = [diff[0] / dist, diff[1] / dist, diff[2] / dist];
            let n_world = hull_pose.rot.rotate_vec(n_local);
            let pt_world = hull_pose.apply_point(closest_local);
            out.push(Contact {
                a: sphere_idx,
                b: hull_idx,
                normal: vec3_from_f64(n_world),
                penetration: S::from_f64(radius - dist),
                point: vec3_from_f64(pt_world),
                feature_id: 0,
            });
            return;
        }
    }

    // Sphere center lies inside the convex hull: extract exact nearest face normal via EPA
    // against a micro-cube around the sphere center.
    let eps = (1e-4 * radius).max(1e-6);
    let micro = box_corners([eps; 3]);
    let sphere_pose = Se3::from_translation(val3(sphere.trans));
    if let Some(cc) = gjk_epa_convex(sphere_pose, &micro, hull_pose, vertices) {
        let n_b_to_a = [-cc.normal[0], -cc.normal[1], -cc.normal[2]];
        let pen = (cc.depth - eps + radius).max(radius);
        out.push(Contact {
            a: sphere_idx,
            b: hull_idx,
            normal: vec3_from_f64(n_b_to_a),
            penetration: S::from_f64(pen),
            point: vec3_from_f64(cc.point_b),
            feature_id: 0,
        });
    }
}

/// Exact GJK minimum-distance query from point `p` to the convex hull of `verts`.
/// Returns `Some((closest_point, distance))` when `p` is strictly outside, or `None` if inside.
fn closest_point_on_convex_hull(p: [f64; 3], verts: &[[f64; 3]]) -> Option<([f64; 3], f64)> {
    let support = |dir: [f64; 3]| -> [f64; 3] {
        let mut best = verts[0];
        let mut best_d = best[0] * dir[0] + best[1] * dir[1] + best[2] * dir[2];
        for &v in &verts[1..] {
            let d = v[0] * dir[0] + v[1] * dir[1] + v[2] * dir[2];
            if d > best_d {
                best_d = d;
                best = v;
            }
        }
        best
    };

    let mut simplex: Vec<[f64; 3]> = Vec::with_capacity(4);
    let mut v = [verts[0][0] - p[0], verts[0][1] - p[1], verts[0][2] - p[2]];
    simplex.push(verts[0]);

    for _ in 0..32 {
        let d2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if d2 <= 1e-20 {
            return None; // Inside or on boundary
        }
        let neg_v = [-v[0], -v[1], -v[2]];
        let w = support(neg_v);
        let wp = [w[0] - p[0], w[1] - p[1], w[2] - p[2]];
        let progress = d2 - (v[0] * wp[0] + v[1] * wp[1] + v[2] * wp[2]);
        if progress <= 1e-10 * d2.max(1.0) {
            let closest = [p[0] + v[0], p[1] + v[1], p[2] + v[2]];
            return Some((closest, d2.sqrt()));
        }
        if simplex.iter().any(|&s| {
            let dx = s[0] - w[0];
            let dy = s[1] - w[1];
            let dz = s[2] - w[2];
            dx * dx + dy * dy + dz * dz <= 1e-20
        }) {
            let closest = [p[0] + v[0], p[1] + v[1], p[2] + v[2]];
            return Some((closest, d2.sqrt()));
        }
        simplex.push(w);
        let Some((next_q, keep)) = closest_on_simplex(p, &simplex) else {
            return None; // Tetrahedron contains `p`
        };
        simplex = keep;
        v = [next_q[0] - p[0], next_q[1] - p[1], next_q[2] - p[2]];
    }
    let d = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    Some(([p[0] + v[0], p[1] + v[1], p[2] + v[2]], d))
}

fn closest_on_simplex(p: [f64; 3], s: &[[f64; 3]]) -> Option<([f64; 3], Vec<[f64; 3]>)> {
    match s.len() {
        1 => Some((s[0], vec![s[0]])),
        2 => {
            let (a, b) = (s[0], s[1]);
            let ab = sub(b, a);
            let ab2 = dot(ab, ab);
            if ab2 <= 1e-20 {
                return Some((a, vec![a]));
            }
            let t = (dot(sub(p, a), ab) / ab2).clamp(0.0, 1.0);
            let q = add(a, scale(ab, t));
            if t <= 0.0 {
                Some((a, vec![a]))
            } else if t >= 1.0 {
                Some((b, vec![b]))
            } else {
                Some((q, vec![a, b]))
            }
        }
        3 => {
            let q = closest_point_on_triangle(p, s[0], s[1], s[2]);
            Some((q, s.to_vec()))
        }
        4 => {
            // Check whether `p` is inside the tetrahedron (same side of all 4 faces as opposite vertex).
            let faces = [[0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2], [1, 3, 2, 0]];
            let mut inside = true;
            let mut best_d2 = f64::INFINITY;
            let mut best_q = s[0];
            let mut best_face = [0, 1, 2];
            for [i0, i1, i2, opp] in faces {
                let n = cross(sub(s[i1], s[i0]), sub(s[i2], s[i0]));
                let sign_opp = dot(sub(s[opp], s[i0]), n);
                let sign_p = dot(sub(p, s[i0]), n);
                if sign_p * sign_opp < -1e-12 {
                    inside = false;
                    let q = closest_point_on_triangle(p, s[i0], s[i1], s[i2]);
                    let d = sub(q, p);
                    let d2 = dot(d, d);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_q = q;
                        best_face = [i0, i1, i2];
                    }
                }
            }
            if inside {
                None
            } else {
                Some((
                    best_q,
                    vec![s[best_face[0]], s[best_face[1]], s[best_face[2]]],
                ))
            }
        }
        _ => None,
    }
}

fn convex_vs_mesh<S: SimScalar>(
    hull: &DynBody<'_, S>,
    hull_idx: usize,
    mesh_body: &DynBody<'_, S>,
    mesh_idx: usize,
    mesh: &crate::world::TriangleMeshCollider,
    out: &mut Vec<Contact<S>>,
) {
    let Collider::ConvexHull {
        vertices,
        bounding_radius,
    } = hull.collider
    else {
        return;
    };
    if mesh.is_empty() || vertices.len() < 4 {
        return;
    }
    let hull_pose = Se3::new(hull.rot.to_quat(), val3(hull.trans));
    let mesh_pose = Se3::new(mesh_body.rot.to_quat(), val3(mesh_body.trans));
    let rel_pose = mesh_pose.inverse() * hull_pose;
    let (q_min, q_max) = compute_convex_aabb(rel_pose, vertices, *bounding_radius, 1e-3);
    let mut best: Option<(Contact<S>, f64)> = None;
    mesh.query_aabb(q_min, q_max, |tri_idx| {
        let [v0, v1, v2] = mesh.triangles()[tri_idx];
        let nf = mesh.normals()[tri_idx];
        let thick = 2e-3;
        let prism = [
            v0,
            v1,
            v2,
            sub(v0, scale(nf, thick)),
            sub(v1, scale(nf, thick)),
            sub(v2, scale(nf, thick)),
        ];
        if let Some(cc) = gjk_epa_convex(rel_pose, vertices, Se3::IDENTITY, &prism)
            && cc.depth > 0.0
            && best.as_ref().is_none_or(|(_, d)| cc.depth > *d)
        {
            let n_local = [-cc.normal[0], -cc.normal[1], -cc.normal[2]];
            let n_world = mesh_pose.rot.rotate_vec(n_local);
            let pt_world = mesh_pose.apply_point(cc.point_b);
            best = Some((
                Contact {
                    a: hull_idx,
                    b: mesh_idx,
                    normal: vec3_from_f64(n_world),
                    penetration: S::from_f64(cc.depth),
                    point: vec3_from_f64(pt_world),
                    feature_id: (tri_idx as u32) + 1,
                },
                cc.depth,
            ));
        }
    });
    if let Some((contact, _)) = best {
        out.push(contact);
    }
}

/// Narrowphase contact generation between arbitrary `body` (`body_idx`) and a `SparseSdf` body
/// (`sdf_idx`). Contact normal points outward from the SDF toward `body`.
fn body_vs_sdf<S: SimScalar>(
    body: &DynBody<'_, S>,
    body_idx: usize,
    sdf_body: &DynBody<'_, S>,
    sdf_idx: usize,
    sdf: &SparseSdf,
    out: &mut Vec<Contact<S>>,
) {
    body_vs_sdf_eval(
        body,
        body_idx,
        sdf_body,
        sdf_idx,
        |p| {
            let d = sdf.sample(p);
            let n = unit_or_fallback(sdf.gradient(p), [0.0, -1.0, 0.0]);
            (d, n)
        },
        out,
    );
}

fn cup_ring_samples(outer_radius: f64, height: f64) -> Vec<[f64; 3]> {
    let mut pts = Vec::with_capacity(17);
    pts.push([0.0, 0.0, 0.0]);
    for k in 0..8 {
        let th = (k as f64) * std::f64::consts::TAU / 8.0;
        let (x, z) = (outer_radius * th.cos(), outer_radius * th.sin());
        pts.push([x, 0.0, z]);
        pts.push([x, height, z]);
    }
    pts
}

fn body_vs_cup<S: SimScalar>(
    body: &DynBody<'_, S>,
    body_idx: usize,
    cup_body: &DynBody<'_, S>,
    cup_idx: usize,
    cup_params: (f64, f64, f64, f64),
    out: &mut Vec<Contact<S>>,
) {
    let (ro, ri, h, b) = cup_params;
    if let Collider::Plane { normal, offset } = *body.collider {
        let cup_pose = Se3::new(cup_body.rot.to_quat(), val3(cup_body.trans));
        let mut hits: Vec<([f64; 3], f64)> = Vec::new();
        for lp in cup_ring_samples(ro, h) {
            let wp = cup_pose.apply_point(lp);
            let dist = dot(wp, normal) - offset;
            if dist < 0.0 {
                hits.push((wp, -dist));
            }
        }
        hits.sort_by(|x, y| y.1.total_cmp(&x.1));
        for (idx, (pt, pen)) in hits.into_iter().take(4).enumerate() {
            out.push(Contact {
                a: cup_idx,
                b: body_idx,
                normal: vec3_from_f64(normal),
                penetration: S::from_f64(pen),
                point: vec3_from_f64(pt),
                feature_id: (idx as u32) + 1,
            });
        }
        return;
    }
    body_vs_sdf_eval(
        body,
        body_idx,
        cup_body,
        cup_idx,
        |p| crate::world::cup_sdf_and_normal(p, ro, ri, h, b),
        out,
    );
}

fn body_vs_sdf_eval<S: SimScalar>(
    body: &DynBody<'_, S>,
    body_idx: usize,
    sdf_body: &DynBody<'_, S>,
    sdf_idx: usize,
    eval: impl Fn([f64; 3]) -> (f64, [f64; 3]),
    out: &mut Vec<Contact<S>>,
) {
    let sdf_pose = Se3::new(sdf_body.rot.to_quat(), val3(sdf_body.trans));
    let sdf_inv = sdf_pose.inverse();
    let body_pose = Se3::new(body.rot.to_quat(), val3(body.trans));

    match body.collider {
        Collider::Sphere { radius } => {
            let p_loc = sdf_inv.apply_point(body_pose.trans);
            let (d, n_loc) = eval(p_loc);
            if d < *radius {
                let pt_loc = sub(p_loc, scale(n_loc, d));
                out.push(Contact {
                    a: body_idx,
                    b: sdf_idx,
                    normal: vec3_from_f64(sdf_pose.rot.rotate_vec(n_loc)),
                    penetration: S::from_f64(*radius - d),
                    point: vec3_from_f64(sdf_pose.apply_point(pt_loc)),
                    feature_id: 0,
                });
            }
        }
        Collider::Capsule { radius, length } => {
            let half = 0.5 * length.max(0.0);
            let mut hits: Vec<([f64; 3], [f64; 3], f64)> = Vec::new();
            for s in [-1.0, -0.5, 0.0, 0.5, 1.0] {
                let wp = body_pose.apply_point([0.0, 0.0, s * half]);
                let p_loc = sdf_inv.apply_point(wp);
                let (d, n_loc) = eval(p_loc);
                if d < *radius {
                    let pt_world = sdf_pose.apply_point(sub(p_loc, scale(n_loc, d)));
                    hits.push((pt_world, sdf_pose.rot.rotate_vec(n_loc), *radius - d));
                }
            }
            emit_top_contacts(body_idx, sdf_idx, hits, out);
        }
        Collider::Box { half_extents: h } => {
            let mut pts = Vec::with_capacity(26);
            pts.extend_from_slice(&box_corners(*h));
            for k in 0..3 {
                for s in [-1.0, 1.0] {
                    let mut p = [0.0; 3];
                    p[k] = s * h[k];
                    pts.push(p);
                }
            }
            for s1 in [-1.0, 1.0] {
                for s2 in [-1.0, 1.0] {
                    pts.push([0.0, s1 * h[1], s2 * h[2]]);
                    pts.push([s1 * h[0], 0.0, s2 * h[2]]);
                    pts.push([s1 * h[0], s2 * h[1], 0.0]);
                }
            }
            sample_points_vs_sdf_eval(body_pose, body_idx, sdf_pose, sdf_idx, &eval, &pts, out);
        }
        Collider::ConvexHull { vertices, .. } => {
            sample_points_vs_sdf_eval(body_pose, body_idx, sdf_pose, sdf_idx, &eval, vertices, out);
        }
        Collider::Cup {
            outer_radius,
            height,
            ..
        } => {
            let pts = cup_ring_samples(*outer_radius, *height);
            sample_points_vs_sdf_eval(body_pose, body_idx, sdf_pose, sdf_idx, &eval, &pts, out);
        }
        _ => {}
    }
}

fn emit_top_contacts<S: SimScalar>(
    a: usize,
    b: usize,
    mut hits: Vec<([f64; 3], [f64; 3], f64)>,
    out: &mut Vec<Contact<S>>,
) {
    if hits.is_empty() {
        return;
    }
    hits.sort_by(|x, y| y.2.total_cmp(&x.2));
    for (idx, (pt, n, pen)) in hits.into_iter().take(4).enumerate() {
        out.push(Contact {
            a,
            b,
            normal: vec3_from_f64(n),
            penetration: S::from_f64(pen),
            point: vec3_from_f64(pt),
            feature_id: (idx as u32) + 1,
        });
    }
}

fn sample_points_vs_sdf_eval<S: SimScalar>(
    body_pose: Se3,
    body_idx: usize,
    sdf_pose: Se3,
    sdf_idx: usize,
    eval: &impl Fn([f64; 3]) -> (f64, [f64; 3]),
    local_pts: &[[f64; 3]],
    out: &mut Vec<Contact<S>>,
) {
    let sdf_inv = sdf_pose.inverse();
    let mut hits: Vec<([f64; 3], [f64; 3], f64)> = Vec::new();
    for &lp in local_pts {
        let wp = body_pose.apply_point(lp);
        let p_loc = sdf_inv.apply_point(wp);
        let (d, n_loc) = eval(p_loc);
        if d < 0.0 {
            let n_world = sdf_pose.rot.rotate_vec(n_loc);
            let pt_world = sdf_pose.apply_point(sub(p_loc, scale(n_loc, d)));
            hits.push((pt_world, n_world, -d));
        }
    }
    emit_top_contacts(body_idx, sdf_idx, hits, out);
}

#[inline]
fn closest_point_on_segment(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let ab = sub(b, a);
    let denom = dot(ab, ab);
    let t = if denom > 1e-18 {
        (dot(sub(p, a), ab) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    add(a, scale(ab, t))
}

fn capsule_vs_body<S: SimScalar>(
    cap: &DynBody<'_, S>,
    cap_idx: usize,
    radius: f64,
    length: f64,
    other: &DynBody<'_, S>,
    other_idx: usize,
    out: &mut Vec<Contact<S>>,
) {
    let cap_pose = Se3::new(cap.rot.to_quat(), val3(cap.trans));
    let half = 0.5 * length.max(0.0);
    let p0 = cap_pose.apply_point([0.0, 0.0, -half]);
    let p1 = cap_pose.apply_point([0.0, 0.0, half]);

    match other.collider {
        Collider::Plane { normal, offset } => {
            let endpoints = if half > 1e-9 {
                vec![p0, p1]
            } else {
                vec![cap_pose.trans]
            };
            for (fid, ep) in endpoints.into_iter().enumerate() {
                let dist = dot(ep, *normal) - offset;
                if dist < radius {
                    let pt = sub(ep, scale(*normal, dist));
                    out.push(Contact {
                        a: cap_idx,
                        b: other_idx,
                        normal: vec3_from_f64(*normal),
                        penetration: S::from_f64(radius - dist),
                        point: vec3_from_f64(pt),
                        feature_id: fid as u32,
                    });
                }
            }
        }
        Collider::Sphere { radius: rb } => {
            let c = val3(other.trans);
            let q = closest_point_on_segment(c, p0, p1);
            let delta = sub(q, c);
            let dist = dot(delta, delta).sqrt();
            let sum = radius + *rb;
            if dist < sum {
                let n = unit_or_fallback(delta, [0.0, 1.0, 0.0]);
                out.push(Contact {
                    a: cap_idx,
                    b: other_idx,
                    normal: vec3_from_f64(n),
                    penetration: S::from_f64(sum - dist),
                    point: vec3_from_f64(add(c, scale(n, *rb))),
                    feature_id: 0,
                });
            }
        }
        Collider::Capsule {
            radius: rb,
            length: lb,
        } => {
            let b_pose = Se3::new(other.rot.to_quat(), val3(other.trans));
            let hb = 0.5 * lb.max(0.0);
            let q0 = b_pose.apply_point([0.0, 0.0, -hb]);
            let q1 = b_pose.apply_point([0.0, 0.0, hb]);
            let (pa, pb, _, _) = crate::ipc::closest_points_segment_segment(p0, p1, q0, q1);
            let delta = sub(pa, pb);
            let dist = dot(delta, delta).sqrt();
            let sum = radius + *rb;
            if dist < sum {
                let n = unit_or_fallback(delta, [0.0, 1.0, 0.0]);
                out.push(Contact {
                    a: cap_idx,
                    b: other_idx,
                    normal: vec3_from_f64(n),
                    penetration: S::from_f64(sum - dist),
                    point: vec3_from_f64(add(pb, scale(n, *rb))),
                    feature_id: 0,
                });
            }
        }
        Collider::Box { half_extents: h } => {
            let box_pose = Se3::new(other.rot.to_quat(), val3(other.trans));
            let box_inv = box_pose.inverse();
            let lp0 = box_inv.apply_point(p0);
            let lp1 = box_inv.apply_point(p1);
            let clamp_box = |p: [f64; 3]| {
                [
                    p[0].clamp(-h[0], h[0]),
                    p[1].clamp(-h[1], h[1]),
                    p[2].clamp(-h[2], h[2]),
                ]
            };
            // Alternate projections between segment and box + endpoints for flat-side resting.
            let mut seg_pt = scale(add(lp0, lp1), 0.5);
            for _ in 0..4 {
                let bp = clamp_box(seg_pt);
                seg_pt = closest_point_on_segment(bp, lp0, lp1);
            }
            let candidates = [lp0, lp1, seg_pt];
            let mut hits: Vec<([f64; 3], [f64; 3], f64)> = Vec::new();
            for c in candidates {
                let bp = clamp_box(c);
                let diff = sub(c, bp);
                let dist = dot(diff, diff).sqrt();
                if dist > 1e-10 {
                    if dist < radius {
                        let n_loc = scale(diff, 1.0 / dist);
                        hits.push((
                            box_pose.apply_point(bp),
                            box_pose.rot.rotate_vec(n_loc),
                            radius - dist,
                        ));
                    }
                } else {
                    let dx = h[0] - c[0].abs();
                    let dy = h[1] - c[1].abs();
                    let dz = h[2] - c[2].abs();
                    let (n_loc, pen) = if dx <= dy && dx <= dz {
                        (
                            [if c[0] >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0],
                            radius + dx,
                        )
                    } else if dy <= dz {
                        (
                            [0.0, if c[1] >= 0.0 { 1.0 } else { -1.0 }, 0.0],
                            radius + dy,
                        )
                    } else {
                        (
                            [0.0, 0.0, if c[2] >= 0.0 { 1.0 } else { -1.0 }],
                            radius + dz,
                        )
                    };
                    hits.push((box_pose.apply_point(c), box_pose.rot.rotate_vec(n_loc), pen));
                }
            }
            emit_top_contacts(cap_idx, other_idx, hits, out);
        }
        Collider::ConvexHull { vertices, .. } => {
            let mut hits: Vec<([f64; 3], [f64; 3], f64)> = Vec::new();
            for s in [-1.0, 0.0, 1.0] {
                let wp = cap_pose.apply_point([0.0, 0.0, s * half]);
                let probe = DynBody {
                    trans: vec3_from_f64(wp),
                    rot: cap.rot,
                    v: cap.v,
                    omega: cap.omega,
                    inv_mass: cap.inv_mass,
                    inv_inertia: cap.inv_inertia,
                    collider: cap.collider,
                    restitution: cap.restitution,
                    friction: cap.friction,
                    linear_damping: cap.linear_damping,
                    angular_damping: cap.angular_damping,
                    spawn_flicks: cap.spawn_flicks,
                };
                let mut sub_out = Vec::new();
                sphere_vs_convex(
                    &probe,
                    cap_idx,
                    radius,
                    other,
                    other_idx,
                    vertices,
                    &mut sub_out,
                );
                for c in sub_out {
                    hits.push((val3(c.point), val3(c.normal), c.penetration.val()));
                }
            }
            emit_top_contacts(cap_idx, other_idx, hits, out);
        }
        Collider::TriangleMesh(mesh) => {
            if mesh.is_empty() {
                return;
            }
            let mesh_pose = Se3::new(other.rot.to_quat(), val3(other.trans));
            let mesh_inv = mesh_pose.inverse();
            let lp0 = mesh_inv.apply_point(p0);
            let lp1 = mesh_inv.apply_point(p1);
            let q_min = [0, 1, 2].map(|k| lp0[k].min(lp1[k]) - radius);
            let q_max = [0, 1, 2].map(|k| lp0[k].max(lp1[k]) + radius);
            let mut hits: Vec<([f64; 3], [f64; 3], f64)> = Vec::new();
            mesh.query_aabb(q_min, q_max, |ti| {
                let [v0, v1, v2] = mesh.triangles()[ti];
                for s in [0.0, 0.5, 1.0] {
                    let pt = add(lp0, scale(sub(lp1, lp0), s));
                    let on = closest_point_on_triangle(pt, v0, v1, v2);
                    let diff = sub(pt, on);
                    let d = dot(diff, diff).sqrt();
                    if d < radius {
                        let n_loc = if d > 1e-10 {
                            scale(diff, 1.0 / d)
                        } else {
                            mesh.normals()[ti]
                        };
                        hits.push((
                            mesh_pose.apply_point(on),
                            mesh_pose.rot.rotate_vec(n_loc),
                            radius - d,
                        ));
                    }
                }
            });
            emit_top_contacts(cap_idx, other_idx, hits, out);
        }
        _ => {}
    }
}

/// Particle collision handler for extended collider shapes (`ConvexHull`, `Compound`,
/// `SignedDistanceField`, `Capsule`, `Cup`).
pub(super) fn collide_particle_extended(
    p: &mut SimParticle,
    prev_pos: [f64; 3],
    body: &DynBody<'_, f64>,
    bounce: f64,
    depth: usize,
) {
    if depth >= MAX_COMPOUND_DEPTH {
        return;
    }
    match body.collider {
        Collider::Compound(parts) => {
            for (local_se3, child_col) in parts.iter() {
                let child = child_dyn_body(body, *local_se3, child_col);
                super::ccd::collide_particle_body(p, prev_pos, &child, bounce, depth + 1);
            }
        }
        Collider::SignedDistanceField(sdf) => {
            let local = inverse_apply_point(body.trans, body.rot, p.pos);
            let d = sdf.sample(local);
            if d < 0.0 {
                let n_local = unit_or_fallback(sdf.gradient(local), [0.0, -1.0, 0.0]);
                let out_local = sub(local, scale(n_local, d));
                p.pos = apply_point(body.trans, body.rot, out_local);
                let normal = body.rot.rotate_vec(n_local);
                let vn = dot(p.vel, normal);
                if vn < 0.0 {
                    p.vel = sub(p.vel, scale(normal, (1.0 + bounce) * vn));
                }
            }
        }
        Collider::Capsule { radius, length } => {
            let local = inverse_apply_point(body.trans, body.rot, p.pos);
            let (d, n_local) = crate::world::capsule_sdf_and_normal(local, *radius, *length);
            if d < 0.0 {
                let out_local = sub(local, scale(n_local, d));
                p.pos = apply_point(body.trans, body.rot, out_local);
                let normal = body.rot.rotate_vec(n_local);
                let vn = dot(p.vel, normal);
                if vn < 0.0 {
                    p.vel = sub(p.vel, scale(normal, (1.0 + bounce) * vn));
                }
            }
        }
        Collider::Cup {
            outer_radius,
            inner_radius,
            height,
            bottom_thickness,
        } => {
            let local = inverse_apply_point(body.trans, body.rot, p.pos);
            let (d, n_local) = crate::world::cup_sdf_and_normal(
                local,
                *outer_radius,
                *inner_radius,
                *height,
                *bottom_thickness,
            );
            if d < 0.0 {
                let out_local = sub(local, scale(n_local, d));
                p.pos = apply_point(body.trans, body.rot, out_local);
                let normal = body.rot.rotate_vec(n_local);
                let vn = dot(p.vel, normal);
                if vn < 0.0 {
                    p.vel = sub(p.vel, scale(normal, (1.0 + bounce) * vn));
                }
            }
        }
        Collider::ConvexHull {
            vertices,
            bounding_radius,
        } => {
            let local = inverse_apply_point(body.trans, body.rot, p.pos);
            if dot(local, local) > bounding_radius * bounding_radius || vertices.len() < 4 {
                return;
            }
            if closest_point_on_convex_hull(local, vertices).is_none() {
                let prev_local = inverse_apply_point(body.trans, body.rot, prev_pos);
                let n_local = unit_or_fallback(sub(prev_local, local), [0.0, -1.0, 0.0]);
                p.pos = prev_pos;
                let normal = body.rot.rotate_vec(n_local);
                let vn = dot(p.vel, normal);
                if vn < 0.0 {
                    p.vel = sub(p.vel, scale(normal, (1.0 + bounce) * vn));
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use crate::solver::step_world;
    use crate::world::{Collider, RigidBody, WorldSpec};
    use gauge_geom::lie::Se3;
    use gauge_geom::vdb::SparseSdf;
    use std::sync::Arc;

    fn regular_octahedron(r: f64) -> Vec<[f64; 3]> {
        vec![
            [r, 0.0, 0.0],
            [-r, 0.0, 0.0],
            [0.0, r, 0.0],
            [0.0, -r, 0.0],
            [0.0, 0.0, r],
            [0.0, 0.0, -r],
        ]
    }

    fn hex_prism(radius: f64, half_h: f64) -> Vec<[f64; 3]> {
        let mut verts = Vec::with_capacity(12);
        for k in 0..6 {
            let a = (k as f64) * std::f64::consts::TAU / 6.0;
            let x = radius * a.cos();
            let z = radius * a.sin();
            verts.push([x, -half_h, z]);
            verts.push([x, half_h, z]);
        }
        verts
    }

    #[test]
    fn convex_hull_gjk_epa_rests_on_plane_and_stacks() {
        let floor = RigidBody::static_plane([0.0, -1.0, 0.0], 0.0);
        // 1. Slightly tilted octahedron rolls off its tip onto a triangular face (`r / sqrt(3)`).
        let mut oct = RigidBody::dynamic_convex_hull(
            [-1.0, -0.35, 0.0],
            [0.0; 3],
            regular_octahedron(0.2),
            1.0,
        );
        oct.pose.rot = gauge_geom::lie::Quat::exp([0.35, 0.0, 0.25]);
        oct.restitution = 0.0;

        // 2. Two flat-faced hexagonal prisms stack via exact 3D GJK+EPA hull-vs-hull contact.
        let mut p1 =
            RigidBody::dynamic_convex_hull([0.0, -0.20, 0.0], [0.0; 3], hex_prism(0.25, 0.15), 2.0);
        p1.restitution = 0.0;
        let mut p2 =
            RigidBody::dynamic_convex_hull([0.0, -0.55, 0.0], [0.0; 3], hex_prism(0.25, 0.15), 1.0);
        p2.restitution = 0.0;

        let spec = WorldSpec {
            bodies: vec![floor, oct, p1, p2],
            ..Default::default()
        };
        let mut state = spec.initial_state();
        for _ in 0..180 {
            step_world(&spec, &mut state);
        }
        let y_oct = state.bodies[1].pose.trans[1];
        let y1 = state.bodies[2].pose.trans[1];
        let y2 = state.bodies[3].pose.trans[1];
        assert!(
            (y_oct + 0.2 / 3.0_f64.sqrt()).abs() < 0.02,
            "octahedron face-rest height mismatch: y={y_oct}"
        );
        assert!((y1 + 0.15).abs() < 0.02, "bottom prism y={y1}");
        assert!(
            ((y1 - y2) - 0.30).abs() < 0.025,
            "top prism y2={y2} should rest cleanly 0.30 m above y1={y1} (gap={:.4})",
            y1 - y2
        );
    }

    #[test]
    fn compound_l_bracket_collides_and_rests_on_plane() {
        let floor = RigidBody::static_plane([0.0, -1.0, 0.0], 0.0);
        let parts = vec![
            (
                Se3::from_translation([0.0, 0.0, 0.0]),
                Collider::Box {
                    half_extents: [0.3, 0.08, 0.08],
                },
            ),
            (
                Se3::from_translation([0.22, -0.2, 0.0]),
                Collider::Box {
                    half_extents: [0.08, 0.2, 0.08],
                },
            ),
        ];
        let mut bracket = RigidBody::dynamic_compound([0.0, -0.4, 0.0], [0.0; 3], parts, 2.0);
        bracket.restitution = 0.0;
        let spec = WorldSpec {
            bodies: vec![floor, bracket],
            ..Default::default()
        };
        let mut state = spec.initial_state();
        for _ in 0..180 {
            step_world(&spec, &mut state);
        }
        let y = state.bodies[1].pose.trans[1];
        assert!(
            y.is_finite() && y < -0.02 && y > -0.5,
            "compound L-bracket settled at y={y}"
        );
    }

    #[test]
    fn sdf_collider_catches_falling_sphere_and_box() {
        let sdf =
            SparseSdf::from_analytic(([-0.8, -0.2, -0.8], [0.8, 0.4, 0.8]), 0.08, 3.0, |p| -p[1])
                .expect("build analytic SDF");
        let sdf_body = RigidBody::static_sdf(Arc::new(sdf), 0.1, 0.4);
        let mut sphere = RigidBody::dynamic_sphere([-0.25, -0.35, 0.0], [0.0; 3], 0.12, 1.0);
        sphere.restitution = 0.0;
        let mut box_body = RigidBody::dynamic_box([0.25, -0.35, 0.0], [0.0; 3], [0.1; 3], 1.0);
        box_body.restitution = 0.0;

        let spec = WorldSpec {
            bodies: vec![sdf_body, sphere, box_body],
            ..Default::default()
        };
        let mut state = spec.initial_state();
        for _ in 0..150 {
            step_world(&spec, &mut state);
        }
        let sy = state.bodies[1].pose.trans[1];
        let by = state.bodies[2].pose.trans[1];
        assert!(
            sy < -0.08 && sy > -0.20,
            "sphere should rest on y=0 SDF surface, got y={sy}"
        );
        assert!(
            by < -0.06 && by > -0.20,
            "box should rest on y=0 SDF surface, got y={by}"
        );
    }
}
