//! Exact 3D GJK + Expanding Polytope Algorithm (EPA) convex polyhedron narrowphase and
//! $O(N \log N)$ [`gauge_geom::bvh::Tree`] AABB broadphase for rigid bodies and fracture shards.

use gauge_geom::bvh::{Node, Tree};
use gauge_geom::lie::Se3;

/// Contact manifold point returned by [`gjk_epa_convex`].
///
/// `normal` is a unit vector pointing **from body A toward body B**, so separating impulses push
/// body A along `-normal` and body B along `+normal`. `depth > 0` is the minimum translation
/// distance needed to separate the two convex hulls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvexContact {
    pub point_a: [f64; 3],
    pub point_b: [f64; 3],
    pub normal: [f64; 3],
    pub depth: f64,
}

#[derive(Clone, Copy, Debug)]
struct SupportPt {
    /// Minkowski difference point $p = a - b$.
    p: [f64; 3],
    /// Witness point on body A in world coordinates.
    a: [f64; 3],
    /// Witness point on body B in world coordinates.
    b: [f64; 3],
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

#[inline]
fn try_unit(v: [f64; 3]) -> Option<[f64; 3]> {
    let l = len3(v);
    if l.is_finite() && l > 1e-12 {
        Some([v[0] / l, v[1] / l, v[2] / l])
    } else {
        None
    }
}

/// Compute tight world-space AABB for a posed convex polyhedron (falling back to a bounding sphere
/// box if `local_vertices` has fewer than 4 points).
pub fn compute_convex_aabb(
    pose: Se3,
    local_vertices: &[[f64; 3]],
    fallback_radius: f64,
    pad: f64,
) -> ([f64; 3], [f64; 3]) {
    if local_vertices.len() < 4 {
        let r = fallback_radius.max(1e-4) + pad;
        let c = pose.trans;
        return (
            [c[0] - r, c[1] - r, c[2] - r],
            [c[0] + r, c[1] + r, c[2] + r],
        );
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &lv in local_vertices {
        let w = add3(pose.trans, pose.rot.rotate_vec(lv));
        for k in 0..3 {
            lo[k] = lo[k].min(w[k]);
            hi[k] = hi[k].max(w[k]);
        }
    }
    (
        [lo[0] - pad, lo[1] - pad, lo[2] - pad],
        [hi[0] + pad, hi[1] + pad, hi[2] + pad],
    )
}

#[inline]
fn aabb_overlap(a_min: [f64; 3], a_max: [f64; 3], b_min: [f64; 3], b_max: [f64; 3]) -> bool {
    a_max[0] >= b_min[0]
        && a_min[0] <= b_max[0]
        && a_max[1] >= b_min[1]
        && a_min[1] <= b_max[1]
        && a_max[2] >= b_min[2]
        && a_min[2] <= b_max[2]
}

/// $O(N \log N)$ deterministic AABB broadphase using [`gauge_geom::bvh::Tree`].
///
/// Returns sorted unique overlapping index pairs `(i, j)` with `i < j`.
pub fn broadphase_aabb_pairs(aabbs: &[([f64; 3], [f64; 3])]) -> Vec<(usize, usize)> {
    let n = aabbs.len();
    if n < 2 {
        return Vec::new();
    }
    if n <= 16 {
        let mut pairs = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if aabb_overlap(aabbs[i].0, aabbs[i].1, aabbs[j].0, aabbs[j].1) {
                    pairs.push((i, j));
                }
            }
        }
        return pairs;
    }

    #[derive(Clone, Copy)]
    struct Item {
        idx: usize,
        min: [f64; 3],
        max: [f64; 3],
        center: [f64; 3],
    }

    let mut items: Vec<Item> = aabbs
        .iter()
        .enumerate()
        .map(|(idx, &(min, max))| Item {
            idx,
            min,
            max,
            center: [
                0.5 * (min[0] + max[0]),
                0.5 * (min[1] + max[1]),
                0.5 * (min[2] + max[2]),
            ],
        })
        .collect();

    let about = |it: &Item| (it.min, it.max);
    let tree = Tree::build(
        &mut items,
        false,
        Some(&about),
        &mut |slice, (from, to), node: &Node| {
            let len = to - from;
            if len <= 4 {
                return None;
            }
            let ext = [
                node.max[0] - node.min[0],
                node.max[1] - node.min[1],
                node.max[2] - node.min[2],
            ];
            let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            let mid = from + len / 2;
            slice[from..to].select_nth_unstable_by(mid - from, |a, b| {
                a.center[axis].total_cmp(&b.center[axis])
            });
            Some(mid)
        },
    );

    let mut pairs = Vec::with_capacity(n * 2);
    for (i, &(qmin, qmax)) in aabbs.iter().enumerate() {
        tree.walk(
            |node| aabb_overlap(qmin, qmax, node.min, node.max),
            |from, to| {
                for item in &items[from..to] {
                    if item.idx > i && aabb_overlap(qmin, qmax, item.min, item.max) {
                        pairs.push((i, item.idx));
                    }
                }
                false
            },
        );
    }
    pairs.sort_unstable();
    pairs
}

#[inline]
fn support_polyhedron(pose: Se3, local_verts: &[[f64; 3]], dir_world: [f64; 3]) -> [f64; 3] {
    let dir_loc = pose.rot.conjugate().rotate_vec(dir_world);
    let mut best_dot = f64::NEG_INFINITY;
    let mut best_v = local_verts[0];
    for &v in local_verts {
        let d = dot3(v, dir_loc);
        if d > best_dot {
            best_dot = d;
            best_v = v;
        }
    }
    add3(pose.trans, pose.rot.rotate_vec(best_v))
}

#[inline]
fn minkowski_support(
    pose_a: Se3,
    verts_a: &[[f64; 3]],
    pose_b: Se3,
    verts_b: &[[f64; 3]],
    dir: [f64; 3],
) -> SupportPt {
    let a = support_polyhedron(pose_a, verts_a, dir);
    let b = support_polyhedron(pose_b, verts_b, mul3(dir, -1.0));
    SupportPt {
        p: sub3(a, b),
        a,
        b,
    }
}

/// Update GJK simplex (up to 4 vertices) toward the origin.
/// Returns `true` if the origin lies inside the tetrahedron simplex.
fn update_simplex(simplex: &mut Vec<SupportPt>, dir: &mut [f64; 3]) -> bool {
    match simplex.len() {
        2 => {
            let a = simplex[1].p;
            let b = simplex[0].p;
            let ab = sub3(b, a);
            let ao = mul3(a, -1.0);
            if dot3(ab, ao) > 0.0 {
                let d = cross3(cross3(ab, ao), ab);
                if dot3(d, d) > 1e-24 {
                    *dir = d;
                } else {
                    *dir = orthogonal_vec(ab);
                }
            } else {
                let latest = simplex[1];
                simplex.clear();
                simplex.push(latest);
                *dir = ao;
            }
            false
        }
        3 => {
            let a = simplex[2].p;
            let b = simplex[1].p;
            let c = simplex[0].p;
            let ab = sub3(b, a);
            let ac = sub3(c, a);
            let ao = mul3(a, -1.0);
            let abc = cross3(ab, ac);

            if dot3(cross3(abc, ac), ao) > 0.0 {
                if dot3(ac, ao) > 0.0 {
                    let s_a = simplex[2];
                    let s_c = simplex[0];
                    simplex.clear();
                    simplex.push(s_c);
                    simplex.push(s_a);
                    *dir = cross3(cross3(ac, ao), ac);
                } else {
                    return handle_line_ab(simplex, dir);
                }
            } else if dot3(cross3(ab, abc), ao) > 0.0 {
                return handle_line_ab(simplex, dir);
            } else if dot3(abc, ao) >= 0.0 {
                *dir = abc;
            } else {
                simplex.swap(0, 1);
                *dir = mul3(abc, -1.0);
            }
            false
        }
        4 => {
            let a = simplex[3].p;
            let b = simplex[2].p;
            let c = simplex[1].p;
            let d = simplex[0].p;
            let ab = sub3(b, a);
            let ac = sub3(c, a);
            let ad = sub3(d, a);
            let ao = mul3(a, -1.0);

            let abc = cross3(ab, ac);
            let acd = cross3(ac, ad);
            let adb = cross3(ad, ab);

            if dot3(abc, ao) > 0.0 {
                let s_a = simplex[3];
                let s_b = simplex[2];
                let s_c = simplex[1];
                simplex.clear();
                simplex.push(s_c);
                simplex.push(s_b);
                simplex.push(s_a);
                return update_simplex(simplex, dir);
            }
            if dot3(acd, ao) > 0.0 {
                let s_a = simplex[3];
                let s_c = simplex[1];
                let s_d = simplex[0];
                simplex.clear();
                simplex.push(s_d);
                simplex.push(s_c);
                simplex.push(s_a);
                return update_simplex(simplex, dir);
            }
            if dot3(adb, ao) > 0.0 {
                let s_a = simplex[3];
                let s_d = simplex[0];
                let s_b = simplex[2];
                simplex.clear();
                simplex.push(s_b);
                simplex.push(s_d);
                simplex.push(s_a);
                return update_simplex(simplex, dir);
            }
            true
        }
        _ => false,
    }
}

fn handle_line_ab(simplex: &mut Vec<SupportPt>, dir: &mut [f64; 3]) -> bool {
    let a = simplex[2];
    let b = simplex[1];
    let ab = sub3(b.p, a.p);
    let ao = mul3(a.p, -1.0);
    simplex.clear();
    if dot3(ab, ao) > 0.0 {
        simplex.push(b);
        simplex.push(a);
        *dir = cross3(cross3(ab, ao), ab);
    } else {
        simplex.push(a);
        *dir = ao;
    }
    false
}

#[inline]
fn orthogonal_vec(v: [f64; 3]) -> [f64; 3] {
    let candidate = if v[0].abs() < 0.8 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    cross3(v, candidate)
}

#[derive(Clone, Copy)]
struct EpaFace {
    idx: [usize; 3],
    normal: [f64; 3],
    dist: f64,
}

fn make_epa_face(
    verts: &[SupportPt],
    i0: usize,
    i1: usize,
    i2: usize,
    interior: [f64; 3],
) -> Option<EpaFace> {
    let a = verts[i0].p;
    let b = verts[i1].p;
    let c = verts[i2].p;
    let n_raw = cross3(sub3(b, a), sub3(c, a));
    let mut normal = try_unit(n_raw)?;
    let mut idx = [i0, i1, i2];
    if dot3(normal, sub3(a, interior)) < 0.0 {
        normal = mul3(normal, -1.0);
        idx.swap(1, 2);
    }
    let dist = dot3(normal, a);
    Some(EpaFace { idx, normal, dist })
}

/// Ensure a 4-vertex non-degenerate tetrahedron exists for EPA when GJK terminates early on a
/// boundary face/edge/vertex.
fn blow_up_simplex(
    simplex: &mut Vec<SupportPt>,
    pose_a: Se3,
    verts_a: &[[f64; 3]],
    pose_b: Se3,
    verts_b: &[[f64; 3]],
) -> bool {
    const AXES: [[f64; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    if simplex.is_empty() {
        return false;
    }
    if simplex.len() == 1 {
        for &ax in &AXES {
            let s = minkowski_support(pose_a, verts_a, pose_b, verts_b, ax);
            if len3(sub3(s.p, simplex[0].p)) > 1e-8 {
                simplex.push(s);
                break;
            }
        }
    }
    if simplex.len() == 2 {
        let ab = sub3(simplex[1].p, simplex[0].p);
        let u = orthogonal_vec(ab);
        let v = cross3(ab, u);
        for d in [u, mul3(u, -1.0), v, mul3(v, -1.0)] {
            let s = minkowski_support(pose_a, verts_a, pose_b, verts_b, d);
            if len3(cross3(ab, sub3(s.p, simplex[0].p))) > 1e-8 {
                simplex.push(s);
                break;
            }
        }
    }
    if simplex.len() == 3 {
        let n = cross3(
            sub3(simplex[1].p, simplex[0].p),
            sub3(simplex[2].p, simplex[0].p),
        );
        for d in [n, mul3(n, -1.0)] {
            let s = minkowski_support(pose_a, verts_a, pose_b, verts_b, d);
            if dot3(n, sub3(s.p, simplex[0].p)).abs() > 1e-9 {
                simplex.push(s);
                break;
            }
        }
    }
    simplex.len() == 4
}

fn barycentric_origin_projection(a: [f64; 3], b: [f64; 3], c: [f64; 3], n: [f64; 3]) -> [f64; 3] {
    // Project origin onto plane of triangle (a, b, c): p = dot(n, a) * n.
    let p = mul3(n, dot3(n, a));
    let v0 = sub3(b, a);
    let v1 = sub3(c, a);
    let v2 = sub3(p, a);
    let d00 = dot3(v0, v0);
    let d01 = dot3(v0, v1);
    let d11 = dot3(v1, v1);
    let d20 = dot3(v2, v0);
    let d21 = dot3(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() <= 1e-18 {
        return [1.0 / 3.0; 3];
    }
    let inv = 1.0 / denom;
    let v = ((d11 * d20 - d01 * d21) * inv).clamp(0.0, 1.0);
    let w = ((d00 * d21 - d01 * d20) * inv).clamp(0.0, 1.0);
    let sum = v + w;
    if sum > 1.0 {
        [0.0, v / sum, w / sum]
    } else {
        [1.0 - sum, v, w]
    }
}

/// Exact 3D GJK + EPA collision test between two convex polyhedra defined by their COM-local
/// vertices (`verts_a`, `verts_b`) and world poses (`pose_a`, `pose_b`).
///
/// Returns `Some(ConvexContact)` if the hulls overlap, or `None` if separated.
pub fn gjk_epa_convex(
    pose_a: Se3,
    verts_a: &[[f64; 3]],
    pose_b: Se3,
    verts_b: &[[f64; 3]],
) -> Option<ConvexContact> {
    gjk_epa_convex_again(pose_a, verts_a, pose_b, verts_b, &mut None)
}

/// [`gjk_epa_convex`] for a pair that is tested again after a small move. `apart` keeps the
/// direction along which the hulls were last seen apart: while they still are, one look along it
/// is the whole test.
fn gjk_epa_convex_again(
    pose_a: Se3,
    verts_a: &[[f64; 3]],
    pose_b: Se3,
    verts_b: &[[f64; 3]],
    apart: &mut Option<[f64; 3]>,
) -> Option<ConvexContact> {
    if verts_a.len() < 4 || verts_b.len() < 4 {
        return None;
    }
    let support = |dir| minkowski_support(pose_a, verts_a, pose_b, verts_b, dir);
    let parts = |s: &SupportPt, dir| dot3(s.p, dir) < -1e-10;
    if apart.is_some_and(|dir| parts(&support(dir), dir)) {
        return None;
    }

    // 1. GJK intersection query.
    let mut dir = sub3(pose_b.trans, pose_a.trans);
    if dot3(dir, dir) < 1e-16 {
        dir = [1.0, 0.0, 0.0];
    }
    let first = support(dir);
    let mut simplex = Vec::with_capacity(4);
    simplex.push(first);
    dir = mul3(first.p, -1.0);
    if dot3(dir, dir) < 1e-20 {
        dir = [0.0, 1.0, 0.0];
    }

    let mut hit = false;
    for _ in 0..48 {
        let Some(unit_dir) = try_unit(dir) else {
            hit = true;
            break;
        };
        let s = support(unit_dir);
        if parts(&s, unit_dir) {
            *apart = Some(unit_dir);
            return None;
        }
        // Check duplicate vertex stall.
        if simplex
            .iter()
            .any(|q| dot3(sub3(q.p, s.p), sub3(q.p, s.p)) < 1e-20)
        {
            // Origin lies on boundary or very close to current simplex.
            if simplex.len() >= 3 {
                hit = true;
            }
            break;
        }
        simplex.push(s);
        if update_simplex(&mut simplex, &mut dir) {
            hit = true;
            break;
        }
    }
    if !hit {
        return None;
    }

    // 2. EPA penetration depth, normal, and exact contact witness points.
    if simplex.len() < 4 && !blow_up_simplex(&mut simplex, pose_a, verts_a, pose_b, verts_b) {
        return None;
    }
    let mut verts = simplex;
    let interior = mul3(
        add3(add3(verts[0].p, verts[1].p), add3(verts[2].p, verts[3].p)),
        0.25,
    );
    // Ensure consistent outward CCW winding for all initial tetrahedron faces.
    let mut faces: Vec<EpaFace> = Vec::with_capacity(32);
    for [i0, i1, i2] in [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]] {
        if let Some(f) = make_epa_face(&verts, i0, i1, i2, interior) {
            faces.push(f);
        }
    }
    if faces.len() < 4 {
        return None;
    }

    let mut best_face = faces[0];
    for _ in 0..48 {
        let (min_idx, min_f) = faces
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.dist.total_cmp(&b.dist))
            .map(|(i, &f)| (i, f))?;
        best_face = min_f;

        let s = minkowski_support(pose_a, verts_a, pose_b, verts_b, min_f.normal);
        let s_dist = dot3(s.p, min_f.normal);
        if s_dist - min_f.dist <= 1e-5 {
            break;
        }
        if verts
            .iter()
            .any(|v| dot3(sub3(v.p, s.p), sub3(v.p, s.p)) < 1e-18)
        {
            break;
        }

        let new_idx = verts.len();
        verts.push(s);

        // Remove all faces visible from `s.p` and extract boundary horizon edges.
        let mut horizon: Vec<(usize, usize)> = Vec::new();
        let mut kept: Vec<EpaFace> = Vec::with_capacity(faces.len());
        for (fi, &f) in faces.iter().enumerate() {
            let visible = fi == min_idx || dot3(f.normal, sub3(s.p, verts[f.idx[0]].p)) > 1e-9;
            if visible {
                for &(u, v) in &[
                    (f.idx[0], f.idx[1]),
                    (f.idx[1], f.idx[2]),
                    (f.idx[2], f.idx[0]),
                ] {
                    if let Some(pos) = horizon.iter().position(|&(hu, hv)| hu == v && hv == u) {
                        horizon.swap_remove(pos);
                    } else {
                        horizon.push((u, v));
                    }
                }
            } else {
                kept.push(f);
            }
        }
        if horizon.is_empty() {
            break;
        }
        for (u, v) in horizon {
            if let Some(nf) = make_epa_face(&verts, u, v, new_idx, interior) {
                kept.push(nf);
            }
        }
        if kept.is_empty() {
            break;
        }
        faces = kept;
    }

    if !(best_face.dist.is_finite() && best_face.dist > 1e-9) {
        return None;
    }

    let [i0, i1, i2] = best_face.idx;
    let bary =
        barycentric_origin_projection(verts[i0].p, verts[i1].p, verts[i2].p, best_face.normal);
    let point_a = add3(
        add3(mul3(verts[i0].a, bary[0]), mul3(verts[i1].a, bary[1])),
        mul3(verts[i2].a, bary[2]),
    );
    let point_b = add3(
        add3(mul3(verts[i0].b, bary[0]), mul3(verts[i1].b, bary[1])),
        mul3(verts[i2].b, bary[2]),
    );

    Some(ConvexContact {
        point_a,
        point_b,
        normal: best_face.normal,
        depth: best_face.dist,
    })
}

/// Compute exact polyhedral volume, center of mass, mass, and diagonal inertia tensor of a
/// closed outward-wound [`gauge_geom::geo::GeoTable`] via the Divergence Theorem (Mirtich 1996).
pub fn polyhedral_mass_properties(
    geo: &gauge_geom::geo::GeoTable,
    density: f64,
) -> super::PolyhedralInertia {
    let tris = geo.triangulate_point_indices();
    let mut vol6 = 0.0;
    let mut com_num = [0.0; 3];
    for [i0, i1, i2] in &tris {
        let a = geo.positions[*i0 as usize];
        let b = geo.positions[*i1 as usize];
        let c = geo.positions[*i2 as usize];
        let dv6 = dot3(a, cross3(b, c));
        vol6 += dv6;
        com_num = add3(com_num, mul3(add3(add3(a, b), c), dv6));
    }
    let volume = (vol6 / 6.0).abs();
    let com = if vol6.abs() > 1e-12 {
        mul3(com_num, 1.0 / (4.0 * vol6))
    } else if !geo.positions.is_empty() {
        let sum = geo.positions.iter().fold([0.0; 3], |acc, &p| add3(acc, p));
        mul3(sum, 1.0 / geo.positions.len() as f64)
    } else {
        [0.0; 3]
    };

    let mass = (volume * density.max(1e-6)).max(1e-6);

    let mut second = [0.0; 3];
    for [i0, i1, i2] in &tris {
        let a = sub3(geo.positions[*i0 as usize], com);
        let b = sub3(geo.positions[*i1 as usize], com);
        let c = sub3(geo.positions[*i2 as usize], com);
        let dv = dot3(a, cross3(b, c)) / 6.0;
        let dm = dv * density.max(1e-6);
        for k in 0..3 {
            let s =
                a[k] * a[k] + b[k] * b[k] + c[k] * c[k] + a[k] * b[k] + b[k] * c[k] + c[k] * a[k];
            second[k] += dm * s / 10.0;
        }
    }
    let mut max_r2 = 0.0f64;
    for &p in &geo.positions {
        let d = sub3(p, com);
        max_r2 = max_r2.max(dot3(d, d));
    }
    let r = max_r2.sqrt().max(1e-4);
    let min_i = (0.1 * mass * r * r).max(1e-8);
    let ixx = (second[1] + second[2]).abs().max(min_i);
    let iyy = (second[0] + second[2]).abs().max(min_i);
    let izz = (second[0] + second[1]).abs().max(min_i);

    super::PolyhedralInertia {
        volume,
        mass,
        center_of_mass: com,
        inertia_diag: [ixx, iyy, izz],
        bounding_radius: r,
    }
}

pub(super) fn shard_contact(
    a: &super::FracturePiece,
    b: &super::FracturePiece,
    pad: f64,
    apart: &mut Option<[f64; 3]>,
) -> Option<ConvexContact> {
    let (va, vb) = (&a.local_vertices, &b.local_vertices);
    if va.len() >= 4 && vb.len() >= 4 {
        return gjk_epa_convex_again(a.pose, va, b.pose, vb, apart);
    }
    let delta = sub3(b.pose.trans, a.pose.trans);
    let dist = len3(delta);
    let min_sep = 0.65 * (a.bounding_radius + b.bounding_radius) + pad;
    if dist < min_sep {
        let normal = if dist > 1e-10 {
            mul3(delta, 1.0 / dist)
        } else {
            [0.0, 1.0, 0.0]
        };
        let mid = mul3(add3(a.pose.trans, b.pose.trans), 0.5);
        Some(ConvexContact {
            point_a: mid,
            point_b: mid,
            normal,
            depth: min_sep - dist,
        })
    } else {
        None
    }
}

pub(super) fn effective_inv_mass(
    p: &super::FracturePiece,
    r_world: [f64; 3],
    dir: [f64; 3],
) -> f64 {
    if p.inv_mass <= 0.0 {
        return 0.0;
    }
    let rxn = cross3(r_world, dir);
    let rxn_loc = p.pose.rot.conjugate().rotate_vec(rxn);
    let rot_term = rxn_loc[0] * rxn_loc[0] * p.inv_inertia_local[0]
        + rxn_loc[1] * rxn_loc[1] * p.inv_inertia_local[1]
        + rxn_loc[2] * rxn_loc[2] * p.inv_inertia_local[2];
    p.inv_mass + rot_term
}

pub(super) fn angular_inv_inertia(p: &super::FracturePiece, axis_world: [f64; 3]) -> f64 {
    if p.inv_mass <= 0.0 {
        return 0.0;
    }
    let ax_loc = p.pose.rot.conjugate().rotate_vec(axis_world);
    ax_loc[0] * ax_loc[0] * p.inv_inertia_local[0]
        + ax_loc[1] * ax_loc[1] * p.inv_inertia_local[1]
        + ax_loc[2] * ax_loc[2] * p.inv_inertia_local[2]
}

pub(super) fn apply_positional_impulse(
    p: &mut super::FracturePiece,
    r_world: [f64; 3],
    p_vec: [f64; 3],
) {
    if p.inv_mass <= 0.0 {
        return;
    }
    p.pose.trans = add3(p.pose.trans, mul3(p_vec, p.inv_mass));
    let tau = cross3(r_world, p_vec);
    apply_angular_correction(p, tau);
}

pub(super) fn apply_angular_correction(p: &mut super::FracturePiece, tau_world: [f64; 3]) {
    if p.inv_mass <= 0.0 {
        return;
    }
    let tau_loc = p.pose.rot.conjugate().rotate_vec(tau_world);
    let dtheta_loc = [
        tau_loc[0] * p.inv_inertia_local[0],
        tau_loc[1] * p.inv_inertia_local[1],
        tau_loc[2] * p.inv_inertia_local[2],
    ];
    let dtheta = p.pose.rot.rotate_vec(dtheta_loc);
    let mag = len3(dtheta);
    if mag > 1e-12 {
        let dq = gauge_geom::lie::Quat::from_axis_angle(mul3(dtheta, 1.0 / mag), mag);
        p.pose.rot = (dq * p.pose.rot).normalized();
    }
}

pub(super) fn apply_velocity_impulse(
    p: &mut super::FracturePiece,
    r_world: [f64; 3],
    j_vec: [f64; 3],
) {
    if p.inv_mass <= 0.0 {
        return;
    }
    p.vel = add3(p.vel, mul3(j_vec, p.inv_mass));
    let tau = cross3(r_world, j_vec);
    let tau_loc = p.pose.rot.conjugate().rotate_vec(tau);
    let dw_loc = [
        tau_loc[0] * p.inv_inertia_local[0],
        tau_loc[1] * p.inv_inertia_local[1],
        tau_loc[2] * p.inv_inertia_local[2],
    ];
    p.omega = add3(p.omega, p.pose.rot.rotate_vec(dw_loc));
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_geom::lie::Quat;

    fn unit_cube_verts(half: f64) -> Vec<[f64; 3]> {
        vec![
            [-half, -half, -half],
            [half, -half, -half],
            [-half, half, -half],
            [half, half, -half],
            [-half, -half, half],
            [half, -half, half],
            [-half, half, half],
            [half, half, half],
        ]
    }

    #[test]
    fn gjk_epa_exact_depth_and_normal_on_overlapping_and_rotated_cubes() {
        let verts = unit_cube_verts(0.5);
        // Separated cubes along X: center distance 1.05 > 1.0 -> no contact.
        let sep = gjk_epa_convex(
            Se3::from_translation([0.0, 0.0, 0.0]),
            &verts,
            Se3::from_translation([1.05, 0.0, 0.0]),
            &verts,
        );
        assert!(sep.is_none(), "separated cubes must not collide");

        // Overlapping cubes along X by 0.15 m.
        let hit = gjk_epa_convex(
            Se3::from_translation([0.0, 0.0, 0.0]),
            &verts,
            Se3::from_translation([0.85, 0.0, 0.0]),
            &verts,
        )
        .expect("overlapping cubes must collide");
        assert!(
            (hit.depth - 0.15).abs() < 1e-4,
            "expected penetration 0.15, got {}",
            hit.depth
        );
        assert!(
            hit.normal[0] > 0.99,
            "normal must point from A to B (+X), got {:?}",
            hit.normal
        );

        // 45-degree rotated cube touching corner into flat cube: half-diagonal is sqrt(2)*0.5 = 0.70710678.
        let rot45 = Quat::from_axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_4);
        let expected_touch = 0.5 + 0.5 * std::f64::consts::SQRT_2;
        let offset = expected_touch - 0.08;
        let hit_rot = gjk_epa_convex(
            Se3::from_translation([0.0, 0.0, 0.0]),
            &verts,
            Se3::new(rot45, [offset, 0.0, 0.0]),
            &verts,
        )
        .expect("rotated corner penetration must collide");
        assert!(
            (hit_rot.depth - 0.08).abs() < 1e-3,
            "expected rotated penetration 0.08, got {}",
            hit_rot.depth
        );
    }

    #[test]
    fn a_remembered_direction_does_not_change_the_contact() {
        let verts = unit_cube_verts(0.5);
        let (mut apart, mut remembered, mut hits) = (None, 0, 0);
        for i in 0..400 {
            let t = f64::from(i) * 0.02;
            // The second cube turns and swings in and out of the first.
            let axis = [0.6, 0.0, 0.8];
            let pose = Se3::new(
                Quat::from_axis_angle(axis, 0.7 * t),
                [1.3 + 0.5 * (1.1 * t).sin(), 0.3 * (0.9 * t).cos(), 0.1 * t],
            );
            let before = apart;
            let again = gjk_epa_convex_again(Se3::IDENTITY, &verts, pose, &verts, &mut apart);
            let new = gjk_epa_convex(Se3::IDENTITY, &verts, pose, &verts);
            let parts = |c: ConvexContact| (c.point_a, c.point_b, c.normal, c.depth);
            assert_eq!(again.map(parts), new.map(parts), "at step {i}");
            hits += usize::from(new.is_some());
            remembered += usize::from(new.is_none() && before.is_some() && before == apart);
        }
        assert!(hits > 50 && remembered > 100, "{hits} {remembered}");
    }

    #[test]
    fn bvh_broadphase_matches_bruteforce_exactly() {
        let mut aabbs = Vec::with_capacity(64);
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f64 / ((1u64 << 53) as f64)
        };
        for _ in 0..64 {
            let cx = next() * 10.0;
            let cy = next() * 10.0;
            let cz = next() * 10.0;
            let r = 0.3 + next() * 0.6;
            aabbs.push(([cx - r, cy - r, cz - r], [cx + r, cy + r, cz + r]));
        }
        let bvh_pairs = broadphase_aabb_pairs(&aabbs);
        let mut brute = Vec::new();
        for i in 0..aabbs.len() {
            for j in (i + 1)..aabbs.len() {
                if aabb_overlap(aabbs[i].0, aabbs[i].1, aabbs[j].0, aabbs[j].1) {
                    brute.push((i, j));
                }
            }
        }
        assert_eq!(bvh_pairs, brute);
    }
}
