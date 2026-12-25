//! Conservative-Advancement Rigid Body Continuous Collision Detection (CCD) on $SE(3)$.
//!
//! Only activates for dynamic bodies whose substep displacement exceeds `0.4 * min_extent`, so
//! ordinary slow motion incurs zero overhead and stays bit-identical. When a high-speed body would
//! otherwise skip across a thin wall, plane, triangle mesh, or sparse SDF, clamps its predicted
//! pose to a microscopic front-face contact depth so XPBD projection and restitution immediately
//! resolve the impact cleanly with zero tunneling.

use super::extended_contacts::{self, child_dyn_body, MAX_COMPOUND_DEPTH};
use super::{
    add, apply_point, closest_point_on_triangle, cross, dot, inverse_apply_point, norm, scale,
    scale_f64, sub, val3, DynBody, QuatS, Vec3,
};
use crate::world::{Collider, ParticleFieldSpec, SimParticle};
use gauge_geom::dual::SimScalar;
use gauge_geom::lie::Se3;

/// Conservative minimum radius/half-extent used to gate Rigid Body CCD.
fn collider_min_extent(col: &Collider, depth: usize) -> f64 {
    if depth >= MAX_COMPOUND_DEPTH {
        return 0.05;
    }
    match col {
        Collider::Sphere { radius } => radius.max(1e-4),
        Collider::Box { half_extents } => half_extents[0]
            .min(half_extents[1])
            .min(half_extents[2])
            .max(1e-4),
        Collider::Capsule { radius, .. } => radius.max(1e-4),
        Collider::Cup {
            outer_radius,
            inner_radius,
            bottom_thickness,
            ..
        } => (outer_radius - inner_radius)
            .abs()
            .min(*bottom_thickness)
            .max(1e-4),
        Collider::ConvexHull {
            bounding_radius, ..
        } => (0.5 * bounding_radius).max(1e-4),
        Collider::Compound(parts) => parts
            .iter()
            .map(|(_, c)| collider_min_extent(c, depth + 1))
            .fold(f64::INFINITY, f64::min)
            .clamp(1e-4, 1.0),
        Collider::SignedDistanceField(sdf) => sdf.voxel_size().max(1e-4),
        Collider::Plane { .. } | Collider::TriangleMesh(_) => f64::INFINITY,
    }
}

/// Support radius of a dynamic body along unit direction `dir` (world coordinates).
fn body_support_radius<S: SimScalar>(body: &DynBody<'_, S>, dir: [f64; 3], depth: usize) -> f64 {
    if depth >= MAX_COMPOUND_DEPTH {
        return 0.0;
    }
    let rot = body.rot.to_quat();
    match body.collider {
        Collider::Sphere { radius } => *radius,
        Collider::Box { half_extents } => {
            let [ax, ay, az] = rot.to_basis();
            dot(ax, dir).abs() * half_extents[0]
                + dot(ay, dir).abs() * half_extents[1]
                + dot(az, dir).abs() * half_extents[2]
        }
        Collider::Capsule { radius, length } => {
            let [_, _, az] = rot.to_basis();
            radius + 0.5 * length.max(0.0) * dot(az, dir).abs()
        }
        Collider::Cup {
            outer_radius,
            height,
            ..
        } => {
            let local_d = rot.inverse().rotate_vec(dir);
            let radial = (local_d[0] * local_d[0] + local_d[2] * local_d[2]).sqrt() * outer_radius;
            let vertical = if local_d[1] > 0.0 {
                local_d[1] * height
            } else {
                0.0
            };
            (radial + vertical).max(0.0)
        }
        Collider::ConvexHull {
            vertices,
            bounding_radius,
        } => {
            if vertices.is_empty() {
                return *bounding_radius;
            }
            let local_d = rot.inverse().rotate_vec(dir);
            vertices
                .iter()
                .map(|&v| dot(v, local_d))
                .fold(0.0_f64, f64::max)
        }
        Collider::Compound(parts) => parts
            .iter()
            .map(|(se3, col)| {
                let child = child_dyn_body(body, *se3, col);
                let shift = dot(rot.rotate_vec(se3.trans), dir);
                (shift + body_support_radius(&child, dir, depth + 1)).max(0.0)
            })
            .fold(0.0_f64, f64::max),
        _ => collider_min_extent(body.collider, depth),
    }
}

/// Exact ray-vs-AABB slab intersection on `t in [0, 1]` for segment `p0 -> p1` against
/// `[-ext, +ext]`. Returns `Some(t_enter)` strictly when the segment enters the box interior from
/// outside (ignoring tangentially touching or outward-exiting trajectories).
fn segment_aabb_toi(p0: [f64; 3], p1: [f64; 3], ext: [f64; 3]) -> Option<f64> {
    let d = sub(p1, p0);
    let mut t_min = 0.0_f64;
    let mut t_max = 1.0_f64;
    for k in 0..3 {
        if d[k].abs() <= 1e-12 {
            if p0[k] < -ext[k] || p0[k] > ext[k] {
                return None;
            }
        } else {
            let inv = 1.0 / d[k];
            let mut t1 = (-ext[k] - p0[k]) * inv;
            let mut t2 = (ext[k] - p0[k]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return None;
            }
        }
    }
    // Require a strictly positive penetration interval (`t_max > t_min + 1e-9`) so a rebounding
    // body resting on the boundary (`t_min = t_max = 0`) and moving away is never clamped.
    if t_max <= t_min + 1e-9 {
        return None;
    }
    let started_inside =
        p0[0].abs() < ext[0] - 1e-6 && p0[1].abs() < ext[1] - 1e-6 && p0[2].abs() < ext[2] - 1e-6;
    if started_inside {
        return None;
    }
    (0.0..=1.0).contains(&t_min).then_some(t_min)
}

/// Compute earliest conservative-advancement Time of Impact `(toi, obs_half_thickness)` for a
/// dynamic body moving linearly from `p0` to `p1` against a single static collider.
fn swept_toi_vs_static<S: SimScalar>(
    dyn_body: &DynBody<'_, S>,
    p0: [f64; 3],
    p1: [f64; 3],
    obs: &DynBody<'_, S>,
    depth: usize,
) -> Option<(f64, f64)> {
    if depth >= MAX_COMPOUND_DEPTH {
        return None;
    }
    let disp = sub(p1, p0);
    let disp_len = norm(disp);
    let r_min = collider_min_extent(dyn_body.collider, 0);

    match obs.collider {
        Collider::Plane { normal, offset } => {
            let n = *normal;
            let r_proj = body_support_radius(dyn_body, [-n[0], -n[1], -n[2]], 0);
            let d0 = dot(p0, n) - offset - r_proj;
            let d1 = dot(p1, n) - offset - r_proj;
            if d0 >= -1e-6 && d1 < 0.0 {
                let denom = d0 - d1;
                if denom > 1e-12 {
                    return Some(((d0 / denom).clamp(0.0, 1.0), r_min));
                }
            }
            None
        }
        Collider::Box { half_extents } => {
            let obs_pose = Se3::new(obs.rot.to_quat(), val3(obs.trans));
            let obs_inv = obs_pose.inverse();
            let lp0 = obs_inv.apply_point(p0);
            let lp1 = obs_inv.apply_point(p1);
            let [bx, by, bz] = obs_pose.rot.to_basis();
            let inflated = [
                half_extents[0] + body_support_radius(dyn_body, bx, 0),
                half_extents[1] + body_support_radius(dyn_body, by, 0),
                half_extents[2] + body_support_radius(dyn_body, bz, 0),
            ];
            let toi = segment_aabb_toi(lp0, lp1, inflated)?;
            let obs_thick = half_extents[0]
                .min(half_extents[1])
                .min(half_extents[2])
                .max(1e-4);
            Some((toi, obs_thick))
        }
        Collider::Sphere { radius } => {
            let c = val3(obs.trans);
            let r_sum = radius + r_min;
            let m = sub(p0, c);
            let a = dot(disp, disp);
            let b = dot(m, disp);
            let c_val = dot(m, m) - r_sum * r_sum;
            if c_val <= 0.0 || b >= 0.0 || a <= 1e-18 {
                return None;
            }
            let disc = b * b - a * c_val;
            if disc < 0.0 {
                return None;
            }
            let t = (-b - disc.sqrt()) / a;
            (0.0..=1.0).contains(&t).then_some((t, *radius))
        }
        Collider::TriangleMesh(mesh) => {
            if mesh.is_empty() {
                return None;
            }
            let obs_pose = Se3::new(obs.rot.to_quat(), val3(obs.trans));
            let obs_inv = obs_pose.inverse();
            let lp0 = obs_inv.apply_point(p0);
            let lp1 = obs_inv.apply_point(p1);
            let seg = sub(lp1, lp0);
            let pad = r_min + 1e-3;
            let q_min = [0, 1, 2].map(|k| lp0[k].min(lp1[k]) - pad);
            let q_max = [0, 1, 2].map(|k| lp0[k].max(lp1[k]) + pad);
            let mut best_t = f64::INFINITY;
            mesh.query_aabb(q_min, q_max, |tri_idx| {
                let [v0, v1, v2] = mesh.triangles()[tri_idx];
                let nf = mesh.normals()[tri_idx];
                let d0 = dot(sub(lp0, v0), nf);
                let d1 = dot(sub(lp1, v0), nf);
                let side = if d0 >= 0.0 { 1.0 } else { -1.0 };
                let s0 = d0 * side - r_min;
                let s1 = d1 * side - r_min;
                if s0 >= -1e-6 && s1 < 0.0 {
                    let denom = s0 - s1;
                    if denom > 1e-12 {
                        let t = (s0 / denom).clamp(0.0, 1.0);
                        if t < best_t {
                            let pt = add(lp0, scale(seg, t));
                            let closest = closest_point_on_triangle(pt, v0, v1, v2);
                            let diff = sub(pt, closest);
                            if dot(diff, diff) <= (r_min + 1e-3) * (r_min + 1e-3) {
                                best_t = t;
                            }
                        }
                    }
                }
            });
            best_t.is_finite().then_some((best_t, r_min))
        }
        Collider::SignedDistanceField(sdf) => {
            // Exact Hart/Mirtich Conservative Advancement sphere-tracing along `lp0 -> lp1`
            // leveraging the 1-Lipschitz SDF property `|phi(x) - phi(y)| <= ||x - y||`.
            let obs_pose = Se3::new(obs.rot.to_quat(), val3(obs.trans));
            let obs_inv = obs_pose.inverse();
            let lp0 = obs_inv.apply_point(p0);
            let lp1 = obs_inv.apply_point(p1);
            let seg = sub(lp1, lp0);
            let mut t = 0.0_f64;
            for _ in 0..32 {
                let pt = add(lp0, scale(seg, t));
                let clearance = sdf.sample(pt) - r_min;
                if clearance <= 1e-4 {
                    return (t > 0.0).then_some((t, sdf.voxel_size().max(1e-3)));
                }
                let dt_step = (clearance / disp_len.max(1e-12)).max(1e-3);
                t += dt_step;
                if t >= 1.0 {
                    break;
                }
            }
            None
        }
        Collider::Compound(parts) => {
            let mut best: Option<(f64, f64)> = None;
            for (local_se3, child_col) in parts.iter() {
                let child = child_dyn_body(obs, *local_se3, child_col);
                if let Some((t, thick)) = swept_toi_vs_static(dyn_body, p0, p1, &child, depth + 1)
                    && best.is_none_or(|(bt, _)| t < bt)
                {
                    best = Some((t, thick));
                }
            }
            best
        }
        Collider::Capsule { radius, length } => {
            let obs_pose = Se3::new(obs.rot.to_quat(), val3(obs.trans));
            let obs_inv = obs_pose.inverse();
            let lp0 = obs_inv.apply_point(p0);
            let lp1 = obs_inv.apply_point(p1);
            let seg = sub(lp1, lp0);
            let mut t = 0.0_f64;
            for _ in 0..32 {
                let pt = add(lp0, scale(seg, t));
                let clearance =
                    crate::world::capsule_sdf_and_normal(pt, *radius, *length).0 - r_min;
                if clearance <= 1e-4 {
                    return (t > 0.0).then_some((t, radius.max(1e-3)));
                }
                let dt_step = (clearance / disp_len.max(1e-12)).max(1e-3);
                t += dt_step;
                if t >= 1.0 {
                    break;
                }
            }
            None
        }
        Collider::Cup {
            outer_radius,
            inner_radius,
            height,
            bottom_thickness,
        } => {
            let obs_pose = Se3::new(obs.rot.to_quat(), val3(obs.trans));
            let obs_inv = obs_pose.inverse();
            let lp0 = obs_inv.apply_point(p0);
            let lp1 = obs_inv.apply_point(p1);
            let seg = sub(lp1, lp0);
            let wall_thick = (outer_radius - inner_radius)
                .abs()
                .min(*bottom_thickness)
                .max(1e-3);
            let mut t = 0.0_f64;
            for _ in 0..32 {
                let pt = add(lp0, scale(seg, t));
                let clearance = crate::world::cup_sdf(
                    pt,
                    *outer_radius,
                    *inner_radius,
                    *height,
                    *bottom_thickness,
                ) - r_min;
                if clearance <= 1e-4 {
                    return (t > 0.0).then_some((t, wall_thick));
                }
                let dt_step = (clearance / disp_len.max(1e-12)).max(1e-3);
                t += dt_step;
                if t >= 1.0 {
                    break;
                }
            }
            None
        }
        Collider::ConvexHull {
            bounding_radius, ..
        } => {
            let c = val3(obs.trans);
            let r_sum = bounding_radius + r_min;
            let m = sub(p0, c);
            let a = dot(disp, disp);
            let b = dot(m, disp);
            let c_val = dot(m, m) - r_sum * r_sum;
            if c_val <= 0.0 || b >= 0.0 || a <= 1e-18 {
                return None;
            }
            let disc = b * b - a * c_val;
            if disc < 0.0 {
                return None;
            }
            let t = (-b - disc.sqrt()) / a;
            (0.0..=1.0).contains(&t).then_some((t, *bounding_radius))
        }
    }
}

/// Swept dynamic-dynamic Time-of-Impact `(toi, pair_thick)` in body `b`'s moving frame using
/// relative displacement `p1_rel = p0_a + (disp_a - disp_b)`.
fn swept_toi_dynamic_pair<S: SimScalar>(
    a: &DynBody<'_, S>,
    p0_a: [f64; 3],
    disp_a: [f64; 3],
    b: &DynBody<'_, S>,
    p0_b: [f64; 3],
    disp_b: [f64; 3],
) -> Option<(f64, f64)> {
    let rel_disp = sub(disp_a, disp_b);
    let rel_len = norm(rel_disp);
    let r_a = collider_min_extent(a.collider, 0);
    let r_b = collider_min_extent(b.collider, 0);
    if rel_len <= 0.4 * r_a.min(r_b) || !rel_len.is_finite() {
        return None;
    }
    let p1_rel = add(p0_a, rel_disp);
    match b.collider {
        Collider::Box { half_extents } => {
            let b_pose = Se3::new(b.rot.to_quat(), p0_b);
            let b_inv = b_pose.inverse();
            let lp0 = b_inv.apply_point(p0_a);
            let lp1 = b_inv.apply_point(p1_rel);
            let [bx, by, bz] = b_pose.rot.to_basis();
            let inflated = [
                half_extents[0] + body_support_radius(a, bx, 0),
                half_extents[1] + body_support_radius(a, by, 0),
                half_extents[2] + body_support_radius(a, bz, 0),
            ];
            let toi = segment_aabb_toi(lp0, lp1, inflated)?;
            Some((toi, r_a.min(r_b)))
        }
        Collider::Sphere { radius } => {
            let r_sum = *radius + body_support_radius(a, scale(rel_disp, 1.0 / rel_len), 0);
            let m = sub(p0_a, p0_b);
            let qa = dot(rel_disp, rel_disp);
            let qb = dot(m, rel_disp);
            let qc = dot(m, m) - r_sum * r_sum;
            if qc <= 0.0 || qb >= 0.0 || qa <= 1e-18 {
                return None;
            }
            let disc = qb * qb - qa * qc;
            if disc < 0.0 {
                return None;
            }
            let t = (-qb - disc.sqrt()) / qa;
            (0.0..=1.0).contains(&t).then_some((t, r_a.min(*radius)))
        }
        Collider::ConvexHull {
            bounding_radius, ..
        } => {
            let r_sum = *bounding_radius + r_a;
            let m = sub(p0_a, p0_b);
            let qa = dot(rel_disp, rel_disp);
            let qb = dot(m, rel_disp);
            let qc = dot(m, m) - r_sum * r_sum;
            if qc <= 0.0 || qb >= 0.0 || qa <= 1e-18 {
                return None;
            }
            let disc = qb * qb - qa * qc;
            if disc < 0.0 {
                return None;
            }
            let t = (-qb - disc.sqrt()) / qa;
            (0.0..=1.0)
                .contains(&t)
                .then_some((t, r_a.min(*bounding_radius)))
        }
        _ => None,
    }
}

/// Execute Conservative-Advancement Rigid Body CCD (dynamic-vs-static and fast dynamic-vs-dynamic)
/// right after symplectic prediction.
pub(super) fn apply_rigid_ccd<S: SimScalar>(
    bodies: &mut [DynBody<'_, S>],
    prev_trans: &[Vec3<S>],
    prev_rot: &[QuatS<S>],
    t_sub_flicks: i64,
) {
    let nb = bodies.len();
    let mut t_clamps = vec![1.0f64; nb];

    for i in 0..nb {
        if !bodies[i].is_dynamic() || !bodies[i].is_active_at(t_sub_flicks) {
            continue;
        }
        let p0 = val3(prev_trans[i]);
        let p1 = val3(bodies[i].trans);
        let disp = sub(p1, p0);
        let disp_len = norm(disp);
        let r_min = collider_min_extent(bodies[i].collider, 0);
        if disp_len <= 0.4 * r_min || !disp_len.is_finite() {
            continue;
        }

        let mut min_hit: Option<(f64, f64)> = None;
        for j in 0..nb {
            if i == j || bodies[j].is_dynamic() || !bodies[j].is_active_at(t_sub_flicks) {
                continue;
            }
            if let Some((toi, obs_thick)) = swept_toi_vs_static(&bodies[i], p0, p1, &bodies[j], 0)
                && min_hit.is_none_or(|(bt, _)| toi < bt)
            {
                min_hit = Some((toi, obs_thick));
            }
        }

        if let Some((toi, obs_thick)) = min_hit {
            let embed = (0.04 * r_min).min(0.25 * obs_thick).min(2e-3);
            t_clamps[i] = t_clamps[i].min((toi + embed / disp_len).min(1.0));
        }
    }

    // Dynamic-dynamic swept pair TOI clamping prevents fast projectiles from tunneling dynamic walls.
    for i in 0..nb {
        if !bodies[i].is_dynamic() || !bodies[i].is_active_at(t_sub_flicks) {
            continue;
        }
        let p0_i = val3(prev_trans[i]);
        let d_i = sub(val3(bodies[i].trans), p0_i);
        let r_i = collider_min_extent(bodies[i].collider, 0);
        for j in (i + 1)..nb {
            if !bodies[j].is_dynamic() || !bodies[j].is_active_at(t_sub_flicks) {
                continue;
            }
            let p0_j = val3(prev_trans[j]);
            let d_j = sub(val3(bodies[j].trans), p0_j);
            let r_j = collider_min_extent(bodies[j].collider, 0);
            let rel_len = norm(sub(d_i, d_j));
            if rel_len <= 0.4 * r_i.min(r_j) || !rel_len.is_finite() {
                continue;
            }
            let hit = swept_toi_dynamic_pair(&bodies[i], p0_i, d_i, &bodies[j], p0_j, d_j)
                .or_else(|| swept_toi_dynamic_pair(&bodies[j], p0_j, d_j, &bodies[i], p0_i, d_i));
            if let Some((toi, thick)) = hit {
                let embed = (0.04 * thick).min(2e-3);
                let tc = (toi + embed / rel_len).min(1.0);
                t_clamps[i] = t_clamps[i].min(tc);
                t_clamps[j] = t_clamps[j].min(tc);
            }
        }
    }

    for i in 0..nb {
        let t_clamp = t_clamps[i];
        if t_clamp < 1.0 {
            let disp_s = sub(bodies[i].trans, prev_trans[i]);
            bodies[i].trans = add(prev_trans[i], scale_f64(disp_s, t_clamp));
            let dq = bodies[i].rot.mul(prev_rot[i].inverse());
            let dtheta = dq.log();
            bodies[i].rot = QuatS::exp(scale_f64(dtheta, t_clamp))
                .mul(prev_rot[i])
                .normalized();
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

/// Swept-segment particle collision against the floor and all active rigid-body colliders.
pub(super) fn collide_particle(
    p: &mut SimParticle,
    prev_pos: [f64; 3],
    pf: &ParticleFieldSpec,
    bodies: &[DynBody<'_, f64>],
    bounce: f64,
    time_flicks: i64,
) {
    if let Some(floor_y) = pf.floor_y
        && p.pos[1] > floor_y
    {
        p.pos[1] = floor_y;
        if p.vel[1] > 0.0 {
            p.vel[1] = -p.vel[1] * bounce;
            p.vel[0] *= 1.0 - 0.15 * (1.0 - bounce);
        }
    }
    for body in bodies {
        if body.is_active_at(time_flicks) {
            collide_particle_body(p, prev_pos, body, bounce, 0);
        }
    }
}

pub(super) fn collide_particle_body(
    p: &mut SimParticle,
    prev_pos: [f64; 3],
    body: &DynBody<'_, f64>,
    bounce: f64,
    depth: usize,
) {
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
                return;
            }
            let p0 = inverse_apply_point(body.trans, body.rot, prev_pos);
            let p1 = inverse_apply_point(body.trans, body.rot, p.pos);
            let eps = 1e-5;
            let q_min = [0, 1, 2].map(|k| p0[k].min(p1[k]) - eps);
            let q_max = [0, 1, 2].map(|k| p0[k].max(p1[k]) + eps);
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
        Collider::ConvexHull { .. }
        | Collider::Compound(_)
        | Collider::SignedDistanceField(_)
        | Collider::Capsule { .. }
        | Collider::Cup { .. } => {
            extended_contacts::collide_particle_extended(p, prev_pos, body, bounce, depth);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::solver::step_world;
    use crate::world::{RigidBody, WorldSpec};

    #[test]
    fn rigid_ccd_prevents_high_speed_thin_wall_tunneling() {
        // Thin 2 cm static wall at x = 0 (`half_extents = [0.01, 2.0, 2.0]`).
        let mut wall = RigidBody::dynamic_box([0.0, 0.0, 0.0], [0.0; 3], [0.01, 2.0, 2.0], 1.0);
        wall.inv_mass = 0.0;
        wall.inv_inertia = [0.0; 3];
        wall.restitution = 0.8;

        // 200 m/s sphere projectile (`r = 0.05`, moves 0.42 m/substep — 21x thicker than wall!).
        let mut bullet_sphere =
            RigidBody::dynamic_sphere([-0.5, 0.0, 0.0], [200.0, 0.0, 0.0], 0.05, 0.5);
        bullet_sphere.restitution = 0.8;

        // 200 m/s box projectile hitting the same 2 cm wall at a separate y offset.
        let mut bullet_box =
            RigidBody::dynamic_box([-0.5, 0.5, 0.0], [200.0, 0.0, 0.0], [0.04, 0.04, 0.04], 0.5);
        bullet_box.restitution = 0.8;

        let spec = WorldSpec {
            gravity: [0.0, 0.0, 0.0],
            substeps: 4,
            bodies: vec![wall, bullet_sphere, bullet_box],
            ..Default::default()
        };
        let mut state = spec.initial_state();
        for _ in 0..8 {
            step_world(&spec, &mut state);
            assert!(
                state.bodies[1].pose.trans[0] < 0.0,
                "high-speed sphere tunneled past x=0 wall: x={}",
                state.bodies[1].pose.trans[0]
            );
            assert!(
                state.bodies[2].pose.trans[0] < 0.0,
                "high-speed box tunneled past x=0 wall: x={}",
                state.bodies[2].pose.trans[0]
            );
        }
        // Both projectiles must have cleanly rebounded back toward -x.
        assert!(
            state.bodies[1].twist.v[0] < -100.0,
            "sphere should rebound strongly, vx={}",
            state.bodies[1].twist.v[0]
        );
        assert!(
            state.bodies[2].twist.v[0] < -100.0,
            "box should rebound strongly, vx={}",
            state.bodies[2].twist.v[0]
        );
    }

    #[test]
    fn rigid_ccd_stops_high_speed_sphere_against_thin_triangle_mesh() {
        // Zero-thickness static vertical quad at x = 0.
        let tris = vec![
            [[0.0, -2.0, -2.0], [0.0, 2.0, -2.0], [0.0, 2.0, 2.0]],
            [[0.0, -2.0, -2.0], [0.0, 2.0, 2.0], [0.0, -2.0, 2.0]],
        ];
        let wall_mesh = RigidBody::static_mesh(tris, 0.8, 0.1);
        let mut bullet = RigidBody::dynamic_sphere([-0.4, 0.0, 0.0], [200.0, 0.0, 0.0], 0.05, 0.5);
        bullet.restitution = 0.8;

        let spec = WorldSpec {
            gravity: [0.0, 0.0, 0.0],
            substeps: 4,
            bodies: vec![wall_mesh, bullet],
            ..Default::default()
        };
        let mut state = spec.initial_state();
        for _ in 0..8 {
            step_world(&spec, &mut state);
            assert!(
                state.bodies[1].pose.trans[0] < 0.0,
                "sphere tunneled past zero-thickness triangle mesh: x={}",
                state.bodies[1].pose.trans[0]
            );
        }
        assert!(
            state.bodies[1].twist.v[0] < -100.0,
            "sphere should rebound off thin mesh, vx={}",
            state.bodies[1].twist.v[0]
        );
    }

    #[test]
    fn rigid_ccd_prevents_high_speed_dynamic_dynamic_tunneling() {
        let mut left = RigidBody::dynamic_sphere([-0.4, 0.0, 0.0], [180.0, 0.0, 0.0], 0.05, 1.0);
        left.restitution = 0.85;
        let mut right =
            RigidBody::dynamic_box([0.4, 0.0, 0.0], [-180.0, 0.0, 0.0], [0.05, 0.4, 0.4], 1.0);
        right.restitution = 0.85;
        let spec = WorldSpec {
            gravity: [0.0, 0.0, 0.0],
            substeps: 4,
            bodies: vec![left, right],
            ..Default::default()
        };
        let mut state = spec.initial_state();
        for _ in 0..8 {
            step_world(&spec, &mut state);
            assert!(
                state.bodies[0].pose.trans[0] < state.bodies[1].pose.trans[0],
                "fast dynamic sphere tunneled through dynamic box: x_left={}, x_right={}",
                state.bodies[0].pose.trans[0],
                state.bodies[1].pose.trans[0]
            );
        }
        assert!(
            state.bodies[0].twist.v[0] < 0.0 && state.bodies[1].twist.v[0] > 0.0,
            "dynamic pair should exchange momentum and rebound: vx0={}, vx1={}",
            state.bodies[0].twist.v[0],
            state.bodies[1].twist.v[0]
        );
    }
}
