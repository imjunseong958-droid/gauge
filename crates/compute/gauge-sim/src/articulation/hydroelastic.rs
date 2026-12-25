//! Continuous $C^1$ Hydroelastic Contact (Elandt et al. 2019) and link-shape contact queries for
//! Featherstone ABA articulations.
//!
//! Provides exact closed-form integration of a parabolic hydroelastic pressure field over the
//! circular contact cap, yielding globally $C^1$-smooth normal forces, Hunt–Crossley nonlinear
//! dissipation, smooth tangential Coulomb friction, and exact analytical torsional friction torque
//! ($\frac{8}{15} a \mu F_n$) around the contact normal.

use gauge_geom::lie::Se3;
use gauge_geom::skel::{LinkCollider, LinkShape};

use crate::world::Collider;

use super::{add3, dot3, len3, mul3, normalize_or, sub3, ArticulationConfig};

/// Closed-form continuous hydroelastic contact evaluation on a circular contact patch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HydroelasticPatch {
    pub world_point: [f64; 3],
    /// Unit normal pointing into body A (pushing body A out of body B / plane).
    pub world_normal: [f64; 3],
    pub penetration: f64,
    /// Contact disk radius $a$ (m).
    pub patch_radius: f64,
    /// Contact patch area $\pi a^2$ ($\text{m}^2$).
    pub patch_area: f64,
    /// Peak pressure at the center of the contact disk (Pa).
    pub peak_pressure: f64,
    /// Total normal force vector on body A (N), including Hunt–Crossley dissipation.
    pub normal_force: [f64; 3],
    /// Total tangential friction force vector on body A (N).
    pub friction_force: [f64; 3],
    /// Torsional friction torque around the contact normal acting on body A (N·m).
    pub torsional_torque: [f64; 3],
    /// Tangential slip speed at the center of pressure (m/s).
    pub slip_speed: f64,
}

/// Parameters controlling the $C^1$ hydroelastic contact patch force/torque law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HydroelasticParams {
    /// Hydroelastic modulus $E_h$ (Pa).
    pub modulus: f64,
    /// Hunt–Crossley nonlinear dissipation coefficient $d_{\text{hc}}$ (s/m).
    pub hunt_crossley_damping: f64,
    /// Coulomb sliding/torsional friction coefficient $\mu \ge 0$.
    pub friction: f64,
    /// Smooth tangential friction transition speed $v_\epsilon$ (m/s).
    pub slip_regularization: f64,
    /// Smooth torsional friction transition spin $\omega_\epsilon$ (rad/s).
    pub spin_regularization: f64,
}

impl Default for HydroelasticParams {
    fn default() -> Self {
        Self {
            modulus: 2.0e6,
            hunt_crossley_damping: 0.5,
            friction: 0.6,
            slip_regularization: 0.02,
            spin_regularization: 0.1,
        }
    }
}

/// Evaluate the globally $C^1$-smooth analytical hydroelastic normal force $F_n(\delta)$,
/// contact disk radius $a$, and peak pressure $p_0$ for effective radius $R_{\text{eff}} > 0$
/// and penetration $\delta > 0$.
#[inline]
pub fn hydroelastic_normal_force(delta: f64, r_eff: f64, modulus: f64) -> (f64, f64, f64) {
    if !(delta.is_finite() && delta > 0.0 && r_eff > 1e-9 && modulus > 0.0) {
        return (0.0, 0.0, 0.0);
    }
    let pi = std::f64::consts::PI;
    let peak_p = modulus * (delta / r_eff);
    if delta <= r_eff {
        let a2 = (delta * (2.0 * r_eff - delta)).max(0.0);
        let a = a2.sqrt();
        let fn_el = 0.5 * pi * a2 * peak_p;
        (fn_el, a, peak_p)
    } else {
        let a = r_eff;
        let fn_el = 0.5 * pi * modulus * r_eff * delta;
        (fn_el, a, peak_p)
    }
}

fn eval_hydroelastic_patch(
    contact_pt: [f64; 3],
    normal: [f64; 3],
    penetration: f64,
    r_eff: f64,
    v_rel: [f64; 3],
    omega_rel: [f64; 3],
    params: HydroelasticParams,
) -> HydroelasticPatch {
    let (fn_el, a, peak_p) = hydroelastic_normal_force(penetration, r_eff, params.modulus);
    let vn = dot3(v_rel, normal);
    let hc_factor = (1.0 - params.hunt_crossley_damping.max(0.0) * vn).max(0.0);
    let fn_tot = fn_el * hc_factor;
    let normal_force = mul3(normal, fn_tot);

    let vt = sub3(v_rel, mul3(normal, vn));
    let slip = len3(vt);
    let mu = params.friction.max(0.0);
    let friction_force = if slip > 1e-12 && mu > 0.0 && fn_tot > 0.0 {
        let v_eps = params.slip_regularization.max(1e-5);
        let ft_mag = mu * fn_tot * (slip / v_eps).tanh();
        mul3(vt, -ft_mag / slip)
    } else {
        [0.0; 3]
    };

    let omega_n = dot3(omega_rel, normal);
    let torsional_torque = if mu > 0.0 && fn_tot > 0.0 && a > 1e-9 && omega_n.abs() > 1e-12 {
        let w_eps = params.spin_regularization.max(1e-4);
        let tau_max = (8.0 / 15.0) * a * mu * fn_tot;
        mul3(normal, -tau_max * (omega_n / w_eps).tanh())
    } else {
        [0.0; 3]
    };

    HydroelasticPatch {
        world_point: contact_pt,
        world_normal: normal,
        penetration,
        patch_radius: a,
        patch_area: std::f64::consts::PI * a * a,
        peak_pressure: peak_p,
        normal_force,
        friction_force,
        torsional_torque,
        slip_speed: slip,
    }
}

/// Evaluate exact $C^1$ hydroelastic contact patch between a sphere `(center, radius)` and a
/// half-space plane `(plane_normal, plane_offset)` where `dot(x, n) >= offset`.
pub fn hydroelastic_sphere_plane(
    center: [f64; 3],
    radius: f64,
    v_sphere_at_pt: [f64; 3],
    omega_sphere: [f64; 3],
    plane_normal: [f64; 3],
    plane_offset: f64,
    params: HydroelasticParams,
) -> Option<HydroelasticPatch> {
    let n = normalize_or(plane_normal, [0.0, 1.0, 0.0]);
    let dist = dot3(center, n) - plane_offset;
    let pen = radius - dist;
    if !(pen.is_finite() && pen > 0.0) {
        return None;
    }
    let pt = sub3(center, mul3(n, radius - 0.5 * pen));
    Some(eval_hydroelastic_patch(
        pt,
        n,
        pen,
        radius.max(1e-4),
        v_sphere_at_pt,
        omega_sphere,
        params,
    ))
}

/// Evaluate exact $C^1$ hydroelastic contact patch between sphere A `(center_a, radius_a)` and
/// sphere B `(center_b, radius_b)`. Returned forces/torques act on sphere A.
pub fn hydroelastic_sphere_sphere(
    center_a: [f64; 3],
    radius_a: f64,
    v_rel_a_minus_b: [f64; 3],
    omega_rel_a_minus_b: [f64; 3],
    center_b: [f64; 3],
    radius_b: f64,
    params: HydroelasticParams,
) -> Option<HydroelasticPatch> {
    let delta = sub3(center_a, center_b);
    let d = len3(delta);
    let sum_r = radius_a + radius_b;
    let pen = sum_r - d;
    if !(pen.is_finite() && pen > 0.0) {
        return None;
    }
    let n = if d > 1e-10 {
        mul3(delta, 1.0 / d)
    } else {
        [0.0, 1.0, 0.0]
    };
    let r_eff = ((radius_a * radius_b) / sum_r.max(1e-6)).max(1e-4);
    let pt = add3(center_b, mul3(n, radius_b - 0.5 * pen));
    Some(eval_hydroelastic_patch(
        pt,
        n,
        pen,
        r_eff,
        v_rel_a_minus_b,
        omega_rel_a_minus_b,
        params,
    ))
}

/// Represent a link's collider shape as up to 2 world-space bounding contact spheres.
pub(super) fn link_contact_spheres(
    col: &LinkCollider,
    world_pose: Se3,
) -> ([[f64; 3]; 2], usize, f64) {
    match col.shape {
        LinkShape::Sphere { radius } => ([world_pose.trans, [0.0; 3]], 1, radius.max(1e-4)),
        LinkShape::Capsule { radius, length } => {
            let half = 0.5 * length.max(0.0);
            let a = world_pose.apply_point([0.0, 0.0, -half]);
            let b = world_pose.apply_point([0.0, 0.0, half]);
            ([a, b], 2, radius.max(1e-4))
        }
        LinkShape::Box { half_extents } => {
            let r = half_extents[0]
                .min(half_extents[1])
                .min(half_extents[2])
                .max(1e-4);
            let (axis, ext) =
                if half_extents[0] >= half_extents[1] && half_extents[0] >= half_extents[2] {
                    (0, half_extents[0])
                } else if half_extents[1] >= half_extents[2] {
                    (1, half_extents[1])
                } else {
                    (2, half_extents[2])
                };
            let span = (ext - r).max(0.0);
            if span <= 1e-5 {
                ([world_pose.trans, [0.0; 3]], 1, r)
            } else {
                let mut off = [0.0; 3];
                off[axis] = span;
                let a = world_pose.apply_point([-off[0], -off[1], -off[2]]);
                let b = world_pose.apply_point(off);
                ([a, b], 2, r)
            }
        }
    }
}

/// Sphere-vs-Collider signed penetration query returning `(contact_point, outward_normal, depth)`.
pub(super) fn sphere_vs_collider(
    center: [f64; 3],
    radius: f64,
    col: &Collider,
    col_pose: Se3,
) -> Option<([f64; 3], [f64; 3], f64)> {
    match col {
        Collider::Plane { normal, offset } => {
            let n = normalize_or(*normal, [0.0, 1.0, 0.0]);
            let dist = dot3(center, n) - *offset;
            let pen = radius - dist;
            if pen > 0.0 {
                let pt = sub3(center, mul3(n, radius - 0.5 * pen));
                Some((pt, n, pen))
            } else {
                None
            }
        }
        Collider::Sphere { radius: r_other } => {
            let delta = sub3(center, col_pose.trans);
            let d = len3(delta);
            let sum_r = radius + *r_other;
            if d < sum_r {
                let n = if d > 1e-10 {
                    mul3(delta, 1.0 / d)
                } else {
                    [0.0, 1.0, 0.0]
                };
                let pen = sum_r - d;
                let pt = add3(col_pose.trans, mul3(n, *r_other));
                Some((pt, n, pen))
            } else {
                None
            }
        }
        Collider::Box { half_extents } => {
            let local = col_pose.inverse().apply_point(center);
            let clamped = [
                local[0].clamp(-half_extents[0], half_extents[0]),
                local[1].clamp(-half_extents[1], half_extents[1]),
                local[2].clamp(-half_extents[2], half_extents[2]),
            ];
            let diff = sub3(local, clamped);
            let d = len3(diff);
            if d > 1e-10 {
                if d < radius {
                    let n_local = mul3(diff, 1.0 / d);
                    let n_world = col_pose.rot.rotate_vec(n_local);
                    let pt_world = col_pose.apply_point(clamped);
                    let pen = radius - d;
                    Some((pt_world, n_world, pen))
                } else {
                    None
                }
            } else {
                let dx = half_extents[0] - local[0].abs();
                let dy = half_extents[1] - local[1].abs();
                let dz = half_extents[2] - local[2].abs();
                let (n_local, pt_local, face_dist) = if dx <= dy && dx <= dz {
                    let sx = if local[0] >= 0.0 { 1.0 } else { -1.0 };
                    (
                        [sx, 0.0, 0.0],
                        [sx * half_extents[0], local[1], local[2]],
                        dx,
                    )
                } else if dy <= dz {
                    let sy = if local[1] >= 0.0 { 1.0 } else { -1.0 };
                    (
                        [0.0, sy, 0.0],
                        [local[0], sy * half_extents[1], local[2]],
                        dy,
                    )
                } else {
                    let sz = if local[2] >= 0.0 { 1.0 } else { -1.0 };
                    (
                        [0.0, 0.0, sz],
                        [local[0], local[1], sz * half_extents[2]],
                        dz,
                    )
                };
                let n_world = col_pose.rot.rotate_vec(n_local);
                let pt_world = col_pose.apply_point(pt_local);
                Some((pt_world, n_world, radius + face_dist))
            }
        }
        Collider::TriangleMesh(mesh) => {
            let local = col_pose.inverse().apply_point(center);
            let b_min = [local[0] - radius, local[1] - radius, local[2] - radius];
            let b_max = [local[0] + radius, local[1] + radius, local[2] + radius];
            let mut best: Option<([f64; 3], [f64; 3], f64)> = None;
            mesh.query_aabb(b_min, b_max, |ti| {
                let tri = mesh.triangles()[ti];
                let (closest, _) =
                    crate::ipc::closest_point_on_triangle(local, tri[0], tri[1], tri[2]);
                let diff = sub3(local, closest);
                let d = len3(diff);
                if d < radius {
                    let pen = radius - d;
                    if best.is_none_or(|b| pen > b.2) {
                        let n_local = if d > 1e-10 {
                            mul3(diff, 1.0 / d)
                        } else {
                            mesh.normals()[ti]
                        };
                        best = Some((
                            col_pose.apply_point(closest),
                            col_pose.rot.rotate_vec(n_local),
                            pen,
                        ));
                    }
                }
            });
            best
        }
        Collider::SignedDistanceField(sdf) => {
            let local = col_pose.inverse().apply_point(center);
            let d = sdf.sample(local);
            if d < radius {
                let g = sdf.gradient(local);
                let n_local = normalize_or(g, [0.0, 1.0, 0.0]);
                let pt_local = sub3(local, mul3(n_local, d));
                Some((
                    col_pose.apply_point(pt_local),
                    col_pose.rot.rotate_vec(n_local),
                    radius - d,
                ))
            } else {
                None
            }
        }
        Collider::Compound(parts) => {
            let mut best: Option<([f64; 3], [f64; 3], f64)> = None;
            for (local_se3, child_col) in parts.iter() {
                let child_pose = col_pose * *local_se3;
                if let Some(hit) = sphere_vs_collider(center, radius, child_col, child_pose)
                    && best.is_none_or(|b| hit.2 > b.2)
                {
                    best = Some(hit);
                }
            }
            best
        }
        Collider::Capsule {
            radius: r_c,
            length,
        } => {
            let local = col_pose.inverse().apply_point(center);
            let (d, n_local) = crate::world::capsule_sdf_and_normal(local, *r_c, *length);
            if d < radius {
                let pt_local = sub3(local, mul3(n_local, d));
                Some((
                    col_pose.apply_point(pt_local),
                    col_pose.rot.rotate_vec(n_local),
                    radius - d,
                ))
            } else {
                None
            }
        }
        Collider::Cup {
            outer_radius,
            inner_radius,
            height,
            bottom_thickness,
        } => {
            let local = col_pose.inverse().apply_point(center);
            let (d, n_local) = crate::world::cup_sdf_and_normal(
                local,
                *outer_radius,
                *inner_radius,
                *height,
                *bottom_thickness,
            );
            if d < radius {
                let pt_local = sub3(local, mul3(n_local, d));
                Some((
                    col_pose.apply_point(pt_local),
                    col_pose.rot.rotate_vec(n_local),
                    radius - d,
                ))
            } else {
                None
            }
        }
        Collider::ConvexHull {
            bounding_radius, ..
        } => {
            let delta = sub3(center, col_pose.trans);
            let d = len3(delta);
            let sum_r = radius + *bounding_radius;
            if d < sum_r {
                let n = normalize_or(delta, [0.0, 1.0, 0.0]);
                Some((
                    add3(col_pose.trans, mul3(n, *bounding_radius)),
                    n,
                    sum_r - d,
                ))
            } else {
                None
            }
        }
    }
}

/// Packed link-contact query inputs for [`eval_link_contact_forces`].
pub(super) struct ContactEvalInput {
    pub radius: f64,
    pub contact_pt: [f64; 3],
    pub normal: [f64; 3],
    pub penetration: f64,
    pub v_rel: [f64; 3],
    pub omega_rel: [f64; 3],
    pub mu: f64,
}

/// Evaluate contact normal force, tangential friction force, torsional torque, and slip speed
/// using either the classic spring-damper penalty law or the continuous $C^1$ hydroelastic model.
pub(super) fn eval_link_contact_forces(
    cfg: &ArticulationConfig,
    input: ContactEvalInput,
) -> ([f64; 3], [f64; 3], [f64; 3], f64) {
    if cfg.use_hydroelastic {
        let patch = eval_hydroelastic_patch(
            input.contact_pt,
            input.normal,
            input.penetration,
            input.radius.max(1e-4),
            input.v_rel,
            input.omega_rel,
            HydroelasticParams {
                modulus: cfg.hydroelastic_modulus,
                hunt_crossley_damping: cfg.hunt_crossley_damping,
                friction: input.mu,
                ..HydroelasticParams::default()
            },
        );
        return (
            patch.normal_force,
            patch.friction_force,
            patch.torsional_torque,
            patch.slip_speed,
        );
    }
    let vn = dot3(input.v_rel, input.normal);
    let fn_mag = (cfg.contact_stiffness * input.penetration - cfg.contact_damping * vn).max(0.0);
    let fn_vec = mul3(input.normal, fn_mag);
    let vt = sub3(input.v_rel, mul3(input.normal, vn));
    let slip = len3(vt);
    let ft_vec = if slip > 1e-8 && input.mu > 0.0 && fn_mag > 0.0 {
        let dir = mul3(vt, 1.0 / slip);
        let ft_mag = (input.mu * fn_mag) * (slip / 0.02).min(1.0);
        mul3(dir, -ft_mag)
    } else {
        [0.0; 3]
    };
    (fn_vec, ft_vec, [0.0; 3], slip)
}
