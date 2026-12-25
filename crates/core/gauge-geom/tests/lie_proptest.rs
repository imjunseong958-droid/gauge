//! Property tests for `gauge_geom::lie` ($SO(3)$, $SE(3)$, $\mathfrak{se}(3)$ Twist, Adjoint,
//! geodesic interpolation, `Camera`/`Lens`/`Affine3` bridges, analytical optical flow, and
//! `Ray3`/`Plane3` geometry).

use gauge_geom::dual::{Jet64, SimScalar};
use gauge_geom::lie::{
    left_jacobian_apply, left_jacobian_inv_apply, screen_velocity, screen_velocity_with_zoom,
    Motor, Plane3, Quat, Ray3, Se3, Sim3, Sim3Twist, Twist,
};
use gauge_geom::place::{Camera, Lens};
use gauge_geom::Affine3;
use proptest::prelude::*;

fn small_vec(bound: f64) -> impl Strategy<Value = [f64; 3]> {
    [-bound..bound, -bound..bound, -bound..bound]
}

fn twist_strategy() -> impl Strategy<Value = Twist> {
    // Keep ||omega|| < 2.8 rad so log(exp(omega)) stays strictly inside the unique cut locus (< pi).
    (small_vec(1.5), small_vec(50.0)).prop_map(|(omega, v)| Twist::new(omega, v))
}

fn se3_strategy() -> impl Strategy<Value = Se3> {
    twist_strategy().prop_map(Se3::exp)
}

fn close(a: f64, b: f64, eps: f64) -> bool {
    (a - b).abs() <= eps * (1.0 + a.abs().max(b.abs()))
}

fn vec_close(a: [f64; 3], b: [f64; 3], eps: f64) -> bool {
    (0..3).all(|i| close(a[i], b[i], eps))
}

fn se3_close(a: &Se3, b: &Se3, eps: f64) -> bool {
    let dot_q =
        (a.rot.w * b.rot.w + a.rot.x * b.rot.x + a.rot.y * b.rot.y + a.rot.z * b.rot.z).abs();
    (1.0 - dot_q) <= eps && vec_close(a.trans, b.trans, eps)
}

proptest! {
    #[test]
    fn se3_exp_log_round_trip(xi in twist_strategy()) {
        let t = Se3::exp(xi);
        let recovered = t.log();
        prop_assert!(
            vec_close(xi.omega, recovered.omega, 1e-9),
            "omega mismatch: {xi:?} vs {recovered:?}"
        );
        prop_assert!(
            vec_close(xi.v, recovered.v, 1e-9),
            "v mismatch: {xi:?} vs {recovered:?}"
        );
        let t2 = Se3::exp(recovered);
        prop_assert!(se3_close(&t, &t2, 1e-10));
    }

    #[test]
    fn se3_group_axioms_and_affine3_bridge(a in se3_strategy(), b in se3_strategy(), p in small_vec(100.0)) {
        // Composition matches sequential point application.
        let ab = a.compose(&b);
        prop_assert!(vec_close(ab.apply_point(p), a.apply_point(b.apply_point(p)), 1e-9));

        // Inverse recovers identity.
        let id = a.compose(&a.inverse());
        prop_assert!(se3_close(&id, &Se3::IDENTITY, 1e-10));
        prop_assert!(vec_close(a.inverse().apply_point(a.apply_point(p)), p, 1e-9));

        // Lossless Affine3 round-trip.
        let aff = ab.to_affine3();
        prop_assert!(vec_close(aff.apply(p), ab.apply_point(p), 1e-9));
        let back = Se3::try_from_affine3(&aff).expect("rigid affine3 converts back to Se3");
        prop_assert!(se3_close(&ab, &back, 1e-9));
    }

    #[test]
    fn adjoint_homomorphism_and_conjugation(a in se3_strategy(), b in se3_strategy(), xi in twist_strategy()) {
        // Homomorphism: Ad_{AB}(xi) == Ad_A(Ad_B(xi)).
        let lhs = a.compose(&b).adjoint(xi);
        let rhs = a.adjoint(b.adjoint(xi));
        prop_assert!(vec_close(lhs.omega, rhs.omega, 1e-9));
        prop_assert!(vec_close(lhs.v, rhs.v, 1e-9));

        // Conjugation: A * exp(xi) * A^{-1} == exp(Ad_A(xi)) (scale xi down to stay inside cut locus).
        let small = xi.scale(0.15);
        let conj = a.compose(&Se3::exp(small)).compose(&a.inverse());
        let adj_exp = Se3::exp(a.adjoint(small));
        prop_assert!(se3_close(&conj, &adj_exp, 1e-9));

        // Matrix form matches functional form.
        let m = a.adjoint_matrix();
        let x = [xi.omega[0], xi.omega[1], xi.omega[2], xi.v[0], xi.v[1], xi.v[2]];
        let mut y = [0.0; 6];
        for r in 0..6 {
            for c in 0..6 {
                y[r] += m[r][c] * x[c];
            }
        }
        let direct = a.adjoint(xi);
        prop_assert!(vec_close([y[0], y[1], y[2]], direct.omega, 1e-9));
        prop_assert!(vec_close([y[3], y[4], y[5]], direct.v, 1e-9));
    }

    #[test]
    fn geodesic_interpolation_is_left_invariant_with_constant_twist(
        a in se3_strategy(),
        b in se3_strategy(),
        g in se3_strategy(),
        t in 0.0f64..=1.0,
    ) {
        prop_assert!(se3_close(&a.interpolate(&b, 0.0), &a, 1e-10));
        prop_assert!(se3_close(&a.interpolate(&b, 1.0), &b, 1e-10));
        // Left invariance: g * interp(a, b, t) == interp(g * a, g * b, t).
        let left = g.compose(&a.interpolate(&b, t));
        let right = g.compose(&a).interpolate(&g.compose(&b), t);
        prop_assert!(se3_close(&left, &right, 1e-8));
    }

    #[test]
    fn lens_and_camera_round_trip(
        ax in -2.0f64..2.0,
        ay in -2.0f64..2.0,
        az in -2.0f64..2.0,
        tilt in -75.0f64..75.0,
        pan in -170.0f64..170.0,
        roll in -170.0f64..170.0,
        fov in 20.0f64..110.0,
    ) {
        let size = (1920.0, 1080.0);
        let lens = Lens {
            at: [ax, ay, az],
            tilt,
            pan,
            roll,
            fov,
        };
        let cam = Camera::of(&lens, size, None);
        let pose = Se3::from_camera(&cam);
        let from_lens = Se3::from_lens(&lens, size);
        prop_assert!(se3_close(&pose, &from_lens, 1e-10));
        let back_lens = pose.to_lens(size, fov);
        let back_cam = Camera::of(&back_lens, size, None);
        prop_assert!(vec_close(cam.eye, back_cam.eye, 1e-8));
        prop_assert!(vec_close(cam.right, back_cam.right, 1e-8));
        prop_assert!(vec_close(cam.down, back_cam.down, 1e-8));
        prop_assert!(vec_close(cam.forward, back_cam.forward, 1e-8));
    }

    #[test]
    fn analytical_screen_velocity_matches_central_finite_differences(
        cam_twist in (small_vec(0.4), small_vec(40.0)).prop_map(|(w, v)| Twist::new(w, v)),
        obj_twist in (small_vec(0.4), small_vec(40.0)).prop_map(|(w, v)| Twist::new(w, v)),
        tilt in -30.0f64..30.0,
        pan in -30.0f64..30.0,
        roll in -30.0f64..30.0,
        local_x in -300.0f64..300.0,
        local_y in -200.0f64..200.0,
        local_z in 400.0f64..2000.0,
    ) {
        let size = (1280.0, 720.0);
        let lens = Lens {
            at: [0.05, -0.04, 0.1],
            tilt,
            pan,
            roll,
            fov: 50.0,
        };
        let cam = Camera::of(&lens, size, None);
        let cam_pose = Se3::from_camera(&cam);
        let world_p = cam_pose.apply_point([local_x, local_y, local_z]);
        let world_v = obj_twist.point_velocity(world_p);
        let (du, dv) = screen_velocity(&cam, cam_twist, world_p, world_v)
            .expect("point in front of camera projects");

        let dt = 1e-6;
        let eval_at = |h: f64| {
            let pose_h = Se3::exp(cam_twist.scale(h)).compose(&cam_pose);
            let cam_h = pose_h.to_camera(cam.focal, cam.center, cam.height);
            let p_h = Se3::exp(obj_twist.scale(h)).apply_point(world_p);
            cam_h.on_screen(p_h).expect("perturbed point projects")
        };
        let (u_plus, v_plus) = eval_at(dt);
        let (u_minus, v_minus) = eval_at(-dt);
        let fd_u = (u_plus - u_minus) / (2.0 * dt);
        let fd_v = (v_plus - v_minus) / (2.0 * dt);
        prop_assert!(
            close(du, fd_u, 1e-5) && close(dv, fd_v, 1e-5),
            "screen_velocity ({du}, {dv}) vs fd ({fd_u}, {fd_v})"
        );
    }
}

#[test]
fn quat_slerp_and_ray_plane_geometry_invariants() {
    let q0 = Quat::IDENTITY;
    let q1 = Quat::from_axis_angle([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_2);
    let mid = q0.slerp(q1, 0.5);
    let expected = Quat::from_axis_angle([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_4);
    assert!(vec_close(
        mid.rotate_vec([1.0, 0.0, 0.0]),
        expected.rotate_vec([1.0, 0.0, 0.0]),
        1e-12
    ));

    // Ray from camera pixel hits z=0 plane at the exact pixel world coordinate.
    let cam = Camera::of(&Lens::RESTING, (1920.0, 1080.0), None);
    let plane_z0 = Plane3::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]).expect("valid plane");
    let ray = Ray3::from_camera_pixel(&cam, (1200.0, 300.0));
    let (t, hit) = ray.intersect_plane(&plane_z0).expect("hits z=0");
    assert!(t > 0.0);
    let (sx, sy) = cam.on_screen(hit).expect("projects back");
    assert!(close(sx, 1200.0, 1e-9) && close(sy, 300.0, 1e-9));

    // Plane-plane intersection line lies in both planes.
    let p1 = Plane3::new([0.0, 0.0, 5.0], [0.0, 0.0, 1.0]).expect("p1");
    let p2 = Plane3::new([1.0, 2.0, 3.0], [1.0, 1.0, 0.0]).expect("p2");
    let line = p1.intersect_plane(&p2).expect("planes intersect");
    for s in [-10.0, 0.0, 7.5] {
        let pt = line.at(s);
        assert!(p1.signed_distance(pt).abs() < 1e-11);
        assert!(p2.signed_distance(pt).abs() < 1e-11);
    }
}

#[test]
fn se3_cubic_spline_high_jerk_c1_continuity() {
    let p0 = Se3 {
        rot: Quat::IDENTITY,
        trans: [-39.84512737330948, 46.67920897697848, -34.1825373831625],
    };
    let p1 = Se3 {
        rot: Quat::new(
            0.49290620947529085,
            0.0,
            -0.6180367965303274,
            -0.6124328426817355,
        ),
        trans: [-12.240244909349514, -17.11242216297554, -7.195229562526764],
    };
    let p2 = Se3 {
        rot: Quat::new(0.7529324216235701, 0.6580978411057633, 0.0, 0.0),
        trans: [-44.23228774285115, 48.51520333663551, 1.8312223210590286],
    };
    let p3 = Se3::IDENTITY;
    let t0 = 1.0;
    let t1 = t0 + 0.2812908258264322;
    let t2 = t1 + 0.2823582478301452;
    let t3 = t2 + 0.25;
    let keys = [(t0, p0), (t1, p1), (t2, p2), (t3, p3)];
    let h = 1e-4;
    for &tk in &[t1, t2] {
        let xi_left =
            body_twist_one_sided_order3(|t| Se3::eval_cubic_spline(&keys, t), tk, h, -1.0);
        let xi_right =
            body_twist_one_sided_order3(|t| Se3::eval_cubic_spline(&keys, t), tk, h, 1.0);
        let jump = twist_diff_norm(xi_left, xi_right);
        let scale = 1.0 + xi_left.norm_sq().sqrt().max(xi_right.norm_sq().sqrt());
        assert!(
            jump <= 1e-5 * scale,
            "C^1 twist jump too large at interior keyframe: {jump} (scale {scale})"
        );
    }
}

fn sim3_twist_strategy() -> impl Strategy<Value = Sim3Twist> {
    (small_vec(1.5), small_vec(50.0), -3.5f64..3.5)
        .prop_map(|(omega, v, sigma)| Sim3Twist::new(omega, v, sigma))
}

fn sim3_small_twist_strategy() -> impl Strategy<Value = Sim3Twist> {
    (small_vec(1e-3), small_vec(50.0), -1e-3f64..1e-3)
        .prop_map(|(omega, v, sigma)| Sim3Twist::new(omega, v, sigma))
}

fn sim3_strategy() -> impl Strategy<Value = Sim3> {
    sim3_twist_strategy().prop_map(Sim3::exp)
}

fn sim3_close(a: &Sim3, b: &Sim3, eps: f64) -> bool {
    let dot_q =
        (a.rot.w * b.rot.w + a.rot.x * b.rot.x + a.rot.y * b.rot.y + a.rot.z * b.rot.z).abs();
    close(a.scale, b.scale, eps) && (1.0 - dot_q) <= eps && vec_close(a.trans, b.trans, eps)
}

fn motor_close(a: &Motor, b: &Motor, eps: f64) -> bool {
    let dot_r = a.r[0] * b.r[0] + a.r[1] * b.r[1] + a.r[2] * b.r[2] + a.r[3] * b.r[3];
    let sign = if dot_r < 0.0 { -1.0 } else { 1.0 };
    (0..4).all(|k| close(a.r[k], sign * b.r[k], eps) && close(a.d[k], sign * b.d[k], eps))
}

fn twist_diff_norm(a: Twist, b: Twist) -> f64 {
    let d = a - b;
    d.norm_sq().sqrt()
}

fn affine3_close(a: &Affine3, b: &Affine3, eps: f64) -> bool {
    vec_close(a.x, b.x, eps)
        && vec_close(a.y, b.y, eps)
        && vec_close(a.z, b.z, eps)
        && vec_close(a.t, b.t, eps)
}

fn eval_piecewise_geodesic(keys: &[(f64, Se3)], t: f64) -> Se3 {
    if keys.is_empty() {
        return Se3::IDENTITY;
    }
    if keys.len() == 1 || t <= keys[0].0 {
        return keys[0].1;
    }
    let last = keys.len() - 1;
    if t >= keys[last].0 {
        return keys[last].1;
    }
    let idx = keys.partition_point(|&(kt, _)| kt <= t);
    let seg = idx.saturating_sub(1).min(keys.len() - 2);
    let (t0, p0) = keys[seg];
    let (t1, p1) = keys[seg + 1];
    p0.interpolate(&p1, (t - t0) / (t1 - t0))
}

/// 2nd-order one-sided Richardson estimate of body-frame twist `T(t)^{-1} dT/dt` from the left
/// (`sign = -1.0`) or right (`sign = +1.0`).
fn body_twist_one_sided(eval: impl Fn(f64) -> Se3, t: f64, h: f64, sign: f64) -> Twist {
    let center = eval(t);
    let first = |step: f64| {
        if sign > 0.0 {
            center
                .inverse()
                .compose(&eval(t + step))
                .log()
                .scale(1.0 / step)
        } else {
            eval(t - step)
                .inverse()
                .compose(&center)
                .log()
                .scale(1.0 / step)
        }
    };
    first(h).scale(2.0) - first(2.0 * h)
}

/// 3rd-order one-sided Richardson estimate of body-frame twist `T(t)^{-1} dT/dt`, eliminating both
/// $O(h)$ acceleration and $O(h^2)$ cubic-spline jerk truncation error without loosening bounds.
fn body_twist_one_sided_order3(eval: impl Fn(f64) -> Se3, t: f64, h: f64, sign: f64) -> Twist {
    let d2_h = body_twist_one_sided(&eval, t, h, sign);
    let d2_2h = body_twist_one_sided(&eval, t, 2.0 * h, sign);
    (d2_h.scale(4.0) - d2_2h).scale(1.0 / 3.0)
}

proptest! {
    #[test]
    fn affine3_inverse_round_trip(
        x in small_vec(5.0),
        y in small_vec(5.0),
        z in small_vec(5.0),
        t in small_vec(200.0),
        p in small_vec(100.0),
    ) {
        let a = Affine3 { x, y, z, t };
        let det = a.determinant();
        prop_assume!(det.abs() > 1e-2);
        let inv = a.inverse().expect("non-singular affine3 must invert");
        let prod_r = a.then_apply(&inv);
        let prod_l = inv.then_apply(&a);
        prop_assert!(affine3_close(&prod_r, &Affine3::IDENTITY, 1e-8));
        prop_assert!(affine3_close(&prod_l, &Affine3::IDENTITY, 1e-8));
        prop_assert!(vec_close(inv.apply(a.apply(p)), p, 1e-7));
        prop_assert!(vec_close(a.apply(inv.apply(p)), p, 1e-7));
        prop_assert!(vec_close(inv.apply_vec(a.apply_vec(p)), p, 1e-7));
        prop_assert!(close(det * inv.determinant(), 1.0, 1e-8));
    }

    #[test]
    fn left_jacobian_public_inverse_round_trip(
        omega in small_vec(1.5),
        tiny_omega in small_vec(1e-5),
        v in small_vec(50.0),
    ) {
        for w in [omega, tiny_omega] {
            let jv = left_jacobian_apply(w, v);
            let back = left_jacobian_inv_apply(w, jv);
            prop_assert!(vec_close(back, v, 1e-10));
            let jinv_v = left_jacobian_inv_apply(w, v);
            let back2 = left_jacobian_apply(w, jinv_v);
            prop_assert!(vec_close(back2, v, 1e-10));
        }
    }

    /// A motion made in two steps is the motion made in one, to the last digits a float
    /// has, at every angle down to the smallest: the numbers a small turn is written with
    /// lose none of their digits.
    #[test]
    fn a_motion_made_in_two_steps_is_the_motion_made_in_one(
        axis in small_vec(1.0).prop_filter("an axis", |a| {
            let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            n > 0.1 && n <= 1.0
        }),
        angle_exp in -7.0..0.4_f64,
        v in small_vec(5.0),
        s_exp in -6.0..0.0_f64,
    ) {
        let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let angle = 10f64.powf(angle_exp) / n;
        let xi = Twist::new([axis[0] * angle, axis[1] * angle, axis[2] * angle], v);
        let s = 10f64.powf(s_exp);
        let two = Se3::exp(xi.scale(s)).compose(&Se3::exp(xi.scale(1.0 - s)));
        let one = Se3::exp(xi);
        prop_assert!(se3_close(&two, &one, 1e-13), "{two:?} vs {one:?}");
        let back = one.log();
        prop_assert!(vec_close(back.omega, xi.omega, 1e-13), "{back:?} vs {xi:?}");
        prop_assert!(vec_close(back.v, xi.v, 1e-13), "{back:?} vs {xi:?}");
    }

    /// Tilt, pan and roll are read back as the same turn, to the last digits a float has,
    /// close to straight up or down (at it, the two of them are one: `gauge-compose` holds
    /// what is read there).
    #[test]
    fn tilt_pan_and_roll_are_read_back_as_the_same_turn_close_to_the_pole(
        off_exp in -5.0..0.0_f64,
        up in any::<bool>(),
        pan in -180.0..180.0_f64,
        roll in -180.0..180.0_f64,
    ) {
        let off = 10f64.powf(off_exp);
        let tilt = if up { 90.0 - off } else { off - 90.0 };
        let turn = Quat::from_euler_yxz_deg(tilt, pan, roll);
        let (t, p, r) = turn.to_euler_yxz_deg();
        let back = Quat::from_euler_yxz_deg(t, p, r);
        for (was, is) in turn.to_basis().into_iter().zip(back.to_basis()) {
            prop_assert!(
                vec_close(was, is, 1e-13),
                "{tilt} {pan} {roll} read as {t} {p} {r}"
            );
        }
    }

    #[test]
    fn se3_cubic_spline_invariants(
        p0 in se3_strategy(),
        p1 in se3_strategy(),
        p2 in se3_strategy(),
        p3 in se3_strategy(),
        left in se3_strategy(),
        dt0 in 0.25f64..2.5,
        dt1 in 0.25f64..2.5,
        dt2 in 0.25f64..2.5,
        u in 0.0f64..=1.0,
    ) {
        let t0 = 1.0;
        let t1 = t0 + dt0;
        let t2 = t1 + dt1;
        let t3 = t2 + dt2;
        let keys = [(t0, p0), (t1, p1), (t2, p2), (t3, p3)];

        // Exact keyframe interpolation and clamping.
        for &(tk, pk) in &keys {
            prop_assert!(se3_close(&Se3::eval_cubic_spline(&keys, tk), &pk, 1e-10));
        }
        prop_assert!(se3_close(&Se3::eval_cubic_spline(&keys, t0 - 1.5), &p0, 1e-12));
        prop_assert!(se3_close(&Se3::eval_cubic_spline(&keys, t3 + 1.5), &p3, 1e-12));

        // 2-key exact reduction to Se3::interpolate.
        let t_seg0 = t0 + u * dt0;
        let two_key = Se3::eval_cubic_spline(&keys[0..2], t_seg0);
        let geodesic = p0.interpolate(&p1, u);
        prop_assert!(se3_close(&two_key, &geodesic, 1e-12));

        // Exact left-invariance: L * eval(T_k, t) == eval(L * T_k, t).
        let t_sample = t0 + u * (t3 - t0);
        let shifted_keys = [
            (t0, left.compose(&p0)),
            (t1, left.compose(&p1)),
            (t2, left.compose(&p2)),
            (t3, left.compose(&p3)),
        ];
        let lhs = left.compose(&Se3::eval_cubic_spline(&keys, t_sample));
        let rhs = Se3::eval_cubic_spline(&shifted_keys, t_sample);
        prop_assert!(se3_close(&lhs, &rhs, 1e-8));

        // C^1 body-frame tangent twist continuity across both interior keyframes.
        let h = 1e-4;
        for &tk in &[t1, t2] {
            let xi_left =
                body_twist_one_sided_order3(|t| Se3::eval_cubic_spline(&keys, t), tk, h, -1.0);
            let xi_right =
                body_twist_one_sided_order3(|t| Se3::eval_cubic_spline(&keys, t), tk, h, 1.0);
            let jump = twist_diff_norm(xi_left, xi_right);
            let scale = 1.0 + xi_left.norm_sq().sqrt().max(xi_right.norm_sq().sqrt());
            prop_assert!(
                jump <= 1e-5 * scale,
                "C^1 twist jump too large at interior keyframe: {jump} (scale {scale})"
            );
        }
    }

    #[test]
    fn sim3_exp_log_round_trip(
        xi in sim3_twist_strategy(),
        xi_small in sim3_small_twist_strategy(),
    ) {
        for twist in [xi, xi_small] {
            let s = Sim3::exp(twist);
            let recovered = s.log();
            prop_assert!(
                vec_close(twist.omega, recovered.omega, 1e-10),
                "omega mismatch: {twist:?} vs {recovered:?}"
            );
            prop_assert!(
                vec_close(twist.v, recovered.v, 1e-10),
                "v mismatch: {twist:?} vs {recovered:?}"
            );
            prop_assert!(
                close(twist.sigma, recovered.sigma, 1e-10),
                "sigma mismatch: {twist:?} vs {recovered:?}"
            );
            let s2 = Sim3::exp(recovered);
            prop_assert!(sim3_close(&s, &s2, 1e-10));

            // One-parameter subgroup homomorphism: exp(0.5 * xi) * exp(0.5 * xi) == exp(xi).
            // Independently validates W(sigma, omega) against the true matrix exponential.
            let half = Sim3::exp(twist.scale(0.5));
            let squared = half.compose(&half);
            prop_assert!(
                sim3_close(&squared, &s, 1e-10),
                "1-parameter subgroup mismatch: {squared:?} vs {s:?}"
            );
        }
    }

    #[test]
    fn sim3_group_axioms_geodesic_and_affine3_bridge(
        a in sim3_strategy(),
        b in sim3_strategy(),
        g in sim3_strategy(),
        p in small_vec(100.0),
        t in 0.0f64..=1.0,
    ) {
        // Composition matches sequential point/vector application.
        let ab = a.compose(&b);
        prop_assert!(vec_close(ab.apply_point(p), a.apply_point(b.apply_point(p)), 1e-8));
        prop_assert!(vec_close(ab.apply_vec(p), a.apply_vec(b.apply_vec(p)), 1e-8));

        // Inverse recovers identity and undoes action.
        let id = a.compose(&a.inverse());
        prop_assert!(sim3_close(&id, &Sim3::IDENTITY, 1e-9));
        prop_assert!(vec_close(a.inverse().apply_point(a.apply_point(p)), p, 1e-8));

        // Se3 embedding/projection.
        let se3 = a.to_se3();
        let lifted = Sim3::from_se3(&se3);
        prop_assert!(close(lifted.scale, 1.0, 1e-12));
        prop_assert!(se3_close(&lifted.to_se3(), &se3, 1e-12));

        // Lossless Affine3 bridge.
        let aff = ab.to_affine3();
        prop_assert!(vec_close(aff.apply(p), ab.apply_point(p), 1e-8));
        let back = Sim3::try_from_affine3(&aff).expect("similarity affine3 converts back");
        prop_assert!(sim3_close(&ab, &back, 1e-9));

        // Left-invariant geodesic interpolation.
        prop_assert!(sim3_close(&a.interpolate(&b, 0.0), &a, 1e-10));
        prop_assert!(sim3_close(&a.interpolate(&b, 1.0), &b, 1e-10));
        let lhs = g.compose(&a.interpolate(&b, t));
        let rhs = g.compose(&a).interpolate(&g.compose(&b), t);
        prop_assert!(sim3_close(&lhs, &rhs, 1e-8));
        let expected_scale = a.scale.powf(1.0 - t) * b.scale.powf(t);
        prop_assert!(close(a.interpolate(&b, t).scale, expected_scale, 1e-10));
    }

    #[test]
    fn sim3_umeyama_exact_recovery_3d_and_coplanar(
        gt in sim3_strategy(),
        offset in small_vec(20.0),
    ) {
        // Non-degenerate 3D point cloud.
        let base_3d = [
            [0.0, 0.0, 0.0],
            [2.5, -1.0, 0.5],
            [-1.5, 3.0, -0.75],
            [0.5, 1.2, 4.0],
            [-2.2, -2.8, 1.9],
            [3.1, 0.7, -2.4],
        ];
        let src_3d: Vec<[f64; 3]> = base_3d
            .iter()
            .map(|p| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]])
            .collect();
        let dst_3d: Vec<[f64; 3]> = src_3d.iter().map(|&p| gt.apply_point(p)).collect();
        let est_3d = Sim3::align_points(&src_3d, &dst_3d).expect("3D alignment succeeds");
        prop_assert!(sim3_close(&est_3d, &gt, 1e-8), "3D mismatch: {est_3d:?} vs {gt:?}");

        // Coplanar 3-point set (rank 2).
        let src_planar = [
            [offset[0], offset[1], offset[2]],
            [offset[0] + 3.0, offset[1] - 1.0, offset[2]],
            [offset[0] - 0.5, offset[1] + 2.5, offset[2]],
        ];
        let dst_planar: Vec<[f64; 3]> = src_planar.iter().map(|&p| gt.apply_point(p)).collect();
        let est_planar = Sim3::align_points(&src_planar, &dst_planar).expect("coplanar alignment");
        prop_assert!(
            sim3_close(&est_planar, &gt, 1e-8),
            "coplanar mismatch: {est_planar:?} vs {gt:?}"
        );
    }

    #[test]
    fn motor_se3_exact_isomorphism(
        a in se3_strategy(),
        b in se3_strategy(),
        p in small_vec(100.0),
    ) {
        let ma = Motor::from_se3(&a);
        let mb = Motor::from_se3(&b);

        // Unit norm and Plücker orthogonality r . d = 0.
        let norm_r = (ma.r[0] * ma.r[0] + ma.r[1] * ma.r[1] + ma.r[2] * ma.r[2] + ma.r[3] * ma.r[3]).sqrt();
        let plucker = ma.r[0] * ma.d[0] + ma.r[1] * ma.d[1] + ma.r[2] * ma.d[2] + ma.r[3] * ma.d[3];
        prop_assert!((norm_r - 1.0).abs() < 1e-12);
        prop_assert!(plucker.abs() < 1e-12);

        // Exact round-trip Se3 <-> Motor and Affine3 -> Motor.
        prop_assert!(se3_close(&ma.to_se3(), &a, 1e-11));
        let from_aff = Motor::from_rigid_affine3(&a.to_affine3()).expect("rigid affine3");
        prop_assert!(motor_close(&ma, &from_aff, 1e-10));

        // Group homomorphism: from_se3(a * b) == from_se3(a) * from_se3(b).
        let mab = ma.compose(&mb);
        let ab = a.compose(&b);
        prop_assert!(motor_close(&mab, &Motor::from_se3(&ab), 1e-10));
        prop_assert!(se3_close(&mab.to_se3(), &ab, 1e-10));

        // Reverse equals group inverse.
        let id = ma.compose(&ma.reverse());
        prop_assert!(motor_close(&id, &Motor::IDENTITY, 1e-10));
        prop_assert!(se3_close(&ma.reverse().to_se3(), &a.inverse(), 1e-10));

        // Point and direction vector actions agree with Se3.
        prop_assert!(vec_close(ma.apply_point(p), a.apply_point(p), 1e-10));
        prop_assert!(vec_close(ma.apply_vec(p), a.apply_vec(p), 1e-10));

        // Study-norm renormalization recovers exact motor after dual scalar perturbation.
        let perturbed = Motor {
            r: [ma.r[0] * 3.5, ma.r[1] * 3.5, ma.r[2] * 3.5, ma.r[3] * 3.5],
            d: [
                ma.d[0] * 3.5 + 1.25 * ma.r[0],
                ma.d[1] * 3.5 + 1.25 * ma.r[1],
                ma.d[2] * 3.5 + 1.25 * ma.r[2],
                ma.d[3] * 3.5 + 1.25 * ma.r[3],
            ],
        };
        let renorm = perturbed.normalized();
        prop_assert!(motor_close(&renorm, &ma, 1e-12));
    }

    #[test]
    fn analytical_screen_velocity_with_zoom_matches_central_finite_differences(
        cam_twist in (small_vec(0.4), small_vec(40.0)).prop_map(|(w, v)| Twist::new(w, v)),
        obj_twist in (small_vec(0.4), small_vec(40.0)).prop_map(|(w, v)| Twist::new(w, v)),
        focal_dot in -600.0f64..600.0,
        tilt in -30.0f64..30.0,
        pan in -30.0f64..30.0,
        roll in -30.0f64..30.0,
        local_x in -300.0f64..300.0,
        local_y in -200.0f64..200.0,
        local_z in 400.0f64..2000.0,
    ) {
        let size = (1280.0, 720.0);
        let lens = Lens {
            at: [0.05, -0.04, 0.1],
            tilt,
            pan,
            roll,
            fov: 50.0,
        };
        let cam = Camera::of(&lens, size, None);
        let cam_pose = Se3::from_camera(&cam);
        let world_p = cam_pose.apply_point([local_x, local_y, local_z]);
        let world_v = obj_twist.point_velocity(world_p);
        let (du, dv) = screen_velocity_with_zoom(&cam, cam_twist, focal_dot, world_p, world_v)
            .expect("point in front of camera projects");

        let dt = 1e-6;
        let eval_at = |h: f64| {
            let pose_h = Se3::exp(cam_twist.scale(h)).compose(&cam_pose);
            let cam_h = pose_h.to_camera(cam.focal + focal_dot * h, cam.center, cam.height);
            let p_h = Se3::exp(obj_twist.scale(h)).apply_point(world_p);
            cam_h.on_screen(p_h).expect("perturbed point projects")
        };
        let (u_plus, v_plus) = eval_at(dt);
        let (u_minus, v_minus) = eval_at(-dt);
        let fd_u = (u_plus - u_minus) / (2.0 * dt);
        let fd_v = (v_plus - v_minus) / (2.0 * dt);
        prop_assert!(
            close(du, fd_u, 1e-5) && close(dv, fd_v, 1e-5),
            "screen_velocity_with_zoom ({du}, {dv}) vs fd ({fd_u}, {fd_v})"
        );
    }
}

#[test]
fn affine3_inverse_singular_and_non_finite_return_none() {
    let singular_rank2 = Affine3 {
        x: [1.0, 2.0, 3.0],
        y: [4.0, 5.0, 6.0],
        z: [5.0, 7.0, 9.0], // x + y
        t: [1.0, -2.0, 3.0],
    };
    assert!(singular_rank2.inverse().is_none());

    let tiny_det = Affine3 {
        x: [1e-6, 0.0, 0.0],
        y: [0.0, 1e-6, 0.0],
        z: [0.0, 0.0, 1e-4], // det = 1e-16 <= 1e-15
        t: [0.0; 3],
    };
    assert!(tiny_det.inverse().is_none());

    let nan_affine = Affine3 {
        x: [f64::NAN, 0.0, 0.0],
        ..Affine3::IDENTITY
    };
    assert!(nan_affine.inverse().is_none());

    let inf_trans = Affine3 {
        t: [0.0, f64::INFINITY, 0.0],
        ..Affine3::IDENTITY
    };
    assert!(inf_trans.inverse().is_none());

    // Just above threshold (det = 1e-12 > 1e-15) must succeed.
    let small_valid = Affine3 {
        x: [1e-4, 0.0, 0.0],
        y: [0.0, 1e-4, 0.0],
        z: [0.0, 0.0, 1e-4],
        t: [1.0, 2.0, 3.0],
    };
    let inv = small_valid.inverse().expect("det 1e-12 is invertible");
    assert!(affine3_close(
        &small_valid.then_apply(&inv),
        &Affine3::IDENTITY,
        1e-11
    ));
}

#[test]
fn sim3_exp_log_regime_sweep_precision() {
    let sigmas = [
        0.0, 1e-10, -1e-10, 1e-6, -1e-6, 1e-4, -1e-4, 0.049, -0.049, 0.051, -0.051, 1.0, -1.0, 4.0,
        -4.0,
    ];
    let thetas = [
        0.0,
        1e-10,
        1e-6,
        1e-4,
        0.049,
        0.051,
        0.7,
        2.1,
        std::f64::consts::PI - 1e-5,
    ];
    let axis = [
        1.0 / 3.0f64.sqrt(),
        -1.0 / 3.0f64.sqrt(),
        1.0 / 3.0f64.sqrt(),
    ];
    let v = [12.5, -7.25, 3.75];

    let mut max_twist_err = 0.0f64;
    let mut max_group_err = 0.0f64;
    for &sigma in &sigmas {
        for &theta in &thetas {
            let xi = Sim3Twist::new(
                [axis[0] * theta, axis[1] * theta, axis[2] * theta],
                v,
                sigma,
            );
            let s = Sim3::exp(xi);
            let rec = s.log();
            let err_omega = (0..3)
                .map(|k| (xi.omega[k] - rec.omega[k]).abs())
                .fold(0.0, f64::max);
            let err_v = (0..3)
                .map(|k| (xi.v[k] - rec.v[k]).abs() / (1.0 + xi.v[k].abs()))
                .fold(0.0, f64::max);
            let err_sigma = (xi.sigma - rec.sigma).abs() / (1.0 + xi.sigma.abs());
            max_twist_err = max_twist_err.max(err_omega).max(err_v).max(err_sigma);

            let s2 = Sim3::exp(rec);
            let err_scale = (s.scale - s2.scale).abs() / s.scale;
            let err_trans = (0..3)
                .map(|k| (s.trans[k] - s2.trans[k]).abs() / (1.0 + s.trans[k].abs()))
                .fold(0.0, f64::max);
            max_group_err = max_group_err.max(err_scale).max(err_trans);

            // Independently verify 1-parameter subgroup identity exp(xi/2)^2 == exp(xi).
            let half = Sim3::exp(xi.scale(0.5));
            let sq = half.compose(&half);
            assert!(
                sim3_close(&sq, &s, 1e-11),
                "subgroup mismatch at sigma={sigma}, theta={theta}: {sq:?} vs {s:?}"
            );
        }
    }
    eprintln!(
        "[measure] Sim3 exp/log sweep ({} regimes): max_twist_rel_err={:.3e}, max_group_rel_err={:.3e}",
        sigmas.len() * thetas.len(),
        max_twist_err,
        max_group_err
    );
    assert!(
        max_twist_err < 1e-10,
        "Sim3 exp/log twist round-trip error too high: {max_twist_err}"
    );
    assert!(
        max_group_err < 1e-10,
        "Sim3 log/exp group round-trip error too high: {max_group_err}"
    );

    // Non-uniform scale, shear, and reflection must be rejected by Sim3::try_from_affine3.
    let non_uniform = Affine3 {
        x: [2.0, 0.0, 0.0],
        y: [0.0, 1.0, 0.0],
        z: [0.0, 0.0, 1.0],
        t: [0.0; 3],
    };
    assert!(Sim3::try_from_affine3(&non_uniform).is_none());
    let sheared = Affine3 {
        x: [2.0, 0.0, 0.0],
        y: [0.1, 2.0, 0.0],
        z: [0.0, 0.0, 2.0],
        t: [0.0; 3],
    };
    assert!(Sim3::try_from_affine3(&sheared).is_none());
    let reflected = Affine3 {
        x: [-2.0, 0.0, 0.0],
        y: [0.0, 2.0, 0.0],
        z: [0.0, 0.0, 2.0],
        t: [0.0; 3],
    };
    assert!(Sim3::try_from_affine3(&reflected).is_none());
}

#[test]
fn sim3_umeyama_exact_noisy_and_reflection_guard() {
    // Ground-truth similarity transform.
    let gt = Sim3::new(
        2.35,
        Quat::from_axis_angle([0.3, -0.7, 0.65], 1.23),
        [14.2, -9.8, 22.5],
    );

    // Deterministic 64-point 3D cloud via golden-ratio quasi-random sequence.
    let mut src = Vec::with_capacity(64);
    for i in 0..64 {
        let f = i as f64;
        src.push([
            ((f * 0.618_033_988_7).fract() - 0.5) * 10.0,
            ((f * 0.324_717_957_2).fract() - 0.5) * 10.0,
            ((f * 0.220_744_084_6).fract() - 0.5) * 10.0,
        ]);
    }
    let dst_exact: Vec<[f64; 3]> = src.iter().map(|&p| gt.apply_point(p)).collect();
    let est_exact = Sim3::align_points(&src, &dst_exact).expect("exact alignment");
    let exact_scale_err = (est_exact.scale - gt.scale).abs();
    let exact_rot_err = est_exact.rot.inverse() * gt.rot;
    let exact_rot_rad = {
        let w = exact_rot_err.log();
        (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt()
    };
    let exact_trans_err = (0..3)
        .map(|k| (est_exact.trans[k] - gt.trans[k]).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(exact_scale_err < 1e-12);
    assert!(exact_rot_rad < 1e-12);
    assert!(exact_trans_err < 1e-11);

    // Noisy 3D cloud (deterministic zero-mean-ish bounded perturbations).
    let dst_noisy: Vec<[f64; 3]> = dst_exact
        .iter()
        .enumerate()
        .map(|(i, &q)| {
            let f = (i + 1) as f64;
            [
                q[0] + 0.02 * (f * 1.7).sin(),
                q[1] + 0.02 * (f * 2.3).cos(),
                q[2] + 0.02 * (f * 3.1).sin(),
            ]
        })
        .collect();
    let est_noisy = Sim3::align_points(&src, &dst_noisy).expect("noisy alignment");
    let rms = |s: &Sim3| -> f64 {
        let mse: f64 = src
            .iter()
            .zip(dst_noisy.iter())
            .map(|(&p, &q)| {
                let r = s.apply_point(p);
                (r[0] - q[0]).powi(2) + (r[1] - q[1]).powi(2) + (r[2] - q[2]).powi(2)
            })
            .sum::<f64>()
            / (src.len() as f64);
        mse.sqrt()
    };
    let rms_opt = rms(&est_noisy);
    let rms_gt = rms(&gt);
    let noisy_scale_err = (est_noisy.scale - gt.scale).abs();
    let noisy_rot_rad = {
        let w = (est_noisy.rot.inverse() * gt.rot).log();
        (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt()
    };
    let noisy_trans_err = (0..3)
        .map(|k| (est_noisy.trans[k] - gt.trans[k]).powi(2))
        .sum::<f64>()
        .sqrt();
    eprintln!(
        "[measure] Umeyama align_points: exact(dscale={:.3e}, drot={:.3e} rad, dtrans={:.3e}), noisy(dscale={:.3e}, drot={:.3e} rad, dtrans={:.3e}, rms_opt={:.5} <= rms_gt={:.5})",
        exact_scale_err,
        exact_rot_rad,
        exact_trans_err,
        noisy_scale_err,
        noisy_rot_rad,
        noisy_trans_err,
        rms_opt,
        rms_gt
    );
    // Global least-squares optimality: Umeyama RMS must be <= ground-truth RMS on noisy data.
    assert!(rms_opt <= rms_gt + 1e-12);
    assert!(noisy_scale_err < 1e-2 && noisy_rot_rad < 1e-2 && noisy_trans_err < 5e-2);

    // Reflection guard: pure inversion q_i = -p_i on unit axis octahedron has exact optimum
    // s = 1/3 and a proper 180° rotation (det(R) = +1).
    let octa = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let inv_octa: Vec<[f64; 3]> = octa.iter().map(|p| [-p[0], -p[1], -p[2]]).collect();
    let reflected_fit = Sim3::align_points(&octa, &inv_octa).expect("reflection-guarded fit");
    assert!(close(reflected_fit.scale, 1.0 / 3.0, 1e-12));
    let [rx, ry, rz] = reflected_fit.rot.to_basis();
    let det_r = rx[0] * (ry[1] * rz[2] - ry[2] * rz[1]) - rx[1] * (ry[0] * rz[2] - ry[2] * rz[0])
        + rx[2] * (ry[0] * rz[1] - ry[1] * rz[0]);
    assert!(close(det_r, 1.0, 1e-12), "det(R) must be +1, got {det_r}");

    // Degenerate cases must return None.
    assert!(Sim3::align_points(&octa[..2], &octa[..2]).is_none());
    assert!(Sim3::align_points(&octa[..3], &octa[..4]).is_none());
    let collinear = [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [2.0, 4.0, 6.0]];
    assert!(Sim3::align_points(&collinear, &collinear).is_none());
}

#[test]
fn motor_blend_normalized_180_twist_preserves_radius() {
    let m0 = Motor::IDENTITY;
    let pose_180 = Se3::new(
        Quat::from_axis_angle([0.0, 0.0, 1.0], std::f64::consts::PI),
        [0.0, 0.0, 10.0],
    );
    let m1 = Motor::from_se3(&pose_180);
    // Also test antipodal double-cover negation (-m1 represents the identical SE(3) pose).
    let m1_neg = Motor {
        r: [-m1.r[0], -m1.r[1], -m1.r[2], -m1.r[3]],
        d: [-m1.d[0], -m1.d[1], -m1.d[2], -m1.d[3]],
    };

    let radius = 2.5f64;
    let p_a = [radius, 0.0, 0.0];
    let p_b = [0.0, radius, 0.0];
    let orig_dist = ((p_a[0] - p_b[0]).powi(2) + (p_a[1] - p_b[1]).powi(2)).sqrt();

    let mut max_radius_err = 0.0f64;
    let mut max_plucker_err = 0.0f64;
    for step in 0..=10 {
        let w = (step as f64) * 0.1;
        for &other in &[m1, m1_neg] {
            let blended = Motor::blend_normalized(&[(m0, 1.0 - w), (other, w)]);
            let r_norm = (blended.r[0].powi(2)
                + blended.r[1].powi(2)
                + blended.r[2].powi(2)
                + blended.r[3].powi(2))
            .sqrt();
            let plucker = (blended.r[0] * blended.d[0]
                + blended.r[1] * blended.d[1]
                + blended.r[2] * blended.d[2]
                + blended.r[3] * blended.d[3])
                .abs();
            assert!((r_norm - 1.0).abs() < 1e-14);
            max_plucker_err = max_plucker_err.max(plucker);

            let qa = blended.apply_point(p_a);
            let qb = blended.apply_point(p_b);
            let blended_radius = qa[0].hypot(qa[1]);
            let blended_dist =
                ((qa[0] - qb[0]).powi(2) + (qa[1] - qb[1]).powi(2) + (qa[2] - qb[2]).powi(2))
                    .sqrt();
            max_radius_err = max_radius_err.max((blended_radius - radius).abs());
            assert!((blended_dist - orig_dist).abs() < 1e-13);
        }
    }

    // Compare against naive matrix LBS at w = 0.5 under 180° twist (candy-wrapper collapse).
    let a0 = Se3::IDENTITY.to_affine3();
    let a1 = pose_180.to_affine3();
    let lbs_p = [
        0.5 * (a0.apply(p_a)[0] + a1.apply(p_a)[0]),
        0.5 * (a0.apply(p_a)[1] + a1.apply(p_a)[1]),
    ];
    let lbs_radius = lbs_p[0].hypot(lbs_p[1]);
    eprintln!(
        "[measure] Motor 180-deg twist blend: max_radius_err={:.3e}, max_plucker_err={:.3e} vs matrix LBS midpoint radius={:.3e} (true={:.2})",
        max_radius_err, max_plucker_err, lbs_radius, radius
    );
    assert!(max_radius_err < 1e-14);
    assert!(max_plucker_err < 1e-14);
    assert!(
        lbs_radius < 1e-12,
        "matrix LBS collapses to 0 at 180° midpoint"
    );

    // Antipodal double-cover alignment check at 60°: blending (m0, 0.5) with (-m_60, 0.5) must
    // yield the exact same 30° midpoint as blending with (+m_60, 0.5).
    let pose_60 = Se3::new(
        Quat::from_axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_3),
        [2.0, -3.0, 4.0],
    );
    let m60 = Motor::from_se3(&pose_60);
    let m60_neg = Motor {
        r: [-m60.r[0], -m60.r[1], -m60.r[2], -m60.r[3]],
        d: [-m60.d[0], -m60.d[1], -m60.d[2], -m60.d[3]],
    };
    let blend_pos = Motor::blend_normalized(&[(m0, 0.5), (m60, 0.5)]);
    let blend_neg = Motor::blend_normalized(&[(m0, 0.5), (m60_neg, 0.5)]);
    assert!(
        motor_close(&blend_pos, &blend_neg, 1e-13),
        "antipodal alignment failed: {blend_pos:?} vs {blend_neg:?}"
    );
    assert!(close(
        blend_pos.apply_vec([1.0, 0.0, 0.0])[0],
        (std::f64::consts::FRAC_PI_6).cos(),
        1e-13
    ));

    // Empty / zero-weight blend cleanly returns IDENTITY.
    assert_eq!(Motor::blend_normalized(&[]), Motor::IDENTITY);
    assert_eq!(Motor::blend_normalized(&[(m1, 0.0)]), Motor::IDENTITY);
}

#[test]
fn se3_cubic_spline_velocity_continuity_experiment() {
    // 5-keyframe 3D trajectory with non-uniform timestamps and sharp rotational/linear turns.
    let keys = [
        (0.0, Se3::IDENTITY),
        (
            0.8,
            Se3::new(
                Quat::from_axis_angle([0.0, 1.0, 0.0], 0.9),
                [10.0, 2.0, -3.0],
            ),
        ),
        (
            2.0,
            Se3::new(
                Quat::from_axis_angle([1.0, 0.3, -0.4], 1.6),
                [14.0, -8.0, 7.0],
            ),
        ),
        (
            2.7,
            Se3::new(
                Quat::from_axis_angle([-0.2, 0.5, 1.0], 2.1),
                [2.0, -4.0, 15.0],
            ),
        ),
        (
            4.0,
            Se3::new(
                Quat::from_axis_angle([0.6, -0.8, 0.2], 0.5),
                [-5.0, 6.0, 10.0],
            ),
        ),
    ];

    let mut max_c0_jump = 0.0f64;
    let mut max_spline_jump_fd1 = 0.0f64;
    let mut max_spline_jump_richardson = 0.0f64;
    for &(tk, _) in &keys[1..keys.len() - 1] {
        // C^0 piecewise geodesic jump.
        let c0_l = body_twist_one_sided(|t| eval_piecewise_geodesic(&keys, t), tk, 1e-5, -1.0);
        let c0_r = body_twist_one_sided(|t| eval_piecewise_geodesic(&keys, t), tk, 1e-5, 1.0);
        let c0_jump = twist_diff_norm(c0_l, c0_r);
        max_c0_jump = max_c0_jump.max(c0_jump);

        // Cumulative cubic spline jump: 1st-order FD at h=1e-6 and 2nd-order Richardson at h=1e-5.
        let h1 = 1e-6;
        let center = Se3::eval_cubic_spline(&keys, tk);
        let fd1_l = Se3::eval_cubic_spline(&keys, tk - h1)
            .inverse()
            .compose(&center)
            .log()
            .scale(1.0 / h1);
        let fd1_r = center
            .inverse()
            .compose(&Se3::eval_cubic_spline(&keys, tk + h1))
            .log()
            .scale(1.0 / h1);
        max_spline_jump_fd1 = max_spline_jump_fd1.max(twist_diff_norm(fd1_l, fd1_r));

        let rich_l_2e4 = body_twist_one_sided(|t| Se3::eval_cubic_spline(&keys, t), tk, 2e-4, -1.0);
        let rich_r_2e4 = body_twist_one_sided(|t| Se3::eval_cubic_spline(&keys, t), tk, 2e-4, 1.0);
        let rich_l_2e5 = body_twist_one_sided(|t| Se3::eval_cubic_spline(&keys, t), tk, 2e-5, -1.0);
        let rich_r_2e5 = body_twist_one_sided(|t| Se3::eval_cubic_spline(&keys, t), tk, 2e-5, 1.0);
        let rich_l_2e6 = body_twist_one_sided(|t| Se3::eval_cubic_spline(&keys, t), tk, 2e-6, -1.0);
        let rich_r_2e6 = body_twist_one_sided(|t| Se3::eval_cubic_spline(&keys, t), tk, 2e-6, 1.0);
        let jump_2e4 = twist_diff_norm(rich_l_2e4, rich_r_2e4);
        let jump_2e5 = twist_diff_norm(rich_l_2e5, rich_r_2e5);
        let jump_2e6 = twist_diff_norm(rich_l_2e6, rich_r_2e6);
        // Confirm exact O(h^2) convergence toward 0 in the truncation-dominated regime
        // (10x step reduction h=2e-4 -> h=2e-5 yields ~100x jump reduction).
        assert!(
            jump_2e5 < jump_2e4 * 0.015,
            "expected O(h^2) convergence to zero jump: h=2e-4 -> {jump_2e4}, h=2e-5 -> {jump_2e5}"
        );
        max_spline_jump_richardson = max_spline_jump_richardson.max(jump_2e6);
    }

    eprintln!(
        "[measure] Se3 spline velocity discontinuity at interior knots: C0_geodesic_jump={:.6}, cubic_spline_fd1_jump={:.3e}, cubic_spline_richardson_jump={:.3e}",
        max_c0_jump, max_spline_jump_fd1, max_spline_jump_richardson
    );
    assert!(
        max_c0_jump > 1.0,
        "expected substantial C0 velocity discontinuity"
    );
    assert!(
        max_spline_jump_richardson < 1e-8,
        "cubic spline must have zero velocity discontinuity across knots: {max_spline_jump_richardson}"
    );

    // Edge cases: empty and 1-key.
    assert_eq!(Se3::eval_cubic_spline(&[], 1.0), Se3::IDENTITY);
    assert_eq!(Se3::eval_cubic_spline(&keys[..1], 5.0), keys[0].1);
}

#[test]
fn screen_velocity_with_zoom_quantitative_verification() {
    let lens = Lens {
        at: [0.1, -0.05, 0.2],
        tilt: 12.0,
        pan: -18.0,
        roll: 7.0,
        fov: 45.0,
    };
    let cam = Camera::of(&lens, (1920.0, 1080.0), None);
    let cam_pose = Se3::from_camera(&cam);
    let cam_twist = Twist::new([0.15, -0.25, 0.08], [30.0, -15.0, 45.0]);
    let obj_twist = Twist::new([-0.1, 0.2, -0.05], [-12.0, 18.0, -25.0]);
    let focal_dot = 350.0;
    let dt = 1e-6;

    let mut max_rel_err = 0.0f64;
    let mut max_abs_err = 0.0f64;
    for &(lx, ly, lz) in &[
        (0.0, 0.0, 800.0),
        (350.0, -220.0, 600.0),
        (-480.0, 310.0, 1400.0),
        (120.0, 95.0, 450.0),
    ] {
        let world_p = cam_pose.apply_point([lx, ly, lz]);
        let world_v = obj_twist.point_velocity(world_p);
        let (du, dv) = screen_velocity_with_zoom(&cam, cam_twist, focal_dot, world_p, world_v)
            .expect("visible point");
        // Zero focal_dot matches screen_velocity identically.
        assert_eq!(
            screen_velocity(&cam, cam_twist, world_p, world_v),
            screen_velocity_with_zoom(&cam, cam_twist, 0.0, world_p, world_v)
        );

        let eval_at = |h: f64| {
            let pose_h = Se3::exp(cam_twist.scale(h)).compose(&cam_pose);
            let cam_h = pose_h.to_camera(cam.focal + focal_dot * h, cam.center, cam.height);
            let p_h = Se3::exp(obj_twist.scale(h)).apply_point(world_p);
            cam_h.on_screen(p_h).expect("perturbed point projects")
        };
        let (u_p, v_p) = eval_at(dt);
        let (u_m, v_m) = eval_at(-dt);
        let fd_u = (u_p - u_m) / (2.0 * dt);
        let fd_v = (v_p - v_m) / (2.0 * dt);
        let abs_err = (du - fd_u).abs().max((dv - fd_v).abs());
        let rel_err = abs_err / (1.0 + du.abs().max(dv.abs()));
        max_abs_err = max_abs_err.max(abs_err);
        max_rel_err = max_rel_err.max(rel_err);
    }
    eprintln!(
        "[measure] screen_velocity_with_zoom vs central FD (dt={dt:.0e}): max_abs_err={:.3e} px/s, max_rel_err={:.3e}",
        max_abs_err, max_rel_err
    );
    assert!(max_rel_err < 1e-6);

    // Point behind camera returns None.
    let behind = cam_pose.apply_point([0.0, 0.0, -10.0]);
    assert!(screen_velocity_with_zoom(&cam, cam_twist, focal_dot, behind, [0.0; 3]).is_none());
}

/// The blend of [`Motor::blend_with_jacobian`] over any [`SimScalar`], written straight from its
/// formula `vec((r p + 2d) r̃) / ‖r‖²`, for checking the analytic derivative against jets.
fn blend_formula<S: SimScalar>(r: [S; 4], d: [S; 4], p: [f64; 3]) -> [S; 3] {
    let mul = |a: [S; 4], b: [S; 4]| {
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    };
    let pq = [
        S::ZERO,
        S::from_f64(p[0]),
        S::from_f64(p[1]),
        S::from_f64(p[2]),
    ];
    let turned = mul(r, pq);
    let two = S::from_f64(2.0);
    let carried = [0, 1, 2, 3].map(|i| turned[i] + two * d[i]);
    let placed = mul(carried, [r[0], -r[1], -r[2], -r[3]]);
    let length_sq = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3];
    [
        placed[1] / length_sq,
        placed[2] / length_sq,
        placed[3] / length_sq,
    ]
}

proptest! {
    /// A weighted sum of motors (each in the first's hemisphere, as a skin sums them): the
    /// blend's point is `blend_apply`'s; its tangent map matches central differences and an
    /// eight-lane jet through the formula; and the VJP is its adjoint.
    #[test]
    fn motor_blend_jacobian_matches_differences_jets_and_its_adjoint(
        poses in proptest::collection::vec(se3_strategy(), 1..4),
        weights in proptest::collection::vec(0.05f64..1.0, 3),
        p in small_vec(3.0),
        tangent in proptest::array::uniform8(-1.0f64..1.0),
        x_bar in small_vec(1.0),
    ) {
        let first = Motor::from_se3(&poses[0]);
        let mut sum = Motor::ZERO;
        for (pose, w) in poses.iter().zip(&weights) {
            let m = Motor::from_se3(pose);
            let sign = if first.rotor_dot(&m) < 0.0 { -1.0 } else { 1.0 };
            sum.add_scaled(&m, w * sign);
        }
        let Some(blend) = sum.blend_with_jacobian(p) else {
            return Ok(());
        };
        let (applied, _) = sum.blend_apply(p, [0.0, 0.0, 1.0]).expect("the same rotor");
        prop_assert!(vec_close(blend.point, applied, 1e-11), "{:?} vs {applied:?}", blend.point);

        let dr = [tangent[0], tangent[1], tangent[2], tangent[3]];
        let dd = [tangent[4], tangent[5], tangent[6], tangent[7]];
        let jvp = blend.jvp(dr, dd);

        // Central differences along the tangent.
        let h = 1e-6;
        let moved = |s: f64| {
            let mut m = sum;
            for k in 0..4 {
                m.r[k] += s * dr[k];
                m.d[k] += s * dd[k];
            }
            m.blend_with_jacobian(p).expect("near the sum").point
        };
        let (ahead, behind) = (moved(h), moved(-h));
        for i in 0..3 {
            let fd = (ahead[i] - behind[i]) / (2.0 * h);
            prop_assert!((jvp[i] - fd).abs() <= 1e-6 * (1.0 + fd.abs()), "{i}: {} vs {fd}", jvp[i]);
        }

        // Forward AD: one Jet64<8> pass seeded on the eight numbers of the sum.
        let r: [Jet64<8>; 4] = std::array::from_fn(|k| Jet64::variable(sum.r[k], k));
        let d: [Jet64<8>; 4] = std::array::from_fn(|k| Jet64::variable(sum.d[k], 4 + k));
        let jets = blend_formula(r, d, p);
        for (i, jet) in jets.iter().enumerate() {
            prop_assert!(close(jet.value, blend.point[i], 1e-12));
            let along: f64 = (0..8).map(|k| jet.grad[k] * tangent[k]).sum();
            prop_assert!(close(along, jvp[i], 1e-10), "{i}: jet {along} vs jvp {}", jvp[i]);
        }

        // Reverse: <x̄, J t> = <Jᵀ x̄, t>.
        let (r_bar, d_bar) = blend.vjp(x_bar);
        let lhs: f64 = (0..3).map(|i| x_bar[i] * jvp[i]).sum();
        let rhs: f64 = (0..4).map(|k| r_bar[k] * dr[k] + d_bar[k] * dd[k]).sum();
        prop_assert!(close(lhs, rhs, 1e-12), "{lhs} vs {rhs}");
    }
}

#[test]
fn a_motor_sum_with_no_rotor_has_no_blend() {
    assert!(Motor::ZERO.blend_with_jacobian([1.0, 2.0, 3.0]).is_none());
    let identity = Motor::IDENTITY
        .blend_with_jacobian([1.0, 2.0, 3.0])
        .expect("a rotor");
    assert_eq!(identity.point, [1.0, 2.0, 3.0]);
}
