//! Property and invariant tests for `gauge-sim`:
//! - Bit-identical random-access scrubbing vs fresh sequential stepping.
//! - Causal edit invalidation preserving pre-edit checkpoints.
//! - Rigid-body non-penetration, elastic momentum/energy conservation, and XPBD constraints.
//! - Particle bounce/drag/turbulence invariants.
//! - One-way contact of a cloth with rigid shapes: no free vertex ends a tick inside one or
//!   is passed by one, and no face ends one on a small ball's centre or a box's corner.
//! - Inverse Director shooting solver and $SE(3)$ tracking camera bridge to `gauge_geom::Camera`.

use gauge_geom::lie::{Quat, Se3};
use gauge_geom::place::Camera;
use gauge_sim::{
    interpolate_state, plan_tracking_camera, solve_cbf_avoidance, solve_launch_velocity,
    step_world, ActorTrack, CbfConfig, Collider, Constraint, ParticleFieldSpec, RigidBody,
    SurfaceElasticModel, SurfaceMeshSpec, SurfaceObstacle, SurfaceTimeline, TrajectoryGoal,
    TriangleMeshCollider, WorldSpec, WorldTimeline, DEFAULT_STEP_FLICKS,
};
use gauge_spacetime::time::FLICKS_PER_SECOND;
use gauge_spacetime::Time;
use proptest::prelude::*;

fn reference_state_at(spec: &WorldSpec, time: Time) -> gauge_sim::WorldState {
    let flicks = time.flicks();
    let mut state = spec.initial_state();
    if flicks <= 0 {
        return state;
    }
    let step_flicks = spec.step_flicks.max(1);
    let step_lo = (flicks / step_flicks) as u64;
    let rem = flicks % step_flicks;
    while state.step < step_lo {
        step_world(spec, &mut state);
    }
    if rem == 0 {
        return state;
    }
    let mut hi = state.clone();
    step_world(spec, &mut hi);
    let alpha = rem as f64 / step_flicks as f64;
    interpolate_state(&state, &hi, alpha)
}

fn demo_world(seed: u64, gravity_y: f64, restitution: f64, drag: f64) -> WorldSpec {
    let mut sphere = RigidBody::dynamic_sphere([-0.4, -0.8, 0.2], [0.6, -0.3, 0.1], 0.15, 1.5);
    sphere.restitution = restitution;
    sphere.linear_damping = drag;

    let mut box_body = RigidBody::dynamic_box([0.35, -0.9, -0.1], [-0.4, 0.1, 0.2], [0.12; 3], 2.0);
    box_body.pose.rot = Quat::exp([0.3, -0.4, 0.2]);
    box_body.restitution = restitution;

    // Static floor at y = 0.5 with upward normal [0, -1, 0] (Gauge +y is downward):
    // dot(p, [0, -1, 0]) >= -0.5  <=>  p.y <= 0.5.
    let floor = RigidBody::static_plane([0.0, -1.0, 0.0], -0.5);

    WorldSpec {
        gravity: [0.0, gravity_y, 0.0],
        substeps: 3,
        step_flicks: DEFAULT_STEP_FLICKS,
        bodies: vec![sphere, box_body, floor],
        constraints: vec![Constraint::Distance {
            a: 0,
            b: 1,
            rest_length: 0.85,
            compliance: 1e-4,
        }],
        particles: Some(ParticleFieldSpec {
            rate: 30.0,
            life: 1.2,
            velocity: 1.5,
            vary: 0.25,
            direction_deg: 90.0,
            spread_deg: 45.0,
            gravity: gravity_y,
            drag,
            bounce: restitution,
            floor_y: Some(0.5),
            turbulence: 1.2,
            turbulence_scale: 0.5,
            origin: [0.0, -0.4],
            area: [0.2, 0.1],
            seed,
        }),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Invariant: Random-access scrubbing in any order (including sub-tick flicks and aggressive
    /// checkpoint eviction) yields bit-for-bit identical world states to sequential stepping from 0.
    #[test]
    fn random_seek_is_bit_identical_to_sequential(
        seed in 0u64..10_000,
        gravity_y in 2.0f64..15.0,
        restitution in 0.1f64..0.95,
        drag in 0.0f64..2.0,
        stride in 2u64..10,
        max_cp in 2usize..7,
        queries in prop::collection::vec(0i64..(FLICKS_PER_SECOND * 3 / 2), 4..14),
    ) {
        let spec = demo_world(seed, gravity_y, restitution, drag);
        let mut timeline = WorldTimeline::new(spec.clone(), stride, max_cp);
        for flicks in queries {
            let t = Time::from_flicks(flicks);
            let cached = timeline.state_at(t);
            let direct = reference_state_at(&spec, t);
            prop_assert_eq!(cached, direct, "mismatch at flicks={}", flicks);
        }
        prop_assert!(timeline.cached_checkpoints() <= max_cp);
    }

    /// Invariant: Sphere and oriented box colliders dropped onto a static half-space floor never
    /// penetrate beneath the plane after stepping.
    #[test]
    fn rigid_bodies_never_penetrate_static_floor(
        y0 in -1.5f64..-0.2,
        vy0 in -1.0f64..4.0,
        rot_vec in prop::array::uniform3(-1.5f64..1.5),
        restitution in 0.0f64..0.9,
    ) {
        let floor_y = 0.5;
        let radius = 0.14;
        let half = [0.1, 0.12, 0.08];
        let mut sphere = RigidBody::dynamic_sphere([-0.3, y0, 0.0], [0.2, vy0, 0.0], radius, 1.0);
        sphere.restitution = restitution;
        let mut box_b = RigidBody::dynamic_box([0.3, y0, 0.0], [-0.1, vy0, 0.0], half, 1.5);
        box_b.pose.rot = Quat::exp(rot_vec);
        box_b.restitution = restitution;
        let floor = RigidBody::static_plane([0.0, -1.0, 0.0], -floor_y);

        let spec = WorldSpec {
            gravity: [0.0, 9.81, 0.0],
            substeps: 4,
            step_flicks: DEFAULT_STEP_FLICKS,
            bodies: vec![sphere, box_b, floor],
            constraints: Vec::new(),
            particles: None,
        };
        let mut state = spec.initial_state();
        for _ in 0..180 {
            step_world(&spec, &mut state);
            // Sphere bottom: trans.y + radius <= floor_y
            prop_assert!(
                state.bodies[0].pose.trans[1] + radius <= floor_y + 1e-6,
                "sphere penetrated floor: y={}, r={radius}, floor={floor_y}",
                state.bodies[0].pose.trans[1]
            );
            // Box lowest corner: max_corner_y <= floor_y
            let [ax, ay, az] = state.bodies[1].pose.rot.to_basis();
            let extent_y = ax[1].abs() * half[0] + ay[1].abs() * half[1] + az[1].abs() * half[2];
            prop_assert!(
                state.bodies[1].pose.trans[1] + extent_y <= floor_y + 1e-6,
                "box penetrated floor: y={}, extent_y={extent_y}, floor={floor_y}",
                state.bodies[1].pose.trans[1]
            );
        }
    }
}

#[test]
fn causal_invalidation_keeps_past_checkpoints_and_recomputes_future() {
    let spec = demo_world(42, 9.81, 0.6, 0.2);
    let mut timeline = WorldTimeline::new(spec.clone(), 10, 64);

    // Populate checkpoints across [0, 1.0s] (120 ticks -> checkpoints at 0, 10, 20, ..., 120).
    let t_before = Time::from_flicks(DEFAULT_STEP_FLICKS * 30);
    let t_edit = Time::from_flicks(DEFAULT_STEP_FLICKS * 50);
    let t_after = Time::from_flicks(DEFAULT_STEP_FLICKS * 90);
    let before_old = timeline.state_at(t_before);
    let after_old = timeline.state_at(t_after);

    // Edit gravity starting at t_edit = step 50.
    let mut edited_spec = spec;
    edited_spec.gravity = [0.0, 2.0, 0.0];
    timeline.update_spec(edited_spec, t_edit);

    // Seeking to t_before = step 30 must hit the preserved checkpoint with ZERO replay steps.
    let replays_before = timeline.replay_steps();
    let before_new = timeline.state_at(t_before);
    assert_eq!(before_new, before_old);
    assert_eq!(
        timeline.replay_steps(),
        replays_before,
        "pre-edit checkpoint must survive causal invalidation"
    );

    // Seeking to t_after must recompute under the new gravity and diverge from the old future.
    let after_new = timeline.state_at(t_after);
    assert_ne!(
        after_new.bodies[0].pose.trans,
        after_old.bodies[0].pose.trans
    );
    assert!(timeline.replay_steps() > replays_before);
}

#[test]
fn elastic_head_on_collision_conserves_momentum_and_energy() {
    let mut a = RigidBody::dynamic_sphere([-0.5, 0.0, 0.0], [2.0, 0.0, 0.0], 0.15, 1.0);
    a.restitution = 1.0;
    a.friction = 0.0;
    let mut b = RigidBody::dynamic_sphere([0.5, 0.0, 0.0], [-1.0, 0.0, 0.0], 0.15, 2.0);
    b.restitution = 1.0;
    b.friction = 0.0;

    let spec = WorldSpec {
        gravity: [0.0, 0.0, 0.0],
        substeps: 4,
        step_flicks: DEFAULT_STEP_FLICKS,
        bodies: vec![a, b],
        constraints: Vec::new(),
        particles: None,
    };
    let mut state = spec.initial_state();
    let p0 = state.total_momentum();
    let ke0 = state.kinetic_energy();

    for _ in 0..80 {
        step_world(&spec, &mut state);
    }

    // Confirm collision happened (a bounced left, b moved right).
    assert!(state.bodies[0].twist.v[0] < 0.0, "body a must rebound");
    assert!(state.bodies[1].twist.v[0] > 0.0, "body b must rebound");

    let p1 = state.total_momentum();
    let ke1 = state.kinetic_energy();
    for k in 0..3 {
        assert!(
            (p1[k] - p0[k]).abs() < 1e-9,
            "momentum axis {k}: before={}, after={}",
            p0[k],
            p1[k]
        );
    }
    assert!(
        (ke1 - ke0).abs() < 1e-4,
        "elastic kinetic energy must hold: before={ke0}, after={ke1}"
    );
}

#[test]
fn xpbd_pin_and_distance_constraints_hold_length() {
    let a = RigidBody::dynamic_sphere([0.6, 0.0, 0.0], [0.0, 0.0, 0.0], 0.08, 1.0);
    let b = RigidBody::dynamic_sphere([1.2, 0.0, 0.0], [0.0, 0.0, 0.0], 0.08, 1.0);
    let spec = WorldSpec {
        gravity: [0.0, 9.81, 0.0],
        substeps: 6,
        step_flicks: DEFAULT_STEP_FLICKS,
        bodies: vec![a, b],
        constraints: vec![
            Constraint::Pin {
                body: 0,
                anchor: [0.0, 0.0, 0.0],
                distance: 0.6,
                bilateral: true,
                compliance: 0.0,
            },
            Constraint::Distance {
                a: 0,
                b: 1,
                rest_length: 0.6,
                compliance: 0.0,
            },
        ],
        particles: None,
    };
    let mut state = spec.initial_state();
    for step in 0..240 {
        step_world(&spec, &mut state);
        let pa = state.bodies[0].pose.trans;
        let pb = state.bodies[1].pose.trans;
        let d_pin = (pa[0] * pa[0] + pa[1] * pa[1] + pa[2] * pa[2]).sqrt();
        let d_ab =
            ((pb[0] - pa[0]).powi(2) + (pb[1] - pa[1]).powi(2) + (pb[2] - pa[2]).powi(2)).sqrt();
        assert!(
            (d_pin - 0.6).abs() < 2e-3,
            "step {step}: pin length drifted to {d_pin}"
        );
        assert!(
            (d_ab - 0.6).abs() < 2e-3,
            "step {step}: link length drifted to {d_ab}"
        );
    }
}

#[test]
fn particle_floor_drag_and_turbulence_invariants() {
    let base = ParticleFieldSpec {
        rate: 50.0,
        life: 1.5,
        velocity: 100.0,
        vary: 0.0,
        direction_deg: 90.0, // straight down
        spread_deg: 0.0,
        gravity: 300.0,
        drag: 0.0,
        bounce: 0.8,
        floor_y: Some(200.0),
        turbulence: 0.0,
        turbulence_scale: 80.0,
        origin: [100.0, 50.0],
        area: [0.0, 0.0],
        seed: 7,
    };
    let with_drag = ParticleFieldSpec { drag: 2.5, ..base };
    let with_turb = ParticleFieldSpec {
        turbulence: 180.0,
        ..base
    };

    let t = Time::from_flicks(FLICKS_PER_SECOND);
    let s_base = reference_state_at(
        &WorldSpec {
            gravity: [0.0, 300.0, 0.0],
            particles: Some(base),
            ..WorldSpec::default()
        },
        t,
    );
    let s_drag = reference_state_at(
        &WorldSpec {
            gravity: [0.0, 300.0, 0.0],
            particles: Some(with_drag),
            ..WorldSpec::default()
        },
        t,
    );
    let s_turb = reference_state_at(
        &WorldSpec {
            gravity: [0.0, 300.0, 0.0],
            particles: Some(with_turb),
            ..WorldSpec::default()
        },
        t,
    );

    assert!(!s_base.particles.is_empty());
    for p in &s_base.particles {
        assert!(
            p.pos[1] <= 200.0 + 1e-9,
            "particle passed floor: {}",
            p.pos[1]
        );
        // Zero spread, zero turbulence -> strictly stays at x = 100.
        assert!((p.pos[0] - 100.0).abs() < 1e-9);
    }

    let avg_speed = |s: &gauge_sim::WorldState| {
        s.particles
            .iter()
            .map(|p| (p.vel[0].powi(2) + p.vel[1].powi(2)).sqrt())
            .sum::<f64>()
            / s.particles.len() as f64
    };
    assert!(
        avg_speed(&s_drag) < avg_speed(&s_base) * 0.7,
        "drag must reduce particle speed: drag={}, base={}",
        avg_speed(&s_drag),
        avg_speed(&s_base)
    );

    let max_dx = s_turb
        .particles
        .iter()
        .map(|p| (p.pos[0] - 100.0).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_dx > 5.0,
        "curl turbulence must displace particles laterally: max_dx={max_dx}"
    );
}

#[test]
fn director_shooting_solver_hits_target_under_gravity_and_drag() {
    let mut ball = RigidBody::dynamic_sphere([-1.2, -0.3, 0.4], [0.0; 3], 0.1, 1.0);
    ball.linear_damping = 0.65;
    let spec = WorldSpec {
        gravity: [0.0, 9.81, 0.0],
        substeps: 4,
        step_flicks: DEFAULT_STEP_FLICKS,
        bodies: vec![ball],
        constraints: Vec::new(),
        particles: None,
    };
    let goal = TrajectoryGoal {
        body: 0,
        target_pos: [1.3, 0.25, -0.5],
        arrive_at: Time::from_flicks(FLICKS_PER_SECOND * 4 / 5), // 0.8s
    };

    let sol = solve_launch_velocity(&spec, &goal, 25, 1e-5).expect("solution");
    assert!(
        sol.error < 1e-4,
        "shooting solver should hit target tightly: err={}, iters={}",
        sol.error,
        sol.iterations
    );

    // Independently replay through WorldTimeline and confirm arrival.
    let mut verified_spec = spec;
    verified_spec.bodies[0].twist.v = sol.initial_velocity;
    let mut timeline = WorldTimeline::new(verified_spec, 12, 32);
    let landed = timeline.state_at(goal.arrive_at).bodies[0].pose.trans;
    let dist = ((landed[0] - goal.target_pos[0]).powi(2)
        + (landed[1] - goal.target_pos[1]).powi(2)
        + (landed[2] - goal.target_pos[2]).powi(2))
    .sqrt();
    assert!(
        dist < 1e-4,
        "replayed arrival error {dist}, landed={landed:?}"
    );
}

#[test]
fn tracking_camera_keeps_dynamic_body_centered_through_gauge_camera() {
    let mut ball = RigidBody::dynamic_sphere([-0.8, -0.5, 0.0], [1.6, -1.2, 0.4], 0.1, 1.0);
    ball.restitution = 0.7;
    let floor = RigidBody::static_plane([0.0, -1.0, 0.0], -0.4);
    let spec = WorldSpec {
        gravity: [0.0, 4.0, 0.0],
        substeps: 4,
        step_flicks: DEFAULT_STEP_FLICKS,
        bodies: vec![ball, floor],
        constraints: Vec::new(),
        particles: None,
    };
    let mut timeline = WorldTimeline::new(spec, 12, 64);
    let times: Vec<Time> = (0..30)
        .map(|f| Time::from_flicks(f * FLICKS_PER_SECOND / 24))
        .collect();

    // Instant lock (smoothing = 1.0) must project target right onto screen center (960, 540).
    let locked = plan_tracking_camera(
        |at| Some(timeline.state_at(at)),
        0,
        [0.0, -0.2, -2.5],
        &times,
        1.0,
    );
    assert_eq!(locked.len(), times.len());
    let focal = 540.0 / (45.0_f64.to_radians() / 2.0).tan();
    for (&t, pose) in times.iter().zip(&locked) {
        let target = timeline.state_at(t).bodies[0].pose.trans;
        let cam: Camera = pose.to_camera(focal, (960.0, 540.0), 1080.0);
        let screen = cam.on_screen(target).expect("target in front of camera");
        assert!(
            (screen.0 - 960.0).abs() < 1e-4 && (screen.1 - 540.0).abs() < 1e-4,
            "locked camera drifted off center at {:?}: screen={screen:?}",
            t
        );
    }

    // Smooth tracking (smoothing = 0.25) keeps poses unit-length and reduces step-to-step deltas.
    let smooth = plan_tracking_camera(
        |at| Some(timeline.state_at(at)),
        0,
        [0.0, -0.2, -2.5],
        &times,
        0.25,
    );
    let step_motion = |poses: &[Se3]| -> f64 {
        poses
            .windows(2)
            .map(|w| {
                let d = w[0].inverse().compose(&w[1]).log();
                (d.v[0].powi(2) + d.v[1].powi(2) + d.v[2].powi(2)).sqrt()
            })
            .sum()
    };
    assert!(
        step_motion(&smooth) < step_motion(&locked),
        "smoothed camera path should have lower total twist motion"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Invariants of CBF multi-actor collision avoidance:
    /// 1. Frame 0 positions are locked to nominal (`p_i[0] == p_nom_i[0]`).
    /// 2. Whenever Frame 0 is non-overlapping, no two actors ever interpenetrate on any frame.
    /// 3. Output positions are finite across all frames and actors.
    #[test]
    fn cbf_avoidance_guarantees_non_penetration_and_frame0_lock(
        n_actors in 2usize..=5,
        starts in prop::collection::vec((-1.8f64..1.8, -1.8f64..1.8), 5),
        ends in prop::collection::vec((-1.8f64..1.8, -1.8f64..1.8), 5),
        radii in prop::collection::vec(0.12f64..0.28, 5),
        gamma in 1.0f64..8.0,
    ) {
        let frames = 36usize;
        // Arrange non-overlapping starts on a circle + jitter so Frame 0 starts safe.
        let actors: Vec<ActorTrack> = (0..n_actors)
            .map(|i| {
                let angle = std::f64::consts::TAU * (i as f64) / (n_actors as f64);
                let p0 = [1.5 * angle.cos() + 0.1 * starts[i].0, 1.5 * angle.sin() + 0.1 * starts[i].1];
                let p1 = [ends[i].0, ends[i].1];
                let positions = (0..frames)
                    .map(|k| {
                        let t = k as f64 / (frames - 1) as f64;
                        [p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]
                    })
                    .collect();
                ActorTrack {
                    id: format!("p{i}"),
                    positions,
                    radius: radii[i],
                    yield_weight: 1.0,
                }
            })
            .collect();
        let cfg = CbfConfig {
            gamma,
            ..CbfConfig::default()
        };
        let res = solve_cbf_avoidance(&actors, cfg);
        prop_assert_eq!(res.trajectories.len(), n_actors);
        for i in 0..n_actors {
            prop_assert_eq!(res.trajectories[i][0], actors[i].positions[0]);
            for p in &res.trajectories[i] {
                prop_assert!(p[0].is_finite() && p[1].is_finite());
            }
        }
        prop_assert!(
            res.min_clearance_after >= -1e-5,
            "CBF violated clearance: {} (before {})",
            res.min_clearance_after,
            res.min_clearance_before
        );
    }
}

fn build_v_valley_mesh(half_x: f64, half_z: f64, y_bottom: f64, slope: f64) -> Vec<[[f64; 3]; 3]> {
    // Concave V-shaped trough: y(x) = y_bottom - slope * |x| (+y is down in Gauge).
    let y_rim = y_bottom - slope * half_x;
    let bl = [-half_x, y_rim, -half_z];
    let fl = [-half_x, y_rim, half_z];
    let bm = [0.0, y_bottom, -half_z];
    let fm = [0.0, y_bottom, half_z];
    let br = [half_x, y_rim, -half_z];
    let fr = [half_x, y_rim, half_z];
    vec![
        // Left sloped wall
        [bl, bm, fm],
        [bl, fm, fl],
        // Right sloped wall
        [bm, br, fr],
        [bm, fr, fm],
    ]
}

fn build_parabolic_bowl_mesh(
    grid_n: usize,
    half_extent: f64,
    y_bottom: f64,
    curvature: f64,
) -> Vec<[[f64; 3]; 3]> {
    let mut tris = Vec::with_capacity(grid_n * grid_n * 2);
    let pt = |ix: usize, iz: usize| -> [f64; 3] {
        let x = -half_extent + 2.0 * half_extent * (ix as f64 / grid_n as f64);
        let z = -half_extent + 2.0 * half_extent * (iz as f64 / grid_n as f64);
        let y = y_bottom - curvature * (x * x + z * z);
        [x, y, z]
    };
    for ix in 0..grid_n {
        for iz in 0..grid_n {
            let p00 = pt(ix, iz);
            let p10 = pt(ix + 1, iz);
            let p01 = pt(ix, iz + 1);
            let p11 = pt(ix + 1, iz + 1);
            tris.push([p00, p10, p11]);
            tris.push([p00, p11, p01]);
        }
    }
    tris
}

#[test]
fn triangle_mesh_concave_v_valley_catches_and_settles_sphere_and_box() {
    let slope = 0.65;
    let y_bottom = 0.8;
    let tris = build_v_valley_mesh(2.0, 3.0, y_bottom, slope);
    let valley = RigidBody::static_mesh(tris, 0.4, 0.55);

    let radius = 0.14;
    let mut sphere = RigidBody::dynamic_sphere([-0.85, -0.25, -0.6], [0.0; 3], radius, 1.0);
    sphere.restitution = 0.4;
    sphere.friction = 0.55;
    sphere.linear_damping = 0.4;
    sphere.angular_damping = 0.4;

    let half = [0.12, 0.10, 0.14];
    let mut bx = RigidBody::dynamic_box([0.85, -0.30, 0.6], [0.0; 3], half, 1.4);
    bx.pose.rot = Quat::exp([0.25, -0.35, 0.2]);
    bx.restitution = 0.35;
    bx.friction = 0.6;
    bx.linear_damping = 0.4;
    bx.angular_damping = 0.4;

    let spec = WorldSpec {
        gravity: [0.0, 9.81, 0.0],
        substeps: 4,
        step_flicks: DEFAULT_STEP_FLICKS,
        bodies: vec![sphere, bx, valley],
        constraints: Vec::new(),
        particles: None,
    };
    let mut state = spec.initial_state();
    let wall_scale = (1.0 + slope * slope).sqrt();
    let mut sphere_bounced_inward = false;
    let mut box_bounced_inward = false;

    for tick in 0..420 {
        step_world(&spec, &mut state);
        let sp = &state.bodies[0];
        let b = &state.bodies[1];

        if sp.twist.v[0] > 0.3 {
            sphere_bounced_inward = true;
        }
        if b.twist.v[0] < -0.3 {
            box_bounced_inward = true;
        }

        // Sphere must stay strictly on the inside (above) BOTH sloped walls of the V-valley.
        let dist_left = (slope * sp.pose.trans[0] - (sp.pose.trans[1] - y_bottom)) / wall_scale;
        let dist_right = (-slope * sp.pose.trans[0] - (sp.pose.trans[1] - y_bottom)) / wall_scale;
        assert!(
            dist_left >= radius - 3e-3 && dist_right >= radius - 3e-3,
            "tick {tick}: sphere penetrated V-valley wall: pos={:?}, dL={dist_left:.4}, dR={dist_right:.4}",
            sp.pose.trans
        );

        // Every OBB corner of the dynamic box must stay above the V-valley surface `y_v(x)`.
        let [ax, ay, az] = b.pose.rot.to_basis();
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    let cx = b.pose.trans[0]
                        + sx * half[0] * ax[0]
                        + sy * half[1] * ay[0]
                        + sz * half[2] * az[0];
                    let cy = b.pose.trans[1]
                        + sx * half[0] * ax[1]
                        + sy * half[1] * ay[1]
                        + sz * half[2] * az[1];
                    let surface_y = y_bottom - slope * cx.abs();
                    assert!(
                        cy <= surface_y + 4e-3,
                        "tick {tick}: box corner penetrated V-valley: corner=({cx:.3},{cy:.3}), surf_y={surface_y:.3}"
                    );
                }
            }
        }
    }

    assert!(
        sphere_bounced_inward,
        "sphere must bounce off sloped left wall toward trough"
    );
    assert!(
        box_bounced_inward,
        "box must bounce off sloped right wall toward trough"
    );

    let sp = &state.bodies[0];
    let b = &state.bodies[1];
    let sp_speed = (sp.twist.v[0].powi(2) + sp.twist.v[1].powi(2) + sp.twist.v[2].powi(2)).sqrt();
    let b_speed = (b.twist.v[0].powi(2) + b.twist.v[1].powi(2) + b.twist.v[2].powi(2)).sqrt();
    assert!(
        sp.pose.trans[0].abs() < 0.08 && sp.pose.trans[1] < y_bottom && sp_speed < 0.15,
        "sphere did not settle cleanly in V-valley bottom: pos={:?}, speed={sp_speed:.4}",
        sp.pose.trans
    );
    assert!(
        b.pose.trans[0].abs() < 0.12 && b.pose.trans[1] < y_bottom && b_speed < 0.20,
        "box did not settle cleanly in V-valley bottom: pos={:?}, speed={b_speed:.4}",
        b.pose.trans
    );
}

#[test]
fn triangle_mesh_parabolic_bowl_contains_sphere_box_posed_mesh_and_particles() {
    let y_bottom = 0.9;
    let curvature = 0.45;
    let tris = build_parabolic_bowl_mesh(16, 1.5, y_bottom, curvature);
    assert_eq!(TriangleMeshCollider::new(tris.clone()).len(), 512);

    // 1. Dynamic sphere dropped off-center into curved parabolic bowl.
    {
        let bowl = RigidBody::static_mesh(tris.clone(), 0.35, 0.5);
        let radius = 0.13;
        let mut sphere = RigidBody::dynamic_sphere([-0.75, -0.1, 0.45], [0.0; 3], radius, 1.0);
        sphere.restitution = 0.35;
        sphere.friction = 0.5;
        sphere.linear_damping = 0.5;
        sphere.angular_damping = 0.5;

        let spec = WorldSpec {
            gravity: [0.0, 9.81, 0.0],
            substeps: 4,
            step_flicks: DEFAULT_STEP_FLICKS,
            bodies: vec![sphere, bowl],
            constraints: Vec::new(),
            particles: None,
        };
        let mut state = spec.initial_state();
        for tick in 0..420 {
            step_world(&spec, &mut state);
            let p = state.bodies[0].pose.trans;
            let r2 = p[0] * p[0] + p[2] * p[2];
            let surf_y = y_bottom - curvature * r2;
            assert!(
                p[1] <= surf_y + 1e-2,
                "tick {tick}: sphere fell through parabolic bowl: pos={p:?}, surf_y={surf_y:.4}"
            );
        }
        let p = state.bodies[0].pose.trans;
        let radial = (p[0] * p[0] + p[2] * p[2]).sqrt();
        assert!(
            radial < 0.25 && p[1] > y_bottom - 0.35 && p[1] < y_bottom,
            "sphere did not settle near parabolic bowl bottom: pos={p:?}, radial={radial:.3}"
        );
    }

    // 2. Dynamic rotated box dropped off-center into curved parabolic bowl.
    {
        let bowl = RigidBody::static_mesh(tris.clone(), 0.25, 0.6);
        let half = [0.11, 0.09, 0.13];
        let mut bx = RigidBody::dynamic_box([0.70, -0.15, -0.40], [0.0; 3], half, 1.5);
        bx.pose.rot = Quat::exp([0.4, -0.3, 0.5]);
        bx.restitution = 0.25;
        bx.friction = 0.6;
        bx.linear_damping = 0.5;
        bx.angular_damping = 0.5;

        let spec = WorldSpec {
            gravity: [0.0, 9.81, 0.0],
            substeps: 4,
            step_flicks: DEFAULT_STEP_FLICKS,
            bodies: vec![bx, bowl],
            constraints: Vec::new(),
            particles: None,
        };
        let mut state = spec.initial_state();
        for tick in 0..420 {
            step_world(&spec, &mut state);
            let b = &state.bodies[0];
            let [ax, ay, az] = b.pose.rot.to_basis();
            for sx in [-1.0, 1.0] {
                for sy in [-1.0, 1.0] {
                    for sz in [-1.0, 1.0] {
                        let cx = b.pose.trans[0]
                            + sx * half[0] * ax[0]
                            + sy * half[1] * ay[0]
                            + sz * half[2] * az[0];
                        let cy = b.pose.trans[1]
                            + sx * half[0] * ax[1]
                            + sy * half[1] * ay[1]
                            + sz * half[2] * az[1];
                        let cz = b.pose.trans[2]
                            + sx * half[0] * ax[2]
                            + sy * half[1] * ay[2]
                            + sz * half[2] * az[2];
                        let surf_y = y_bottom - curvature * (cx * cx + cz * cz);
                        // Account for tiny chord-sagitta between 16x16 flat facets and smooth parabola.
                        assert!(
                            cy <= surf_y + 1.5e-2,
                            "tick {tick}: box corner fell through bowl: corner=({cx:.3},{cy:.3},{cz:.3}), surf_y={surf_y:.3}"
                        );
                    }
                }
            }
        }
        let p = state.bodies[0].pose.trans;
        let radial = (p[0] * p[0] + p[2] * p[2]).sqrt();
        let speed = (state.bodies[0].twist.v[0].powi(2)
            + state.bodies[0].twist.v[1].powi(2)
            + state.bodies[0].twist.v[2].powi(2))
        .sqrt();
        assert!(
            radial < 0.35 && p[1] > y_bottom - 0.35 && p[1] < y_bottom && speed < 0.25,
            "box did not settle cleanly in parabolic bowl: pos={p:?}, radial={radial:.3}, speed={speed:.3}"
        );
    }

    // 3. Posed (translated + rotated) static TriangleMesh catching a rolling sphere.
    {
        let mut shifted_bowl = RigidBody::static_mesh(tris, 0.4, 0.4);
        shifted_bowl.pose = Se3::new(
            Quat::from_axis_angle([0.0, 1.0, 0.0], 0.7),
            [2.0, 0.5, -1.0],
        );
        let mut ball = RigidBody::dynamic_sphere([1.6, 0.3, -1.0], [0.0; 3], 0.12, 1.0);
        ball.linear_damping = 0.5;
        ball.angular_damping = 0.5;
        let spec = WorldSpec {
            gravity: [0.0, 9.81, 0.0],
            substeps: 4,
            step_flicks: DEFAULT_STEP_FLICKS,
            bodies: vec![ball, shifted_bowl],
            constraints: Vec::new(),
            particles: None,
        };
        let mut state = spec.initial_state();
        let mut crossed_center = false;
        let mut min_radial = f64::INFINITY;
        for tick in 0..420 {
            step_world(&spec, &mut state);
            let p = state.bodies[0].pose.trans;
            let dx = p[0] - 2.0;
            let dz = p[2] + 1.0;
            let radial = (dx * dx + dz * dz).sqrt();
            min_radial = min_radial.min(radial);
            if dx > 0.0 {
                crossed_center = true;
            }
            let surf_y = 0.5 + y_bottom - curvature * (dx * dx + dz * dz);
            assert!(
                p[1] <= surf_y + 1e-2,
                "tick {tick}: sphere fell through posed bowl: pos={p:?}, surf_y={surf_y:.4}"
            );
        }
        let p = state.bodies[0].pose.trans;
        assert!(
            crossed_center && min_radial < 0.05,
            "sphere should roll through shifted bowl center (crossed={crossed_center}, min_radial={min_radial:.4})"
        );
        assert!(
            (p[0] - 2.0).abs() < 0.25 && (p[2] + 1.0).abs() < 0.25 && p[1] < 1.4,
            "posed static TriangleMesh must settle sphere near shifted bowl center (2, ~1.28, -1), got {p:?}"
        );
    }

    // 4. Swept particle collision against a thin TriangleMesh horizontal deck (zero tunneling).
    {
        let deck_y = 1.0;
        let deck_tris = vec![
            [
                [-5.0, deck_y, -5.0],
                [5.0, deck_y, -5.0],
                [5.0, deck_y, 5.0],
            ],
            [
                [-5.0, deck_y, -5.0],
                [5.0, deck_y, 5.0],
                [-5.0, deck_y, 5.0],
            ],
        ];
        let deck = RigidBody::static_mesh(deck_tris, 0.8, 0.1);
        let pf = ParticleFieldSpec {
            rate: 40.0,
            life: 2.0,
            velocity: 4.0,
            vary: 0.1,
            direction_deg: 90.0,
            spread_deg: 20.0,
            gravity: 9.81,
            drag: 0.0,
            bounce: 0.8,
            floor_y: None,
            turbulence: 0.0,
            turbulence_scale: 1.0,
            origin: [0.0, 0.0],
            area: [0.5, 0.0],
            seed: 99,
        };
        let spec = WorldSpec {
            gravity: [0.0, 9.81, 0.0],
            substeps: 4,
            step_flicks: DEFAULT_STEP_FLICKS,
            bodies: vec![deck],
            constraints: Vec::new(),
            particles: Some(pf),
        };
        let mut state = spec.initial_state();
        for _ in 0..120 {
            step_world(&spec, &mut state);
            for p in &state.particles {
                assert!(
                    p.pos[1] <= deck_y + 1e-3,
                    "particle tunneled through thin TriangleMesh shell: y={} > {deck_y}",
                    p.pos[1]
                );
            }
        }
        assert!(
            !state.particles.is_empty(),
            "expected active particles bounced above mesh deck"
        );
    }
}

#[test]
fn elastic_bounce_under_gravity_preserves_height_with_predicted_restitution_velocity() {
    let mut ball = RigidBody::dynamic_sphere([0.0, -1.0, 0.0], [0.0; 3], 0.1, 1.0);
    ball.restitution = 1.0;
    ball.friction = 0.0;
    let floor = RigidBody::static_plane([0.0, -1.0, 0.0], 0.0);
    let spec = WorldSpec {
        gravity: [0.0, 9.81, 0.0],
        substeps: 4,
        step_flicks: DEFAULT_STEP_FLICKS,
        bodies: vec![ball, floor],
        constraints: Vec::new(),
        particles: None,
    };
    let mut state = spec.initial_state();
    let mut peaks = Vec::new();
    let mut prev_vy = 0.0;
    let mut prev_y = state.bodies[0].pose.trans[1];
    for _ in 0..360 {
        step_world(&spec, &mut state);
        let vy = state.bodies[0].twist.v[1];
        let y = state.bodies[0].pose.trans[1];
        if prev_vy < 0.0 && vy >= 0.0 {
            peaks.push(prev_y);
        }
        prev_vy = vy;
        prev_y = y;
    }
    assert!(
        peaks.len() >= 3,
        "expected at least 3 elastic bounces in 3s, got {peaks:?}"
    );
    for (idx, &peak_y) in peaks.iter().enumerate() {
        assert!(
            (peak_y - (-1.0)).abs() < 0.015,
            "bounce {idx} drifted too far from initial height -1.0: peak_y={peak_y:.5} (peaks={peaks:?})"
        );
    }
}

/// How far inside an obstacle's contact gap a free cloth vertex may end a tick.
const CLOTH_CONTACT_TOLERANCE: f64 = 1e-9;
const CLOTH_CONTACT_MARGIN: f64 = 0.004;

/// A square sheet in the `xy` plane at `z = 0` that falls toward `+z`.
fn falling_sheet(side: usize, pinned_corners: bool) -> SurfaceMeshSpec {
    let mut points = Vec::new();
    for j in 0..side {
        for i in 0..side {
            let at = |k: usize| (k as f64 / (side - 1) as f64 - 0.5) * 0.5;
            points.push([at(i), at(j), 0.0]);
        }
    }
    let mut triangles = Vec::new();
    for j in 0..side - 1 {
        for i in 0..side - 1 {
            let v = |di: usize, dj: usize| ((j + dj) * side + i + di) as u32;
            triangles.push([v(0, 0), v(1, 0), v(1, 1)]);
            triangles.push([v(0, 0), v(1, 1), v(0, 1)]);
        }
    }
    let mut spec = SurfaceMeshSpec::try_new(points, triangles, DEFAULT_STEP_FLICKS).unwrap();
    spec.gravity = [0.0, 0.0, 2.5];
    spec.stretch_stiffness = 12.0;
    spec.bending_stiffness = 0.004;
    spec.linear_damping = 0.3;
    spec.elastic = SurfaceElasticModel::COROTATIONAL;
    if pinned_corners {
        spec.pinned[0] = true;
        spec.pinned[side - 1] = true;
    }
    spec
}

/// One of four shapes under the sheet, none of which it touches at rest: `(obstacle, the
/// floor's height for the mesh, which has no inside to measure)`.
fn shape_under_sheet(kind: u8, size: f64, tilt: f64, friction: f64) -> (SurfaceObstacle, f64) {
    let (sin, cos) = tilt.sin_cos();
    let turned = [[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]];
    let level = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let (collider, rot, trans) = match kind {
        0 => (
            Collider::Sphere { radius: size },
            level,
            [0.03, -0.02, size + 0.05],
        ),
        1 => (
            Collider::Box {
                half_extents: [size, 0.6 * size, 0.8 * size],
            },
            turned,
            [0.02, 0.01, 2.0 * size + 0.05],
        ),
        2 => (
            Collider::Plane {
                normal: [0.0, sin, -cos],
                offset: -0.12,
            },
            level,
            [0.0; 3],
        ),
        _ => {
            let (a, b, c, d) = (
                [-2.0, -2.0, 0.12],
                [2.0, -2.0, 0.12],
                [2.0, 2.0, 0.12],
                [-2.0, 2.0, 0.12],
            );
            // The winding, and with it the face normal, is either way round.
            let triangles = if tilt > 0.0 {
                vec![[a, b, c], [a, c, d]]
            } else {
                vec![[a, c, b], [a, d, c]]
            };
            (
                Collider::TriangleMesh(std::sync::Arc::new(TriangleMeshCollider::new(triangles))),
                level,
                [0.0; 3],
            )
        }
    };
    (
        SurfaceObstacle {
            collider,
            rot,
            trans,
            friction,
            margin: CLOTH_CONTACT_MARGIN,
            active: true,
        },
        0.12,
    )
}

/// How far `point` is from the nearest face of the cloth.
fn off_the_faces(spec: &SurfaceMeshSpec, positions: &[[f64; 3]], point: [f64; 3]) -> f64 {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    // From `point` to the segment `a b`.
    let to_edge = |a: [f64; 3], b: [f64; 3]| {
        let (ab, ap) = (sub(b, a), sub(point, a));
        let t = (dot(ap, ab) / dot(ab, ab).max(1e-300)).clamp(0.0, 1.0);
        let off = sub(ap, [ab[0] * t, ab[1] * t, ab[2] * t]);
        dot(off, off).sqrt()
    };
    let mut nearest = f64::INFINITY;
    for triangle in spec.triangles() {
        let [a, b, c] = triangle.map(|v| positions[v as usize]);
        let n = cross(sub(b, a), sub(c, a));
        // Over the inside of the face the plane is the nearest of it; elsewhere an edge is.
        let inside = [(a, b), (b, c), (c, a)]
            .iter()
            .all(|(from, to)| dot(cross(sub(*to, *from), sub(point, *from)), n) >= 0.0);
        let far = if inside && dot(n, n) > 0.0 {
            dot(sub(point, a), n).abs() / dot(n, n).sqrt()
        } else {
            to_edge(a, b).min(to_edge(b, c)).min(to_edge(c, a))
        };
        nearest = nearest.min(far);
    }
    nearest
}

/// How far inside its gap a face of the cloth may end a tick off a ball's centre or a box's
/// corner. The faces are corrected in a few rounds that the vertices' own contact follows, and
/// the last round leaves a little: 2.2e-5 at most over 3000 sheets, against a gap of
/// `CLOTH_CONTACT_MARGIN` that a face with nothing to hold it is inside whole.
const CLOTH_FACE_TOLERANCE: f64 = 1e-4;

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, .. ProptestConfig::default() })]

    /// A sheet that falls on a ball smaller than its faces, or on a corner of a box, is held
    /// by its faces: no tick ends with the ball's centre nearer to a face than its radius and
    /// the gap, or with a corner of the box nearer to one than the gap.
    #[test]
    fn cloth_faces_stay_off_a_small_ball_and_the_corners_of_a_box(
        boxed in proptest::bool::ANY,
        size in 0.0f64..1.0,
        at in (-0.12f64..0.12, -0.12f64..0.12),
        lean in (-0.2f64..0.2, -0.2f64..0.2),
        sticky in proptest::bool::ANY,
        pinned in proptest::bool::ANY,
    ) {
        let ticks = 60u64;
        // Seven vertices a side: an edge is 0.083 long.
        let spec = falling_sheet(7, pinned);
        let (collider, rot, trans, points, reach) = if boxed {
            // A box stood on a corner, more or less: its diagonal leans off the way the sheet
            // falls by `lean`.
            let half = 0.05 + 0.05 * size;
            let (sa, ca) = (std::f64::consts::FRAC_PI_4 + lean.0).sin_cos();
            let (sb, cb) = (0.9553166181245093 + lean.1).sin_cos();
            let rot = [
                [ca, -sa, 0.0],
                [cb * sa, cb * ca, -sb],
                [sb * sa, sb * ca, cb],
            ];
            let trans = [at.0, at.1, 0.05 + half * 3f64.sqrt()];
            let corners: Vec<[f64; 3]> = (0..8)
                .map(|n| {
                    let c = [0, 1, 2].map(|k| if (n >> k) & 1 == 0 { -half } else { half });
                    [0, 1, 2].map(|row| (0..3).map(|k| rot[row][k] * c[k]).sum::<f64>() + trans[row])
                })
                .collect();
            (Collider::Box { half_extents: [half; 3] }, rot, trans, corners, 0.0)
        } else {
            let radius = 0.008 + 0.022 * size;
            let trans = [at.0, at.1, 0.05 + radius];
            (
                Collider::Sphere { radius },
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                trans,
                vec![trans],
                radius,
            )
        };
        let obstacle = SurfaceObstacle {
            collider,
            rot,
            trans,
            friction: if sticky { 0.6 } else { 0.0 },
            margin: CLOTH_CONTACT_MARGIN,
            active: true,
        };
        let mut met = SurfaceTimeline::try_new(spec.clone(), spec.initial_state(), 0, 5, 8)
            .unwrap()
            .with_obstacles(vec![vec![obstacle.clone()]])
            .unwrap();
        let mut nearest = f64::INFINITY;
        for tick in 1..=ticks {
            let state = met.state_at_step(tick);
            prop_assert_eq!(state.step, tick);
            for (which, point) in points.iter().enumerate() {
                let far = off_the_faces(&spec, &state.positions, *point);
                nearest = nearest.min(far - reach);
                prop_assert!(
                    far >= reach + CLOTH_CONTACT_MARGIN - CLOTH_FACE_TOLERANCE,
                    "tick {}, point {}: a face is {} inside the gap",
                    tick, which, reach + CLOTH_CONTACT_MARGIN - far
                );
            }
        }
        // The sheet did come to the ball or the corner.
        prop_assert!(nearest <= 2.0 * CLOTH_CONTACT_MARGIN, "the sheet came no nearer than {}", nearest);
    }

    /// A cloth that falls on a sphere, box, half-space or triangle mesh, standing or rising to
    /// meet it, ends no tick with a free vertex inside the shape's contact gap by more than
    /// `CLOTH_CONTACT_TOLERANCE`, and a seek gives the bits of stepping tick by tick.
    #[test]
    fn cloth_vertices_never_end_a_tick_inside_an_obstacle(
        kind in 0u8..4,
        size in 0.06f64..0.16,
        tilt in prop_oneof![-0.3f64..-0.02, 0.02f64..0.3],
        sticky in proptest::bool::ANY,
        pinned in proptest::bool::ANY,
        rise in 0.0f64..0.6,
        seek in 1u64..48,
    ) {
        let ticks = 48usize;
        let spec = falling_sheet(7, pinned);
        let (base, floor) = shape_under_sheet(kind, size, tilt, if sticky { 0.6 } else { 0.0 });
        // The shape rises toward the sheet (`-z`) at `rise` a second.
        let lift = |tick: usize| rise * spec.dt_seconds() * (tick as f64 + 1.0);
        let table: Vec<Vec<SurfaceObstacle>> = (0..ticks)
            .map(|tick| {
                let mut placed = base.clone();
                placed.trans[2] -= lift(tick);
                vec![placed]
            })
            .collect();
        let build = || {
            SurfaceTimeline::try_new(spec.clone(), spec.initial_state(), 0, 5, 8)
                .unwrap()
                .with_obstacles(table.clone())
                .unwrap()
        };
        let mut stepped = build();
        let mass = spec.operator().mass();
        for (tick, obstacles) in table.iter().enumerate() {
            let state = stepped.state_at_step(tick as u64 + 1);
            prop_assert_eq!(state.step, tick as u64 + 1);
            for (i, p) in state.positions.iter().enumerate() {
                if spec.pinned[i] || mass[i] <= 0.0 {
                    continue;
                }
                let gap = match obstacles[0].clearance(*p) {
                    Some(gap) => gap,
                    // The mesh is a floor the sheet stays above (`-z`).
                    None => floor - lift(tick) - p[2],
                };
                prop_assert!(
                    gap >= CLOTH_CONTACT_MARGIN - CLOTH_CONTACT_TOLERANCE,
                    "tick {}, vertex {}: {} inside the gap", tick, i, CLOTH_CONTACT_MARGIN - gap
                );
            }
        }
        let mut sought = build();
        prop_assert_eq!(sought.state_at_step(seek), stepped.state_at_step(seek));
    }

    /// An obstacle the cloth never reaches changes no bit of it, and neither does one that is
    /// not active.
    #[test]
    fn an_obstacle_out_of_reach_leaves_the_cloth_bit_identical(
        kind in 0u8..3,
        size in 0.06f64..0.16,
        pinned in proptest::bool::ANY,
        probe in 1u64..40,
        part in 0i64..DEFAULT_STEP_FLICKS,
    ) {
        let spec = falling_sheet(6, pinned);
        let (mut far, _) = shape_under_sheet(kind, size, 0.1, 0.5);
        // Behind the sheet, which falls the other way.
        match &mut far.collider {
            Collider::Plane { offset, .. } => *offset = -50.0,
            _ => far.trans[2] = -50.0,
        }
        let (mut idle, _) = shape_under_sheet(kind, size, 0.1, 0.5);
        idle.active = false;
        let at = Time::from_flicks(probe as i64 * DEFAULT_STEP_FLICKS + part);
        let mut plain = SurfaceTimeline::try_new(spec.clone(), spec.initial_state(), 0, 4, 8).unwrap();
        let expected = plain.state_at(at);
        for obstacle in [far, idle] {
            let mut met = SurfaceTimeline::try_new(spec.clone(), spec.initial_state(), 0, 4, 8)
                .unwrap()
                .with_obstacles(vec![vec![obstacle]])
                .unwrap();
            prop_assert_eq!(&met.state_at(at), &expected);
        }
    }

    /// A plate or a small ball thrown at a sheet, from under a body's width a tick to many,
    /// passes no free vertex: over every tick, the path of each vertex as the body sees it
    /// stays out of the body, so the plate ends no tick with a vertex behind it.
    #[test]
    fn a_thrown_body_never_passes_a_cloth_vertex(
        ball in proptest::bool::ANY,
        thin in 0.002f64..0.02,
        widths in 0.3f64..40.0,
        tilt in -0.3f64..0.3,
        aim in (-0.5f64..0.5, -0.5f64..0.5),
        sticky in proptest::bool::ANY,
    ) {
        let ticks = 10usize;
        let spec = falling_sheet(7, false);
        let (sin, cos) = tilt.sin_cos();
        // The body flies along its own `-z`, toward the sheet, from 0.1 under it.
        let (collider, rot, start) = if ball {
            // At the sheet's middle vertex, off its centre by less than the radius.
            (
                Collider::Sphere { radius: thin },
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                [aim.0 * thin, aim.1 * thin, 0.1],
            )
        } else {
            (
                Collider::Box { half_extents: [0.8, 0.8, thin] },
                [[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]],
                [0.0, -0.1 * sin, 0.1 * cos],
            )
        };
        let axis = [rot[0][2], rot[1][2], rot[2][2]];
        let speed = widths * 2.0 * thin;
        let table: Vec<Vec<SurfaceObstacle>> = (0..ticks)
            .map(|tick| {
                // The first tick has no earlier placement and takes the body to have stood.
                let far = speed * tick as f64;
                vec![SurfaceObstacle {
                    collider: collider.clone(),
                    rot,
                    trans: [0, 1, 2].map(|k| start[k] - far * axis[k]),
                    friction: if sticky { 0.6 } else { 0.0 },
                    margin: CLOTH_CONTACT_MARGIN,
                    active: true,
                }]
            })
            .collect();
        let mut met = SurfaceTimeline::try_new(spec.clone(), spec.initial_state(), 0, 5, 8)
            .unwrap()
            .with_obstacles(table.clone())
            .unwrap();
        // Where the body sees `p` when it stands at `trans`.
        let seen = |trans: [f64; 3], p: [f64; 3]| {
            [0, 1, 2].map(|col| (0..3).map(|row| rot[row][col] * (p[row] - trans[row])).sum::<f64>())
        };
        let mut was = spec.initial_state();
        let mut stood = start;
        for (tick, obstacles) in table.iter().enumerate() {
            let state = met.state_at_step(tick as u64 + 1);
            prop_assert_eq!(state.step, tick as u64 + 1);
            let stands = obstacles[0].trans;
            for (i, (p, q)) in was.positions.iter().zip(&state.positions).enumerate() {
                let (from, to) = (seen(stood, *p), seen(stands, *q));
                if ball {
                    // The nearest the segment `from -> to` comes to the ball's centre.
                    let d = [0, 1, 2].map(|k| to[k] - from[k]);
                    let dd = d.iter().map(|c| c * c).sum::<f64>();
                    let t = if dd > 0.0 {
                        (-(0..3).map(|k| from[k] * d[k]).sum::<f64>() / dd).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let near = (0..3).map(|k| (from[k] + t * d[k]).powi(2)).sum::<f64>().sqrt();
                    prop_assert!(
                        near >= thin - CLOTH_CONTACT_TOLERANCE,
                        "tick {}, vertex {}: its path comes {} from the centre of a ball of {}",
                        tick, i, near, thin
                    );
                } else {
                    prop_assert!(
                        to[2] <= -(thin + CLOTH_CONTACT_MARGIN) + CLOTH_CONTACT_TOLERANCE,
                        "tick {}, vertex {}: {} past the plate's near face", tick, i, to[2] + thin
                    );
                }
            }
            was = state;
            stood = stands;
        }
    }
}

/// A sheet at rest that a standing ball is put into is moved out of it and not thrown: the
/// tick that takes a vertex out leaves it no speed away from the ball, however deep it was.
#[test]
fn cloth_a_standing_sphere_starts_inside_is_put_out_and_not_thrown() {
    let spec = falling_sheet(9, false);
    let (mut ball, _) = shape_under_sheet(0, 0.15, 0.1, 0.0);
    // The top of the ball is 0.05 past the sheet, which lies at `z = 0`.
    ball.trans = [0.0, 0.0, 0.10];
    let start = spec.initial_state();
    let mut met = SurfaceTimeline::try_new(spec.clone(), start.clone(), 0, 6, 8)
        .unwrap()
        .with_obstacles(vec![vec![ball.clone()]])
        .unwrap();
    let after = met.state_at_step(1);
    let mut deepest = 0.0f64;
    for ((p, v), was) in after
        .positions
        .iter()
        .zip(&after.velocities)
        .zip(&start.positions)
    {
        deepest = deepest.max(CLOTH_CONTACT_MARGIN - ball.clearance(*was).unwrap());
        let out = [0, 1, 2].map(|k| p[k] - ball.trans[k]);
        let far = out.iter().map(|c| c * c).sum::<f64>().sqrt();
        let away = (0..3).map(|k| v[k] * out[k] / far).sum::<f64>();
        assert!(away <= 1e-9, "a vertex leaves the ball at {away} a second");
        assert!(ball.clearance(*p).unwrap() >= CLOTH_CONTACT_MARGIN - CLOTH_CONTACT_TOLERANCE);
    }
    assert!(
        deepest > 0.05,
        "the sheet started {deepest} inside the ball"
    );
}

#[test]
fn cloth_comes_to_rest_on_a_sphere_it_would_fall_through_and_waits_for_streamed_obstacles() {
    let spec = falling_sheet(9, false);
    let (ball, _) = shape_under_sheet(0, 0.15, 0.1, 0.8);
    let ticks = 240u64;
    let mut free = SurfaceTimeline::try_new(spec.clone(), spec.initial_state(), 0, 6, 8).unwrap();
    let fell = free.state_at_step(ticks);
    assert!(
        fell.positions.iter().all(|p| p[2] > 1.0),
        "with nothing in its way the sheet falls past the ball"
    );

    // Given tick by tick, the ball stops a tick it has not been given for.
    let mut met = SurfaceTimeline::try_new(spec.clone(), spec.initial_state(), 0, 6, 8)
        .unwrap()
        .with_streamed_obstacles();
    assert_eq!(met.state_at_step(5).step, 0);
    for _ in 0..ticks {
        met.push_obstacles(vec![ball.clone()]).unwrap();
    }
    let rests = met.state_at_step(ticks);
    assert_eq!(rests.step, ticks);
    let gaps: Vec<f64> = rests
        .positions
        .iter()
        .map(|p| ball.clearance(*p).unwrap())
        .collect();
    assert!(
        gaps.iter()
            .all(|gap| *gap >= CLOTH_CONTACT_MARGIN - CLOTH_CONTACT_TOLERANCE),
        "no vertex is in the ball's gap"
    );
    // It lies on the ball by a face, whose vertices are then further from it than the gap.
    let nearest = off_the_faces(&spec, &rests.positions, ball.trans) - 0.15;
    assert!(
        (nearest - CLOTH_CONTACT_MARGIN).abs() <= 1e-6,
        "the sheet lies on the ball: nearest {nearest}"
    );
    let centre = rests.positions[40];
    assert!(
        centre[2] < 0.06 && centre[0].abs() < 0.02 && centre[1].abs() < 0.02,
        "friction holds the sheet's middle on top of the ball: {centre:?}"
    );
    // The same table whole gives the same bits as the stream.
    let mut whole = SurfaceTimeline::try_new(spec.clone(), spec.initial_state(), 0, 6, 8)
        .unwrap()
        .with_obstacles(vec![vec![ball]])
        .unwrap();
    assert_eq!(whole.state_at_step(ticks), rests);
}
