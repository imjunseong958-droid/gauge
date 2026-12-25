//! Shots whose camera is known: points projected straight into paths, with a known noise, and pictures
//! of a scene filmed by that camera, through the real tracker.

use super::follow::Path;
use super::math::*;
use super::scene::{self, Shot};
use super::views::Draws;
use super::*;

const W: f64 = 1280.0;
const H: f64 = 720.0;

/// What points look like through `shots`: a path ends when its point leaves the frame.
fn paths_of(points: &[Vector], shots: &[Shot], noise: f64, seed: u64) -> Followed {
    let mut draws = Draws::new(seed);
    let mut paths = Vec::new();
    for point in points {
        let mut current: Option<Path> = None;
        for (frame, shot) in shots.iter().enumerate() {
            let shown = shot
                .shows(*point)
                .map(|at| [at[0] + W / 2.0, at[1] + H / 2.0])
                .filter(|at| at[0] >= 2.0 && at[1] >= 2.0 && at[0] < W - 2.0 && at[1] < H - 2.0);
            match shown {
                Some(at) => {
                    // A sum of uniforms is near enough to Gaussian, of deviation `noise`.
                    let mut wander = |_: f64| (0..12).map(|_| draws.part()).sum::<f64>() * noise;
                    let at = [at[0] + wander(0.0), at[1] + wander(0.0)];
                    match &mut current {
                        Some(path) => path.at.push(at),
                        None => {
                            current = Some(Path {
                                start: frame,
                                at: vec![at],
                            })
                        }
                    }
                }
                None => {
                    if let Some(path) = current.take() {
                        paths.push(path);
                    }
                }
            }
        }
        if let Some(path) = current.take() {
            paths.push(path);
        }
    }
    paths.retain(|path| path.at.len() >= 3);
    Followed {
        width: W,
        height: H,
        frames: shots.len(),
        paths,
        ended_at: None,
    }
}

fn scattered(count: usize, seed: u64, middle: Vector, span: Vector) -> Vec<Vector> {
    let mut draws = Draws::new(seed);
    (0..count)
        .map(|_| {
            [
                middle[0] + draws.part() * span[0],
                middle[1] + draws.part() * span[1],
                middle[2] + draws.part() * span[2],
            ]
        })
        .collect()
}

/// A camera going sideways and forward, turning to keep the scene in view, with a little roll.
fn moving(frames: usize, focal: f64) -> Vec<Shot> {
    (0..frames)
        .map(|frame| {
            let t = frame as f64 / (frames - 1) as f64;
            let place = [
                -3.0 + 6.0 * t,
                -0.6 + 0.8 * t + 0.5 * (std::f64::consts::PI * t).sin(),
                -1.0 + 2.0 * t - 1.5 * (t - 0.5) * (t - 0.5),
            ];
            let target = [0.3 * t, 0.2, 10.0];
            Shot::looking(place, target, 0.05 * (t * 6.0).sin(), focal)
        })
        .collect()
}

/// How far the solved way is from the true one, as a share of how far the camera went, once scaled:
/// the solve cannot know how big the world is. And the worst it is turned off, in degrees.
fn way_off(shot: &SolvedShot, truth: &[Shot]) -> (f64, f64) {
    let first = &truth[shot.cameras[0].frame];
    let (mut solved, mut known) = (Vec::new(), Vec::new());
    let start = &shot.cameras[0];
    for camera in &shot.cameras {
        solved.push([
            (camera.x - start.x) * shot.width,
            (camera.y - start.y) * shot.height,
            (camera.z - start.z) * shot.height,
        ]);
        known.push(apply(
            &first.turn,
            minus(truth[camera.frame].place, first.place),
        ));
    }
    let across: f64 = solved.iter().zip(&known).map(|(s, k)| dot(*s, *k)).sum();
    let along: f64 = known.iter().map(|k| dot(*k, *k)).sum();
    let scale = across / along.max(1e-12);
    let squares: f64 = solved
        .iter()
        .zip(&known)
        .map(|(s, k)| {
            let off = minus(*s, times(*k, scale));
            dot(off, off)
        })
        .sum();
    let rms = (squares / solved.len() as f64).sqrt();
    let went = known
        .iter()
        .map(|k| length(*k) * scale.abs())
        .fold(0.0, f64::max);
    let mut worst = 0.0f64;
    for camera in &shot.cameras {
        let found = turn_of(camera);
        let true_turn = product(&truth[camera.frame].turn, &transposed(&first.turn));
        let off = length(axis_of(&product(&found, &transposed(&true_turn))));
        worst = worst.max(off.to_degrees());
    }
    (rms / went.max(1e-12), worst)
}

fn fov_of(focal: f64, height: f64) -> f64 {
    (2.0 * (height / 2.0 / focal).atan()).to_degrees()
}

#[test]
#[ignore = "slow: full 3D camera trajectory bundle adjustment"]
fn paths_without_noise_give_the_camera_and_nothing_off() {
    let shots = moving(40, 1100.0);
    let points = scattered(400, 1, [0.0, 0.0, 10.0], [14.0, 8.0, 8.0]);
    let shot = solve_followed(&paths_of(&points, &shots, 0.0, 2), None).expect("solves");
    assert_eq!(shot.cameras.len(), 40);
    assert!(shot.lens_known);
    assert!(shot.error < 0.01, "{}", shot.error);
    assert!(
        (shot.fov - fov_of(1100.0, H)).abs() < 0.05,
        "{} not {}",
        shot.fov,
        fov_of(1100.0, H)
    );
    let (way, turned) = way_off(&shot, &shots);
    assert!(way < 0.001, "{way}");
    assert!(turned < 0.01, "{turned}");
    // Its first frame is the 2D picture.
    let first = shot.cameras[0];
    assert!(first.x.abs() < 1e-9 && first.y.abs() < 1e-9);
    assert!(first.pan.abs() < 1e-9 && first.tilt.abs() < 1e-9 && first.roll.abs() < 1e-9);
    let rest = focal_of_fov(H, REST_FOV);
    let focal = focal_of_fov(H, shot.fov);
    assert!((first.z - (rest - focal) / H).abs() < 1e-9, "{}", first.z);
}

#[test]
#[ignore = "slow: noisy synthetic 3D camera bundle adjustment"]
fn known_noise_comes_back_as_the_error_it_should_be() {
    let shots = moving(40, 1100.0);
    let points = scattered(400, 3, [0.0, 0.0, 10.0], [14.0, 8.0, 8.0]);
    // The mean distance of 2D Gaussian noise of deviation s is 1.2533 s, less what the fit takes up.
    let deviation = 0.2;
    let shot = solve_followed(&paths_of(&points, &shots, deviation, 4), None).expect("solves");
    let expected = 1.2533 * deviation;
    assert!(
        (shot.error - expected).abs() < 0.03,
        "{} not {expected}",
        shot.error
    );
    assert!((shot.fov - fov_of(1100.0, H)).abs() < 0.4, "{}", shot.fov);
    let (way, turned) = way_off(&shot, &shots);
    assert!(way < 0.01, "{way}");
    assert!(turned < 0.2, "{turned}");
}

#[test]
#[ignore = "slow: 3D homography camera bundle adjustment"]
fn a_flat_scene_solves_from_its_homography() {
    let focal = 1000.0;
    let shots: Vec<Shot> = (0..40)
        .map(|frame| {
            let t = frame as f64 / 39.0;
            let place = [
                -2.0 + 4.0 * t,
                -0.3 * (std::f64::consts::PI * t).sin(),
                2.0 * t,
            ];
            let way = unit([0.1 - 0.2 * t, 0.45, 1.0]);
            Shot::looking(place, add(place, way), 0.0, focal)
        })
        .collect();
    let mut draws = Draws::new(11);
    let floor: Vec<Vector> = (0..500)
        .map(|_| [draws.part() * 20.0, 2.0, 12.0 + draws.part() * 20.0])
        .collect();
    let shot = solve_followed(&paths_of(&floor, &shots, 0.1, 12), None).expect("solves");
    assert!(shot.error < 0.5, "{}", shot.error);
    let (way, _) = way_off(&shot, &shots);
    assert!(way < 0.02, "{way}");
}

#[test]
#[ignore = "slow: outlier rejection in 3D camera bundle adjustment"]
fn points_going_their_own_ways_do_not_fit() {
    let mut draws = Draws::new(51);
    let paths = (0..300)
        .map(|_| {
            let (x, y) = (640.0 + draws.part() * 1200.0, 360.0 + draws.part() * 660.0);
            let (dx, dy) = (draws.part() * 16.0, draws.part() * 16.0);
            let (bend, phase) = (draws.part() * 40.0, draws.part() * 6.0);
            Path {
                start: 0,
                at: (0..40)
                    .map(|frame| {
                        let t = frame as f64;
                        [x + dx * t, y + dy * t + bend * (t * 0.3 + phase).sin()]
                    })
                    .collect(),
            }
        })
        .collect();
    let followed = Followed {
        width: W,
        height: H,
        frames: 40,
        paths,
        ended_at: None,
    };
    assert_eq!(solve_followed(&followed, None), Err(Unsolved::DoesNotFit));
}

#[test]
#[ignore = "slow: rendered room 3D camera tracking solve"]
fn pictures_of_a_room_give_the_camera_that_filmed_them() {
    let (width, height) = (480usize, 270usize);
    let focal = 380.0;
    let shots = scene::across_the_room(36, focal);
    let room = scene::room();
    let shot = solve(shots.len(), None, |frame| {
        let picture = scene::picture(&room, &shots[frame], width, height);
        Some((width, height, picture))
    })
    .expect("solves");
    assert_eq!(shot.cameras.len(), 36);
    assert_eq!(shot.ended_at, None);
    assert!(shot.lens_known);
    assert!(shot.error < 0.3, "{}", shot.error);
    assert!(shot.worst < 0.8, "{}", shot.worst);
    let true_fov = fov_of(focal, height as f64);
    assert!(
        (shot.fov - true_fov).abs() < 1.0,
        "{} not {true_fov}",
        shot.fov
    );
    let (way, turned) = way_off(&shot, &shots);
    assert!(way < 0.02, "{way}");
    assert!(turned < 0.4, "{turned}");
    // What it found stands where the scene does: how far from the first camera, against what the true
    // camera sees there, all but the world's one scale.
    let focal_found = focal_of_fov(height as f64, shot.fov);
    let mut ratios: Vec<(f64, f64)> = Vec::new();
    for point in shot.points.iter().filter(|point| point.frame == 0) {
        let at = [
            (point.seen_at[0] - 0.5) * width as f64,
            (point.seen_at[1] - 0.5) * height as f64,
        ];
        let Some(there) = scene::point_at(&room, &shots[0], at) else {
            continue;
        };
        let known = apply(&shots[0].turn, minus(there, shots[0].place))[2];
        ratios.push((point.z * height as f64 + focal_found, known));
    }
    assert!(ratios.len() > 50, "{}", ratios.len());
    let mut scales: Vec<f64> = ratios.iter().map(|(found, known)| found / known).collect();
    scales.sort_by(f64::total_cmp);
    let scale = scales[scales.len() / 2];
    let mut offs: Vec<f64> = ratios
        .iter()
        .map(|(found, known)| (found / (known * scale) - 1.0).abs())
        .collect();
    offs.sort_by(f64::total_cmp);
    let off = offs[offs.len() * 9 / 10];
    assert!(off < 0.05, "nine in ten within {off} of their depth");
}

#[test]
#[ignore = "slow: multi-shot camera tracking with cut detection"]
fn a_cut_ends_the_shot_where_it_falls() {
    let (width, height) = (480usize, 270usize);
    let shots = scene::across_the_room(30, 380.0);
    let (room, wall) = (scene::room(), scene::wall());
    let other = Shot::looking([40.0, 0.0, 0.0], [40.0, 0.0, 10.0], 0.0, 200.0);
    let shot = solve(shots.len(), None, |frame| {
        Some(if frame < 24 {
            (
                width,
                height,
                scene::picture(&room, &shots[frame], width, height),
            )
        } else {
            (width, height, scene::picture(&wall, &other, width, height))
        })
    })
    .expect("solves");
    assert_eq!(shot.ended_at, Some(24));
    assert_eq!(shot.cameras.len(), 24);
}

fn pan_shot(yaw_deg: f64, focal: f64) -> Shot {
    let rad = yaw_deg.to_radians();
    let target = [rad.sin() * 10.0, 0.0, rad.cos() * 10.0];
    Shot::looking([0.0, 0.0, 0.0], target, 0.0, focal)
}

#[test]
fn pure_rotation_non_resting_fov_aligns_gauge_camera_origin() {
    let (width, height) = (320usize, 180usize);
    let (wf, hf) = (width as f64, height as f64);
    let true_fov = 65.0;
    let focal = focal_of_fov(hf, true_fov);
    let room = scene::room();
    let frames = 14usize;
    let shots: Vec<Shot> = (0..frames)
        .map(|i| pan_shot(18.0 * i as f64 / (frames - 1) as f64, focal))
        .collect();

    let solved = solve_with(
        frames,
        SolveOptions {
            fov: Some(true_fov),
            exclude_bbox: None,
            allow_degenerate: true,
        },
        |f| {
            Some((
                width,
                height,
                scene::picture(&room, &shots[f], width, height),
            ))
        },
    )
    .expect("pure rotation solves");

    assert_eq!(solved.regime, CameraRegime::PureRotation);
    assert_eq!(solved.shot.cameras.len(), frames);
    assert!(
        solved.shot.error < 0.8,
        "reproj error={}",
        solved.shot.error
    );

    let first = solved.shot.cameras[0];
    let rest = focal_of_fov(hf, REST_FOV);
    let expected_z = (rest - focal) / hf;
    assert!(
        expected_z.abs() > 0.5,
        "65 deg must differ from 40 deg rest"
    );
    assert!(
        (first.z - expected_z).abs() < 1e-9,
        "z={} expected {expected_z}",
        first.z
    );
    let cam = gauge_geom::place::Camera::of(
        &gauge_geom::place::Lens {
            at: [first.x, first.y, first.z],
            tilt: first.tilt,
            pan: first.pan,
            roll: first.roll,
            fov: first.fov,
        },
        (wf, hf),
        None,
    );
    assert!(
        (cam.eye[2] + cam.focal).abs() < 1e-6,
        "eye[2]={} must equal -focal={}",
        cam.eye[2],
        -cam.focal
    );
    let last_pan = solved.shot.cameras.last().unwrap().pan.abs();
    assert!(
        (last_pan - 18.0).abs() < 1.5,
        "recovered pan={last_pan} expected ~18 deg"
    );
}

#[test]
fn pure_rotation_unwraps_pan_smoothly_across_180_degrees() {
    let (width, height) = (320usize, 180usize);
    let hf = height as f64;
    let true_fov = 55.0;
    let focal = focal_of_fov(hf, true_fov);
    let mut room = scene::room();
    // Enclose the back wall so a full 215-degree nodal pan sees textured geometry all around.
    room.push(scene::Surface {
        origin: [0.0, 0.0, -14.0],
        axis_u: [1.0, 0.0, 0.0],
        axis_v: [0.0, 1.0, 0.0],
        reach: [100.0, 100.0],
        seed: 9.0,
    });
    let frames = 44usize;
    let shots: Vec<Shot> = (0..frames)
        .map(|i| pan_shot(215.0 * i as f64 / (frames - 1) as f64, focal))
        .collect();

    let solved = solve_with(
        frames,
        SolveOptions {
            fov: Some(true_fov),
            exclude_bbox: None,
            allow_degenerate: true,
        },
        |f| {
            Some((
                width,
                height,
                scene::picture(&room, &shots[f], width, height),
            ))
        },
    )
    .expect("215-deg pure rotation solves");

    assert_eq!(solved.regime, CameraRegime::PureRotation);
    assert_eq!(solved.shot.cameras.len(), frames);
    for pair in solved.shot.cameras.windows(2) {
        let step = (pair[1].pan - pair[0].pan).abs();
        assert!(
            step < 12.0,
            "pan jumped across +/-180 wrap: {} -> {} (delta={step})",
            pair[0].pan,
            pair[1].pan
        );
    }
    let end_pan = solved.shot.cameras.last().unwrap().pan.abs();
    assert!(
        end_pan > 195.0 && end_pan < 235.0,
        "unwrapped end pan={end_pan} expected ~215 deg"
    );
}

#[test]
fn exclude_bbox_ignores_moving_foreground_distractor() {
    let (width, height) = (320usize, 180usize);
    let focal = focal_of_fov(height as f64, REST_FOV);
    let room = scene::room();
    let base = scene::picture(&room, &pan_shot(0.0, focal), width, height);
    let frames = 10usize;
    let make_frame = |f: usize| {
        let mut img = base.clone();
        // Smooth, high-contrast moving plaid covering the central ~70% of the frame so KLT tracks
        // it cleanly unless excluded by `exclude_bbox`.
        let shift = (f as f64) * 2.5;
        let x0 = (width * 10) / 100;
        let x1 = (width * 90) / 100;
        let y0 = (height * 10) / 100;
        let y1 = (height * 90) / 100;
        for y in y0..y1 {
            for x in x0..x1 {
                let u = (x as f64 - shift) * 0.45;
                let v = (y as f64 - shift * 0.4) * 0.45;
                let lum = (128.0 + 115.0 * (u.sin() * v.sin())).clamp(0.0, 255.0) as u8;
                let idx = (y * width + x) * 4;
                img[idx] = lum;
                img[idx + 1] = lum;
                img[idx + 2] = lum;
                img[idx + 3] = 255;
            }
        }
        Some((width, height, img))
    };

    let solved = solve_with(
        frames,
        SolveOptions {
            fov: Some(REST_FOV),
            exclude_bbox: Some([0.08, 0.08, 0.92, 0.92]),
            allow_degenerate: true,
        },
        make_frame,
    )
    .expect("static background solves with exclude_bbox");

    assert_eq!(solved.regime, CameraRegime::Static);
    assert!(solved.shot.error < 0.2, "error={}", solved.shot.error);
}

#[test]
fn segment_frames_splits_hard_and_flash_cuts_while_preserving_fast_pan_and_strobe() {
    let (width, height) = (320usize, 180usize);
    let focal = focal_of_fov(height as f64, REST_FOV);
    let room = scene::room();
    let wall = scene::wall();
    let other = Shot::looking([40.0, 0.0, 0.0], [40.0, 0.0, 10.0], 0.0, 200.0);
    let white_flash = || (width, height, vec![250u8; width * height * 4]);

    // 1. Hard cut at frame 6 between two distinct 3D scenes -> exactly 2 segments.
    let mut hard_cut_frames: Vec<(usize, usize, Vec<u8>)> = (0..6)
        .map(|i| {
            (
                width,
                height,
                scene::picture(&room, &pan_shot(i as f64 * 1.5, focal), width, height),
            )
        })
        .collect();
    for i in 0..6 {
        let wall_shot = Shot::looking(
            [40.0 + i as f64 * 0.2, 0.0, 0.0],
            [40.0 + i as f64 * 0.2, 0.0, 10.0],
            0.0,
            200.0,
        );
        hard_cut_frames.push((
            width,
            height,
            scene::picture(&wall, &wall_shot, width, height),
        ));
    }
    let seg_hard = cuts::segment_frames(&hard_cut_frames);
    assert_eq!(seg_hard.segments.len(), 2, "{seg_hard:?}");
    assert_eq!(seg_hard.cut_indices, vec![6]);
    assert_eq!(seg_hard.segments[0].frames, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(seg_hard.segments[1].frames, vec![6, 7, 8, 9, 10, 11]);

    // 2. Flash-cut transition (white flash at frame 5 separating room and wall) -> 2 segments,
    //    flash frame excluded from both.
    let mut flash_cut_frames: Vec<(usize, usize, Vec<u8>)> = (0..5)
        .map(|i| {
            (
                width,
                height,
                scene::picture(&room, &pan_shot(i as f64 * 1.0, focal), width, height),
            )
        })
        .collect();
    flash_cut_frames.push(white_flash());
    for _ in 0..5 {
        flash_cut_frames.push((width, height, scene::picture(&wall, &other, width, height)));
    }
    let seg_fc = cuts::segment_frames(&flash_cut_frames);
    assert_eq!(seg_fc.flash_indices, vec![5], "{seg_fc:?}");
    assert_eq!(seg_fc.segments.len(), 2, "{seg_fc:?}");
    assert_eq!(seg_fc.cut_indices, vec![6]);
    assert!(!seg_fc.segments[0].frames.contains(&5));
    assert!(!seg_fc.segments[1].frames.contains(&5));

    // 3. Intra-shot strobe flash inside one continuous pan -> flash omitted, STILL 1 shot!
    let mut strobe_frames: Vec<(usize, usize, Vec<u8>)> = (0..10)
        .map(|i| {
            if i == 5 {
                white_flash()
            } else {
                (
                    width,
                    height,
                    scene::picture(&room, &pan_shot(i as f64 * 1.2, focal), width, height),
                )
            }
        })
        .collect();
    let seg_strobe = cuts::segment_frames(&strobe_frames);
    assert_eq!(seg_strobe.flash_indices, vec![5], "{seg_strobe:?}");
    assert_eq!(
        seg_strobe.segments.len(),
        1,
        "intra-shot strobe must bridge geometrically without splitting: {seg_strobe:?}"
    );
    assert!(seg_strobe.cut_indices.is_empty());
    assert_eq!(
        seg_strobe.segments[0].frames,
        vec![0, 1, 2, 3, 4, 6, 7, 8, 9]
    );
    strobe_frames.clear();

    // 4. Fast continuous pan (4.5 deg/frame across textured room) -> KLT+homography verifies
    //    geometric continuity so it is NOT falsely split even with elevated pixel MAD.
    let fast_pan: Vec<(usize, usize, Vec<u8>)> = (0..8)
        .map(|i| {
            (
                width,
                height,
                scene::picture(&room, &pan_shot(i as f64 * 4.5, focal), width, height),
            )
        })
        .collect();
    let seg_pan = cuts::segment_frames(&fast_pan);
    assert_eq!(
        seg_pan.segments.len(),
        1,
        "fast continuous pan must not be falsely split: {seg_pan:?}"
    );
    assert!(seg_pan.cut_indices.is_empty());

    // 5. Dark-to-dark scene cut (low luma MAD < 0.08, high RGB Bhattacharyya) -> detected!
    let solid = |r: u8, g: u8, b: u8| -> (usize, usize, Vec<u8>) {
        let mut buf = vec![0u8; width * height * 4];
        for px in buf.as_chunks_mut::<4>().0 {
            px[0] = r;
            px[1] = g;
            px[2] = b;
            px[3] = 255;
        }
        (width, height, buf)
    };
    let mut dark_cut = Vec::new();
    for _ in 0..4 {
        dark_cut.push(solid(10, 15, 65));
    }
    for _ in 0..4 {
        dark_cut.push(solid(68, 12, 10));
    }
    let m_dark = cuts::compare_frames(&dark_cut[3], &dark_cut[4]);
    assert!(
        m_dark.luma_mad < 0.12,
        "test fixture should have low luma MAD, got {}",
        m_dark.luma_mad
    );
    assert!(
        m_dark.is_cut,
        "dark-to-dark color scene cut must be detected via histogram Bhattacharyya: {m_dark:?}"
    );
    let seg_dark = cuts::segment_frames(&dark_cut);
    assert_eq!(seg_dark.segments.len(), 2, "{seg_dark:?}");
    assert_eq!(seg_dark.cut_indices, vec![4]);

    // 6. 1-frame pure-white flash right before a bright shot (mean_luma ~0.82) must still be
    //    classified as a flash (2 shots, NOT 3 shots with a bogus 1-frame static flash shot).
    let mut bright_flash_cut = Vec::new();
    for _ in 0..4 {
        bright_flash_cut.push(solid(40, 50, 75));
    }
    bright_flash_cut.push(solid(255, 255, 255));
    for _ in 0..4 {
        bright_flash_cut.push(solid(223, 210, 182));
    }
    let seg_bf = cuts::segment_frames(&bright_flash_cut);
    assert_eq!(seg_bf.flash_indices, vec![4], "{seg_bf:?}");
    assert_eq!(seg_bf.segments.len(), 2, "{seg_bf:?}");
    assert_eq!(seg_bf.cut_indices, vec![5]);
}

#[test]
fn angles_of_and_turn_of_are_stable_at_gimbal_lock() {
    use gauge_geom::place::{Camera as GaugeCamera, Lens};

    let tilts = [
        -90.0, -89.999, -89.99, -45.0, 0.0, 45.0, 89.99, 89.999, 90.0,
    ];
    let pans = [-165.0, -73.0, 0.0, 37.5, 142.0];
    let rolls = [-120.0, -35.0, 0.0, 48.0, 155.0];

    let mut max_entry_err = 0.0f64;
    let mut max_geodesic_deg = 0.0f64;
    let mut max_gimbal_deg = 0.0f64;

    for &tilt in &tilts {
        for &pan in &pans {
            for &roll in &rolls {
                let cam = SolvedCamera {
                    frame: 0,
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                    pan,
                    tilt,
                    roll,
                    fov: REST_FOV,
                };
                let turn = turn_of(&cam);

                // Match `gauge_geom::place::Camera::of` basis rows exactly.
                let kcam = GaugeCamera::of(
                    &Lens {
                        at: [0.0; 3],
                        tilt,
                        pan,
                        roll,
                        fov: REST_FOV,
                    },
                    (W, H),
                    None,
                );
                let expected = [kcam.right, kcam.down, kcam.forward];
                for r in 0..3 {
                    for c in 0..3 {
                        assert!(
                            (turn[r][c] - expected[r][c]).abs() < 1e-12,
                            "turn_of mismatch vs Camera::of at ({pan}, {tilt}, {roll})"
                        );
                    }
                }

                // Exact SO(3) orthogonality and +1 determinant.
                let rtr = product(&transposed(&turn), &turn);
                for r in 0..3 {
                    for c in 0..3 {
                        let target = if r == c { 1.0 } else { 0.0 };
                        assert!((rtr[r][c] - target).abs() < 1e-12);
                    }
                }
                assert!((determinant(&turn) - 1.0).abs() < 1e-12);

                // Extract angles via `angles_of` and reconstruct via `turn_of`.
                let [pan2, tilt2, roll2] = angles_of(&turn);
                assert!(
                    pan2.is_finite() && tilt2.is_finite() && roll2.is_finite(),
                    "non-finite angles at ({pan}, {tilt}, {roll}): [{pan2}, {tilt2}, {roll2}]"
                );
                let turn2 = turn_of(&SolvedCamera {
                    pan: pan2,
                    tilt: tilt2,
                    roll: roll2,
                    ..cam
                });

                let mut entry_err = 0.0f64;
                for r in 0..3 {
                    for c in 0..3 {
                        entry_err = entry_err.max((turn[r][c] - turn2[r][c]).abs());
                    }
                }
                let q1 = Quat::from_basis(turn[0], turn[1], turn[2]);
                let q2 = Quat::from_basis(turn2[0], turn2[1], turn2[2]);
                let ang_deg = length((q1.inverse() * q2).log()).to_degrees();

                max_entry_err = max_entry_err.max(entry_err);
                max_geodesic_deg = max_geodesic_deg.max(ang_deg);
                if tilt.abs() >= 89.99 {
                    max_gimbal_deg = max_gimbal_deg.max(ang_deg);
                }
                // At exact ±90°, `asin(1 - eps)` has fundamental precision floor `sqrt(2*eps) ≈ 1.49e-8 rad`
                // (`8.5e-7 deg`), vs up to 180° rotation loss in unguarded `atan2(0, 0)`.
                let (entry_lim, ang_lim) = if tilt.abs() >= 89.9999 {
                    (1e-7, 1e-5)
                } else {
                    (1e-10, 1e-8)
                };
                assert!(
                    entry_err < entry_lim && ang_deg < ang_lim,
                    "round-trip drift at tilt={tilt}, pan={pan}, roll={roll}: entry={entry_err:.3e}, ang={ang_deg:.3e} deg"
                );
            }
        }
    }
    eprintln!(
        "gimbal-lock check: max_entry_err={max_entry_err:.3e}, max_geodesic_deg={max_geodesic_deg:.3e}, max_gimbal_deg={max_gimbal_deg:.3e}"
    );
}

#[test]
fn simplified_geodesic_within_keeps_a_drawn_camera_within_tolerance_and_a_screw_to_its_ends() {
    use gauge_geom::lie::{Se3, Twist};

    let aspect = W / H;
    let frames = 60usize;
    let tolerance = 0.5;

    // 1. Curved 3D overhead crane/orbit arc with simultaneous 3D translation, sweeping pan,
    //    steep crane tilt (~75° where linear Euler interpolation suffers strong pan/roll coupling),
    //    roll, and FOV sweep.
    let mut cameras = Vec::with_capacity(frames);
    for i in 0..frames {
        let u = i as f64 / (frames - 1) as f64;
        let theta = -1.3 + 2.6 * u;
        let eye_iso = [
            1.6 * theta.sin(),
            -2.9 - 0.6 * (std::f64::consts::PI * u).sin(),
            1.4 - 1.6 * theta.cos(),
        ];
        let target_iso = [0.0, 0.3, 1.4];
        let forward = unit(minus(target_iso, eye_iso));
        let level_right = unit(cross([0.0, 1.0, 0.0], forward));
        let level_down = cross(forward, level_right);
        let roll_rad = (35.0 * (u * std::f64::consts::TAU * 0.5).sin()).to_radians();
        let (sr, cr) = roll_rad.sin_cos();
        let right = add(times(level_right, cr), times(level_down, sr));
        let down = add(times(level_down, cr), times(level_right, -sr));
        let pose = Se3::new(Quat::from_basis(right, down, forward), eye_iso);
        let fov = 46.0 - 10.0 * u;
        let lens = pose.to_lens((aspect, 1.0), fov);
        let (pan, roll) = if let Some(prev) = cameras.last() {
            let prev: &SolvedCamera = prev;
            (
                nearest_turn(lens.pan, prev.pan),
                nearest_turn(lens.roll, prev.roll),
            )
        } else {
            (lens.pan, lens.roll)
        };
        cameras.push(SolvedCamera {
            frame: i,
            x: lens.at[0],
            y: lens.at[1],
            z: lens.at[2],
            pan,
            tilt: lens.tilt,
            roll,
            fov,
        });
    }

    // Points the arc looks at, few enough that every one of them is watched.
    let mut draws = Draws::new(77);
    let points: Vec<SolvedPoint> = (0..48)
        .map(|_| SolvedPoint {
            x: (draws.part() * 1.4) / aspect,
            y: 0.35 + draws.part() * 1.1,
            z: 1.4 + draws.part() * 1.4,
            frame: 0,
            seen_at: [0.5, 0.5],
            last_frame: frames - 1,
        })
        .collect();

    let shot = SolvedShot {
        cameras: cameras.clone(),
        fov: cameras[0].fov,
        zooms: true,
        zoom_or_push: false,
        lens_known: true,
        points,
        error: 0.1,
        worst: 0.3,
        agreeing: 1.0,
        width: W,
        height: H,
        ended_at: None,
    };

    // How far a point strays at worst, over every solved frame, once only the kept cameras are
    // written and the rest drawn between them as the compositor draws a camera with
    // `geodesic=true`: on the shortest way in SE(3), in pixels of the frame, its lens mixed.
    let strays = |shot: &SolvedShot, kept: &[usize]| -> f64 {
        let mut worst = 0.0f64;
        for (index, truth) in shot.cameras.iter().enumerate() {
            let next = kept
                .partition_point(|k| *k <= index)
                .clamp(1, kept.len() - 1);
            let (a, b) = (&shot.cameras[kept[next - 1]], &shot.cameras[kept[next]]);
            let t = (truth.frame - a.frame) as f64 / (b.frame - a.frame) as f64;
            let fov = a.fov + (b.fov - a.fov) * t;
            let lens = Se3::from_lens(&camera_to_lens(a), (W, H))
                .interpolate(&Se3::from_lens(&camera_to_lens(b), (W, H)), t)
                .to_lens((W, H), fov);
            let drawn = SolvedCamera {
                frame: truth.frame,
                x: lens.at[0],
                y: lens.at[1],
                z: lens.at[2],
                pan: lens.pan,
                tilt: lens.tilt,
                roll: lens.roll,
                fov,
            };
            for point in &shot.points {
                if let (Some(there), Some(here)) =
                    (shot.shows_at(truth, point), shot.shows_at(&drawn, point))
                {
                    worst = worst.max((there[0] - here[0]).hypot(there[1] - here[1]));
                }
            }
        }
        worst
    };

    let kept = shot.simplified_geodesic_within(tolerance, aspect);
    assert_eq!((kept[0], kept[kept.len() - 1]), (0, frames - 1));
    let off = strays(&shot, &kept);
    eprintln!(
        "curved 3D arc: {} of {frames} cameras kept, drawn at worst {off:.3} pixels off",
        kept.len()
    );
    assert!(
        kept.len() < frames,
        "nothing was thinned: {} of {frames} cameras kept",
        kept.len()
    );
    assert!(
        off <= tolerance + 1e-6,
        "{} kept cameras are drawn {off} pixels off, past {tolerance}",
        kept.len()
    );

    // 2. One twist all the way is exactly the way a camera is drawn between two keyframes, so its
    //    ends say all of it, though every one of its numbers bends on the way.
    let start_pose = Se3::new(
        Quat::from_euler_yxz_deg(20.0, -35.0, 10.0),
        [-0.6, -0.2, -1.2],
    );
    let twist = Twist::new([0.45, 0.9, -0.55], [0.8, 0.35, 0.5]);
    let screw_poses: Vec<Se3> = (0..40)
        .map(|i| start_pose.compose(&Se3::exp(twist.scale(i as f64 / 39.0))))
        .collect();
    let mut screw_cams: Vec<SolvedCamera> = Vec::with_capacity(screw_poses.len());
    for (i, pose) in screw_poses.iter().enumerate() {
        let lens = pose.to_lens((aspect, 1.0), REST_FOV);
        let (pan, roll) = match screw_cams.last() {
            Some(prev) => (
                nearest_turn(lens.pan, prev.pan),
                nearest_turn(lens.roll, prev.roll),
            ),
            None => (lens.pan, lens.roll),
        };
        screw_cams.push(SolvedCamera {
            frame: i,
            x: lens.at[0],
            y: lens.at[1],
            z: lens.at[2],
            pan,
            tilt: lens.tilt,
            roll,
            fov: REST_FOV,
        });
    }
    // Points in front of the cameras along the way.
    let half = (REST_FOV.to_radians() / 2.0).tan();
    let screw_points: Vec<SolvedPoint> = (0..48)
        .map(|k| {
            let depth = 1.5 + 4.0 * draws.part().abs();
            let at = screw_poses[(k * screw_poses.len()) / 48].apply_point([
                draws.part() * 1.8 * half * aspect * depth,
                draws.part() * 1.8 * half * depth,
                depth,
            ]);
            SolvedPoint {
                x: at[0] / aspect,
                y: at[1],
                z: at[2],
                frame: 0,
                seen_at: [0.5, 0.5],
                last_frame: screw_poses.len() - 1,
            }
        })
        .collect();
    let screw_shot = SolvedShot {
        cameras: screw_cams,
        points: screw_points,
        zooms: false,
        ..shot.clone()
    };
    assert_eq!(
        screw_shot.simplified_geodesic_within(tolerance, aspect),
        vec![0, 39],
        "one twist is told by its two ends"
    );
}

#[test]
fn apply_sim3_to_shot_preserves_projection_invariance_and_ransac_recovers_with_outliers() {
    use gauge_geom::lie::Sim3;

    // 1. Exact projection invariance of `apply_sim3_to_shot` across landscape (16:9) & portrait (9:16).
    let sims = [
        Sim3::new(
            2.37,
            Quat::from_euler_yxz_deg(31.0, -118.0, 47.0),
            [1.45, -0.82, 2.91],
        ),
        Sim3::new(
            0.31,
            Quat::from_euler_yxz_deg(-76.0, 152.0, -123.0),
            [-3.2, 1.9, -0.75],
        ),
    ];
    let mut worst_px_err = 0.0f64;
    let mut checked_projections = 0usize;

    for (w, h) in [(1280.0, 720.0), (720.0, 1280.0)] {
        let aspect = w / h;
        let cameras: Vec<SolvedCamera> = (0..12)
            .map(|i| {
                let u = i as f64 / 11.0;
                SolvedCamera {
                    frame: i,
                    x: -0.4 + 0.8 * u,
                    y: -0.15 + 0.3 * (u * 3.0).sin(),
                    z: -0.25 + 0.5 * u,
                    pan: -22.0 + 44.0 * u,
                    tilt: -14.0 + 28.0 * u,
                    roll: -12.0 + 24.0 * (u * 2.0).cos(),
                    fov: 38.0 + 18.0 * u,
                }
            })
            .collect();
        let mut draws = Draws::new(1337);
        let points: Vec<SolvedPoint> = (0..80)
            .map(|i| SolvedPoint {
                x: draws.part() * 1.4,
                y: draws.part() * 1.1,
                z: 0.4 + (draws.part() + 0.5) * 2.5,
                frame: 0,
                seen_at: [0.5, 0.5],
                last_frame: i % 12,
            })
            .collect();
        let shot = SolvedShot {
            cameras,
            fov: 38.0,
            zooms: true,
            zoom_or_push: false,
            lens_known: true,
            points,
            error: 0.1,
            worst: 0.2,
            agreeing: 1.0,
            width: w,
            height: h,
            ended_at: None,
        };

        for sim in &sims {
            let transformed = apply_sim3_to_shot(&shot, sim, aspect);
            assert_eq!(transformed.cameras.len(), shot.cameras.len());
            assert_eq!(transformed.points.len(), shot.points.len());
            for (c0, c1) in shot.cameras.iter().zip(&transformed.cameras) {
                assert!((c0.fov - c1.fov).abs() < 1e-12);
                for (p0, p1) in shot.points.iter().zip(&transformed.points) {
                    match (shot.shows_at(c0, p0), transformed.shows_at(c1, p1)) {
                        (Some(uv0), Some(uv1)) => {
                            let err = (uv0[0] - uv1[0]).hypot(uv0[1] - uv1[1]);
                            worst_px_err = worst_px_err.max(err);
                            checked_projections += 1;
                            assert!(
                                err < 1e-8,
                                "Sim(3) projection invariance violated: err={err:.3e} px (uv0={uv0:?}, uv1={uv1:?})"
                            );
                        }
                        (None, None) => {}
                        (a, b) => panic!("cheirality mismatch after Sim(3): {a:?} vs {b:?}"),
                    }
                }
            }
            // Inverse round-trip restores original 3D points.
            let back = apply_sim3_to_shot(&transformed, &sim.inverse(), aspect);
            for (p0, pb) in shot.points.iter().zip(&back.points) {
                let d = ((p0.x - pb.x) * aspect)
                    .hypot(p0.y - pb.y)
                    .hypot(p0.z - pb.z);
                assert!(d < 1e-9, "Sim(3) inverse point round-trip drift: {d:.3e}");
            }
        }
    }
    assert!(checked_projections > 2000);

    // 2. `align_correspondences_sim3_ransac` recovery with 35% gross outliers.
    let mut draws = Draws::new(202612);
    let n = 60usize;
    let outliers = 21usize; // 21 / 60 = 35%
    let src_pts: Vec<[f64; 3]> = (0..n)
        .map(|_| {
            [
                draws.part() * 8.0,
                draws.part() * 6.0,
                3.0 + (draws.part() + 0.5) * 7.0,
            ]
        })
        .collect();
    let true_sim = Sim3::new(2.37, Quat::exp([0.42, -0.85, 0.31]), [1.8, -0.9, 3.2]);
    let mut dst_pts: Vec<[f64; 3]> = src_pts
        .iter()
        .map(|&p| {
            let q = true_sim.apply_point(p);
            [
                q[0] + draws.part() * 0.004,
                q[1] + draws.part() * 0.004,
                q[2] + draws.part() * 0.004,
            ]
        })
        .collect();
    for i in 0..outliers {
        let idx = (i * n) / outliers;
        dst_pts[idx] = [
            dst_pts[idx][0] + 15.0 * (draws.part().signum() + 0.5),
            dst_pts[idx][1] - 18.0 * (draws.part() + 0.7),
            dst_pts[idx][2] + 12.0 * (draws.part() - 0.8),
        ];
    }

    let aligned = align_correspondences_sim3_ransac(&src_pts, &dst_pts, 0.03, 42)
        .expect("Sim(3) RANSAC must recover alignment under 35% gross outliers");
    let aligned_repeat = align_correspondences_sim3_ransac(&src_pts, &dst_pts, 0.03, 42)
        .expect("deterministic repeat");
    assert_eq!(aligned, aligned_repeat);

    let scale_rel_err = ((aligned.sim3.scale - true_sim.scale) / true_sim.scale).abs();
    let rot_err_deg = length((aligned.sim3.rot.inverse() * true_sim.rot).log()).to_degrees();
    let trans_err = length(minus(aligned.sim3.trans, true_sim.trans));
    eprintln!(
        "Sim(3) invariance & RANSAC: max_proj_err={worst_px_err:.3e} px ({checked_projections} checks) | 35%-outlier RANSAC inliers={}/{} rmse={:.4e} scale_rel={scale_rel_err:.4e} rot_err={rot_err_deg:.4e} deg trans_err={trans_err:.4e}",
        aligned.inliers,
        n - outliers,
        aligned.rmse
    );
    assert_eq!(aligned.inliers, n - outliers);
    assert!(scale_rel_err < 1e-3, "scale_rel_err={scale_rel_err}");
    assert!(rot_err_deg < 0.05, "rot_err_deg={rot_err_deg}");
    assert!(trans_err < 5e-3, "trans_err={trans_err}");
    assert!(aligned.rmse < 0.01, "rmse={}", aligned.rmse);

    // 3. Clean rejection (`None`) on mismatched, reflected, collinear, and collapsed-scale inputs.
    let unrelated_dst: Vec<[f64; 3]> = (0..40)
        .map(|_| {
            [
                draws.part() * 12.0 + 3.0,
                draws.part() * 10.0 - 2.0,
                draws.part() * 12.0 + 7.0,
            ]
        })
        .collect();
    assert_eq!(
        align_correspondences_sim3_ransac(&src_pts[..40], &unrelated_dst, 0.05, 99),
        None,
        "unrelated 3D point clouds must be rejected"
    );

    let reflected_dst: Vec<[f64; 3]> = src_pts[..30]
        .iter()
        .map(|&p| [-p[0] * 1.5 + 1.0, p[1] * 1.5, p[2] * 1.5])
        .collect();
    assert_eq!(
        align_correspondences_sim3_ransac(&src_pts[..30], &reflected_dst, 0.05, 7),
        None,
        "reflected (det = -1) point cloud must be rejected"
    );

    let collinear_src: Vec<[f64; 3]> = (0..12)
        .map(|i| [i as f64, 2.0 * i as f64, -0.5 * i as f64])
        .collect();
    let collinear_dst: Vec<[f64; 3]> = collinear_src
        .iter()
        .map(|&p| true_sim.apply_point(p))
        .collect();
    assert_eq!(
        align_correspondences_sim3_ransac(&collinear_src, &collinear_dst, 0.05, 7),
        None,
        "collinear point cloud must be rejected"
    );

    let collapsed_dst: Vec<[f64; 3]> = (0..20)
        .map(|_| {
            [
                draws.part() * 0.01,
                draws.part() * 0.01,
                draws.part() * 0.01,
            ]
        })
        .collect();
    assert_eq!(
        align_correspondences_sim3_ransac(&src_pts[..20], &collapsed_dst, 0.05, 7),
        None,
        "collapsed-scale cluster trap must be rejected"
    );
    assert_eq!(
        align_correspondences_sim3_ransac(&src_pts[..3], &dst_pts[..3], 0.05, 7),
        None,
        "fewer than 4 points must be rejected"
    );
}

#[test]
#[ignore = "slow: multi-shot 3D SfM relocalization solve"]
fn align_shots_by_frames_relocalizes_overlapping_room_shots_and_rejects_different_scenes() {
    use gauge_geom::lie::Se3;

    let (width, height) = (480usize, 270usize);
    let aspect = width as f64 / height as f64;
    let focal = 380.0;
    let room = scene::room();
    let all_shots = scene::across_the_room(36, focal);
    let frames: Vec<Frame> = all_shots
        .iter()
        .map(|s| (width, height, scene::picture(&room, s, width, height)))
        .collect();

    // Independently solve two overlapping segments of the same room (frames 0..24 and 12..36),
    // which therefore live in different monocular scales and coordinate origins.
    let ref_shot = solve(24, None, |f| Some(frames[f].clone())).expect("ref shot solves");
    let query_shot = solve(24, None, |f| Some(frames[12 + f].clone())).expect("query shot solves");
    assert_eq!(ref_shot.cameras.len(), 24);
    assert_eq!(query_shot.cameras.len(), 24);

    // Align across two distinct overlapping frames (global frame 16 in ref vs global frame 18 in query).
    let (alignment, aligned_query) =
        align_shot_to_reference_sim3(&frames[16], &ref_shot, 16, &frames[18], &query_shot, 6)
            .expect("overlapping room shots must align via Sim(3)");

    let mut max_overlap_ang_deg = 0.0f64;
    let mut max_overlap_pos_fh = 0.0f64;
    for k in 0..12 {
        let p_ref = Se3::from_lens(&camera_to_lens(&ref_shot.cameras[12 + k]), (aspect, 1.0));
        let p_al = Se3::from_lens(&camera_to_lens(&aligned_query.cameras[k]), (aspect, 1.0));
        let ang = length((p_ref.rot.inverse() * p_al.rot).log()).to_degrees();
        let pos = length(minus(p_ref.trans, p_al.trans));
        max_overlap_ang_deg = max_overlap_ang_deg.max(ang);
        max_overlap_pos_fh = max_overlap_pos_fh.max(pos);
    }
    eprintln!(
        "cross-shot Sim(3) relocalization: inliers={}, rmse={:.4e} fh, scale={:.4}, overlap max_ang={max_overlap_ang_deg:.3} deg, max_pos={max_overlap_pos_fh:.4} fh",
        alignment.inliers, alignment.rmse, alignment.sim3.scale
    );
    assert!(alignment.inliers >= 8, "inliers={}", alignment.inliers);
    assert!(
        max_overlap_ang_deg < 2.5,
        "aligned overlap rotation error too large: {max_overlap_ang_deg:.3} deg"
    );
    assert!(
        max_overlap_pos_fh < 0.12,
        "aligned overlap position error too large: {max_overlap_pos_fh:.4} fh"
    );

    // Genuinely different scene (`scene::wall` with different texture & geometry) must return `None`.
    let wall = scene::wall();
    let wall_shots: Vec<Shot> = (0..14)
        .map(|i| {
            let t = i as f64 / 13.0;
            Shot::looking([35.0 + 3.0 * t, -0.5, 0.0], [36.5, 0.0, 10.0], 0.0, 320.0)
        })
        .collect();
    let wall_frames: Vec<Frame> = wall_shots
        .iter()
        .map(|s| (width, height, scene::picture(&wall, s, width, height)))
        .collect();
    let wall_shot =
        solve(wall_frames.len(), None, |f| Some(wall_frames[f].clone())).expect("wall shot solves");
    assert_eq!(
        align_shots_by_frames(&frames[16], &ref_shot, 16, &wall_frames[4], &wall_shot, 4),
        None,
        "alignment between genuinely different scenes must return None"
    );
}

/// A camera going sideways past a wall it faces, and one that only pans across it.
fn wall_shots(frames: usize, focal: f64, slides: bool) -> (Vec<Vector>, Vec<Shot>) {
    let mut draws = Draws::new(41);
    let wall: Vec<Vector> = (0..400)
        .map(|_| [draws.part() * 14.0, draws.part() * 8.0, 12.0])
        .collect();
    let shots = (0..frames)
        .map(|frame| {
            let t = frame as f64 / (frames - 1) as f64;
            if slides {
                let place = [1.6 * t, 0.0, 0.0];
                Shot::looking(place, add(place, [0.0, 0.0, 1.0]), 0.0, focal)
            } else {
                pan_shot(8.0 * t, focal)
            }
        })
        .collect();
    (wall, shots)
}

#[test]
fn a_camera_sliding_past_a_wall_is_not_taken_for_one_that_pans() {
    let focal = 1000.0;
    let known = SolveOptions {
        fov: Some(fov_of(focal, H)),
        exclude_bbox: None,
        allow_degenerate: true,
    };
    // A wall fits a homography either way: with the lens known, which it was is told apart.
    let (wall, slides) = wall_shots(30, focal, true);
    let slid = gric::solve_followed_with(&paths_of(&wall, &slides, 0.1, 5), known).expect("solves");
    assert_eq!(slid.regime, CameraRegime::ParallaxSe3);
    let (way, turned) = way_off(&slid.shot, &slides);
    assert!(way < 0.05 && turned < 0.5, "{way} {turned}");

    let (wall, pans) = wall_shots(30, focal, false);
    let panned = gric::solve_followed_with(&paths_of(&wall, &pans, 0.1, 5), known).expect("solves");
    assert_eq!(panned.regime, CameraRegime::PureRotation);
    let (_, turned) = way_off(&panned.shot, &pans);
    assert!(turned < 0.1, "{turned}");

    // A person's lens is near, not exact: a wide pan through one named a tenth off is still
    // a pan, and a slide still a slide.
    let wide: Vec<Shot> = (0..30)
        .map(|frame| pan_shot(40.0 * frame as f64 / 29.0, focal))
        .collect();
    let around = scattered(600, 9, [6.0, 0.0, 12.0], [30.0, 8.0, 6.0]);
    for off in [0.9, 0.95, 1.05, 1.1] {
        let near = SolveOptions {
            fov: Some(fov_of(focal * off, H)),
            ..known
        };
        let panned =
            gric::solve_followed_with(&paths_of(&around, &wide, 0.3, 5), near).expect("solves");
        assert_eq!(
            panned.regime,
            CameraRegime::PureRotation,
            "lens off by {off}"
        );
        let (wall, slides) = wall_shots(30, focal, true);
        let slid =
            gric::solve_followed_with(&paths_of(&wall, &slides, 0.1, 5), near).expect("solves");
        assert_eq!(slid.regime, CameraRegime::ParallaxSe3, "lens off by {off}");
    }
}

#[test]
fn a_camera_solved_as_turning_starts_in_step_with_its_later_frames() {
    // With the lens unknown a slide past a wall is solved as a turn, which fits it only
    // roughly: the first frame must not be left a step apart from the frames that follow.
    let (wall, slides) = wall_shots(30, 1000.0, true);
    let solved = gric::solve_followed_with(
        &paths_of(&wall, &slides, 0.1, 5),
        SolveOptions {
            fov: None,
            exclude_bbox: None,
            allow_degenerate: true,
        },
    )
    .expect("solves");
    assert_eq!(solved.regime, CameraRegime::PureRotation);
    let pans: Vec<f64> = solved.shot.cameras.iter().map(|c| c.pan).collect();
    assert_eq!(pans[0], 0.0);
    let steps: Vec<f64> = pans.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
    let mut sorted = steps.clone();
    sorted.sort_by(f64::total_cmp);
    let usual = sorted[sorted.len() / 2];
    assert!(steps[0] < 2.0 * usual, "first {} usual {usual}", steps[0]);
}
