//! Torr's Geometric Robust Information Criterion (GRIC) model selection and pure-rotation
//! ($\mathrm{SO}(3)$ + IAC self-calibration) solver unified inside `gauge-track::camera`.
//!
//! Unifies the strict structure-from-motion solver ([`super::reconstruct`]) with degenerate
//! motion regimes (`Static`, `PureRotation`) so every camera tracker in Gauge shares one KLT
//! feature tracker ([`super::follow`]), one linear algebra / Lie-group kernel ([`super::math`],
//! [`super::adjust`]), one Essential/Homography RANSAC ([`super::views`], [`crate::planar`]),
//! and one canonical `gauge_geom::place::Camera::of` coordinate frame.

use super::follow::{self, Followed};
use super::math::*;
use super::reconstruct;
use super::views::{self, View};
use super::{
    angles_of, focal_of_fov, nearest_turn, written, SolvedCamera, SolvedShot, Unsolved, REST_FOV,
};
pub(super) use crate::planar::is_plausible_homography;
use crate::planar::{fit_robustly, Homography};
use gauge_geom::place::{Camera as GaugeCamera, Lens};

/// Physical camera motion regime selected automatically via Torr's GRIC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraRegime {
    /// Locked-off / tripod camera with sub-pixel background motion.
    Static,
    /// Pan / tilt / roll / nodal rotation with negligible translation parallax.
    PureRotation,
    /// Full 6-DoF translating / dollying / orbiting camera (`SE(3)` SfM + BA).
    ParallaxSe3,
}

/// Options for [`solve_with`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SolveOptions {
    /// Known vertical field of view in degrees, if any.
    pub fov: Option<f64>,
    /// Optional normalized `[x0, y0, x1, y1]` subject box excluded from background feature seeding.
    pub exclude_bbox: Option<[f64; 4]>,
    /// When `true`, static and pure-rotation shots return `Ok` with their physical regime instead
    /// of `Err(Unsolved::Still | OnlyTurns | TurnsAndZooms)`.
    pub allow_degenerate: bool,
}

/// Complete output of [`solve_with`], pairing the solved trajectory with GRIC diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct RegimeSolve {
    pub regime: CameraRegime,
    pub shot: SolvedShot,
    pub tracked_points: usize,
    pub inlier_points: usize,
    pub gric_homography: f64,
    pub gric_essential: f64,
}

/// Torr's Geometric Robust Information Criterion (GRIC):
/// `GRIC = sum_i rho(e_i^2) + lambda1 * d * n + lambda2 * k`,
/// with `rho(e^2) = min(e^2 / sigma^2, lambda3 * (r - d))`, `r = 4`, `lambda1 = ln(4)`,
/// `lambda2 = ln(4 * n)`, `lambda3 = 2`, `sigma = 1.0 px`.
pub fn compute_gric(errors_px: &[f64], d: f64, k: f64) -> f64 {
    let n = errors_px.len().max(1) as f64;
    let r = 4.0f64;
    let sigma2 = 1.0f64;
    let lam1 = r.ln();
    let lam2 = (r * n).ln();
    let lam3 = 2.0;
    let cap = lam3 * (r - d);
    let data: f64 = errors_px.iter().map(|&e| ((e * e) / sigma2).min(cap)).sum();
    data + lam1 * d * n + lam2 * k
}

fn homography_sym_error_px(
    h: &Homography,
    h_inv: Option<&Homography>,
    p0: [f64; 2],
    p1: [f64; 2],
) -> f64 {
    let q1 = h.apply(p0);
    let d1 = (q1[0] - p1[0]).hypot(q1[1] - p1[1]);
    if let Some(hi) = h_inv {
        let q0 = hi.apply(p1);
        let d0 = (q0[0] - p0[0]).hypot(q0[1] - p0[1]);
        0.5 * (d1 + d0)
    } else {
        d1
    }
}

fn shared_pairs(followed: &Followed, f0: usize, f1: usize) -> Vec<(usize, [f64; 2], [f64; 2])> {
    let mut out = Vec::new();
    for (tid, path) in followed.paths.iter().enumerate() {
        let Some(o0) = f0.checked_sub(path.start).and_then(|s| path.at.get(s)) else {
            continue;
        };
        let Some(o1) = f1.checked_sub(path.start).and_then(|s| path.at.get(s)) else {
            continue;
        };
        out.push((tid, *o0, *o1));
    }
    out
}

/// Evaluate Image of the Absolute Conic (IAC) orthogonality residual across chained homographies
/// `H_{0 -> t}` for a candidate vertical FOV: for pure rotation `M = K^-1 H K`, `M^T M` is
/// proportional to `I`.
fn iac_orthogonality_cost(homs_0_to_t: &[Homography], w: f64, h: f64, fov_deg: f64) -> f64 {
    let f = focal_of_fov(h, fov_deg);
    let cx = w * 0.5;
    let cy = h * 0.5;
    let k: Matrix = [[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]];
    let k_inv: Matrix = [
        [1.0 / f, 0.0, -cx / f],
        [0.0, 1.0 / f, -cy / f],
        [0.0, 0.0, 1.0],
    ];
    let mut total = 0.0;
    let mut count = 0usize;
    for hm in homs_0_to_t.iter().skip(1) {
        let m = product(&k_inv, &product(&hm.0, &k));
        let det = determinant(&m);
        if !det.is_finite() || det.abs() < 1e-8 {
            continue;
        }
        let s = det.abs().cbrt();
        let mn = scaled(&m, 1.0 / s);
        let mtm = product(&transposed(&mn), &mn);
        let mut err2 = 0.0;
        for r in 0..3 {
            for c in 0..3 {
                let target = if r == c { 1.0 } else { 0.0 };
                let d = mtm[r][c] - target;
                err2 += d * d;
            }
        }
        total += err2;
        count += 1;
    }
    if count == 0 {
        f64::INFINITY
    } else {
        total / count as f64
    }
}

fn self_calibrate_fov_iac(homs_0_to_t: &[Homography], w: f64, h: f64) -> f64 {
    let mut max_rot = 0.0f64;
    let f0 = focal_of_fov(h, REST_FOV);
    let cx = w * 0.5;
    let cy = h * 0.5;
    let k0: Matrix = [[f0, 0.0, cx], [0.0, f0, cy], [0.0, 0.0, 1.0]];
    let k0_inv: Matrix = [
        [1.0 / f0, 0.0, -cx / f0],
        [0.0, 1.0 / f0, -cy / f0],
        [0.0, 0.0, 1.0],
    ];
    for hm in homs_0_to_t.iter().skip(1) {
        let r = nearest_rotation(&product(&k0_inv, &product(&hm.0, &k0)));
        let tr = ((r[0][0] + r[1][1] + r[2][2] - 1.0) * 0.5).clamp(-1.0, 1.0);
        max_rot = max_rot.max(tr.acos().to_degrees());
    }
    if max_rot < 8.0 {
        return REST_FOV;
    }

    let mut best_fov = REST_FOV;
    let mut best_cost = iac_orthogonality_cost(homs_0_to_t, w, h, REST_FOV);
    for deg in (20..=90).step_by(2) {
        let fov = deg as f64;
        let cost = iac_orthogonality_cost(homs_0_to_t, w, h, fov);
        if cost < best_cost {
            best_cost = cost;
            best_fov = fov;
        }
    }
    let mut lo = (best_fov - 2.5).max(16.0);
    let mut hi = (best_fov + 2.5).min(100.0);
    let phi = 0.618_033_988_75;
    for _ in 0..16 {
        let m1 = hi - phi * (hi - lo);
        let m2 = lo + phi * (hi - lo);
        if iac_orthogonality_cost(homs_0_to_t, w, h, m1)
            < iac_orthogonality_cost(homs_0_to_t, w, h, m2)
        {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    let refined = 0.5 * (lo + hi);
    let ref_cost = iac_orthogonality_cost(homs_0_to_t, w, h, refined);
    let rest_cost = iac_orthogonality_cost(homs_0_to_t, w, h, REST_FOV);
    if ref_cost < rest_cost * 0.72 {
        refined
    } else {
        REST_FOV
    }
}

/// Huber-weighted Gauss-Newton optimization of a single frame rotation `R_wc` in `SO(3)` from
/// world unit rays to observed pixel locations `(u, v)`.
fn optimize_rotation_so3(
    init_r: &Matrix,
    world_rays: &[Vector],
    obs_uv: &[[f64; 2]],
    f_px: f64,
    cx: f64,
    cy: f64,
) -> Matrix {
    let mut r = *init_r;
    let huber = 2.0;
    let mut lambda = 1e-4;
    for _ in 0..14 {
        let mut jt_j = [[0.0f64; 3]; 3];
        let mut jt_r = [0.0f64; 3];
        let mut cur_cost = 0.0;
        let mut valid = 0usize;
        for (&ray_w, &uv) in world_rays.iter().zip(obs_uv) {
            let p = apply(&r, ray_w);
            if p[2] <= 1e-4 {
                continue;
            }
            let inv_z = 1.0 / p[2];
            let inv_z2 = inv_z * inv_z;
            let pu = cx + f_px * p[0] * inv_z;
            let pv = cy + f_px * p[1] * inv_z;
            let ru = pu - uv[0];
            let rv = pv - uv[1];
            let err = ru.hypot(rv);
            let w = if err <= huber { 1.0 } else { huber / err };
            cur_cost += if err <= huber {
                0.5 * err * err
            } else {
                huber * (err - 0.5 * huber)
            };
            // Left perturbation R' = exp([w]_x) R => dp = -p x w.
            let x = p[0];
            let y = p[1];
            let ju = [
                -f_px * x * y * inv_z2,
                f_px * (1.0 + x * x * inv_z2),
                -f_px * y * inv_z,
            ];
            let jv = [
                -f_px * (1.0 + y * y * inv_z2),
                f_px * x * y * inv_z2,
                f_px * x * inv_z,
            ];
            for a in 0..3 {
                jt_r[a] += w * (ju[a] * ru + jv[a] * rv);
                for b in 0..3 {
                    jt_j[a][b] += w * (ju[a] * ju[b] + jv[a] * jv[b]);
                }
            }
            valid += 1;
        }
        if valid < 4 {
            break;
        }
        let mut lhs = jt_j;
        for d in 0..3 {
            lhs[d][d] += lambda * (1.0 + jt_j[d][d]);
        }
        let rhs = [-jt_r[0], -jt_r[1], -jt_r[2]];
        let Some(inv_lhs) = inverse(&lhs) else {
            lambda *= 10.0;
            continue;
        };
        let dw = apply(&inv_lhs, rhs);
        let cand_r = product(&rotation(dw), &r);
        let mut cand_cost = 0.0;
        for (&ray_w, &uv) in world_rays.iter().zip(obs_uv) {
            let p = apply(&cand_r, ray_w);
            if p[2] <= 1e-4 {
                cand_cost += 1e4;
                continue;
            }
            let ru = cx + f_px * p[0] / p[2] - uv[0];
            let rv = cy + f_px * p[1] / p[2] - uv[1];
            let err = ru.hypot(rv);
            cand_cost += if err <= huber {
                0.5 * err * err
            } else {
                huber * (err - 0.5 * huber)
            };
        }
        if cand_cost <= cur_cost + 1e-9 {
            r = cand_r;
            lambda = (lambda * 0.3).max(1e-7);
            if length(dw) < 1e-7 {
                break;
            }
        } else {
            lambda = (lambda * 8.0).min(1e6);
        }
    }
    nearest_rotation(&r)
}

/// Evaluate cheirality and median parallax angle on the baseline pair for GRIC parallax gating.
fn check_essential_parallax(
    e: &Matrix,
    norm0: &[[f64; 2]],
    norm1: &[[f64; 2]],
    inliers: &[bool],
) -> (f64, usize, f64) {
    let mut best = (0.0f64, 0usize, 0.0f64);
    let inlier_count = inliers.iter().filter(|&&b| b).count().max(1);
    for (r, t) in views::apart(e) {
        let v0 = View::AT_REST;
        let v1 = View::from_shift(r, t);
        let mut angles = Vec::new();
        for ((&a, &b), &ok) in norm0.iter().zip(norm1).zip(inliers) {
            if !ok {
                continue;
            }
            let Some(p) = views::triangulate(&[(v0, a), (v1, b)]) else {
                continue;
            };
            let q = v1.seen(p);
            if p[2] <= 1e-4 || q[2] <= 1e-4 || p[2] > 1e4 {
                continue;
            }
            let ray0 = unit(p);
            let ray1 = unit(minus(p, v1.place));
            let cos_a = dot(ray0, ray1).clamp(-1.0, 1.0);
            angles.push(cos_a.acos().to_degrees());
        }
        if angles.len() > best.1 {
            angles.sort_by(f64::total_cmp);
            let med = angles.get(angles.len() / 2).copied().unwrap_or(0.0);
            let ratio = angles.len() as f64 / inlier_count as f64;
            best = (ratio, angles.len(), med);
        }
    }
    best
}

fn solve_pure_rotation(
    followed: &Followed,
    fixed_fov: Option<f64>,
    gric_homography: f64,
    gric_essential: f64,
) -> RegimeSolve {
    let n = followed.frames;
    let (wf, hf) = (followed.width, followed.height);
    let (cx, cy) = (wf * 0.5, hf * 0.5);
    let max_shift = 0.45 * wf.max(hf);

    let mut step_homs = Vec::with_capacity(n.saturating_sub(1));
    for t in 0..(n.saturating_sub(1)) {
        let pairs = shared_pairs(followed, t, t + 1);
        let step = if pairs.len() >= 8 {
            let p0: Vec<[f64; 2]> = pairs.iter().map(|&(_, a, _)| a).collect();
            let p1: Vec<[f64; 2]> = pairs.iter().map(|&(_, _, b)| b).collect();
            fit_robustly(&p0, &p1, 2.0)
                .map(|(h, _)| h)
                .filter(|h| is_plausible_homography(h, wf, hf, max_shift))
                .unwrap_or(Homography::IDENTITY)
        } else {
            Homography::IDENTITY
        };
        step_homs.push(step);
    }

    // Build bounded-angle chained homographies for IAC focal self-calibration (stopping before the
    // 90° projective pole where `H[2][2] -> 0`).
    let mut iac_homs = vec![Homography::IDENTITY];
    let mut acc = Homography::IDENTITY;
    for step in &step_homs {
        let raw = product(&step.0, &acc.0);
        if raw[2][2] <= 0.35 {
            break;
        }
        acc = step.after(&acc);
        iac_homs.push(acc);
    }

    let fov_deg = fixed_fov
        .map(|v| v.clamp(15.0, 120.0))
        .unwrap_or_else(|| self_calibrate_fov_iac(&iac_homs, wf, hf));
    let f_px = focal_of_fov(hf, fov_deg);
    let k: Matrix = [[f_px, 0.0, cx], [0.0, f_px, cy], [0.0, 0.0, 1.0]];
    let k_inv: Matrix = [
        [1.0 / f_px, 0.0, -cx / f_px],
        [0.0, 1.0 / f_px, -cy / f_px],
        [0.0, 0.0, 1.0],
    ];

    // Compose step rotations directly on SO(3) so arbitrarily large (>= 90°, >= 180°, 360°+) pans
    // never hit the projective H[2][2] = 0 singularity or flip orientation sign.
    let mut rots = vec![IDENTITY; n];
    for (t, step) in step_homs.iter().enumerate() {
        let m = product(&k_inv, &product(&step.0, &k));
        let m = if determinant(&m) < 0.0 {
            scaled(&m, -1.0)
        } else {
            m
        };
        let r_step = nearest_rotation(&m);
        rots[t + 1] = product(&r_step, &rots[t]);
    }

    // 2 outer iterations of multi-frame SO(3) ray bundle adjustment (drift-free).
    let mut world_rays: Vec<Option<Vector>> = vec![None; followed.paths.len()];
    for _pass in 0..2 {
        for (tid, path) in followed.paths.iter().enumerate() {
            let mut sum = [0.0f64; 3];
            for (step, &uv) in path.at.iter().enumerate() {
                let frame_t = path.start + step;
                if frame_t >= n {
                    break;
                }
                let ray_c = unit([(uv[0] - cx) / f_px, (uv[1] - cy) / f_px, 1.0]);
                sum = add(sum, apply_back(&rots[frame_t], ray_c));
            }
            if length(sum) > 1e-6 {
                world_rays[tid] = Some(unit(sum));
            }
        }
        // Every frame is fitted, the first among them: the rays are the mean of what all the
        // frames saw, and a first frame held still while the others follow that mean is left
        // a step apart from them wherever the points do not quite fit a turn.
        for (t, rot) in rots.iter_mut().enumerate().take(n) {
            let mut rays_t = Vec::new();
            let mut obs_t = Vec::new();
            for (tid, path) in followed.paths.iter().enumerate() {
                let Some(ray_w) = world_rays[tid] else {
                    continue;
                };
                if let Some(step) = t.checked_sub(path.start)
                    && let Some(&uv) = path.at.get(step)
                {
                    rays_t.push(ray_w);
                    obs_t.push(uv);
                }
            }
            if rays_t.len() >= 6 {
                *rot = optimize_rotation_so3(rot, &rays_t, &obs_t, f_px, cx, cy);
            }
        }
    }

    // The world is the first frame's: what is left of its fit is taken out of every frame and
    // of the rays alike, which changes nothing any frame sees.
    let first = rots[0];
    for rot in &mut rots {
        *rot = product(rot, &transposed(&first));
    }
    for ray in world_rays.iter_mut().flatten() {
        *ray = apply(&first, *ray);
    }

    // Exact Gauge camera coordinates: frame-0 eye sits at z_world = -focal so z = 0 fills frame,
    // hence `z_param = (rest - focal) / height` (fixes non-40° FOV origin offset), with smooth
    // ±180° angle unwrapping via `nearest_turn`.
    let rest = focal_of_fov(hf, REST_FOV);
    let z_origin = (rest - f_px) / hf;
    let mut cameras = Vec::with_capacity(n);
    let mut last = [0.0, 0.0];
    for (t, rot) in rots.iter().enumerate() {
        let [pan, tilt, roll] = angles_of(rot);
        let (pan, roll) = (nearest_turn(pan, last[0]), nearest_turn(roll, last[1]));
        last = [pan, roll];
        cameras.push(SolvedCamera {
            frame: t,
            x: 0.0,
            y: 0.0,
            z: z_origin,
            pan,
            tilt,
            roll,
            fov: fov_deg,
        });
    }

    // Verify reprojection error directly through `gauge_geom::place::Camera::of`.
    let gauge_cams: Vec<GaugeCamera> = cameras
        .iter()
        .map(|c| {
            GaugeCamera::of(
                &Lens {
                    at: [c.x, c.y, c.z],
                    tilt: c.tilt,
                    pan: c.pan,
                    roll: c.roll,
                    fov: c.fov,
                },
                (wf, hf),
                None,
            )
        })
        .collect();
    let mut errs = Vec::new();
    let mut inlier_tracks = 0usize;
    for (tid, path) in followed.paths.iter().enumerate() {
        let Some(ray_w) = world_rays[tid] else {
            continue;
        };
        let mut tr_err = 0.0;
        let mut tr_cnt = 0usize;
        for (step, &uv) in path.at.iter().enumerate() {
            let t = path.start + step;
            if t >= n {
                break;
            }
            let cam = &gauge_cams[t];
            let pt_w = add(cam.eye, times(ray_w, 1000.0));
            let rel = minus(pt_w, cam.eye);
            let dz = dot(rel, cam.forward);
            if dz > 1e-4 {
                let pu = cam.center.0 + cam.focal * dot(rel, cam.right) / dz;
                let pv = cam.center.1 + cam.focal * dot(rel, cam.down) / dz;
                let e = (pu - uv[0]).hypot(pv - uv[1]);
                errs.push(e);
                tr_err += e;
                tr_cnt += 1;
            }
        }
        if tr_cnt > 0 && tr_err / tr_cnt as f64 <= 3.0 {
            inlier_tracks += 1;
        }
    }
    errs.sort_by(f64::total_cmp);
    let mean_err = if errs.is_empty() {
        0.0
    } else {
        errs.iter().sum::<f64>() / errs.len() as f64
    };
    let worst = errs
        .get((errs.len() * 19) / 20)
        .copied()
        .unwrap_or(mean_err);
    let agreeing = inlier_tracks as f64 / followed.paths.len().max(1) as f64;

    RegimeSolve {
        regime: CameraRegime::PureRotation,
        shot: SolvedShot {
            cameras,
            fov: fov_deg,
            zooms: false,
            zoom_or_push: false,
            lens_known: fixed_fov.is_some() || (fov_deg - REST_FOV).abs() > 0.5,
            points: Vec::new(),
            error: mean_err,
            worst,
            agreeing,
            width: wf,
            height: hf,
            ended_at: followed.ended_at,
        },
        tracked_points: followed.paths.len(),
        inlier_points: inlier_tracks,
        gric_homography,
        gric_essential,
    }
}

/// How far apart, as a share of the middle one, the singular values of a lens-free homography
/// must be for the camera to have moved: what a camera going a fiftieth of the way to the plane
/// gives, and many times what the noise of followed points does.
const MOVED_FROM: f64 = 0.02;
/// How far off the lens a person names may be, as a share of its focal length: a turn seen
/// through a lens taken for a quarter longer or shorter than it is must still read as a turn.
const LENS_OFF_BY: f64 = 0.25;
/// How many focal lengths are tried across that range.
const LENSES_TRIED: usize = 25;

/// Whether the homography `h` between two frames, seen through a lens of focal length about
/// `focal` around `(cx, cy)`, is of a camera that moved past a plane rather than one that only
/// turned.
///
/// Without the lens it is `R + t nᵀ / d` (the turn, the move, and the plane's normal and
/// distance), up to scale. Its middle singular value is that scale, and all three are equal
/// exactly when `t` is nothing (Faugeras and Lustman, 1988): their spread is the move as a
/// share of the plane's distance.
///
/// A turn through the wrong lens spreads them as well, the more the further it turns, so the
/// lens named is not taken at its word: the camera moved only if no lens within
/// [`LENS_OFF_BY`] of it makes the homography a turn. A move keeps its spread across those
/// lenses, where a turn loses it at its own.
fn moved_past_a_plane(h: &Homography, focal: f64, cx: f64, cy: f64) -> bool {
    let spread_through = |focal: f64| {
        let k: Matrix = [[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]];
        let k_inv: Matrix = [
            [1.0 / focal, 0.0, -cx / focal],
            [0.0, 1.0 / focal, -cy / focal],
            [0.0, 0.0, 1.0],
        ];
        let (_, mut values, _) = svd3(&product(&k_inv, &product(&h.0, &k)));
        values.sort_by(|a, b| b.total_cmp(a));
        let [most, middle, least] = values;
        if middle > 1e-12 {
            (most - least) / middle
        } else {
            0.0
        }
    };
    let (shortest, longest) = (1.0 - LENS_OFF_BY, 1.0 + LENS_OFF_BY);
    (0..LENSES_TRIED).all(|step| {
        let along = step as f64 / (LENSES_TRIED - 1) as f64;
        // Evenly by ratio, as a lens is off by a share of itself.
        let by = shortest * (longest / shortest).powf(along);
        spread_through(focal * by) > MOVED_FROM
    })
}

/// Solve camera motion with Torr's GRIC regime selection (`Static` / `PureRotation` / `ParallaxSe3`).
///
/// When `opts.allow_degenerate` is `false`, this behaves identically to [`super::solve`] (strict
/// 3D SfM that returns `Err(Unsolved::Still | OnlyTurns | TurnsAndZooms)` when translation parallax
/// is absent), while supporting `opts.exclude_bbox`. When `opts.allow_degenerate` is `true`,
/// static and pure-rotation shots return `Ok` with exact `gauge_geom::place::Camera::of` poses.
pub fn solve_with(
    count: usize,
    opts: SolveOptions,
    frame: impl FnMut(usize) -> Option<(usize, usize, Vec<u8>)>,
) -> Result<RegimeSolve, Unsolved> {
    if count < 3 {
        return Err(Unsolved::TooShort);
    }
    let followed = follow::follow_with(
        count,
        follow::FollowOptions {
            exclude_bbox: opts.exclude_bbox,
            wide_baseline: opts.allow_degenerate,
        },
        frame,
    );
    solve_followed_with(&followed, opts)
}

/// [`solve_with`], of what was followed already.
pub(super) fn solve_followed_with(
    followed: &Followed,
    opts: SolveOptions,
) -> Result<RegimeSolve, Unsolved> {
    if followed.frames < 3 {
        return Err(Unsolved::TooShort);
    }
    if !opts.allow_degenerate {
        let known = opts.fov.map(|fov| focal_of_fov(followed.height, fov));
        let solved = reconstruct::solve(followed, known)?;
        let shot = written(followed, &solved).ok_or(Unsolved::DoesNotFit)?;
        let tracked_points = followed.paths.len();
        let inlier_points = shot.points.len();
        return Ok(RegimeSolve {
            regime: CameraRegime::ParallaxSe3,
            shot,
            tracked_points,
            inlier_points,
            gric_homography: 0.0,
            gric_essential: 0.0,
        });
    }
    if followed.paths.len() < 12 {
        return Err(Unsolved::NoDetail);
    }

    let n = followed.frames;
    let (wf, hf) = (followed.width, followed.height);
    let (cx, cy) = (wf * 0.5, hf * 0.5);
    let init_fov = opts.fov.unwrap_or(REST_FOV).clamp(15.0, 120.0);

    // 1. Measure max median background displacement to detect Static / locked-off cameras.
    let mut max_med_disp = 0.0f64;
    let mut best_base_frame = n - 1;
    let mut best_base_score = -1.0f64;
    for t in 1..n {
        let pairs = shared_pairs(followed, 0, t);
        if pairs.len() < 12 {
            continue;
        }
        let mut disps: Vec<f64> = pairs
            .iter()
            .map(|&(_, a, b)| (b[0] - a[0]).hypot(b[1] - a[1]))
            .collect();
        disps.sort_by(f64::total_cmp);
        let med = disps[disps.len() / 2];
        max_med_disp = max_med_disp.max(med);
        if pairs.len() >= 20 {
            let score = med * (pairs.len() as f64).sqrt();
            if score > best_base_score {
                best_base_score = score;
                best_base_frame = t;
            }
        }
    }

    if max_med_disp < 1.25 {
        let f_px = focal_of_fov(hf, init_fov);
        let rest = focal_of_fov(hf, REST_FOV);
        let z_origin = (rest - f_px) / hf;
        let cameras: Vec<SolvedCamera> = (0..n)
            .map(|t| SolvedCamera {
                frame: t,
                x: 0.0,
                y: 0.0,
                z: z_origin,
                pan: 0.0,
                tilt: 0.0,
                roll: 0.0,
                fov: init_fov,
            })
            .collect();
        let mut errs = Vec::new();
        for path in &followed.paths {
            let p0 = path.at[0];
            for &pt in path.at.iter().skip(1) {
                errs.push((pt[0] - p0[0]).hypot(pt[1] - p0[1]));
            }
        }
        errs.sort_by(f64::total_cmp);
        let mean_err = if errs.is_empty() {
            0.0
        } else {
            errs.iter().sum::<f64>() / errs.len() as f64
        };
        let worst = errs.get((errs.len() * 19) / 20).copied().unwrap_or(0.0);
        return Ok(RegimeSolve {
            regime: CameraRegime::Static,
            shot: SolvedShot {
                cameras,
                fov: init_fov,
                zooms: false,
                zoom_or_push: false,
                lens_known: opts.fov.is_some(),
                points: Vec::new(),
                error: mean_err,
                worst,
                agreeing: 1.0,
                width: wf,
                height: hf,
                ended_at: followed.ended_at,
            },
            tracked_points: followed.paths.len(),
            inlier_points: followed.paths.len(),
            gric_homography: 0.0,
            gric_essential: 0.0,
        });
    }

    // 2. Torr's GRIC model selection between planar Homography H (d=2, k=8) and Essential E (d=3, k=5).
    let base_pairs = shared_pairs(followed, 0, best_base_frame);
    let p0_base: Vec<[f64; 2]> = base_pairs.iter().map(|&(_, a, _)| a).collect();
    let pb_base: Vec<[f64; 2]> = base_pairs.iter().map(|&(_, _, b)| b).collect();
    let f_init = focal_of_fov(hf, init_fov);

    let mut flat_and_moved = false;
    let (gric_h, p75_h_err) = if let Some((h_mat, _)) = fit_robustly(&p0_base, &pb_base, 2.0) {
        if let Some(fov) = opts.fov {
            flat_and_moved = moved_past_a_plane(&h_mat, focal_of_fov(hf, fov), cx, cy);
        }
        let h_inv = h_mat.inverse();
        let mut errs: Vec<f64> = p0_base
            .iter()
            .zip(&pb_base)
            .map(|(&a, &b)| homography_sym_error_px(&h_mat, h_inv.as_ref(), a, b))
            .collect();
        let gric = compute_gric(&errs, 2.0, 8.0);
        errs.sort_by(f64::total_cmp);
        let p75 = errs.get((errs.len() * 3) / 4).copied().unwrap_or(100.0);
        (gric, p75)
    } else {
        (f64::INFINITY, 100.0)
    };

    let norm0: Vec<[f64; 2]> = p0_base
        .iter()
        .map(|p| [(p[0] - cx) / f_init, (p[1] - cy) / f_init])
        .collect();
    let normb: Vec<[f64; 2]> = pb_base
        .iter()
        .map(|p| [(p[0] - cx) / f_init, (p[1] - cy) / f_init])
        .collect();
    let (gric_e, parallax_ok) = if let Some((e_mat, inliers)) =
        views::essential_robustly(&norm0, &normb, 2.5 / f_init, 300, 0x5EED_E55E)
    {
        let errs: Vec<f64> = norm0
            .iter()
            .zip(&normb)
            .map(|(&a, &b)| views::off_essential(&e_mat, a, b).sqrt() * f_init)
            .collect();
        let gric = compute_gric(&errs, 3.0, 5.0);
        let (cheirality_ratio, n_pts, med_parallax_deg) =
            check_essential_parallax(&e_mat, &norm0, &normb, &inliers);
        let ok = cheirality_ratio >= 0.65 && n_pts >= 14 && med_parallax_deg >= 1.2;
        (gric, ok)
    } else {
        (f64::INFINITY, false)
    };

    // A flat scene fits a homography however the camera went, so the homography winning does
    // not say the camera only turned: with the lens known, the homography itself says which.
    let prefer_parallax = (gric_e < gric_h && p75_h_err > 1.8 && parallax_ok) || flat_and_moved;

    // 3A. ParallaxSe3: delegate directly to `reconstruct::solve` + `written` (which uses exact
    //     SO(3) left Jacobian V(w) `adjust::se3_left_update`, Huber-IRLS LM BA, exact non-40°
    //     Z origin `(eye[2] + rest) / height`, and ±180° `nearest_turn` unwrapping).
    if prefer_parallax {
        let known = opts.fov.map(|fov| focal_of_fov(hf, fov));
        if let Ok(solved) = reconstruct::solve(followed, known)
            && let Some(shot) = written(followed, &solved)
            && shot.cameras.len() >= 3
            && shot.error < 4.0
        {
            let inlier_points = shot.points.len().max(1);
            return Ok(RegimeSolve {
                regime: CameraRegime::ParallaxSe3,
                shot,
                tracked_points: followed.paths.len(),
                inlier_points,
                gric_homography: gric_h,
                gric_essential: gric_e,
            });
        }
    }

    // 3B. PureRotation: chained homographies + IAC FOV self-calibration + SO(3) ray BA.
    Ok(solve_pure_rotation(followed, opts.fov, gric_h, gric_e))
}
