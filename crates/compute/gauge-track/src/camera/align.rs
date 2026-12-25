//! Cross-shot $\mathrm{Sim}(3)$ alignment and visual relocalization.
//!
//! Monocular structure-from-motion reconstructs each shot up to an unknown 7-DoF similarity
//! transform $S = (s, R, t) \in \mathrm{Sim}(3)$ in Gauge's isotropic frame-height world space
//! `(x * aspect, y, z)`. This module provides:
//! - [`align_correspondences_sim3_ransac`]: deterministic minimal 3-point Umeyama RANSAC with
//!   MSAC scoring, scale-collapse rejection, and iterative inlier least-squares refinement.
//! - [`align_shots_by_frames`]: visual feature matching (pyramidal KLT + wide-baseline ZNCC
//!   mutual nearest neighbors) with 2D epipolar/homography gating, 3D $\mathrm{Sim}(3)$ RANSAC,
//!   and strict cross-shot 2D reprojection + photometric verification.
//! - [`apply_sim3_to_shot`]: exact projection-invariant $\mathrm{Sim}(3)$ transformation of all
//!   solved cameras and 3D points into a shared reference world.

use super::gric::is_plausible_homography;
use super::math::{self, Vector};
use super::views;
use super::{camera_to_lens, focal_of_fov, nearest_turn, SolvedCamera, SolvedPoint, SolvedShot};
use crate::planar::{corners_inside, fit_robustly};
use crate::pyramid;
use gauge_geom::lie::{Se3, Sim3};
use gauge_raster::klt::{track, LkOpts};
use gauge_raster::plane::Plane;
use std::collections::HashMap;

/// A decoded RGBA8 video frame `(width, height, rgba)` matching [`super::cuts`] and [`super::solve`].
pub type Frame = (usize, usize, Vec<u8>);

/// Recovered 7-DoF $\mathrm{Sim}(3)$ alignment mapping a query shot into a reference shot's
/// isotropic frame-height world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShotAlignment {
    /// Similarity transform `p_ref ≈ sim3.apply_point(p_query)` in frame-height space `(aspect, 1.0)`.
    pub sim3: Sim3,
    /// Number of verified 3D inlier correspondences supporting `sim3`.
    pub inliers: usize,
    /// Root-mean-square 3D residual of the inliers in reference frame-height units.
    pub rmse: f64,
}

const MIN_VALID_SCALE: f64 = 1e-6;
const MAX_VALID_SCALE: f64 = 1e6;

/// Deterministic xorshift64 PRNG for repeatable RANSAC draws.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self((seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9) | 1)
    }

    #[inline]
    fn below(&mut self, n: usize) -> usize {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x % n.max(1) as u64) as usize
    }

    fn distinct_triple(&mut self, n: usize) -> Option<[usize; 3]> {
        if n < 3 {
            return None;
        }
        let i0 = self.below(n);
        let mut i1 = self.below(n);
        let mut guard = 0;
        while i1 == i0 && guard < 128 {
            i1 = self.below(n);
            guard += 1;
        }
        if i1 == i0 {
            return None;
        }
        let mut i2 = self.below(n);
        guard = 0;
        while (i2 == i0 || i2 == i1) && guard < 128 {
            i2 = self.below(n);
            guard += 1;
        }
        if i2 == i0 || i2 == i1 {
            return None;
        }
        Some([i0, i1, i2])
    }
}

#[inline]
fn dist_sq(a: Vector, b: Vector) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn all_finite(v: Vector) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

/// Reject degenerate or nearly collinear 3-point triangles before invoking Umeyama SVD.
fn triangle_well_conditioned(a: Vector, b: Vector, c: Vector) -> bool {
    let ab = math::minus(b, a);
    let ac = math::minus(c, a);
    let e2 = math::dot(ab, ab).max(math::dot(ac, ac));
    if !e2.is_finite() || e2 <= 1e-20 {
        return false;
    }
    let area2 = math::cross(ab, ac);
    math::dot(area2, area2) > 1e-16 * e2 * e2
}

/// Guard against scale-collapse fits (`s -> 0`) that crush the entire source cloud into one
/// tolerance ball around a destination cluster.
fn inlier_spread_ok(sim: &Sim3, src: &[Vector], inlier_idx: &[usize], inlier_tol: f64) -> bool {
    if inlier_idx.len() < 3
        || !sim.scale.is_finite()
        || !(MIN_VALID_SCALE..=MAX_VALID_SCALE).contains(&sim.scale)
    {
        return false;
    }
    let inv_k = 1.0 / inlier_idx.len() as f64;
    let mut mu = [0.0; 3];
    for &idx in inlier_idx {
        let p = src[idx];
        mu[0] += p[0];
        mu[1] += p[1];
        mu[2] += p[2];
    }
    mu = math::times(mu, inv_k);
    let mut var = 0.0;
    for &idx in inlier_idx {
        var += dist_sq(src[idx], mu);
    }
    let rms = (var * inv_k).sqrt();
    rms.is_finite() && rms > 1e-9 && sim.scale * rms > 2.0 * inlier_tol
}

fn evaluate_sim3(sim: &Sim3, src: &[Vector], dst: &[Vector], tol2: f64) -> (usize, f64) {
    let mut inliers = 0usize;
    let mut msac = 0.0f64;
    for (&p, &q) in src.iter().zip(dst) {
        let d2 = dist_sq(sim.apply_point(p), q);
        if d2 <= tol2 {
            inliers += 1;
            msac += d2;
        } else {
            msac += tol2;
        }
    }
    (inliers, msac)
}

/// Deterministic RANSAC over minimal 3-point triples calling [`Sim3::align_points`], with MSAC
/// scoring, scale-collapse rejection, and iterative least-squares refinement on all inliers.
///
/// Maps `src_pts -> dst_pts` such that `dst_pts[i] ≈ sim3.apply_point(src_pts[i])`.
/// Returns `None` on mismatched/degenerate/collinear inputs, insufficient consensus, or
/// non-positive / collapsed scale fits.
pub fn align_correspondences_sim3_ransac(
    src_pts: &[[f64; 3]],
    dst_pts: &[[f64; 3]],
    inlier_tol: f64,
    seed: u64,
) -> Option<ShotAlignment> {
    if src_pts.len() != dst_pts.len()
        || src_pts.len() < 4
        || !inlier_tol.is_finite()
        || inlier_tol <= 0.0
    {
        return None;
    }

    let mut src = Vec::with_capacity(src_pts.len());
    let mut dst = Vec::with_capacity(dst_pts.len());
    for (&p, &q) in src_pts.iter().zip(dst_pts) {
        if all_finite(p) && all_finite(q) {
            src.push(p);
            dst.push(q);
        }
    }
    let n = src.len();
    if n < 4 {
        return None;
    }

    let tol2 = inlier_tol * inlier_tol;
    let min_inliers = if n <= 6 {
        4
    } else if n <= 9 {
        5
    } else {
        6.max((n * 3 / 10).min(12))
    };

    let mut best: Option<(Sim3, usize, f64)> = None;
    let mut scratch_inliers = Vec::with_capacity(n);

    let mut consider_triple = |i0: usize, i1: usize, i2: usize| -> Option<usize> {
        let sp = [src[i0], src[i1], src[i2]];
        let dp = [dst[i0], dst[i1], dst[i2]];
        if !triangle_well_conditioned(sp[0], sp[1], sp[2])
            || !triangle_well_conditioned(dp[0], dp[1], dp[2])
        {
            return None;
        }
        let sim = Sim3::align_points(&sp, &dp)?;
        if !sim.scale.is_finite() || !(MIN_VALID_SCALE..=MAX_VALID_SCALE).contains(&sim.scale) {
            return None;
        }
        // Minimal 3-point Sim(3) already has 2 redundant triangle-shape degrees of freedom:
        // reject immediately if the sampled triple does not fit itself within `inlier_tol`.
        for k in 0..3 {
            if dist_sq(sim.apply_point(sp[k]), dp[k]) > tol2 {
                return None;
            }
        }
        let (inliers, msac) = evaluate_sim3(&sim, &src, &dst, tol2);
        if inliers < min_inliers {
            return None;
        }
        let better = best.as_ref().is_none_or(|&(_, b_in, b_msac)| {
            msac < b_msac - 1e-15 || ((msac - b_msac).abs() <= 1e-15 && inliers > b_in)
        });
        if !better {
            return None;
        }
        scratch_inliers.clear();
        for i in 0..n {
            if dist_sq(sim.apply_point(src[i]), dst[i]) <= tol2 {
                scratch_inliers.push(i);
            }
        }
        if !inlier_spread_ok(&sim, &src, &scratch_inliers, inlier_tol) {
            return None;
        }
        best = Some((sim, inliers, msac));
        Some(inliers)
    };

    if n <= 12 {
        // Exact deterministic enumeration of all C(n, 3) <= 220 triples.
        for i0 in 0..n {
            for i1 in (i0 + 1)..n {
                for i2 in (i1 + 1)..n {
                    let _ = consider_triple(i0, i1, i2);
                }
            }
        }
    } else {
        let mut rng = Rng::new(seed);
        const MAX_TRIALS: usize = 1500;
        const MIN_TRIALS: usize = 64;
        let mut limit = MAX_TRIALS;
        let mut trial = 0usize;
        while trial < limit {
            trial += 1;
            let Some([i0, i1, i2]) = rng.distinct_triple(n) else {
                break;
            };
            if let Some(inliers) = consider_triple(i0, i1, i2) {
                let p = inliers as f64 / n as f64;
                let p3 = p * p * p;
                if p3 > 1e-9 {
                    let need = (0.001_f64.ln() / (1.0 - p3).max(1e-12).ln()).ceil();
                    if need.is_finite() {
                        limit = limit.min((need as usize).max(MIN_TRIALS));
                    }
                }
            }
        }
    }

    let (mut sim, mut best_inliers, mut best_msac) = best?;

    // Iterative least-squares refinement over all inliers.
    let mut prev_mask = vec![false; n];
    for _ in 0..4 {
        let mut in_src = Vec::with_capacity(n);
        let mut in_dst = Vec::with_capacity(n);
        let mut mask = vec![false; n];
        for i in 0..n {
            if dist_sq(sim.apply_point(src[i]), dst[i]) <= tol2 {
                mask[i] = true;
                in_src.push(src[i]);
                in_dst.push(dst[i]);
            }
        }
        if in_src.len() < min_inliers || mask == prev_mask {
            break;
        }
        prev_mask = mask;
        let Some(cand) = Sim3::align_points(&in_src, &in_dst) else {
            break;
        };
        if !cand.scale.is_finite() || !(MIN_VALID_SCALE..=MAX_VALID_SCALE).contains(&cand.scale) {
            break;
        }
        let (cand_inliers, cand_msac) = evaluate_sim3(&cand, &src, &dst, tol2);
        if cand_inliers < min_inliers {
            break;
        }
        scratch_inliers.clear();
        for i in 0..n {
            if dist_sq(cand.apply_point(src[i]), dst[i]) <= tol2 {
                scratch_inliers.push(i);
            }
        }
        if !inlier_spread_ok(&cand, &src, &scratch_inliers, inlier_tol) {
            break;
        }
        if cand_msac <= best_msac + 1e-15
            && (cand_msac < best_msac - 1e-15 || cand_inliers >= best_inliers)
        {
            sim = cand;
            best_inliers = cand_inliers;
            best_msac = cand_msac;
        } else {
            break;
        }
    }

    // Final verification and exact inlier RMSE.
    scratch_inliers.clear();
    let mut se = 0.0f64;
    for i in 0..n {
        let d2 = dist_sq(sim.apply_point(src[i]), dst[i]);
        if d2 <= tol2 {
            scratch_inliers.push(i);
            se += d2;
        }
    }
    if scratch_inliers.len() < min_inliers
        || !inlier_spread_ok(&sim, &src, &scratch_inliers, inlier_tol)
    {
        return None;
    }
    let rmse = (se / scratch_inliers.len() as f64).sqrt();
    if !rmse.is_finite() || rmse > inlier_tol {
        return None;
    }

    Some(ShotAlignment {
        sim3: sim,
        inliers: scratch_inliers.len(),
        rmse,
    })
}

/// Apply a 3D similarity transform `sim` (defined in isotropic frame-height space `(aspect, 1.0)`)
/// to every camera pose and 3D [`SolvedPoint`] in `shot`, preserving exact pinhole projection
/// invariance (`shows_at(T', p') == shows_at(T, p)`).
pub fn apply_sim3_to_shot(shot: &SolvedShot, sim: &Sim3, aspect: f64) -> SolvedShot {
    let aspect = if aspect.is_finite() && aspect > 1e-9 {
        aspect
    } else {
        (shot.width / shot.height.max(1e-9)).max(1e-9)
    };
    let sim = Sim3::new(sim.scale, sim.rot.normalized(), sim.trans);

    let mut cameras = Vec::with_capacity(shot.cameras.len());
    let mut last_angles: Option<[f64; 2]> = None;
    for cam in &shot.cameras {
        let pose = Se3::from_lens(&camera_to_lens(cam), (aspect, 1.0));
        // S * (1, R_wc, t_wc) = (s, R_s R_wc, s R_s t_wc + t_s); dropping scale keeps the camera
        // basis orthonormal while moving the optical center with the scaled world.
        let moved = sim.compose(&Sim3::from_se3(&pose)).to_se3();
        let lens = moved.to_lens((aspect, 1.0), cam.fov);
        let (pan, roll) = match last_angles {
            Some([last_pan, last_roll]) => (
                nearest_turn(lens.pan, last_pan),
                nearest_turn(lens.roll, last_roll),
            ),
            None => (lens.pan, lens.roll),
        };
        last_angles = Some([pan, roll]);
        cameras.push(SolvedCamera {
            frame: cam.frame,
            x: lens.at[0],
            y: lens.at[1],
            z: lens.at[2],
            pan,
            tilt: lens.tilt,
            roll,
            fov: cam.fov,
        });
    }

    let points = shot
        .points
        .iter()
        .map(|pt| {
            let p_iso = [pt.x * aspect, pt.y, pt.z];
            let q_iso = sim.apply_point(p_iso);
            SolvedPoint {
                x: q_iso[0] / aspect,
                y: q_iso[1],
                z: q_iso[2],
                frame: pt.frame,
                seen_at: pt.seen_at,
                last_frame: pt.last_frame,
            }
        })
        .collect();

    SolvedShot {
        cameras,
        points,
        ..shot.clone()
    }
}

struct Projected3d {
    uv: [f64; 2],
    p3d: Vector,
    depth: f64,
}

fn project_shot_points(
    shot: &SolvedShot,
    cam: &SolvedCamera,
    frame_w: usize,
    frame_h: usize,
    aspect: f64,
    margin: f64,
) -> Vec<Projected3d> {
    let wf = frame_w as f64;
    let hf = frame_h as f64;
    let sx = wf / shot.width;
    let sy = hf / shot.height;
    let cam_se3 = Se3::from_lens(&camera_to_lens(cam), (aspect, 1.0));
    let cam_inv = cam_se3.inverse();
    let mut out = Vec::with_capacity(shot.points.len());
    for pt in &shot.points {
        let Some(uv_shot) = shot.shows_at(cam, pt) else {
            continue;
        };
        let uv = [uv_shot[0] * sx, uv_shot[1] * sy];
        if uv[0] < margin || uv[0] > wf - margin || uv[1] < margin || uv[1] > hf - margin {
            continue;
        }
        let p3d = [pt.x * aspect, pt.y, pt.z];
        let depth = cam_inv.apply_point(p3d)[2];
        if depth > 1e-4 && depth.is_finite() {
            out.push(Projected3d { uv, p3d, depth });
        }
    }
    out
}

/// Extract a zero-mean unit-L2 grayscale patch around `center`; returns `None` for flat patches.
fn normalized_patch(plane: &Plane, center: [f64; 2], radius: isize) -> Option<Vec<f32>> {
    let side = (2 * radius + 1) as usize;
    let len = side * side;
    let mut vals = Vec::with_capacity(len);
    let mut sample = [0.0f32];
    let mut sum = 0.0f64;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            plane.sample(center[0] + dx as f64, center[1] + dy as f64, &mut sample);
            vals.push(sample[0]);
            sum += f64::from(sample[0]);
        }
    }
    let mean = sum / len as f64;
    let mut norm2 = 0.0f64;
    for v in &mut vals {
        let d = f64::from(*v) - mean;
        norm2 += d * d;
        *v = d as f32;
    }
    let min_std = 0.012;
    if !norm2.is_finite() || norm2 < min_std * min_std * len as f64 {
        return None;
    }
    let inv = (1.0 / norm2.sqrt()) as f32;
    for v in &mut vals {
        *v *= inv;
    }
    Some(vals)
}

#[inline]
fn patch_zncc(a: &[f32], b: &[f32]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum();
    sum.clamp(-1.0, 1.0)
}

/// Zero-mean normalized cross-correlation between two frames around `(uv_a, uv_b)`.
fn zncc_at(plane_a: &Plane, uv_a: [f64; 2], plane_b: &Plane, uv_b: [f64; 2], radius: isize) -> f64 {
    match (
        normalized_patch(plane_a, uv_a, radius),
        normalized_patch(plane_b, uv_b, radius),
    ) {
        (Some(pa), Some(pb)) => patch_zncc(&pa, &pb),
        _ => -1.0,
    }
}

/// Mean per-channel RGB L1 difference in `[0, 1]` over a `(2r+1)^2` patch around `(uv_a, uv_b)`.
fn rgb_patch_mad(
    (wa, ha, rgba_a): &Frame,
    uv_a: [f64; 2],
    (wb, hb, rgba_b): &Frame,
    uv_b: [f64; 2],
    radius: isize,
) -> f64 {
    let ax0 = uv_a[0].round() as isize;
    let ay0 = uv_a[1].round() as isize;
    let bx0 = uv_b[0].round() as isize;
    let by0 = uv_b[1].round() as isize;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for dy in -radius..=radius {
        let ay = ay0 + dy;
        let by = by0 + dy;
        if ay < 0 || ay >= *ha as isize || by < 0 || by >= *hb as isize {
            continue;
        }
        for dx in -radius..=radius {
            let ax = ax0 + dx;
            let bx = bx0 + dx;
            if ax < 0 || ax >= *wa as isize || bx < 0 || bx >= *wb as isize {
                continue;
            }
            let oa = (ay as usize * wa + ax as usize) * 4;
            let ob = (by as usize * wb + bx as usize) * 4;
            let dr = (f64::from(rgba_a[oa]) - f64::from(rgba_b[ob])).abs();
            let dg = (f64::from(rgba_a[oa + 1]) - f64::from(rgba_b[ob + 1])).abs();
            let db = (f64::from(rgba_a[oa + 2]) - f64::from(rgba_b[ob + 2])).abs();
            sum += (dr + dg + db) / (3.0 * 255.0);
            count += 1;
        }
    }
    if count == 0 {
        1.0
    } else {
        sum / count as f64
    }
}

fn nearest_projected(points: &[Projected3d], uv: [f64; 2], max_radius: f64) -> Option<usize> {
    let max_r2 = max_radius * max_radius;
    let mut best: Option<(usize, f64)> = None;
    for (idx, pt) in points.iter().enumerate() {
        let dx = pt.uv[0] - uv[0];
        let dy = pt.uv[1] - uv[1];
        let d2 = dx * dx + dy * dy;
        if d2 <= max_r2 && best.is_none_or(|(_, bd2)| d2 < bd2) {
            best = Some((idx, d2));
        }
    }
    best.map(|(idx, _)| idx)
}

#[derive(Clone, Copy)]
struct CandidateMatch {
    q_idx: usize,
    r_idx: usize,
    uv_q: [f64; 2],
    uv_r_tracked: [f64; 2],
    ncc: f64,
}

fn insert_candidate(dedup: &mut HashMap<(usize, usize), CandidateMatch>, cand: CandidateMatch) {
    dedup
        .entry((cand.q_idx, cand.r_idx))
        .and_modify(|existing| {
            if cand.ncc > existing.ncc {
                *existing = cand;
            }
        })
        .or_insert(cand);
}

/// Align `query_shot` into `ref_shot`'s world coordinate frame by visually matching `query_frame`
/// against `ref_frame`, associating matched 2D features with projected 3D [`SolvedPoint`]s, fitting
/// a 7-DoF $\mathrm{Sim}(3)$ transform via [`align_correspondences_sim3_ransac`], and strictly
/// verifying cross-shot 2D reprojection and photometric consistency.
///
/// The returned [`ShotAlignment::sim3`] maps `query_shot` isotropic 3D coordinates into `ref_shot`
/// isotropic 3D coordinates (ready to pass directly to [`apply_sim3_to_shot`]). Genuinely
/// different scenes or weakly overlapping views cleanly return `None`.
pub fn align_shots_by_frames(
    ref_frame: &Frame,
    ref_shot: &SolvedShot,
    ref_frame_idx: usize,
    query_frame: &Frame,
    query_shot: &SolvedShot,
    query_frame_idx: usize,
) -> Option<ShotAlignment> {
    let (rw, rh, ref_rgba) = ref_frame;
    let (qw, qh, query_rgba) = query_frame;
    if *rw < 24
        || *rh < 24
        || *qw < 24
        || *qh < 24
        || ref_rgba.len() < rw * rh * 4
        || query_rgba.len() < qw * qh * 4
    {
        return None;
    }
    if ref_shot.width <= 1.0
        || ref_shot.height <= 1.0
        || query_shot.width <= 1.0
        || query_shot.height <= 1.0
        || ref_shot.points.len() < 4
        || query_shot.points.len() < 4
    {
        return None;
    }

    let ref_cam = ref_shot.cameras.iter().find(|c| c.frame == ref_frame_idx)?;
    let query_cam = query_shot
        .cameras
        .iter()
        .find(|c| c.frame == query_frame_idx)?;

    let ref_aspect = ref_shot.width / ref_shot.height;
    let query_aspect = query_shot.width / query_shot.height;
    let margin = 7.0;

    let ref_proj = project_shot_points(ref_shot, ref_cam, *rw, *rh, ref_aspect, margin);
    let query_proj = project_shot_points(query_shot, query_cam, *qw, *qh, query_aspect, margin);
    if ref_proj.len() < 5 || query_proj.len() < 5 {
        return None;
    }

    let pyr_r = pyramid(*rw, *rh, ref_rgba);
    let pyr_q = pyramid(*qw, *qh, query_rgba);
    let plane_r0 = pyr_r.levels.first()?;
    let plane_q0 = pyr_q.levels.first()?;

    let min_dim = (*rw.min(rh).min(qw).min(qh)) as f64;
    let assoc_radius = (min_dim * 0.025).clamp(4.0, 8.0);
    let same_dims = *rw == *qw && *rh == *qh;

    let mut dedup: HashMap<(usize, usize), CandidateMatch> = HashMap::new();

    let lk_opts = LkOpts {
        radius: 5,
        iterations: 20,
        epsilon: 0.005,
        min_eigen: 1e-4,
        fb_max: 1.5,
    };

    // 1. Direct pyramidal KLT from projected query 3D points into ref_frame.
    if same_dims {
        let q_uvs: Vec<[f64; 2]> = query_proj.iter().map(|p| p.uv).collect();
        let tracked = track(&pyr_q, &pyr_r, &q_uvs, None, &lk_opts);
        for (q_idx, found) in tracked.into_iter().enumerate() {
            let Some(uv_r) = found else {
                continue;
            };
            let uv_q = query_proj[q_idx].uv;
            let ncc = zncc_at(plane_q0, uv_q, plane_r0, uv_r, 6);
            if ncc < 0.72 {
                continue;
            }
            if let Some(r_idx) = nearest_projected(&ref_proj, uv_r, assoc_radius) {
                insert_candidate(
                    &mut dedup,
                    CandidateMatch {
                        q_idx,
                        r_idx,
                        uv_q,
                        uv_r_tracked: uv_r,
                        ncc,
                    },
                );
            }
        }

        // 2. Fresh Shi-Tomasi corners tracked via KLT and associated to nearest 3D points.
        let wf = *qw as f64;
        let hf = *qh as f64;
        let region = [
            [margin, margin],
            [wf - margin, margin],
            [wf - margin, hf - margin],
            [margin, hf - margin],
        ];
        let corners = corners_inside(plane_q0, &region, 200);
        if !corners.is_empty() {
            let tracked_c = track(&pyr_q, &pyr_r, &corners, None, &lk_opts);
            for (&c_q, found) in corners.iter().zip(tracked_c) {
                let Some(c_r) = found else {
                    continue;
                };
                let ncc = zncc_at(plane_q0, c_q, plane_r0, c_r, 6);
                if ncc < 0.72 {
                    continue;
                }
                if let (Some(q_idx), Some(r_idx)) = (
                    nearest_projected(&query_proj, c_q, assoc_radius),
                    nearest_projected(&ref_proj, c_r, assoc_radius),
                ) {
                    insert_candidate(
                        &mut dedup,
                        CandidateMatch {
                            q_idx,
                            r_idx,
                            uv_q: query_proj[q_idx].uv,
                            uv_r_tracked: c_r,
                            ncc,
                        },
                    );
                }
            }
        }
    }

    // 3. Wide-baseline ZNCC mutual-nearest-neighbor patch matching between projected 3D points
    //    (recovers correspondences when camera displacement exceeds KLT's zero-guess basin).
    {
        let (desc_plane_q, desc_plane_r, scale_div, desc_rad) =
            if pyr_q.levels.len() >= 2 && pyr_r.levels.len() >= 2 {
                (&pyr_q.levels[1], &pyr_r.levels[1], 2.0, 5isize)
            } else {
                (plane_q0, plane_r0, 1.0, 6isize)
            };
        let q_step = (query_proj.len() / 240).max(1);
        let r_step = (ref_proj.len() / 240).max(1);
        let q_descs: Vec<(usize, Vec<f32>)> = query_proj
            .iter()
            .enumerate()
            .step_by(q_step)
            .filter_map(|(i, p)| {
                normalized_patch(
                    desc_plane_q,
                    [p.uv[0] / scale_div, p.uv[1] / scale_div],
                    desc_rad,
                )
                .map(|d| (i, d))
            })
            .collect();
        let r_descs: Vec<(usize, Vec<f32>)> = ref_proj
            .iter()
            .enumerate()
            .step_by(r_step)
            .filter_map(|(j, p)| {
                normalized_patch(
                    desc_plane_r,
                    [p.uv[0] / scale_div, p.uv[1] / scale_div],
                    desc_rad,
                )
                .map(|d| (j, d))
            })
            .collect();

        if !q_descs.is_empty() && !r_descs.is_empty() {
            let mut best_for_q = vec![(usize::MAX, -2.0f64, -2.0f64); q_descs.len()];
            let mut best_for_r = vec![(usize::MAX, -2.0f64); r_descs.len()];
            for (qi, (_, qd)) in q_descs.iter().enumerate() {
                let (mut best_j, mut best_s, mut second_s) = (usize::MAX, -2.0, -2.0);
                for (ri, (_, rd)) in r_descs.iter().enumerate() {
                    let s = patch_zncc(qd, rd);
                    if s > best_s {
                        second_s = best_s;
                        best_s = s;
                        best_j = ri;
                    } else if s > second_s {
                        second_s = s;
                    }
                    if s > best_for_r[ri].1 {
                        best_for_r[ri] = (qi, s);
                    }
                }
                best_for_q[qi] = (best_j, best_s, second_s);
            }

            let mut mnn_pairs = Vec::new();
            for (qi, &(ri, best_s, second_s)) in best_for_q.iter().enumerate() {
                if ri == usize::MAX
                    || best_for_r[ri].0 != qi
                    || best_s < 0.76
                    || best_s - second_s < 0.03
                {
                    continue;
                }
                let q_idx = q_descs[qi].0;
                let r_idx = r_descs[ri].0;
                if dedup.contains_key(&(q_idx, r_idx)) {
                    continue;
                }
                mnn_pairs.push((q_idx, r_idx));
            }

            if !mnn_pairs.is_empty() {
                if same_dims {
                    let starts: Vec<[f64; 2]> =
                        mnn_pairs.iter().map(|&(qi, _)| query_proj[qi].uv).collect();
                    let guesses: Vec<[f64; 2]> = mnn_pairs
                        .iter()
                        .map(|&(qi, ri)| {
                            [
                                ref_proj[ri].uv[0] - query_proj[qi].uv[0],
                                ref_proj[ri].uv[1] - query_proj[qi].uv[1],
                            ]
                        })
                        .collect();
                    let refined = track(&pyr_q, &pyr_r, &starts, Some(&guesses), &lk_opts);
                    for (&(q_idx, r_idx), found) in mnn_pairs.iter().zip(refined) {
                        let uv_q = query_proj[q_idx].uv;
                        let uv_r = ref_proj[r_idx].uv;
                        if let Some(uv_ref) = found {
                            let off = (uv_ref[0] - uv_r[0]).hypot(uv_ref[1] - uv_r[1]);
                            let ncc = zncc_at(plane_q0, uv_q, plane_r0, uv_ref, 6);
                            if off <= assoc_radius && ncc >= 0.72 {
                                insert_candidate(
                                    &mut dedup,
                                    CandidateMatch {
                                        q_idx,
                                        r_idx,
                                        uv_q,
                                        uv_r_tracked: uv_ref,
                                        ncc,
                                    },
                                );
                                continue;
                            }
                        }
                        let ncc0 = zncc_at(plane_q0, uv_q, plane_r0, uv_r, 6);
                        if ncc0 >= 0.78 {
                            insert_candidate(
                                &mut dedup,
                                CandidateMatch {
                                    q_idx,
                                    r_idx,
                                    uv_q,
                                    uv_r_tracked: uv_r,
                                    ncc: ncc0,
                                },
                            );
                        }
                    }
                } else {
                    for (q_idx, r_idx) in mnn_pairs {
                        let uv_q = query_proj[q_idx].uv;
                        let uv_r = ref_proj[r_idx].uv;
                        let ncc0 = zncc_at(plane_q0, uv_q, plane_r0, uv_r, 6);
                        if ncc0 >= 0.78 {
                            insert_candidate(
                                &mut dedup,
                                CandidateMatch {
                                    q_idx,
                                    r_idx,
                                    uv_q,
                                    uv_r_tracked: uv_r,
                                    ncc: ncc0,
                                },
                            );
                        }
                    }
                }
            }
        }
    }

    // Sort deterministically so RANSAC and downstream ordering never depend on HashMap iteration.
    let mut candidates: Vec<CandidateMatch> = dedup.into_values().collect();
    candidates.sort_by_key(|c| (c.q_idx, c.r_idx));
    if candidates.len() < 5 {
        return None;
    }

    // 4. 2D geometric pre-filter: choose the better of Essential matrix (3D parallax) or plausible
    //    Homography (planar / near-planar scenes) to discard geometrically inconsistent matches.
    if candidates.len() >= 8 {
        let fq = focal_of_fov(*qh as f64, query_cam.fov);
        let fr = focal_of_fov(*rh as f64, ref_cam.fov);
        let (cqx, cqy) = (*qw as f64 * 0.5, *qh as f64 * 0.5);
        let (crx, cry) = (*rw as f64 * 0.5, *rh as f64 * 0.5);
        let norm_q: Vec<[f64; 2]> = candidates
            .iter()
            .map(|c| [(c.uv_q[0] - cqx) / fq, (c.uv_q[1] - cqy) / fq])
            .collect();
        let norm_r: Vec<[f64; 2]> = candidates
            .iter()
            .map(|c| {
                [
                    (c.uv_r_tracked[0] - crx) / fr,
                    (c.uv_r_tracked[1] - cry) / fr,
                ]
            })
            .collect();
        let f_min = fq.min(fr).max(1.0);
        let ess_mask = views::essential_robustly(&norm_q, &norm_r, 3.0 / f_min, 250, 0xA116_E55E)
            .map(|(_, mask)| mask);

        let uv_q_all: Vec<[f64; 2]> = candidates.iter().map(|c| c.uv_q).collect();
        let uv_r_all: Vec<[f64; 2]> = candidates.iter().map(|c| c.uv_r_tracked).collect();
        let max_shift = (*rw as f64).hypot(*rh as f64) * 0.9;
        let hom_mask = fit_robustly(&uv_q_all, &uv_r_all, 3.5).and_then(|(hm, mask)| {
            is_plausible_homography(&hm, *rw as f64, *rh as f64, max_shift).then_some(mask)
        });

        let ess_count = ess_mask
            .as_ref()
            .map_or(0, |m| m.iter().filter(|&&ok| ok).count());
        let hom_count = hom_mask
            .as_ref()
            .map_or(0, |m| m.iter().filter(|&&ok| ok).count());
        let best_mask = if ess_count >= hom_count {
            ess_mask
        } else {
            hom_mask
        };
        if ess_count.max(hom_count) < 5 {
            return None;
        }
        if let Some(mask) = best_mask {
            let mut filtered = Vec::with_capacity(candidates.len());
            for (c, ok) in candidates.into_iter().zip(mask) {
                if ok {
                    filtered.push(c);
                }
            }
            candidates = filtered;
        }
    }

    if candidates.len() < 5 {
        return None;
    }

    // 5. 3D Sim(3) RANSAC (`query` -> `ref`) with tolerance scaled to the reference scene depth.
    let mut ref_depths: Vec<f64> = ref_proj.iter().map(|p| p.depth).collect();
    ref_depths.sort_by(f64::total_cmp);
    let median_ref_depth = ref_depths[ref_depths.len() / 2].max(0.25);
    let inlier_tol_3d = (0.075 * median_ref_depth).max(0.025);

    let src_pts: Vec<Vector> = candidates.iter().map(|c| query_proj[c.q_idx].p3d).collect();
    let dst_pts: Vec<Vector> = candidates.iter().map(|c| ref_proj[c.r_idx].p3d).collect();
    let initial =
        align_correspondences_sim3_ransac(&src_pts, &dst_pts, inlier_tol_3d, 0x51A3_A116)?;

    // 6. Strict cross-shot 2D reprojection + photometric verification.
    let aligned_query = apply_sim3_to_shot(query_shot, &initial.sim3, query_aspect);
    let aligned_q_cam = aligned_query
        .cameras
        .iter()
        .find(|c| c.frame == query_frame_idx)?;
    let ref_sx = *rw as f64 / ref_shot.width;
    let ref_sy = *rh as f64 / ref_shot.height;
    let q_sx = *qw as f64 / query_shot.width;
    let q_sy = *qh as f64 / query_shot.height;
    let reproj_limit = assoc_radius + 3.5;
    let tol2 = inlier_tol_3d * inlier_tol_3d;

    let mut verified_src = Vec::new();
    let mut verified_dst = Vec::new();
    let mut reproj_errs = Vec::new();
    let mut ncc_sum = 0.0f64;
    let mut rgb_mad_sum = 0.0f64;

    for (idx, c) in candidates.iter().enumerate() {
        let p_q = src_pts[idx];
        let p_r = dst_pts[idx];
        if dist_sq(initial.sim3.apply_point(p_q), p_r) > tol2 {
            continue;
        }
        // Project ref 3D point into aligned query camera.
        let ref_pt_as_query = SolvedPoint {
            x: p_r[0] / query_aspect,
            y: p_r[1],
            z: p_r[2],
            frame: 0,
            seen_at: [0.0, 0.0],
            last_frame: 0,
        };
        let Some(proj_q_shot) = aligned_query.shows_at(aligned_q_cam, &ref_pt_as_query) else {
            continue;
        };
        let proj_q = [proj_q_shot[0] * q_sx, proj_q_shot[1] * q_sy];
        let err_q = (proj_q[0] - c.uv_q[0]).hypot(proj_q[1] - c.uv_q[1]);

        // Project transformed query 3D point into ref camera.
        let p_q_in_ref = initial.sim3.apply_point(p_q);
        let q_pt_as_ref = SolvedPoint {
            x: p_q_in_ref[0] / ref_aspect,
            y: p_q_in_ref[1],
            z: p_q_in_ref[2],
            frame: 0,
            seen_at: [0.0, 0.0],
            last_frame: 0,
        };
        let Some(proj_r_shot) = ref_shot.shows_at(ref_cam, &q_pt_as_ref) else {
            continue;
        };
        let proj_r = [proj_r_shot[0] * ref_sx, proj_r_shot[1] * ref_sy];
        let err_r = (proj_r[0] - c.uv_r_tracked[0]).hypot(proj_r[1] - c.uv_r_tracked[1]);

        let rgb_mad = rgb_patch_mad(query_frame, c.uv_q, ref_frame, c.uv_r_tracked, 3);
        if err_q <= reproj_limit && err_r <= reproj_limit && c.ncc >= 0.68 && rgb_mad <= 0.22 {
            verified_src.push(p_q);
            verified_dst.push(p_r);
            reproj_errs.push(0.5 * (err_q + err_r));
            ncc_sum += c.ncc;
            rgb_mad_sum += rgb_mad;
        }
    }

    let n_ver = verified_src.len();
    if n_ver < 5 {
        return None;
    }
    reproj_errs.sort_by(f64::total_cmp);
    let median_reproj = reproj_errs[n_ver / 2];
    let mean_ncc = ncc_sum / n_ver as f64;
    let mean_rgb_mad = rgb_mad_sum / n_ver as f64;
    if median_reproj > assoc_radius + 1.5 || mean_ncc < 0.72 || mean_rgb_mad > 0.18 {
        return None;
    }

    // Final least-squares polish over strictly verified inliers.
    let final_sim = Sim3::align_points(&verified_src, &verified_dst)
        .filter(|s| s.scale.is_finite() && (MIN_VALID_SCALE..=MAX_VALID_SCALE).contains(&s.scale))
        .unwrap_or(initial.sim3);
    let final_idx: Vec<usize> = (0..n_ver).collect();
    if !inlier_spread_ok(&final_sim, &verified_src, &final_idx, inlier_tol_3d) {
        return None;
    }
    let rmse = (verified_src
        .iter()
        .zip(&verified_dst)
        .map(|(&p, &q)| dist_sq(final_sim.apply_point(p), q))
        .sum::<f64>()
        / n_ver as f64)
        .sqrt();
    if !rmse.is_finite() || rmse > inlier_tol_3d {
        return None;
    }

    Some(ShotAlignment {
        sim3: final_sim,
        inliers: n_ver,
        rmse,
    })
}

/// Align `query_shot` into `ref_shot`'s world frame using matched visual frames, returning both
/// the recovered [`ShotAlignment`] and the transformed [`SolvedShot`].
pub fn align_shot_to_reference_sim3(
    ref_frame: &Frame,
    ref_shot: &SolvedShot,
    ref_frame_idx: usize,
    query_frame: &Frame,
    query_shot: &SolvedShot,
    query_frame_idx: usize,
) -> Option<(ShotAlignment, SolvedShot)> {
    let alignment = align_shots_by_frames(
        ref_frame,
        ref_shot,
        ref_frame_idx,
        query_frame,
        query_shot,
        query_frame_idx,
    )?;
    let aspect = (query_shot.width / query_shot.height.max(1e-9)).max(1e-6);
    let aligned = apply_sim3_to_shot(query_shot, &alignment.sim3, aspect);
    Some((alignment, aligned))
}
