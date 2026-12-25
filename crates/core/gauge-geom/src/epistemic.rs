//! How well a surface point's colour is known from the cameras that saw it: the one definition
//! the texture projection (`gauge-world`) and the Posterior v2 packer (`gauge-render`) both use,
//! so that what a model is trained on and what it is served carry the same numbers.
//!
//! Each camera's sight of the point is one observation: a colour, and a weight
//! ([`footprint_weight`]) that says how well it sees the point. Observations are fused in the
//! natural parameters of a Gaussian, which add: the precision `Λ = Σ w` and `η = Σ w c`, with
//! the mean `μ = η / Λ` ([`fuse_multiview_huber`], which also weighs outliers down). The
//! footprint of each sight is the Jacobian `J` of the map from the surface's own grid (texels
//! of an atlas, or pixels of another frame) to the camera's pixels
//! ([`camera_pullback_jacobian`]), and the metric `G = Σ w JᵀJ` says how finely, and along
//! which way, the cameras sampled the surface ([`metric_from_jacobian`],
//! [`accumulate_metric`]).
//!
//! What a frame shows that the one before it did not is told here too, for the same two
//! ([`disocclusion`]).
//!
//! Lengths are in the world's own unit, frame heights in Gauge: [`WEIGHT_NEAR_SQ`] is of that
//! unit squared. A weight is a precision up to one constant, the variance of an observation of
//! weight 1, which nothing here measures.

use std::borrow::Cow;

use crate::place::Camera;

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// What is added to the squared distance ahead in [`footprint_weight`], in world units squared:
/// a camera as near as can be weighs `1 / WEIGHT_NEAR_SQ` and no more.
pub const WEIGHT_NEAR_SQ: f64 = 0.05;

/// How wide the band at a picture's edge is where [`border_weight`] falls, as a share of the
/// picture's side.
pub const BORDER_BAND: f64 = 0.05;

/// How much a sight at `(u, v)` of a picture counts for where it is in the picture, `u` and `v`
/// each from 0 to 1 across it: 1 inside, falling to 0.25 at the edge over [`BORDER_BAND`].
#[inline]
pub fn border_weight(u: f64, v: f64) -> f64 {
    let border_u = u.min(1.0 - u).clamp(0.0, BORDER_BAND) / BORDER_BAND;
    let border_v = v.min(1.0 - v).clamp(0.0, BORDER_BAND) / BORDER_BAND;
    0.25 + 0.75 * border_u.min(border_v)
}

/// The weight of one camera's sight of a surface point, before any outlier is weighed down:
/// `facing² · border / (ahead² + WEIGHT_NEAR_SQ)`. `facing` is the cosine between the surface's
/// normal and the way to the camera, `border` is [`border_weight`], and `ahead` is how far the
/// point is along the camera's forward axis. It is the share of the camera's solid angle a patch
/// of the surface takes, foreshortened once more: a head-on sight weighs more than a grazing
/// one, and a near one more than a far one.
#[inline]
pub fn footprint_weight(facing: f64, border: f64, ahead: f64) -> f64 {
    (facing * facing * border) / (ahead * ahead + WEIGHT_NEAR_SQ)
}

/// How far from the estimate, in linear RGB, an observation counts whole in
/// [`fuse_multiview_huber`]; one further counts as `HUBER_DELTA / distance` of its weight.
pub const HUBER_DELTA: f64 = 0.06;

/// Antisymmetric weighted median of sorted `(value, weight)` pairs with positive total weight.
///
/// Averages the two straddling samples when cumulative weight lands exactly on `0.5 * total_w`,
/// so negating all values negates the median exactly (`median(-x) == -median(x)`).
#[inline]
pub fn weighted_median_sorted(vals: &[(f64, f64)], total_w: f64) -> f64 {
    let half = 0.5 * total_w;
    let mut cum = 0.0;
    for (i, &(v, w)) in vals.iter().enumerate() {
        cum += w;
        if (cum - half).abs() <= 1e-15 * total_w {
            return if let Some(&(next_v, _)) = vals.get(i + 1) {
                0.5 * (v + next_v)
            } else {
                v
            };
        }
        if cum > half {
            return v;
        }
    }
    vals.last().map_or(0.0, |&(v, _)| v)
}

/// Output of multi-view robust Huber consensus fusion at one surface point.
#[derive(Clone, Copy, Debug)]
pub struct HuberFusion {
    /// Fused linear-light RGB estimate.
    pub rgb: [f64; 3],
    /// Total effective Huber-weighted precision $\Lambda = \sum_t w_{\mathrm{eff},t}$.
    pub precision: f64,
    /// Raw-weight RMS multi-view RGB $L_2$ disagreement around `rgb` (`0.0` for $\le 1$ view).
    pub residual_rms: f64,
}

/// Robust multi-view RGB fusion: antisymmetric weighted coordinate median initialization (50%
/// breakdown point) followed by 2 Huber IRLS steps ([`HUBER_DELTA`] linear RGB).
///
/// Writes the final per-sample effective Huber weights `w_eff,t` into `eff_weights_out` so callers
/// can accumulate `anisotropy = sum(w_eff,t * J_t^T J_t)` strictly under the same natural-parameter
/// weighting as `precision = sum(w_eff,t)`, while `residual_rms` stays raw-weighted so outliers
/// remain visible to uncertainty reporting.
///
/// One or two samples are fused as they are weighed, with no outlier weighed down: there the
/// precision and `precision * rgb` are the sums of the samples' own, exactly.
pub fn fuse_multiview_huber(
    samples: &[([f64; 3], f64)],
    eff_weights_out: &mut Vec<f64>,
) -> HuberFusion {
    eff_weights_out.clear();
    if samples.is_empty() {
        return HuberFusion {
            rgb: [0.0; 3],
            precision: 0.0,
            residual_rms: 0.0,
        };
    }
    let total_w: f64 = samples.iter().map(|(_, w)| *w).sum();
    if !(total_w > 1e-15 && total_w.is_finite()) {
        eff_weights_out.resize(samples.len(), 0.0);
        return HuberFusion {
            rgb: [0.0; 3],
            precision: 0.0,
            residual_rms: 0.0,
        };
    }
    if samples.len() == 1 {
        eff_weights_out.push(samples[0].1.max(0.0));
        return HuberFusion {
            rgb: samples[0].0,
            precision: samples[0].1.max(0.0),
            residual_rms: 0.0,
        };
    }
    let (est, eff_total) = if samples.len() == 2 {
        eff_weights_out.push(samples[0].1);
        eff_weights_out.push(samples[1].1);
        let rgb = [0, 1, 2]
            .map(|c| (samples[0].0[c] * samples[0].1 + samples[1].0[c] * samples[1].1) / total_w);
        (rgb, total_w)
    } else {
        let mut est = [0.0f64; 3];
        let mut vals: Vec<(f64, f64)> = Vec::with_capacity(samples.len());
        for c in 0..3 {
            vals.clear();
            for &(rgb, w) in samples {
                vals.push((rgb[c], w));
            }
            vals.sort_by(|a, b| a.0.total_cmp(&b.0));
            est[c] = weighted_median_sorted(&vals, total_w);
        }
        eff_weights_out.resize(samples.len(), 0.0);
        for (slot, &(_, w)) in eff_weights_out.iter_mut().zip(samples) {
            *slot = w;
        }
        let mut cand_w = vec![0.0f64; samples.len()];
        let mut eff_total = total_w;
        for _ in 0..2 {
            let mut num = [0.0f64; 3];
            let mut den = 0.0f64;
            for (slot, &(rgb, w)) in cand_w.iter_mut().zip(samples) {
                let dr = rgb[0] - est[0];
                let dg = rgb[1] - est[1];
                let db = rgb[2] - est[2];
                let r = (dr * dr + dg * dg + db * db).sqrt();
                let huber = if r > HUBER_DELTA {
                    HUBER_DELTA / r
                } else {
                    1.0
                };
                let ww = w * huber;
                *slot = ww;
                num[0] += rgb[0] * ww;
                num[1] += rgb[1] * ww;
                num[2] += rgb[2] * ww;
                den += ww;
            }
            if den > 1e-15 && den.is_finite() {
                est = [num[0] / den, num[1] / den, num[2] / den];
                eff_total = den;
                eff_weights_out.copy_from_slice(&cand_w);
            } else {
                break;
            }
        }
        (est, eff_total)
    };

    let mut err2_sum = 0.0f64;
    for &(rgb, w) in samples {
        let dr = rgb[0] - est[0];
        let dg = rgb[1] - est[1];
        let db = rgb[2] - est[2];
        err2_sum += w * (dr * dr + dg * dg + db * db);
    }
    let residual_rms = (err2_sum / total_w).max(0.0).sqrt();

    HuberFusion {
        rgb: est,
        precision: eff_total,
        residual_rms,
    }
}

/// How a point seen along `ray` at parameter `t` (the point is the eye plus `t · ray`) moves
/// in the world as the ray moves by `dr_dx` and by `dr_dy`, staying on the plane through the
/// point whose unit normal is `n_hat`: the exact analytical ray-plane differential
/// `(dp/dx, dp/dy)`. `None` where the ray lies in the plane.
#[inline]
pub fn ray_plane_differential(
    t: f64,
    ray: [f64; 3],
    dr_dx: [f64; 3],
    dr_dy: [f64; 3],
    n_hat: [f64; 3],
) -> Option<([f64; 3], [f64; 3])> {
    let ray_len = dot3(ray, ray).sqrt();
    let denom = dot3(ray, n_hat);
    if !(denom.is_finite() && ray_len > 0.0 && denom.abs() > 1e-12 * ray_len) {
        return None;
    }
    let inv_d = 1.0 / denom;
    let kx = dot3(dr_dx, n_hat) * inv_d;
    let ky = dot3(dr_dy, n_hat) * inv_d;
    let dp_dx = [0, 1, 2].map(|a| t * (dr_dx[a] - kx * ray[a]));
    let dp_dy = [0, 1, 2].map(|a| t * (dr_dy[a] - ky * ray[a]));
    if dp_dx.iter().all(|v| v.is_finite()) && dp_dy.iter().all(|v| v.is_finite()) {
        Some((dp_dx, dp_dy))
    } else {
        None
    }
}

/// Exact analytical 2×2 Jacobian
/// `J = ∂(px_obs, py_obs) / ∂(tx_atlas, ty_atlas) = [[j00, j01], [j10, j11]]`
/// measured in `source pixels / atlas texel`.
///
/// `dp_du` and `dp_dv` are how the world point `p_w` moves across the whole of the surface's
/// grid, `atlas_size` cells wide and high; for a grid whose tangents are already per cell,
/// `atlas_size` is `(1, 1)`. `cam` is a camera of a frame one high and `aspect` wide, and
/// `obs_size` its picture in pixels.
#[inline]
pub fn camera_pullback_jacobian(
    cam: &Camera,
    p_w: [f64; 3],
    dp_du: [f64; 3],
    dp_dv: [f64; 3],
    obs_size: (usize, usize),
    atlas_size: (usize, usize),
    aspect: f64,
) -> Option<[[f64; 2]; 2]> {
    let d = sub3(p_w, cam.eye);
    let z = dot3(d, cam.forward);
    if !(z > 1e-9 && z.is_finite()) {
        return None;
    }
    let inv_z = 1.0 / z;
    let xz = dot3(d, cam.right) * inv_z;
    let yz = dot3(d, cam.down) * inv_z;

    let sx_scale = (obs_size.0 as f64) * cam.focal / aspect.max(1e-9) * inv_z;
    let sy_scale = (obs_size.1 as f64) * cam.focal * inv_z;
    let inv_aw = 1.0 / (atlas_size.0.max(1) as f64);
    let inv_ah = 1.0 / (atlas_size.1.max(1) as f64);

    let dx_du = dot3(dp_du, cam.right);
    let dy_du = dot3(dp_du, cam.down);
    let dz_du = dot3(dp_du, cam.forward);

    let dx_dv = dot3(dp_dv, cam.right);
    let dy_dv = dot3(dp_dv, cam.down);
    let dz_dv = dot3(dp_dv, cam.forward);

    let j00 = sx_scale * (dx_du - xz * dz_du) * inv_aw;
    let j10 = sy_scale * (dy_du - yz * dz_du) * inv_aw;
    let j01 = sx_scale * (dx_dv - xz * dz_dv) * inv_ah;
    let j11 = sy_scale * (dy_dv - yz * dz_dv) * inv_ah;

    if j00.is_finite() && j01.is_finite() && j10.is_finite() && j11.is_finite() {
        Some([[j00, j01], [j10, j11]])
    } else {
        None
    }
}

/// Symmetric positive semi-definite 2×2 pullback metric `G = J^T J = [g_uu, g_uv, g_vv]` from
/// Jacobian `j = [[j00, j01], [j10, j11]]`.
#[inline]
pub fn metric_from_jacobian(j: [[f64; 2]; 2]) -> [f64; 3] {
    let [[j00, j01], [j10, j11]] = j;
    let guu = j00 * j00 + j10 * j10;
    let guv = j00 * j01 + j10 * j11;
    let gvv = j01 * j01 + j11 * j11;
    if guu.is_finite() && guv.is_finite() && gvv.is_finite() {
        [guu, guv, gvv]
    } else {
        [0.0; 3]
    }
}

/// Scale a finite symmetric `f64` 2×2 metric uniformly into `[-0.5 * f32::MAX, 0.5 * f32::MAX]`
/// whenever any entry overflows, preserving positive semi-definiteness, eigenvector orientation,
/// and eigenvalue ratio while ensuring `lambda_max <= f32::MAX`.
#[inline]
pub fn clamp_metric_f32(g: [f64; 3]) -> [f32; 3] {
    if !(g[0].is_finite() && g[1].is_finite() && g[2].is_finite()) {
        return [0.0; 3];
    }
    let max_abs = g[0].abs().max(g[1].abs()).max(g[2].abs());
    let limit = 0.5 * f64::from(f32::MAX);
    if max_abs > limit {
        let s = limit / max_abs;
        [(g[0] * s) as f32, (g[1] * s) as f32, (g[2] * s) as f32]
    } else {
        [g[0] as f32, g[1] as f32, g[2] as f32]
    }
}

/// `G = Σ w JᵀJ`: the metrics of a point's observations ([`metric_from_jacobian`]) summed by
/// `effective`, the weights [`fuse_multiview_huber`] settled on, so that the metric is weighed
/// as the precision is.
#[inline]
pub fn accumulate_metric(
    metrics: impl IntoIterator<Item = [f64; 3]>,
    effective: &[f64],
) -> [f64; 3] {
    let mut g_acc = [0.0f64; 3];
    for (metric, &ew) in metrics.into_iter().zip(effective.iter()) {
        g_acc[0] += ew * metric[0];
        g_acc[1] += ew * metric[1];
        g_acc[2] += ew * metric[2];
    }
    g_acc
}

/// What each pixel of a frame shows, row by row: held, or lent by who holds it.
#[derive(Clone, Debug, Default)]
pub struct Shown<'a> {
    /// The mesh there, by a number that is the same at every frame; 0 for none.
    pub entity: Cow<'a, [u32]>,
    /// How far ahead of the camera it is.
    pub depth: Cow<'a, [f32]>,
    /// Where on the mesh at rest it is, three numbers a pixel; NaN where that is not known.
    pub canonical: Cow<'a, [f32]>,
}

impl Shown<'_> {
    fn place(&self, at: usize) -> Option<[f32; 3]> {
        let place = [0, 1, 2].map(|k| self.canonical[at * 3 + k]);
        place.iter().all(|v| v.is_finite()).then_some(place)
    }

    /// How far on its mesh pixel `(x, y)` is from the pixels beside it: the nearer of the two on
    /// each axis, so that an edge of the mesh to one side does not count, and both axes together.
    /// None where nothing beside it is the same mesh.
    fn spacing(&self, (x, y): (usize, usize), (w, h): (usize, usize)) -> Option<f32> {
        let at = y * w + x;
        let here = self.place(at)?;
        let to = |there: usize| {
            (self.entity[there] == self.entity[at])
                .then(|| self.place(there).map(|place| apart(here, place)))
                .flatten()
        };
        let nearer = |before: Option<usize>, after: Option<usize>| {
            [before, after]
                .into_iter()
                .flatten()
                .filter_map(to)
                .reduce(f32::min)
        };
        let across = nearer((x > 0).then(|| at - 1), (x + 1 < w).then_some(at + 1));
        let down = nearer((y > 0).then(|| at - w), (y + 1 < h).then_some(at + w));
        match (across, down) {
            (Some(across), Some(down)) => Some(across + down),
            (Some(one), None) | (None, Some(one)) => Some(2.0 * one),
            (None, None) => None,
        }
    }
}

fn apart(a: [f32; 3], b: [f32; 3]) -> f32 {
    [0, 1, 2]
        .map(|k| (a[k] - b[k]) * (a[k] - b[k]))
        .iter()
        .sum::<f32>()
        .sqrt()
}

/// How newly uncovered each pixel of a frame `size` large is since the frame before, from 0 to 1.
///
/// A reader takes what it had at the frame before from where the pixel was then, `motion_bwd`
/// pixels away (`(across, down)` a pixel), between the four pixels about that place. This is the
/// share of that reading which is not of what the pixel shows `now`: 0 where all four show the
/// same point of the same mesh, 1 where none does, and between the two along an edge. The same
/// point is one as near on the mesh at rest as the pixels beside it are, or, where places at rest
/// are not known, about as deep. What falls outside the frame before was not seen there.
///
/// Where no mesh is, that is newly uncovered where one was. With no frame `before` (the first of
/// a shot), every mesh is.
pub fn disocclusion(
    size: (usize, usize),
    motion_bwd: &[f32],
    now: &Shown<'_>,
    before: Option<&Shown<'_>>,
) -> Vec<f32> {
    /// How many of [`Shown::spacing`] apart the same point may be: the four pixels read are up to
    /// a pixel and a half away on each axis, as the point a pixel stands for is not its middle.
    const NEAR: f32 = 1.5;
    /// The share of its depth a point of a mesh with no place at rest may move ahead or back.
    const AS_DEEP: f32 = 0.03;
    let (w, h) = size;
    let uncovered = |at: usize| {
        let entity = now.entity[at];
        let Some(before) = before else {
            return f32::from(u8::from(entity != 0));
        };
        let moved = [motion_bwd[at * 2], motion_bwd[at * 2 + 1]];
        let moved = match moved.iter().all(|v| v.is_finite()) {
            true => moved,
            // Nothing moves where nothing is; a mesh no one knows the way of was not followed.
            false if entity == 0 => [0.0; 2],
            false => return 1.0,
        };
        let (x, y) = (at % w, at / w);
        let place = now.place(at);
        let near = place.map(|_| {
            now.spacing((x, y), size)
                .map_or(f32::INFINITY, |spacing| NEAR * spacing)
        });
        let same = |there: usize| {
            before.entity[there] == entity
                && (entity == 0
                    || match (place, near, before.place(there)) {
                        (Some(here), Some(near), Some(then)) => apart(here, then) <= near,
                        _ => (now.depth[at] - before.depth[there]).abs() <= AS_DEEP * now.depth[at],
                    })
        };
        let (from_x, from_y) = (x as f32 + moved[0], y as f32 + moved[1]);
        let (left, top) = (from_x.floor(), from_y.floor());
        let (right_share, low_share) = (from_x - left, from_y - top);
        let mut kept = 0.0;
        for (row, down) in [(top, 1.0 - low_share), (top + 1.0, low_share)] {
            for (column, across) in [(left, 1.0 - right_share), (left + 1.0, right_share)] {
                let share = across * down;
                let inside = column >= 0.0 && row >= 0.0 && column < w as f32 && row < h as f32;
                if share > 0.0 && inside && same(row as usize * w + column as usize) {
                    kept += share;
                }
            }
        }
        (1.0 - kept).clamp(0.0, 1.0)
    };
    (0..w * h).map(uncovered).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_head_on_sight_weighs_more_than_a_grazing_one_and_a_near_one_more_than_a_far_one() {
        assert!(footprint_weight(1.0, 1.0, 2.0) > footprint_weight(0.3, 1.0, 2.0));
        assert!(footprint_weight(1.0, 1.0, 1.0) > footprint_weight(1.0, 1.0, 2.0));
        assert_eq!(footprint_weight(1.0, 1.0, 0.0), 1.0 / WEIGHT_NEAR_SQ);
        assert_eq!(border_weight(0.5, 0.5), 1.0);
        assert_eq!(border_weight(0.0, 0.5), 0.25);
    }

    /// A wall one pixel of which is `per` long, `ahead` away, and a post before it from column
    /// `post` on, two wide: what each pixel shows, the camera or the post having moved.
    fn wall_and_post(post: usize, slid: f32) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        let (mut entity, mut depth, mut canonical) = (Vec::new(), Vec::new(), Vec::new());
        for at in 0..8 * 4 {
            let (x, y) = ((at % 8) as f32, (at / 8) as f32);
            let is_post = (post..post + 2).contains(&(at % 8));
            entity.push(if is_post { 7 } else { 5 });
            depth.push(if is_post { 1.0 } else { 3.0 });
            canonical.extend(match is_post {
                true => [(x - post as f32) * 0.1, y * 0.1, 0.0],
                false => [(x + slid) * 0.1, y * 0.1, 3.0],
            });
        }
        (entity, depth, canonical)
    }

    fn shown((entity, depth, canonical): &(Vec<u32>, Vec<f32>, Vec<f32>)) -> Shown<'_> {
        Shown {
            entity: entity.into(),
            depth: depth.into(),
            canonical: canonical.into(),
        }
    }

    #[test]
    fn what_a_post_leaves_is_uncovered_and_all_else_is_not() {
        let (before, now) = (wall_and_post(2, 0.0), wall_and_post(3, 0.0));
        // The post went one to the right; the wall stands.
        let motion: Vec<f32> = now
            .0
            .iter()
            .flat_map(|entity| [if *entity == 7 { -1.0 } else { 0.0 }, 0.0])
            .collect();
        let mask = disocclusion((8, 4), &motion, &shown(&now), Some(&shown(&before)));
        for (at, share) in mask.iter().enumerate() {
            assert_eq!(*share, if at % 8 == 2 { 1.0 } else { 0.0 }, "pixel {at}");
        }
        // Read a quarter of a pixel off, the wall beside what the post hid is in part the post's.
        let off: Vec<f32> = now
            .0
            .iter()
            .flat_map(|entity| [if *entity == 7 { -1.0 } else { 0.25 }, 0.0])
            .collect();
        let mask = disocclusion((8, 4), &off, &shown(&now), Some(&shown(&before)));
        assert_eq!((mask[0], mask[1], mask[2]), (0.0, 0.25, 1.0));
        // And past the frame's edge there was nothing to read.
        assert_eq!(mask[7], 0.25);
    }

    #[test]
    fn a_mesh_is_not_its_other_side_and_a_first_frame_is_all_new() {
        // The same mesh, as deep, but a part of it far from the one seen before.
        let before = wall_and_post(2, 0.0);
        let turned = wall_and_post(2, 40.0);
        let still = vec![0.0; 8 * 4 * 2];
        let mask = disocclusion((8, 4), &still, &shown(&turned), Some(&shown(&before)));
        assert!((0..32).all(|at| mask[at] == if turned.0[at] == 5 { 1.0 } else { 0.0 }));
        // Where neither says where it is at rest, as deep is all that can be asked.
        let blind = |mut of: (Vec<u32>, Vec<f32>, Vec<f32>)| {
            of.2.fill(f32::NAN);
            of
        };
        let (before, turned) = (blind(before), blind(turned));
        let mask = disocclusion((8, 4), &still, &shown(&turned), Some(&shown(&before)));
        assert!(mask.iter().all(|share| *share == 0.0));
        // The first frame, nothing and a mesh; then where the mesh left nothing.
        let mut first = wall_and_post(2, 0.0);
        first.0[0] = 0;
        let mask = disocclusion((8, 4), &still, &shown(&first), None);
        assert_eq!((mask[0], mask[1]), (0.0, 1.0));
        let nowhere = vec![f32::NAN; 8 * 4 * 2];
        let left = disocclusion((8, 4), &nowhere, &shown(&first), Some(&shown(&before)));
        assert_eq!((left[0], left[1]), (1.0, 1.0));
    }
}
