//! Bundle adjustment: Levenberg-Marquardt over cameras and points, with the Schur complement taking
//! the points out of the normal equations (Triggs et al., "Bundle Adjustment: A Modern Synthesis",
//! 2000; Hartley & Zisserman, Appendix 6), and a Huber loss so that what does not fit pulls only so
//! hard. Lens distortion is not modelled.
//!
//! A camera turns by small rotations from where it is, and all cameras share one focal length when it
//! is let go, or have one each for a lens that zooms, adjusted by how much it grows.

use super::math::*;
use super::views::View;
use gauge_geom::gauge::GaugeConnection;
use rayon::prelude::*;

/// A camera in the adjustment. Its focal length is in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub view: View,
    pub focal: f64,
}

/// Camera `camera` sees point `point` at `at`, in pixels from the middle of the frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sighting {
    pub camera: u32,
    pub point: u32,
    pub at: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct Options {
    /// Whether the shared focal length moves.
    pub free_focal: bool,
    /// Whether each camera has a focal length of its own, which moves.
    pub own_focals: bool,
    /// Whether the points stay, for a camera found from them.
    pub fixed_points: bool,
    /// Which cameras stay, by index. With none, every step keeps the points' middle, turn and size
    /// where they were; with one, their size about it.
    pub fixed: Vec<bool>,
    /// A camera to stand back where it started once the solve is done, the whole turned and moved
    /// with it, for a solve with no camera fixed. Where a camera or the points stay, it does nothing.
    pub back_to: Option<usize>,
    /// Where the Huber loss turns from square to straight, in pixels.
    pub huber: f64,
    pub iterations: usize,
}

/// Robust M-estimator loss applied to reprojection residuals in IRLS bundle adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RobustLoss {
    /// Quadratic below `delta`, linear above `delta` (convex, moderate outlier resistance).
    Huber(f64),
    /// Logarithmic redescending loss `delta² * ln(1 + r² / delta²)` (strong outlier rejection).
    Cauchy(f64),
}

impl RobustLoss {
    #[inline]
    pub fn cost(self, square: f64) -> f64 {
        match self {
            Self::Huber(limit) => {
                if square <= limit * limit {
                    square
                } else {
                    2.0 * limit * square.sqrt() - limit * limit
                }
            }
            Self::Cauchy(delta) => {
                let d2 = (delta * delta).max(1e-12);
                d2 * (1.0 + square / d2).ln()
            }
        }
    }

    #[inline]
    pub fn weight(self, error: f64) -> f64 {
        match self {
            Self::Huber(limit) => {
                if error <= limit {
                    1.0
                } else {
                    limit / error
                }
            }
            Self::Cauchy(delta) => {
                let d2 = (delta * delta).max(1e-12);
                1.0 / (1.0 + (error * error) / d2)
            }
        }
    }
}

/// Exact closed-form `SO(3)` left Jacobian `V(ω) = I + ((1 - cos θ)/θ²)[ω]× + ((θ - sin θ)/θ³)[ω]×²`
/// used by the Lie group `SE(3)` exponential map `exp(ξ̂) = [exp([ω]×), V(ω) ρ; 0, 1]`.
pub fn so3_left_jacobian(omega: Vector) -> Matrix {
    from_columns(
        gauge_geom::lie::left_jacobian_apply(omega, [1.0, 0.0, 0.0]),
        gauge_geom::lie::left_jacobian_apply(omega, [0.0, 1.0, 0.0]),
        gauge_geom::lie::left_jacobian_apply(omega, [0.0, 0.0, 1.0]),
    )
}

/// Exact Lie-group `SE(3)` left-perturbation update `T' = exp(ξ̂) · T` for `ξ = (ω, ρ) ∈ se(3)`:
/// `R' = exp([ω]×) R`, `t' = exp([ω]×) t + V(ω) ρ` (where `X_c = R X + t`).
pub fn se3_left_update(view: &View, xi: [f64; 6]) -> View {
    let omega = [xi[0], xi[1], xi[2]];
    let rho = [xi[3], xi[4], xi[5]];
    let dr = rotation(omega);
    let new_turn = product(&dr, &view.turn);
    let new_shift = add(
        apply(&dr, view.shift()),
        gauge_geom::lie::left_jacobian_apply(omega, rho),
    );
    View::from_shift(new_turn, new_shift)
}

/// What a sighting behind its camera costs.
const BEHIND: f64 = 1e6;

/// How far `point` lands from `at`, in pixels: none behind the camera.
pub fn off(camera: &Camera, point: Vector, at: [f64; 2]) -> Option<[f64; 2]> {
    let seen = camera.view.seen(point);
    if seen[2] <= 1e-9 {
        return None;
    }
    Some([
        camera.focal * seen[0] / seen[2] - at[0],
        camera.focal * seen[1] / seen[2] - at[1],
    ])
}

/// How many sightings are added up at a time.
const PART: usize = 1024;

/// The cost of it all, robustly. Added up in parts of a set size, and the parts in their order, so
/// that the same sightings cost the same every time: split wherever a thread took the work up, the
/// sum came out a unit or two apart in its last place from one run to the next, and a last step no
/// better than that was taken in one solve of a shot and not in the next.
fn cost_with_loss(
    cameras: &[Camera],
    points: &[Vector],
    sightings: &[Sighting],
    loss: RobustLoss,
) -> f64 {
    let part_cost = |part: &[Sighting]| -> f64 {
        part.iter()
            .map(|sighting| {
                let camera = &cameras[sighting.camera as usize];
                match off(camera, points[sighting.point as usize], sighting.at) {
                    Some(r) => loss.cost(r[0] * r[0] + r[1] * r[1]),
                    None => BEHIND,
                }
            })
            .sum::<f64>()
    };
    if sightings.len() < PART * 4 {
        return sightings.chunks(PART).map(part_cost).sum();
    }
    let parts: Vec<f64> = sightings.par_chunks(PART).map(part_cost).collect();
    parts.iter().sum()
}

/// A point's part of the normal equations.
struct PointSystem {
    v: Matrix,
    b: Vector,
    /// What ties it to each camera parameter.
    w: Vec<(usize, Vector)>,
}

/// Which of the system's unknowns are whose.
struct Layout {
    /// A camera's first parameter, or none when it stays.
    start: Vec<Option<usize>>,
    focal: Option<usize>,
    /// Each camera's own focal length.
    own: Vec<Option<usize>>,
    size: usize,
}

impl Layout {
    fn of(count: usize, options: &Options) -> Self {
        let mut size = 0;
        let start = (0..count)
            .map(|index| {
                if options.fixed.get(index).copied().unwrap_or(false) {
                    return None;
                }
                size += 6;
                Some(size - 6)
            })
            .collect();
        let focal = options.free_focal.then(|| {
            size += 1;
            size - 1
        });
        let own = (0..count)
            .map(|_| {
                options.own_focals.then(|| {
                    size += 1;
                    size - 1
                })
            })
            .collect();
        Self {
            start,
            focal,
            own,
            size,
        }
    }
}

/// What no sighting can tell: turning, moving and scaling the whole together, `X ↦ X + a × X + b + σX`,
/// with each camera following so that it sees every point the same (Triggs et al. 2000, §9). Of the
/// seven, only those that leave the fixed cameras where they are move what the solve is free to move.
///
/// A step of the solve is taken apart into what changes the sightings and what only moves the whole
/// along these, and only the first is kept: the step with no part along them in the points' metric,
/// which holds the points' middle, turn and size where they were (the inner constraints of a free
/// network, Meissl 1969). It is applied after the points are taken out of the system and the step
/// found, so the reduced system keeps its shape and its cost.
struct Gauge {
    /// Where turns and scalings are about: the points' middle, or the fixed cameras' one centre.
    about: Vector,
    /// The pseudo-inverse of the points' inertia about `about`, `Σ |X|² I - X Xᵀ`, for turns; zero
    /// when only scaling is free.
    turns: Matrix,
    /// `1 / P` for moves, zero when only scaling is free.
    moves: f64,
    /// `1 / Σ |X - about|²` for scalings.
    scales: f64,
    /// Over the cameras' unknowns alone: the reduced right-hand side, which leans on no direction
    /// that changes no sighting.
    reduced: GaugeConnection,
}

/// A similarity's generator `(a, b, σ)`, moving `X` by `a × (X - about) + b + σ (X - about)`.
type Generator = (Vector, Vector, f64);

/// What a generator moves camera `view` by, as `ξ = (ω, ρ)` of [`se3_left_update`]: `X_c = R X + t`
/// stays `(1 + σ) X_c` with `ω = -R a` and `ρ = σ t - R b' + (R a) × t`, `b'` the move of the origin.
fn camera_part(view: &View, (a, b, sigma): Generator, about: Vector) -> [f64; 6] {
    let b = minus(b, add(cross(a, about), times(about, sigma)));
    let turned = apply(&view.turn, a);
    let shift = view.shift();
    let rho = add(
        minus(times(shift, sigma), apply(&view.turn, b)),
        cross(turned, shift),
    );
    [-turned[0], -turned[1], -turned[2], rho[0], rho[1], rho[2]]
}

impl Gauge {
    /// The freedom left with `cameras` and `points` where they are now, or none: all seven with no
    /// camera fixed, the scaling about their centre with fixed cameras that share one, else none.
    fn at(
        cameras: &[Camera],
        points: &[Vector],
        layout: &Layout,
        options: &Options,
    ) -> Option<Self> {
        if options.fixed_points || points.is_empty() {
            return None;
        }
        let held: Vec<Vector> = cameras
            .iter()
            .enumerate()
            .filter(|(index, _)| layout.start[*index].is_none())
            .map(|(_, camera)| camera.view.place)
            .collect();
        let count = points.len() as f64;
        let (about, whole) = match held.first() {
            None => {
                let sum = points.iter().fold([0.0; 3], |sum, point| add(sum, *point));
                (times(sum, 1.0 / count), true)
            }
            Some(centre) => {
                let size = 1.0 + length(*centre);
                if held
                    .iter()
                    .any(|c| length(minus(*c, *centre)) > 1e-12 * size)
                {
                    return None;
                }
                (*centre, false)
            }
        };
        // About the points' middle, their Gram matrix of the seven generators falls apart into
        // turns, moves and scaling: `Σ |X|² I - X Xᵀ`, `P I` and `Σ |X|²`.
        let mut spread = 0.0;
        let mut outer = [[0.0; 3]; 3];
        for point in points {
            let x = minus(*point, about);
            spread += dot(x, x);
            for r in 0..3 {
                for c in 0..3 {
                    outer[r][c] += x[r] * x[c];
                }
            }
        }
        if !(spread > 0.0 && spread.is_finite()) {
            return None;
        }
        let mut turns = [[0.0; 3]; 3];
        if whole {
            let mut inertia = scaled(&outer, -1.0);
            for k in 0..3 {
                inertia[k][k] += spread;
            }
            let flat: Vec<f64> = inertia.iter().flatten().copied().collect();
            let (values, vectors) = symmetric_eigen(&flat, 3);
            for k in 0..3 {
                // A turn about the line all the points lie on moves none of them.
                if values[k] > 1e-12 * spread {
                    for r in 0..3 {
                        for c in 0..3 {
                            turns[r][c] += vectors[r * 3 + k] * vectors[c * 3 + k] / values[k];
                        }
                    }
                }
            }
        }
        let unit = |k: usize| std::array::from_fn(|i| if i == k { 1.0 } else { 0.0 });
        let generators: Vec<Generator> = if whole {
            (0..3)
                .map(|k| (unit(k), [0.0; 3], 0.0))
                .chain((0..3).map(|k| ([0.0; 3], unit(k), 0.0)))
                .chain(std::iter::once(([0.0; 3], [0.0; 3], 1.0)))
                .collect()
        } else {
            vec![([0.0; 3], [0.0; 3], 1.0)]
        };
        let n = layout.size;
        let reduced = GaugeConnection::euclidean(
            n,
            generators.iter().map(|generator| {
                let mut column = vec![0.0; n];
                for (index, camera) in cameras.iter().enumerate() {
                    if let Some(start) = layout.start[index] {
                        let xi = camera_part(&camera.view, *generator, about);
                        column[start..start + 6].copy_from_slice(&xi);
                    }
                }
                column
            }),
        );
        Some(Self {
            about,
            turns,
            moves: if whole { 1.0 / count } else { 0.0 },
            scales: 1.0 / spread,
            reduced,
        })
    }

    /// Take from the whole step, the cameras' `step` and the points' `shifts`, its part along the
    /// freedom, orthogonally in the points' metric: `δ ← δ - N (Nᵀ W N)⁺ Nᵀ W δ`, with `N` the
    /// generators and `W` the identity on the points and nothing on the cameras. In `O(6C + 3P)`,
    /// from the points' moments, with no generator written out.
    fn project(
        &self,
        (step, shifts): (&mut [f64], &mut [Vector]),
        cameras: &[Camera],
        points: &[Vector],
        layout: &Layout,
    ) {
        let (mut turned, mut moved, mut grown) = ([0.0; 3], [0.0; 3], 0.0);
        for (point, shift) in points.iter().zip(shifts.iter()) {
            let x = minus(*point, self.about);
            turned = add(turned, cross(x, *shift));
            moved = add(moved, *shift);
            grown += dot(x, *shift);
        }
        let generator: Generator = (
            apply(&self.turns, turned),
            times(moved, self.moves),
            grown * self.scales,
        );
        let (a, b, sigma) = generator;
        for (point, shift) in points.iter().zip(shifts.iter_mut()) {
            let x = minus(*point, self.about);
            *shift = minus(*shift, add(add(cross(a, x), b), times(x, sigma)));
        }
        for (index, camera) in cameras.iter().enumerate() {
            if let Some(start) = layout.start[index] {
                let xi = camera_part(&camera.view, generator, self.about);
                for (s, part) in step[start..start + 6].iter_mut().zip(xi) {
                    *s -= part;
                }
            }
        }
    }
}

/// Turn and move `cameras` and `points` all together so that camera `index` is `to` again.
fn moved_back(cameras: &mut [Camera], points: &mut [Vector], index: usize, to: View) {
    let from = cameras[index].view;
    // `X ↦ Q X + u` with `Q = Rᵀ_to R_from`, taking the camera's centre to where it was.
    let q = product(&transposed(&to.turn), &from.turn);
    let u = minus(to.place, apply(&q, from.place));
    let q_back = transposed(&q);
    for camera in cameras.iter_mut() {
        camera.view = View {
            turn: product(&camera.view.turn, &q_back),
            place: add(apply(&q, camera.view.place), u),
        };
    }
    cameras[index].view = to;
    for point in points.iter_mut() {
        *point = add(apply(&q, *point), u);
    }
}

/// The normal equations' terms for point `index`, adding to the camera system `s` and `b`.
fn point_system(
    index: usize,
    (cameras, points, sightings, by_point): (&[Camera], &[Vector], &[Sighting], &[Vec<u32>]),
    (layout, options, loss): (&Layout, &Options, RobustLoss),
    s: &mut [f64],
    b: &mut [f64],
) -> PointSystem {
    let n = layout.size;
    let mut system = PointSystem {
        v: [[0.0; 3]; 3],
        b: [0.0; 3],
        w: Vec::new(),
    };
    let mut camera_terms: Vec<(usize, [f64; 2])> = Vec::with_capacity(8);
    for sighting in &by_point[index] {
        let sighting = &sightings[*sighting as usize];
        let which = sighting.camera as usize;
        let camera = &cameras[which];
        let seen = camera.view.seen(points[index]);
        if seen[2] <= 1e-9 {
            continue;
        }
        let over_z = 1.0 / seen[2];
        let landed = [
            camera.focal * seen[0] * over_z,
            camera.focal * seen[1] * over_z,
        ];
        let r = [landed[0] - sighting.at[0], landed[1] - sighting.at[1]];
        let error = r[0].hypot(r[1]);
        let weight = loss.weight(error);
        let a = [
            [
                camera.focal * over_z,
                0.0,
                -camera.focal * seen[0] * over_z * over_z,
            ],
            [
                0.0,
                camera.focal * over_z,
                -camera.focal * seen[1] * over_z * over_z,
            ],
        ];
        camera_terms.clear();
        if let Some(start) = layout.start[which] {
            // Left perturbation in `se(3)`: `∂(exp(ξ̂) X_c)/∂ξ = [-[X_c]×, I_3]`.
            let k = skew(seen);
            for axis in 0..3 {
                let g = [-k[0][axis], -k[1][axis], -k[2][axis]];
                camera_terms.push((start + axis, [dot(a[0], g), dot(a[1], g)]));
            }
            for axis in 0..3 {
                camera_terms.push((start + 3 + axis, [a[0][axis], a[1][axis]]));
            }
        }
        if let Some(focal) = layout.focal.or(layout.own[which]) {
            camera_terms.push((focal, landed));
        }
        let of_point = if options.fixed_points {
            [[0.0; 3]; 2]
        } else {
            [
                apply_back(&camera.view.turn, a[0]),
                apply_back(&camera.view.turn, a[1]),
            ]
        };
        for (i, ji) in &camera_terms {
            b[*i] -= weight * (ji[0] * r[0] + ji[1] * r[1]);
            for (j, jj) in &camera_terms {
                s[i * n + j] += weight * (ji[0] * jj[0] + ji[1] * jj[1]);
            }
        }
        if options.fixed_points {
            continue;
        }
        for i in 0..3 {
            system.b[i] -= weight * (of_point[0][i] * r[0] + of_point[1][i] * r[1]);
            for j in 0..3 {
                system.v[i][j] +=
                    weight * (of_point[0][i] * of_point[0][j] + of_point[1][i] * of_point[1][j]);
            }
        }
        for (i, ji) in &camera_terms {
            let tie: Vector =
                std::array::from_fn(|k| weight * (ji[0] * of_point[0][k] + ji[1] * of_point[1][k]));
            // Each sighting of a point is from another camera: only the shared focal length repeats.
            let repeat = (Some(*i) == layout.focal)
                .then(|| system.w.iter_mut().find(|entry| entry.0 == *i))
                .flatten();
            match repeat {
                Some(entry) => entry.1 = add(entry.1, tie),
                None => system.w.push((*i, tie)),
            }
        }
    }
    system
}

/// Levenberg-Marquardt on the Lie manifold `SE(3)` with Schur complement elimination over
/// `cameras` and `points` in place, using `RobustLoss::Huber(options.huber)`: returns final cost.
pub fn adjust(
    cameras: &mut [Camera],
    points: &mut [Vector],
    sightings: &[Sighting],
    options: &Options,
) -> f64 {
    adjust_with_loss(
        cameras,
        points,
        sightings,
        options,
        RobustLoss::Huber(options.huber),
    )
}

/// Levenberg-Marquardt on the Lie manifold `SE(3)` with Schur complement elimination and a
/// configurable [`RobustLoss`] (`Huber` or `Cauchy` IRLS): returns final robust cost.
pub fn adjust_with_loss(
    cameras: &mut [Camera],
    points: &mut [Vector],
    sightings: &[Sighting],
    options: &Options,
    loss: RobustLoss,
) -> f64 {
    let layout = Layout::of(cameras.len(), options);
    let n = layout.size;
    let count = points.len();
    let mut by_point: Vec<Vec<u32>> = vec![Vec::new(); count];
    for (index, sighting) in sightings.iter().enumerate() {
        by_point[sighting.point as usize].push(index as u32);
    }
    let mut now = cost_with_loss(cameras, points, sightings, loss);
    if n == 0 && options.fixed_points {
        return now;
    }
    // Standing a camera back moves every camera and point with it, so it is done only where
    // nothing is held: a held camera or held points would be moved off where they were told to stay.
    let nothing_held = !options.fixed_points && layout.start.iter().all(Option::is_some);
    let back_to = options
        .back_to
        .filter(|index| nothing_held && *index < cameras.len())
        .map(|index| (index, cameras[index].view));
    let mut damping = 1e-4;
    for _ in 0..options.iterations {
        let gauge = Gauge::at(cameras, points, &layout, options);
        let tied = (&*cameras, &*points, sightings, by_point.as_slice());
        // Build by chunks of points when a copy of the camera system for each is small enough.
        let (base_s, base_b, systems) = if n <= 700 && count >= 512 {
            let chunks = rayon::current_num_threads().clamp(1, 16);
            let per = count.div_ceil(chunks);
            let parts: Vec<(Vec<f64>, Vec<f64>, Vec<PointSystem>)> = (0..chunks)
                .into_par_iter()
                .map(|chunk| {
                    let (mut s, mut b) = (vec![0.0; n * n], vec![0.0; n]);
                    let systems = (chunk * per..((chunk + 1) * per).min(count))
                        .map(|index| {
                            point_system(index, tied, (&layout, options, loss), &mut s, &mut b)
                        })
                        .collect();
                    (s, b, systems)
                })
                .collect();
            let (mut s, mut b) = (vec![0.0; n * n], vec![0.0; n]);
            let mut systems = Vec::with_capacity(count);
            for (part_s, part_b, part) in parts {
                s.iter_mut().zip(part_s).for_each(|(x, y)| *x += y);
                b.iter_mut().zip(part_b).for_each(|(x, y)| *x += y);
                systems.extend(part);
            }
            (s, b, systems)
        } else {
            let (mut s, mut b) = (vec![0.0; n * n], vec![0.0; n]);
            let systems = (0..count)
                .map(|index| point_system(index, tied, (&layout, options, loss), &mut s, &mut b))
                .collect();
            (s, b, systems)
        };
        let mean = ((0..n).map(|i| base_s[i * n + i]).sum::<f64>() / n.max(1) as f64).max(1e-12);
        let mut improved = false;
        for _ in 0..12 {
            let mut s = base_s.clone();
            let mut rhs = base_b.clone();
            for i in 0..n {
                let d = s[i * n + i];
                s[i * n + i] = d + damping * d.max(1e-6 * mean);
            }
            let invert_pt = |system: &PointSystem| {
                let mut v = system.v;
                let mean = (v[0][0] + v[1][1] + v[2][2]) / 3.0;
                for k in 0..3 {
                    v[k][k] += damping * v[k][k].max(1e-6 * mean.max(1e-12)) + 1e-12;
                }
                inverse(&v)
            };
            let inverses: Vec<Option<Matrix>> = if options.fixed_points {
                vec![None; count]
            } else if count >= 512 {
                systems.par_iter().map(invert_pt).collect()
            } else {
                systems.iter().map(invert_pt).collect()
            };
            if !options.fixed_points {
                let reduce = |range: std::ops::Range<usize>, s: &mut [f64], rhs: &mut [f64]| {
                    for j in range {
                        let (Some(vi), system) = (&inverses[j], &systems[j]) else {
                            continue;
                        };
                        let vb = apply(vi, system.b);
                        let wv: Vec<Vector> = system.w.iter().map(|(_, w)| apply(vi, *w)).collect();
                        for (a, (ia, wa)) in system.w.iter().enumerate() {
                            rhs[*ia] -= dot(*wa, vb);
                            for (ib, wb) in &system.w[a..] {
                                let d = dot(wv[a], *wb);
                                s[ia * n + ib] -= d;
                                if ia != ib {
                                    s[ib * n + ia] -= d;
                                }
                            }
                        }
                    }
                };
                let chunks = rayon::current_num_threads().clamp(1, 8);
                if n <= 1200 && count >= 512 && chunks > 1 {
                    let per = count.div_ceil(chunks);
                    let parts: Vec<(Vec<f64>, Vec<f64>)> = (0..chunks)
                        .into_par_iter()
                        .map(|chunk| {
                            let (mut ds, mut dr) = (vec![0.0; n * n], vec![0.0; n]);
                            reduce(
                                chunk * per..((chunk + 1) * per).min(count),
                                &mut ds,
                                &mut dr,
                            );
                            (ds, dr)
                        })
                        .collect();
                    for (ds, dr) in parts {
                        if n * n >= 16_384 {
                            s.par_iter_mut()
                                .zip(ds.par_iter())
                                .for_each(|(x, y)| *x += y);
                        } else {
                            s.iter_mut().zip(ds.iter()).for_each(|(x, y)| *x += y);
                        }
                        rhs.iter_mut().zip(dr).for_each(|(x, y)| *x += y);
                    }
                } else {
                    reduce(0..count, &mut s, &mut rhs);
                }
            }
            if let Some(gauge) = &gauge {
                gauge.reduced.project_gradient(&mut rhs);
            }
            let mut step = rhs;
            if n > 0 && !solve_positive(&mut s, n, &mut step) {
                damping *= 10.0;
                continue;
            }
            // Each point's step, from the cameras'.
            let mut shifts: Vec<Vector> = vec![[0.0; 3]; count];
            if !options.fixed_points {
                let shift_of = |(j, shift): (usize, &mut Vector)| {
                    let Some(vi) = &inverses[j] else {
                        return;
                    };
                    let system = &systems[j];
                    let mut b = system.b;
                    for (i, w) in &system.w {
                        b = minus(b, times(*w, step[*i]));
                    }
                    *shift = apply(vi, b);
                };
                if count >= 512 {
                    shifts.par_iter_mut().enumerate().for_each(shift_of);
                } else {
                    shifts.iter_mut().enumerate().for_each(shift_of);
                }
            }
            if let Some(gauge) = &gauge {
                gauge.project((&mut step, &mut shifts), cameras, points, &layout);
            }
            let mut moved: Vec<Camera> = cameras.to_vec();
            for (index, camera) in moved.iter_mut().enumerate() {
                if let Some(start) = layout.start[index] {
                    let xi = [
                        step[start],
                        step[start + 1],
                        step[start + 2],
                        step[start + 3],
                        step[start + 4],
                        step[start + 5],
                    ];
                    camera.view = se3_left_update(&camera.view, xi);
                }
                if let Some(focal) = layout.focal.or(layout.own[index]) {
                    camera.focal *= step[focal].clamp(-0.5, 0.5).exp();
                }
            }
            let placed: Vec<Vector> = points
                .iter()
                .zip(&shifts)
                .map(|(point, shift)| add(*point, *shift))
                .collect();
            let then = cost_with_loss(&moved, &placed, sightings, loss);
            if then.is_finite() && then < now {
                cameras.copy_from_slice(&moved);
                points.copy_from_slice(&placed);
                let gain = now - then;
                now = then;
                damping = (damping / 3.0).max(1e-9);
                improved = gain > 1e-6 * now.max(1e-12);
                break;
            }
            damping *= 4.0;
        }
        if !improved {
            break;
        }
    }
    if let Some((index, view)) = back_to
        && cameras[index].view != view
    {
        moved_back(cameras, points, index, view);
    }
    now
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::views::Draws;

    /// Parts of a span, from a seeded draw.
    fn parts(seed: u64) -> impl FnMut() -> f64 {
        let mut state = Draws::new(seed);
        move || state.part()
    }

    #[test]
    fn it_finds_its_way_back_from_noise() {
        let mut part = parts(99);
        let truth: Vec<Vector> = (0..80)
            .map(|_| [part() * 6.0, part() * 4.0, 6.0 + part() * 4.0])
            .collect();
        let focal = 900.0;
        let true_cameras: Vec<Camera> = (0..6)
            .map(|index| {
                let i = index as f64;
                Camera {
                    view: View {
                        turn: rotation([0.0, -0.05 * i, 0.01 * i]),
                        place: [0.3 * i, 0.05 * i, 0.0],
                    },
                    focal,
                }
            })
            .collect();
        let mut sightings = Vec::new();
        for (c, camera) in true_cameras.iter().enumerate() {
            for (p, point) in truth.iter().enumerate() {
                sightings.push(Sighting {
                    camera: c as u32,
                    point: p as u32,
                    at: off(camera, *point, [0.0, 0.0]).unwrap(),
                });
            }
        }
        let mut cameras = true_cameras.clone();
        for (index, camera) in cameras.iter_mut().enumerate().skip(2) {
            let i = index as f64;
            camera.view.turn = product(&rotation([0.01, -0.003 * i, 0.005]), &camera.view.turn);
            camera.view.place = add(camera.view.place, [0.02, -0.03, 0.01]);
        }
        let mut points: Vec<Vector> = truth
            .iter()
            .map(|point| add(*point, [part() * 0.1, part() * 0.1, part() * 0.2]))
            .collect();
        let cost = adjust(
            &mut cameras,
            &mut points,
            &sightings,
            &Options {
                free_focal: false,
                own_focals: false,
                fixed_points: false,
                fixed: vec![true, true, false, false, false, false],
                back_to: None,
                huber: 2.0,
                iterations: 50,
            },
        );
        assert!((cost / sightings.len() as f64).sqrt() < 1e-4, "{cost}");
    }

    #[test]
    fn the_same_sightings_cost_the_same_whichever_threads_add_them_up() {
        let mut part = parts(5);
        let points: Vec<Vector> = (0..400)
            .map(|_| [part() * 6.0, part() * 4.0, 6.0 + part() * 4.0])
            .collect();
        let cameras: Vec<Camera> = (0..40)
            .map(|index| Camera {
                view: View {
                    turn: rotation([0.0, -0.01 * index as f64, 0.0]),
                    place: [0.05 * index as f64, 0.0, 0.0],
                },
                focal: 900.0,
            })
            .collect();
        let mut sightings = Vec::new();
        for (c, camera) in cameras.iter().enumerate() {
            for (p, point) in points.iter().enumerate() {
                let at = off(camera, *point, [0.0, 0.0]).unwrap();
                sightings.push(Sighting {
                    camera: c as u32,
                    point: p as u32,
                    at: [at[0] + part(), at[1] + part()],
                });
            }
        }
        let options = Options {
            free_focal: false,
            own_focals: false,
            fixed_points: false,
            fixed: vec![true],
            back_to: None,
            huber: 0.5,
            iterations: 1,
        };
        // Other work on the same threads, as the tests beside this one are: it is what moves the
        // places a sum taken up by any thread is split at.
        let busy = std::sync::atomic::AtomicBool::new(true);
        let costs: std::collections::BTreeSet<u64> = std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    while busy.load(std::sync::atomic::Ordering::Relaxed) {
                        let _: f64 = (0..2000).into_par_iter().map(|i| (i as f64).sqrt()).sum();
                    }
                });
            }
            let costs = (0..2000)
                .map(|_| {
                    cost_with_loss(
                        &cameras,
                        &points,
                        &sightings,
                        RobustLoss::Huber(options.huber),
                    )
                    .to_bits()
                })
                .collect();
            busy.store(false, std::sync::atomic::Ordering::Relaxed);
            costs
        });
        assert_eq!(costs.len(), 1, "{costs:?}");
    }

    /// Cameras along a line looking at a cloud of points, what they see with `noise` pixels of
    /// wander, and a start some way off: every camera but the first turned and moved, every point
    /// moved.
    fn shaken(
        seed: u64,
        count: (usize, usize),
        noise: f64,
    ) -> (Vec<Camera>, Vec<Vector>, Vec<Sighting>) {
        let mut part = parts(seed);
        let truth: Vec<Vector> = (0..count.1)
            .map(|_| [part() * 6.0, part() * 4.0, 7.0 + part() * 4.0])
            .collect();
        let cameras: Vec<Camera> = (0..count.0)
            .map(|index| {
                let i = 7.0 * index as f64 / (count.0 - 1) as f64;
                Camera {
                    view: View {
                        turn: rotation([0.02 * i, -0.05 * i, 0.015 * i]),
                        place: [0.35 * i, 0.06 * i, -0.05 * i],
                    },
                    focal: 850.0,
                }
            })
            .collect();
        let mut sightings = Vec::new();
        for (c, camera) in cameras.iter().enumerate() {
            for (p, point) in truth.iter().enumerate() {
                let at = off(camera, *point, [0.0, 0.0]).unwrap();
                let mut wander = || (0..12).map(|_| part()).sum::<f64>() * noise;
                sightings.push(Sighting {
                    camera: c as u32,
                    point: p as u32,
                    at: [at[0] + wander(), at[1] + wander()],
                });
            }
        }
        let mut start = cameras;
        for (index, camera) in start.iter_mut().enumerate().skip(1) {
            let i = index as f64;
            camera.view = se3_left_update(
                &camera.view,
                [0.015 * (i * 0.3).sin(), -0.012, 0.01, 0.04, -0.03, 0.02],
            );
        }
        let points = truth
            .iter()
            .map(|point| add(*point, [part() * 0.12, part() * 0.12, part() * 0.25]))
            .collect();
        (start, points, sightings)
    }

    fn free(cameras: usize, iterations: usize, back_to: Option<usize>) -> Options {
        Options {
            free_focal: false,
            own_focals: false,
            fixed_points: false,
            fixed: vec![false; cameras],
            back_to,
            huber: 2.0,
            iterations,
        }
    }

    /// The middle of `points`, and how far they spread about it.
    fn middle_and_spread(points: &[Vector]) -> (Vector, f64) {
        let middle = times(
            points.iter().fold([0.0; 3], |sum, point| add(sum, *point)),
            1.0 / points.len() as f64,
        );
        let spread: f64 = points
            .iter()
            .map(|point| dot(minus(*point, middle), minus(*point, middle)))
            .sum();
        (middle, (spread / points.len() as f64).sqrt())
    }

    #[test]
    fn a_step_has_no_part_that_only_turns_moves_or_scales_the_whole() {
        for seed in [3, 17, 2026] {
            for noise in [0.0, 0.5, 2.0] {
                let (start_cameras, start_points, sightings) = shaken(seed, (8, 120), noise);
                // With no camera fixed, none of the step is along a turn, a move or a scaling of
                // everything; with the first fixed, none is along a scaling about it.
                let mut pinned = free(8, 1, None);
                pinned.fixed[0] = true;
                for (options, centre) in [
                    (free(8, 1, None), None),
                    (pinned, Some(start_cameras[0].view.place)),
                ] {
                    let (mut cameras, mut points) = (start_cameras.clone(), start_points.clone());
                    adjust(&mut cameras, &mut points, &sightings, &options);
                    let from = centre.unwrap_or([0.0; 3]);
                    let pairs: Vec<(Vector, Vector)> = start_points
                        .iter()
                        .zip(&points)
                        .map(|(was, now)| (minus(*was, from), minus(*now, *was)))
                        .collect();
                    let size: f64 = pairs.iter().map(|(x, d)| length(*x) * length(*d)).sum();
                    assert!(size > 1e-3, "the step moved nothing: {size}");
                    let scaled: f64 = pairs.iter().map(|(x, d)| dot(*x, *d)).sum();
                    let mut along = vec![scaled.abs()];
                    if centre.is_none() {
                        let moved = pairs.iter().fold([0.0; 3], |sum, (_, d)| add(sum, *d));
                        let turned = pairs
                            .iter()
                            .fold([0.0; 3], |sum, (x, d)| add(sum, cross(*x, *d)));
                        along.extend([length(moved), length(turned)]);
                    }
                    for part in along {
                        assert!(part < 1e-10 * size, "{seed} {noise}: {part} of {size}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_freedom_changes_no_sighting_and_is_taken_out_as_the_shared_connection_would() {
        let (cameras, points, sightings) = shaken(7, (6, 40), 0.5);
        let mut part = parts(8);
        let mut pinned = free(6, 1, None);
        pinned.fixed[0] = true;
        for options in [free(6, 1, None), pinned] {
            let layout = Layout::of(cameras.len(), &options);
            let gauge = Gauge::at(&cameras, &points, &layout, &options).expect("a freedom");
            let about = gauge.about;
            let generators: Vec<Generator> = if options.fixed[0] {
                vec![([0.0; 3], [0.0; 3], 1.0)]
            } else {
                vec![
                    ([1.0, 0.0, 0.0], [0.0; 3], 0.0),
                    ([0.0, 1.0, 0.0], [0.0; 3], 0.0),
                    ([0.0, 0.0, 1.0], [0.0; 3], 0.0),
                    ([0.0; 3], [1.0, 0.0, 0.0], 0.0),
                    ([0.0; 3], [0.0, 1.0, 0.0], 0.0),
                    ([0.0; 3], [0.0, 0.0, 1.0], 0.0),
                    ([0.0; 3], [0.0; 3], 1.0),
                ]
            };
            let n = layout.size;
            let columns: Vec<Vec<f64>> = generators
                .iter()
                .map(|generator| {
                    let mut column = vec![0.0; n];
                    for (index, camera) in cameras.iter().enumerate() {
                        if let Some(start) = layout.start[index] {
                            let xi = camera_part(&camera.view, *generator, about);
                            column[start..start + 6].copy_from_slice(&xi);
                        }
                    }
                    let (a, b, sigma) = *generator;
                    for point in &points {
                        let x = minus(*point, about);
                        column.extend(add(add(cross(a, x), b), times(x, sigma)));
                    }
                    column
                })
                .collect();
            // Along each generator no sighting moves, to first order.
            let step = 1e-6;
            for column in &columns {
                let moved: Vec<Camera> = cameras
                    .iter()
                    .enumerate()
                    .map(|(index, camera)| {
                        let Some(start) = layout.start[index] else {
                            return *camera;
                        };
                        let xi = std::array::from_fn(|k| step * column[start + k]);
                        Camera {
                            view: se3_left_update(&camera.view, xi),
                            ..*camera
                        }
                    })
                    .collect();
                for sighting in &sightings {
                    let (c, p) = (sighting.camera as usize, sighting.point as usize);
                    let shifted = add(
                        points[p],
                        times(
                            [
                                column[n + 3 * p],
                                column[n + 3 * p + 1],
                                column[n + 3 * p + 2],
                            ],
                            step,
                        ),
                    );
                    let before = off(&cameras[c], points[p], sighting.at).unwrap();
                    let after = off(&moved[c], shifted, sighting.at).unwrap();
                    let change = (after[0] - before[0]).hypot(after[1] - before[1]);
                    assert!(change < 1e-6, "a sighting moved by {change} px");
                }
            }
            // The step it keeps is the one `GaugeConnection` keeps, in the points' metric.
            let mut weight = vec![0.0; n];
            weight.extend(vec![1.0; 3 * points.len()]);
            let connection = GaugeConnection::from_weighted(weight, columns);
            let mut camera_step: Vec<f64> = (0..n).map(|_| part()).collect();
            let mut shifts: Vec<Vector> = points.iter().map(|_| [part(), part(), part()]).collect();
            let mut whole = camera_step.clone();
            whole.extend(shifts.iter().flatten());
            connection.project_step(&mut whole);
            gauge.project((&mut camera_step, &mut shifts), &cameras, &points, &layout);
            let ours: Vec<f64> = camera_step
                .into_iter()
                .chain(shifts.into_iter().flatten())
                .collect();
            for (a, b) in ours.iter().zip(&whole) {
                assert!((a - b).abs() < 1e-12, "{a} against {b}");
            }
        }
    }

    #[test]
    fn a_solve_with_no_camera_fixed_fits_as_well_and_leaves_the_whole_where_it_was() {
        for seed in [3, 17, 2026] {
            let (start_cameras, start_points, sightings) = shaken(seed, (8, 120), 0.5);
            let rms = |cost: f64| (cost / sightings.len() as f64).sqrt();
            let mut held = (start_cameras.clone(), start_points.clone());
            let mut pinned = free(8, 50, None);
            pinned.fixed[0] = true;
            let held_cost = adjust(&mut held.0, &mut held.1, &sightings, &pinned);
            let (mut cameras, mut points) = (start_cameras.clone(), start_points.clone());
            let cost = adjust(&mut cameras, &mut points, &sightings, &free(8, 50, None));
            // The same fit: turning, moving or scaling the whole changes no sighting.
            assert!(
                (rms(cost) - rms(held_cost)).abs() <= 1e-6 * rms(held_cost),
                "{} against {}",
                rms(cost),
                rms(held_cost)
            );
            // The points' middle stays where it was; their spread grows only by what the
            // sightings move each point, to second order.
            let (was, was_spread) = middle_and_spread(&start_points);
            let (now, now_spread) = middle_and_spread(&points);
            assert!(
                length(minus(now, was)) < 1e-12 * (1.0 + length(was)),
                "{now:?} {was:?}"
            );
            assert!(
                (now_spread / was_spread - 1.0).abs() < 5e-3,
                "{now_spread} {was_spread}"
            );
            // Brought back to its first camera, it is the solve that held that camera, but for
            // the size of everything about it.
            let (mut back_cameras, mut back_points) = (start_cameras.clone(), start_points);
            adjust(
                &mut back_cameras,
                &mut back_points,
                &sightings,
                &free(8, 50, Some(0)),
            );
            assert_eq!(back_cameras[0].view, start_cameras[0].view);
            let centre = start_cameras[0].view.place;
            let rays: Vec<(Vector, Vector)> = back_points
                .iter()
                .zip(&held.1)
                .map(|(a, b)| (minus(*a, centre), minus(*b, centre)))
                .collect();
            let scale = rays.iter().map(|(a, b)| dot(*a, *b)).sum::<f64>()
                / rays.iter().map(|(a, _)| dot(*a, *a)).sum::<f64>();
            for (a, b) in &rays {
                let off = length(minus(times(*a, scale), *b));
                assert!(off < 1e-4 * length(*b), "{off}: {a:?} {b:?}");
            }
            for camera in &back_cameras {
                let rtr = product(&transposed(&camera.view.turn), &camera.view.turn);
                for r in 0..3 {
                    for c in 0..3 {
                        let target = if r == c { 1.0 } else { 0.0 };
                        assert!((rtr[r][c] - target).abs() < 1e-12, "{rtr:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_camera_that_stays_is_not_moved_by_standing_another_back() {
        let (start_cameras, start_points, sightings) = shaken(17, (8, 120), 0.5);
        let mut held = free(8, 20, None);
        held.fixed[3] = true;
        let mut plain = (start_cameras.clone(), start_points.clone());
        adjust(&mut plain.0, &mut plain.1, &sightings, &held);
        held.back_to = Some(0);
        let (mut cameras, mut points) = (start_cameras.clone(), start_points);
        adjust(&mut cameras, &mut points, &sightings, &held);
        assert_eq!(cameras[3].view, start_cameras[3].view);
        for (camera, was) in cameras.iter().zip(&plain.0) {
            assert_eq!(camera.view, was.view);
        }
        assert_eq!(points, plain.1);
    }

    #[test]
    fn a_solve_with_no_camera_fixed_comes_out_the_same_every_time() {
        let (start_cameras, start_points, sightings) = shaken(41, (20, 600), 1.0);
        let run = || {
            let (mut cameras, mut points) = (start_cameras.clone(), start_points.clone());
            let cost = adjust(
                &mut cameras,
                &mut points,
                &sightings,
                &free(20, 20, Some(0)),
            );
            let mut bits = vec![cost.to_bits()];
            for camera in &cameras {
                bits.extend(camera.view.turn.iter().flatten().map(|v| v.to_bits()));
                bits.extend(camera.view.place.iter().map(|v| v.to_bits()));
            }
            bits.extend(points.iter().flatten().map(|v| v.to_bits()));
            bits
        };
        let first = run();
        for _ in 0..3 {
            assert!(run() == first);
        }
    }

    /// Dense full-Hessian `(6C + 3P) × (6C + 3P)` LM reference solver on `SE(3)` for verifying
    /// Schur-complement accuracy and asymptotic speedup invariant.
    fn adjust_dense_reference(
        cameras: &mut [Camera],
        points: &mut [Vector],
        sightings: &[Sighting],
        options: &Options,
        loss: RobustLoss,
    ) -> f64 {
        let layout = Layout::of(cameras.len(), options);
        let nc = layout.size;
        let np = points.len() * 3;
        let total = nc + np;
        let mut now = cost_with_loss(cameras, points, sightings, loss);
        let mut damping = 1e-4;
        for _ in 0..options.iterations {
            let mut h = vec![0.0f64; total * total];
            let mut g = vec![0.0f64; total];
            for s in sightings {
                let c_idx = s.camera as usize;
                let p_idx = s.point as usize;
                let cam = &cameras[c_idx];
                let seen = cam.view.seen(points[p_idx]);
                if seen[2] <= 1e-9 {
                    continue;
                }
                let inv_z = 1.0 / seen[2];
                let landed = [cam.focal * seen[0] * inv_z, cam.focal * seen[1] * inv_z];
                let r = [landed[0] - s.at[0], landed[1] - s.at[1]];
                let w = loss.weight(r[0].hypot(r[1]));
                let a = [
                    [cam.focal * inv_z, 0.0, -cam.focal * seen[0] * inv_z * inv_z],
                    [0.0, cam.focal * inv_z, -cam.focal * seen[1] * inv_z * inv_z],
                ];
                let mut terms: Vec<(usize, [f64; 2])> = Vec::with_capacity(10);
                if let Some(st) = layout.start[c_idx] {
                    let k = skew(seen);
                    for axis in 0..3 {
                        let d = [-k[0][axis], -k[1][axis], -k[2][axis]];
                        terms.push((st + axis, [dot(a[0], d), dot(a[1], d)]));
                    }
                    for axis in 0..3 {
                        terms.push((st + 3 + axis, [a[0][axis], a[1][axis]]));
                    }
                }
                let jp = [
                    apply_back(&cam.view.turn, a[0]),
                    apply_back(&cam.view.turn, a[1]),
                ];
                let p_base = nc + p_idx * 3;
                for axis in 0..3 {
                    terms.push((p_base + axis, [jp[0][axis], jp[1][axis]]));
                }
                for (i, ji) in &terms {
                    g[*i] -= w * (ji[0] * r[0] + ji[1] * r[1]);
                    for (j, jj) in &terms {
                        h[i * total + j] += w * (ji[0] * jj[0] + ji[1] * jj[1]);
                    }
                }
            }
            let mean = ((0..total).map(|i| h[i * total + i]).sum::<f64>() / total.max(1) as f64)
                .max(1e-12);
            let mut improved = false;
            for _ in 0..10 {
                let mut hd = h.clone();
                for i in 0..total {
                    let d = hd[i * total + i];
                    hd[i * total + i] = d + damping * d.max(1e-6 * mean) + 1e-12;
                }
                let mut step = g.clone();
                if !solve_positive(&mut hd, total, &mut step) {
                    damping *= 10.0;
                    continue;
                }
                let mut moved = cameras.to_vec();
                for (i, cam) in moved.iter_mut().enumerate() {
                    if let Some(st) = layout.start[i] {
                        cam.view = se3_left_update(
                            &cam.view,
                            [
                                step[st],
                                step[st + 1],
                                step[st + 2],
                                step[st + 3],
                                step[st + 4],
                                step[st + 5],
                            ],
                        );
                    }
                }
                let mut placed = points.to_vec();
                for (p_idx, pt) in placed.iter_mut().enumerate() {
                    let b = nc + p_idx * 3;
                    *pt = add(*pt, [step[b], step[b + 1], step[b + 2]]);
                }
                let then = cost_with_loss(&moved, &placed, sightings, loss);
                if then.is_finite() && then < now {
                    cameras.copy_from_slice(&moved);
                    points.copy_from_slice(&placed);
                    let gain = now - then;
                    now = then;
                    damping = (damping / 3.0).max(1e-9);
                    improved = gain > 1e-6 * now.max(1e-12);
                    break;
                }
                damping *= 4.0;
            }
            if !improved {
                break;
            }
        }
        now
    }

    #[test]
    fn wave7_se3_schur_matches_or_beats_dense_lm_and_cauchy_rejects_outliers() {
        let mut part = parts(2026);
        let truth: Vec<Vector> = (0..120)
            .map(|_| [part() * 6.0, part() * 4.0, 7.0 + part() * 4.0])
            .collect();
        let focal = 850.0;
        let true_cams: Vec<Camera> = (0..8)
            .map(|i| {
                let fi = i as f64;
                Camera {
                    view: View {
                        turn: rotation([0.02 * fi, -0.05 * fi, 0.015 * fi]),
                        place: [0.35 * fi, 0.06 * fi, -0.05 * fi],
                    },
                    focal,
                }
            })
            .collect();
        let mut sightings = Vec::new();
        for (c, cam) in true_cams.iter().enumerate() {
            for (p, pt) in truth.iter().enumerate() {
                sightings.push(Sighting {
                    camera: c as u32,
                    point: p as u32,
                    at: off(cam, *pt, [0.0, 0.0]).unwrap(),
                });
            }
        }
        let mut init_cams = true_cams.clone();
        for (i, cam) in init_cams.iter_mut().enumerate().skip(2) {
            cam.view = se3_left_update(
                &cam.view,
                [
                    0.015 * (i as f64 * 0.3).sin(),
                    -0.012,
                    0.01,
                    0.04,
                    -0.03,
                    0.02,
                ],
            );
        }
        let init_pts: Vec<Vector> = truth
            .iter()
            .map(|pt| add(*pt, [part() * 0.12, part() * 0.12, part() * 0.25]))
            .collect();
        let opts = Options {
            free_focal: false,
            own_focals: false,
            fixed_points: false,
            fixed: vec![true, true, false, false, false, false, false, false],
            back_to: None,
            huber: 2.0,
            iterations: 25,
        };

        // 1. Compare Schur Complement SE(3) LM vs Dense full-Hessian SE(3) LM.
        let mut schur_cams = init_cams.clone();
        let mut schur_pts = init_pts.clone();
        let _ = take_cholesky_work();
        let schur_cost = adjust_with_loss(
            &mut schur_cams,
            &mut schur_pts,
            &sightings,
            &opts,
            RobustLoss::Huber(2.0),
        );
        let schur_work = take_cholesky_work();

        let mut dense_cams = init_cams.clone();
        let mut dense_pts = init_pts.clone();
        let _ = take_cholesky_work();
        let dense_cost = adjust_dense_reference(
            &mut dense_cams,
            &mut dense_pts,
            &sightings,
            &opts,
            RobustLoss::Huber(2.0),
        );
        let dense_work = take_cholesky_work();

        let schur_rmse = (schur_cost / sightings.len() as f64).sqrt();
        let dense_rmse = (dense_cost / sightings.len() as f64).sqrt();
        assert!(
            schur_rmse <= dense_rmse + 1e-4 && schur_rmse < 1e-3,
            "Schur RMSE ({schur_rmse:.3e}) worse than dense ({dense_rmse:.3e})"
        );
        assert!(
            schur_work > 0 && schur_work * 100 < dense_work,
            "Schur LM Cholesky work ({schur_work}) should be >100x smaller than dense LM ({dense_work})"
        );
        // Verify exact SO(3) orthogonality `R^T R = I` for every camera.
        for cam in &schur_cams {
            let rtr = product(&transposed(&cam.view.turn), &cam.view.turn);
            for r in 0..3 {
                for c in 0..3 {
                    let target = if r == c { 1.0 } else { 0.0 };
                    assert!(
                        (rtr[r][c] - target).abs() < 1e-12,
                        "SO(3) orthogonality drifted: {rtr:?}"
                    );
                }
            }
        }

        // 2. Cauchy IRLS robustness with 12% gross 60px outliers.
        let mut noisy_sightings = sightings.clone();
        let mut is_outlier = vec![false; noisy_sightings.len()];
        for (idx, s) in noisy_sightings.iter_mut().enumerate() {
            if idx % 9 == 0 {
                s.at[0] += 60.0;
                s.at[1] -= 45.0;
                is_outlier[idx] = true;
            }
        }
        let mut cauchy_cams = init_cams;
        let mut cauchy_pts = init_pts;
        let _ = adjust_with_loss(
            &mut cauchy_cams,
            &mut cauchy_pts,
            &noisy_sightings,
            &opts,
            RobustLoss::Cauchy(1.5),
        );
        let (mut inlier_se, mut inlier_n) = (0.0, 0usize);
        for (idx, s) in noisy_sightings.iter().enumerate() {
            if !is_outlier[idx] {
                let err = off(
                    &cauchy_cams[s.camera as usize],
                    cauchy_pts[s.point as usize],
                    s.at,
                )
                .expect("in front");
                inlier_se += err[0] * err[0] + err[1] * err[1];
                inlier_n += 1;
            }
        }
        let inlier_rmse = (inlier_se / inlier_n as f64).sqrt();
        assert!(
            inlier_rmse < 0.05,
            "Cauchy SE(3) BA failed to reject gross outliers: inlier_rmse={inlier_rmse:.4}"
        );
    }

    #[test]
    fn lie_left_jacobian_and_exp_match_gauge_geom_sign_convention() {
        let omegas = [
            [0.0, 0.0, 0.0],
            [1e-10, -2e-10, 3e-10],
            [1e-5, 2e-5, -1.5e-5],
            [0.3, -0.5, 0.4],
            [-1.2, 0.8, -1.5],
        ];
        let rho = [0.7, -1.3, 2.1];
        for omega in omegas {
            let v_mat = so3_left_jacobian(omega);
            let via_mat = apply(&v_mat, rho);
            let via_lie = gauge_geom::lie::left_jacobian_apply(omega, rho);
            let roundtrip = gauge_geom::lie::left_jacobian_inv_apply(omega, via_mat);
            assert!(
                length(minus(via_mat, via_lie)) < 1e-14,
                "left Jacobian mismatch for {omega:?}"
            );
            assert!(
                length(minus(roundtrip, rho)) < 1e-13,
                "left Jacobian inverse mismatch for {omega:?}"
            );

            // Verify exact sign convention: `exp([ω]×) v == Quat::exp(ω).rotate_vec(v)`.
            let r_mat = apply(&rotation(omega), rho);
            let r_quat = gauge_geom::lie::Quat::exp(omega).rotate_vec(rho);
            assert!(
                length(minus(r_mat, r_quat)) < 1e-13,
                "SO(3) exp sign mismatch for {omega:?}: mat={r_mat:?} quat={r_quat:?}"
            );
        }
    }
}
