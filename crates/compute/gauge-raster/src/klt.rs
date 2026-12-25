//! Sparse point tracking in the Kanade–Lucas–Tomasi family, written from the literature:
//!
//! - Lucas & Kanade (1981): a window around the point is assumed to move by a pure translation,
//!   found by Gauss–Newton steps on the squared intensity difference. Each step solves the 2 × 2
//!   normal equations whose matrix is the gradient structure tensor of the window.
//! - Shi & Tomasi, "Good Features to Track" (CVPR 1994): the window is only trusted when that
//!   tensor's smaller eigenvalue is large enough, i.e. it has texture in two directions.
//! - Bouguet, "Pyramidal Implementation of the Lucas Kanade Feature Tracker" (2000): the
//!   translation is estimated coarse to fine, the motion found on each level doubled into the
//!   starting point of the next finer one, so large motions stay within the window's reach.
//! - Kalal, Mikolajczyk & Matas, "Forward-Backward Error" (ICPR 2010): a result is kept only when
//!   tracking it back lands near where it started.
//!
//! Images are single-channel [`Plane`]s, normally luma at a reduced size
//! ([`GrayPyramid::from_plane`]); positions use the plane convention (cell `i` spans `[i, i + 1)`).

use rayon::prelude::*;

use crate::plane::Plane;

/// Successively halved copies of one image (finest first) with their x and y derivatives.
#[derive(Clone, Debug, Default)]
pub struct GrayPyramid {
    pub levels: Vec<Plane>,
    pub grads: Vec<(Plane, Plane)>,
}

/// Levels are not halved further once either side is under this many cells.
const SMALLEST_SIDE: usize = 16;

impl GrayPyramid {
    /// `base` and up to `levels` halvings of it.
    pub fn from_plane(base: Plane, levels: usize) -> GrayPyramid {
        let mut stack = vec![base];
        while stack.len() <= levels {
            let Some(next) = stack
                .last()
                .filter(|top| top.w.min(top.h) >= SMALLEST_SIDE)
                .map(Plane::downsample)
            else {
                break;
            };
            stack.push(next);
        }
        let grads = stack.par_iter().map(Plane::gradients).collect();
        GrayPyramid {
            levels: stack,
            grads,
        }
    }

    /// Width of the finest level (0 when empty).
    pub fn width(&self) -> usize {
        self.levels.first().map_or(0, |finest| finest.w)
    }

    /// Height of the finest level (0 when empty).
    pub fn height(&self) -> usize {
        self.levels.first().map_or(0, |finest| finest.h)
    }
}

/// How each point is tracked.
#[derive(Clone, Copy, Debug)]
pub struct LkOpts {
    /// Half the side of the square window, which is `2 * radius + 1` cells across.
    pub radius: i32,
    /// Most Gauss–Newton steps per pyramid level.
    pub iterations: usize,
    /// A level is finished once a step moves less than this (cells).
    pub epsilon: f64,
    /// Smallest acceptable mean (per window cell) of the structure tensor's lesser eigenvalue.
    pub min_eigen: f64,
    /// Largest distance (finest-level cells) between a point and its forward-then-backward track;
    /// 0 skips the backward track.
    pub fb_max: f64,
}

impl Default for LkOpts {
    fn default() -> Self {
        LkOpts {
            radius: 5,
            iterations: 20,
            epsilon: 0.01,
            min_eigen: 1e-5,
            fb_max: 1.0,
        }
    }
}

/// One channel of `plane` at a continuous position.
#[inline]
fn read(plane: &Plane, x: f64, y: f64) -> f32 {
    let mut one = [0.0f32; 1];
    plane.sample(x, y, &mut one);
    one[0]
}

/// Window offsets in scan order (rows top to bottom, each left to right).
fn window(radius: i32) -> impl Iterator<Item = (f64, f64)> {
    (-radius..=radius).flat_map(move |dy| (-radius..=radius).map(move |dx| (dx as f64, dy as f64)))
}

/// What one pyramid level knows about the window in the first image: its values, its
/// derivatives, and their structure tensor `[[xx, xy], [xy, yy]]`.
struct Template {
    value: Vec<f32>,
    dx: Vec<f32>,
    dy: Vec<f32>,
    xx: f64,
    xy: f64,
    yy: f64,
}

impl Template {
    fn new(radius: i32) -> Self {
        let cells = ((2 * radius + 1) * (2 * radius + 1)) as usize;
        Template {
            value: Vec::with_capacity(cells),
            dx: Vec::with_capacity(cells),
            dy: Vec::with_capacity(cells),
            xx: 0.0,
            xy: 0.0,
            yy: 0.0,
        }
    }

    /// Fill from `image` and its derivative planes around `centre`.
    fn load(&mut self, image: &Plane, grad: &(Plane, Plane), centre: [f64; 2], radius: i32) {
        self.value.clear();
        self.dx.clear();
        self.dy.clear();
        (self.xx, self.xy, self.yy) = (0.0, 0.0, 0.0);
        for (ox, oy) in window(radius) {
            let (x, y) = (centre[0] + ox, centre[1] + oy);
            self.value.push(read(image, x, y));
            let gx = read(&grad.0, x, y);
            let gy = read(&grad.1, x, y);
            self.dx.push(gx);
            self.dy.push(gy);
            let (gx, gy) = (gx as f64, gy as f64);
            self.xx += gx * gx;
            self.xy += gx * gy;
            self.yy += gy * gy;
        }
    }

    fn determinant(&self) -> f64 {
        self.xx * self.yy - self.xy * self.xy
    }

    /// The tensor's smaller eigenvalue: half its trace less the root of the discriminant.
    fn lesser_eigenvalue(&self) -> f64 {
        let half_trace = 0.5 * (self.xx + self.yy);
        let spread = (0.25 * (self.xx - self.yy).powi(2) + self.xy * self.xy).sqrt();
        half_trace - spread
    }
}

/// Gauss–Newton estimate, on one level, of how far the template at `centre` moved into `next`
/// beyond `prior`. `None` when a step blows up.
fn solve_level(
    next: &Plane,
    tpl: &Template,
    centre: [f64; 2],
    prior: [f64; 2],
    o: &LkOpts,
) -> Option<[f64; 2]> {
    let det = tpl.determinant();
    let mut shift = [0.0f64; 2];
    for _ in 0..o.iterations {
        let origin = [
            centre[0] + prior[0] + shift[0],
            centre[1] + prior[1] + shift[1],
        ];
        let (mut ex, mut ey) = (0.0f64, 0.0f64);
        let mut k = 0;
        for oy in -o.radius..=o.radius {
            let y = origin[1] + oy as f64;
            for ox in -o.radius..=o.radius {
                let moved = read(next, origin[0] + ox as f64, y);
                let residual = (tpl.value[k] - moved) as f64;
                ex += residual * tpl.dx[k] as f64;
                ey += residual * tpl.dy[k] as f64;
                k += 1;
            }
        }
        // Cramer's rule on [[xx, xy], [xy, yy]] · step = (ex, ey).
        let step_x = (tpl.yy * ex - tpl.xy * ey) / det;
        let step_y = (tpl.xx * ey - tpl.xy * ex) / det;
        shift = [shift[0] + step_x, shift[1] + step_y];
        if !shift.iter().all(|s| s.is_finite()) {
            return None;
        }
        if step_x * step_x + step_y * step_y < o.epsilon * o.epsilon {
            break;
        }
    }
    Some(shift)
}

/// Where the finest-level point `p` of `from` lies in `to`, starting from displacement `guess`.
fn follow(
    from: &GrayPyramid,
    to: &GrayPyramid,
    p: [f64; 2],
    guess: [f64; 2],
    o: &LkOpts,
) -> Option<[f64; 2]> {
    let coarsest = from.levels.len().min(to.levels.len()).checked_sub(1)?;
    let cells = ((2 * o.radius + 1) * (2 * o.radius + 1)) as f64;
    let top_scale = (1u32 << coarsest) as f64;
    let mut carried = [guess[0] / top_scale, guess[1] / top_scale];
    let mut tpl = Template::new(o.radius);
    for level in (0..=coarsest).rev() {
        let scale = (1u32 << level) as f64;
        let image = &from.levels[level];
        let centre = [p[0] / scale, p[1] / scale];
        let off_plane = centre[0] < -1.0
            || centre[1] < -1.0
            || centre[0] > image.w as f64 + 1.0
            || centre[1] > image.h as f64 + 1.0;
        if off_plane {
            return None;
        }
        tpl.load(image, &from.grads[level], centre, o.radius);
        let flat = tpl.lesser_eigenvalue() / cells < o.min_eigen;
        if flat || tpl.determinant().abs() < 1e-18 {
            return None;
        }
        let shift = solve_level(&to.levels[level], &tpl, centre, carried, o)?;
        let total = [carried[0] + shift[0], carried[1] + shift[1]];
        carried = if level == 0 {
            total
        } else {
            [2.0 * total[0], 2.0 * total[1]]
        };
    }
    let found = [p[0] + carried[0], p[1] + carried[1]];
    let finest = &to.levels[0];
    let escaped = found[0] < 0.0
        || found[1] < 0.0
        || found[0] > finest.w as f64
        || found[1] > finest.h as f64;
    if escaped {
        return None;
    }
    Some(found)
}

/// Each finest-level point of `pts` followed from pyramid `a` into pyramid `b`, optionally
/// starting from a per-point displacement in `guesses`. A point comes back `None` when its window
/// has too little texture, it leaves the picture, or (with [`LkOpts::fb_max`]) tracking it back
/// from `b` does not return close enough to where it started.
pub fn track(
    a: &GrayPyramid,
    b: &GrayPyramid,
    pts: &[[f64; 2]],
    guesses: Option<&[[f64; 2]]>,
    o: &LkOpts,
) -> Vec<Option<[f64; 2]>> {
    let guess_for = |i: usize| guesses.and_then(|all| all.get(i)).copied();
    pts.par_iter()
        .enumerate()
        .map(|(i, &start)| {
            let end = follow(a, b, start, guess_for(i).unwrap_or_default(), o)?;
            if o.fb_max > 0.0 {
                let back = follow(b, a, end, [start[0] - end[0], start[1] - end[1]], o)?;
                let miss = (back[0] - start[0]).powi(2) + (back[1] - start[1]).powi(2);
                if miss > o.fb_max * o.fb_max {
                    return None;
                }
            }
            Some(end)
        })
        .collect()
}
