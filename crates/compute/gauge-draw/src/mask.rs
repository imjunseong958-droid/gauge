//! A clip's masks as coverage: how much of each pixel an outline covers.
//!
//! Each outline is flattened to a polygon in the pixels it is drawn at. For
//! a pixel center the signed distance `d` to the polygon (positive inside)
//! gives the coverage
//!
//! ```text
//! s = d + expansion
//! w = max(feather, 1)
//! u = clamp(s / w + 0.5, 0, 1)
//! c = lerp(u, smoothstep(u), min(feather, 1))
//! m = opacity · (inverted ? 1 − c : c)
//! ```
//!
//! so a hard mask is the box-filtered coverage of its edge, antialiased,
//! and a feathered one falls off smoothly over `feather` pixels centered on
//! its expanded edge. An outline that says how soft it is at each corner adds
//! that to `feather`, going evenly along each edge, and a pixel takes the edge
//! that covers it least inside the outline, or most outside it, which comes to
//! the nearest edge when they are alike. Masks combine in order by their mode, as Gauge's
//! language describes them: a first mask that subtracts takes from the
//! whole picture, and a first that intersects or darkens covers as one that
//! adds.

use gauge_model::{Catalog, Mask, MaskMode, MaskShape, Time};
use rayon::prelude::*;

/// Flattening tolerance, in pixels drawn.
const TOLERANCE: f64 = 0.05;

/// Analytic shape backing a [`FlatMask`] when it came from a `Rect` or `Ellipse`, enabling exact
/// Euclidean SDF evaluation (matching the GPU `mask.wgsl` kernel without polygon chord error).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AnalyticShape {
    /// Axis-aligned rectangle `[left, top, right, bottom]` in pixel coordinates.
    Rect([f32; 4]),
    /// Axis-aligned ellipse `[cx, cy, |rx|, |ry|]` in pixel coordinates.
    Ellipse([f32; 4]),
}

/// One mask ready to draw, in the pixels of the picture it cuts.
#[derive(Clone, Debug, PartialEq)]
pub struct FlatMask {
    /// A closed polygon: the last corner joins the first.
    pub points: Vec<[f32; 2]>,
    /// Exact analytic shape when known (`Rect` or `Ellipse`), or `None` for arbitrary polygons.
    pub analytic: Option<AnalyticShape>,
    /// How much wider than `feather` the edge's fall-off is at each corner, or empty for not at all.
    pub soft: Vec<f32>,
    pub feather: f32,
    pub expansion: f32,
    /// 0 to 1.
    pub opacity: f32,
    pub inverted: bool,
    pub mode: MaskMode,
}

/// Whether a mask cuts the picture. One that combines by `none`, or an
/// open outline, only gives effects a path.
pub fn cuts(mask: &Mask) -> bool {
    mask.mode != MaskMode::None && mask.shape.is_closed()
}

/// A mask's outline on a `width` × `height` picture drawn at `scale` of
/// its size, flattened to corners in the pixels drawn.
pub fn outline(shape: &MaskShape, width: f64, height: f64, scale: f64) -> Vec<[f32; 2]> {
    let (w, h) = (width * scale, height * scale);
    let at = |x: f64, y: f64| [(x * w) as f32, (y * h) as f32];
    match shape {
        MaskShape::Rect([l, t, r, b]) => vec![at(*l, *t), at(*r, *t), at(*r, *b), at(*l, *b)],
        MaskShape::Ellipse([x, y, rx, ry]) => {
            let (cx, cy, rx, ry) = (x * w, y * h, rx * w, ry * h);
            let radius = rx.abs().max(ry.abs()).max(TOLERANCE);
            let step = 2.0 * (1.0 - TOLERANCE / radius).clamp(-1.0, 1.0).acos();
            let count = (std::f64::consts::TAU / step.max(1e-6))
                .ceil()
                .clamp(16.0, 4096.0) as usize;
            (0..count)
                .map(|index| {
                    let angle = std::f64::consts::TAU * index as f64 / count as f64;
                    [
                        (cx + rx * angle.cos()) as f32,
                        (cy + ry * angle.sin()) as f32,
                    ]
                })
                .collect()
        }
        MaskShape::Polygon { points, .. } => points.iter().map(|[x, y]| at(*x, *y)).collect(),
        // Whoever knows the time asks for the outline at it; without one, it is where it starts.
        MaskShape::Moving(keys) => keys
            .first()
            .map_or_else(Vec::new, |key| outline(&key.shape, width, height, scale)),
    }
}

/// The masks of a clip that cut its picture, at clip time `at`, on a
/// picture of `size` drawn at `scale` of it.
pub fn prepare(masks: &[Mask], size: (f64, f64), scale: f64, at: Time) -> Vec<FlatMask> {
    masks
        .iter()
        .filter(|mask| cuts(mask))
        .map(|mask| {
            let number = |name: &str| {
                mask.params
                    .get(name)
                    .and_then(|param| param.value_at(at).as_number())
                    .or_else(|| {
                        Catalog::builtin()
                            .mask_prop(name)
                            .and_then(|def| def.default.as_number())
                    })
                    .unwrap_or(0.0)
            };
            let shape = mask.shape.at(at);
            let (w, h) = (size.0 * scale, size.1 * scale);
            let analytic = match shape.as_ref() {
                MaskShape::Rect([l, t, r, b]) => Some(AnalyticShape::Rect([
                    (l * w) as f32,
                    (t * h) as f32,
                    (r * w) as f32,
                    (b * h) as f32,
                ])),
                MaskShape::Ellipse([x, y, rx, ry]) => Some(AnalyticShape::Ellipse([
                    (x * w) as f32,
                    (y * h) as f32,
                    (rx * w).abs() as f32,
                    (ry * h).abs() as f32,
                ])),
                _ => None,
            };
            let soft = match shape.as_ref() {
                MaskShape::Polygon { soft, .. } => {
                    soft.iter().map(|soft| (soft * scale) as f32).collect()
                }
                _ => Vec::new(),
            };
            FlatMask {
                points: if analytic.is_some() {
                    Vec::new()
                } else {
                    outline(&shape, size.0, size.1, scale)
                },
                analytic,
                soft,
                feather: (number("feather").max(0.0) * scale) as f32,
                expansion: (number("expansion") * scale) as f32,
                opacity: number("opacity").clamp(0.0, 1.0) as f32,
                inverted: mask.inverted,
                mode: mask.mode,
            }
        })
        .collect()
}

/// What a mask's coverage `covered` leaves of `kept`, the coverage of the
/// masks before it.
fn combine(mode: MaskMode, kept: f32, covered: f32) -> f32 {
    match mode {
        MaskMode::Add => kept + covered - kept * covered,
        MaskMode::Subtract => kept * (1.0 - covered),
        MaskMode::Intersect => kept * covered,
        MaskMode::Lighten => kept.max(covered),
        MaskMode::Darken => kept.min(covered),
        MaskMode::Difference => (kept - covered).abs(),
        MaskMode::None => kept,
    }
}

/// The falloff of a signed, expanded distance for a feather width.
#[inline]
fn falloff(signed: f32, feather: f32) -> f32 {
    let width = feather.max(1.0);
    let ramp = (signed / width + 0.5).clamp(0.0, 1.0);
    // A feather under a pixel wide eases from the plain ramp towards the Hermite curve.
    let hermite = ramp * ramp * (3.0 - 2.0 * ramp);
    let eased = feather.min(1.0);
    ramp + (hermite - ramp) * eased
}

/// How far from the edge coverage stops changing.
fn band(mask: &FlatMask) -> f32 {
    let softest = mask.soft.iter().copied().fold(0.0, f32::max);
    mask.expansion.abs() + (mask.feather + softest).max(1.0) * 0.5 + 1.0
}

/// How far from the place `(px, py)` the segment from `a` to `b` is, squared, and how far along it
/// that is, from 0 to 1.
#[inline]
fn segment_distance2(px: f32, py: f32, a: [f32; 2], b: [f32; 2]) -> (f32, f32) {
    let edge = [b[0] - a[0], b[1] - a[1]];
    let from_a = [px - a[0], py - a[1]];
    let edge_len2 = edge[0] * edge[0] + edge[1] * edge[1];
    // A segment of no length is its start point.
    let along = match edge_len2 > 0.0 {
        true => ((from_a[0] * edge[0] + from_a[1] * edge[1]) / edge_len2).clamp(0.0, 1.0),
        false => 0.0,
    };
    let off = [from_a[0] - edge[0] * along, from_a[1] - edge[1] * along];
    (off[0] * off[0] + off[1] * off[1], along)
}

/// An edge of an outline near a row: from `a` to `b`, near what lies from `left` to `right`, starting
/// at the corner it is by number.
struct NearEdge {
    a: [f32; 2],
    b: [f32; 2],
    left: f32,
    right: f32,
    corner: usize,
}

/// Exact signed distance (positive inside) to an axis-aligned rectangle `[l, t, r, b]`.
#[inline]
fn rect_sdf(px: f32, py: f32, [l, t, r, b]: [f32; 4]) -> f32 {
    let (min_x, max_x) = (l.min(r), l.max(r));
    let (min_y, max_y) = (t.min(b), t.max(b));
    let hx = 0.5 * (max_x - min_x);
    let hy = 0.5 * (max_y - min_y);
    let qx = (px - 0.5 * (min_x + max_x)).abs() - hx;
    let qy = (py - 0.5 * (min_y + max_y)).abs() - hy;
    let outside = qx.max(0.0).hypot(qy.max(0.0));
    let inside = qx.max(qy).min(0.0);
    -(outside + inside)
}

/// Exact Euclidean signed distance (positive inside) to an axis-aligned ellipse `[cx, cy, a, b]`
/// via David Eberly's safeguarded Newton-Bisection on the strictly decreasing convex Lagrange
/// multiplier equation (matching `gauge-gpu/src/mask.wgsl`).
#[inline]
fn ellipse_sdf(px: f32, py: f32, [cx, cy, rx, ry]: [f32; 4]) -> f32 {
    let (mut qx, mut qy) = ((px - cx).abs(), (py - cy).abs());
    let (mut a, mut b) = (rx.abs(), ry.abs());
    if a <= 1e-6 || b <= 1e-6 {
        return -(qx - a).max(0.0).hypot((qy - b).max(0.0));
    }
    if (a - b).abs() <= 1e-5 * a.max(b) {
        return a - qx.hypot(qy);
    }
    if b > a {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut qx, &mut qy);
    }
    let z0 = qx / a;
    let z1 = qy / b;
    let g = z0 * z0 + z1 * z1 - 1.0;
    if g.abs() <= 1e-7 {
        return 0.0;
    }
    let (ex, ey) = if qy <= 1e-7 * b {
        let numer = a * qx;
        let denom = a * a - b * b;
        if numer < denom {
            let xde = numer / denom;
            (a * xde, b * (1.0 - xde * xde).max(0.0).sqrt())
        } else {
            (a, 0.0)
        }
    } else if qx <= 1e-7 * a {
        (0.0, b)
    } else {
        let r = (a / b) * (a / b);
        let rz0 = r * z0;
        let mut lo = z1 - 1.0;
        let mut hi = if g > 0.0 {
            (rz0 * rz0 + z1 * z1).sqrt() - 1.0
        } else {
            0.0
        };
        let mut t = 0.5 * (lo + hi);
        for _ in 0..12 {
            let d0 = t + r;
            let d1 = t + 1.0;
            let q0 = rz0 / d0;
            let q1 = z1 / d1;
            let f = q0 * q0 + q1 * q1 - 1.0;
            if f > 0.0 {
                lo = t;
            } else {
                hi = t;
            }
            let df = -2.0 * (q0 * q0 / d0 + q1 * q1 / d1);
            let mut next = t - f / df;
            if !(next > lo && next < hi) {
                next = 0.5 * (lo + hi);
            }
            t = next;
        }
        ((r * a * z0) / (t + r), (b * z1) / (t + 1.0))
    };
    let dist = (qx - ex).hypot(qy - ey);
    if g > 0.0 {
        -dist
    } else {
        dist
    }
}

/// One mask's coverage of row `y` into `out`: exact analytic SDF for rectangles/ellipses, or the
/// winding from the row's crossings and edge distance for arbitrary polygons.
fn mask_row(mask: &FlatMask, y: usize, out: &mut [f32]) {
    let py = y as f32 + 0.5;
    let kept = |covered: f32| {
        mask.opacity
            * if mask.inverted {
                1.0 - covered
            } else {
                covered
            }
    };
    let value = |distance: f32| kept(falloff(distance + mask.expansion, mask.feather));
    if let Some(analytic) = mask.analytic
        && mask.soft.is_empty()
    {
        match analytic {
            AnalyticShape::Rect(rect) => {
                for (x, out) in out.iter_mut().enumerate() {
                    *out = value(rect_sdf(x as f32 + 0.5, py, rect));
                }
            }
            AnalyticShape::Ellipse(ellipse) => {
                for (x, out) in out.iter_mut().enumerate() {
                    *out = value(ellipse_sdf(x as f32 + 0.5, py, ellipse));
                }
            }
        }
        return;
    }
    let n = mask.points.len();
    let band = band(mask);
    if n < 3 {
        out.fill(value(-band));
        return;
    }
    let mut crossings: Vec<(f32, i32)> = Vec::new();
    let mut near: Vec<NearEdge> = Vec::new();
    for i in 0..n {
        let a = mask.points[i];
        let b = mask.points[(i + 1) % n];
        if (a[1] <= py) != (b[1] <= py) {
            let t = (py - a[1]) / (b[1] - a[1]);
            crossings.push((a[0] + (b[0] - a[0]) * t, if b[1] > a[1] { 1 } else { -1 }));
        }
        if py >= a[1].min(b[1]) - band && py <= a[1].max(b[1]) + band {
            near.push(NearEdge {
                a,
                b,
                left: a[0].min(b[0]) - band,
                right: a[0].max(b[0]) + band,
                corner: i,
            });
        }
    }
    crossings.sort_by(|p, q| p.0.total_cmp(&q.0));
    let (mut next, mut winding) = (0, 0);
    let band2 = band * band;
    for (x, out) in out.iter_mut().enumerate() {
        let px = x as f32 + 0.5;
        while next < crossings.len() && crossings[next].0 < px {
            winding += crossings[next].1;
            next += 1;
        }
        if mask.soft.is_empty() {
            let mut distance2 = band2;
            for edge in &near {
                if px >= edge.left && px <= edge.right {
                    distance2 = distance2.min(segment_distance2(px, py, edge.a, edge.b).0);
                }
            }
            let distance = distance2.sqrt();
            *out = value(if winding != 0 { distance } else { -distance });
            continue;
        }
        let inside = winding != 0;
        let mut covered = if inside { 1.0f32 } else { 0.0 };
        for edge in &near {
            if px >= edge.left && px <= edge.right {
                let (distance2, along) = segment_distance2(px, py, edge.a, edge.b);
                let distance = distance2.min(band2).sqrt();
                let (from, to) = (mask.soft[edge.corner], mask.soft[(edge.corner + 1) % n]);
                let wide = mask.feather + from + (to - from) * along;
                let signed = if inside { distance } else { -distance };
                let here = falloff(signed + mask.expansion, wide);
                covered = if inside {
                    covered.min(here)
                } else {
                    covered.max(here)
                };
            }
        }
        *out = kept(covered);
    }
}

/// The combined coverage of `masks` over a `w` × `h` picture, or `None`
/// with no mask that cuts.
pub fn coverage(masks: &[FlatMask], w: usize, h: usize) -> Option<Vec<f32>> {
    let cutting: Vec<&FlatMask> = masks
        .iter()
        .filter(|mask| mask.mode != MaskMode::None)
        .collect();
    let first = cutting.first()?;
    let start = if first.mode == MaskMode::Subtract {
        1.0
    } else {
        0.0
    };
    let mut kept = vec![start; w * h];
    if w == 0 {
        return Some(kept);
    }
    kept.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let mut covered = vec![0.0f32; w];
        for (index, mask) in cutting.iter().enumerate() {
            mask_row(mask, y, &mut covered);
            let mode = match mask.mode {
                MaskMode::Intersect | MaskMode::Darken if index == 0 => MaskMode::Add,
                mode => mode,
            };
            for (kept, covered) in row.iter_mut().zip(&covered) {
                *kept = combine(mode, *kept, *covered).clamp(0.0, 1.0);
            }
        }
    });
    Some(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(shape: MaskShape, size: f64, mode: MaskMode) -> FlatMask {
        let analytic = match shape {
            MaskShape::Rect([l, t, r, b]) => Some(AnalyticShape::Rect([
                (l * size) as f32,
                (t * size) as f32,
                (r * size) as f32,
                (b * size) as f32,
            ])),
            MaskShape::Ellipse([x, y, rx, ry]) => Some(AnalyticShape::Ellipse([
                (x * size) as f32,
                (y * size) as f32,
                (rx * size).abs() as f32,
                (ry * size).abs() as f32,
            ])),
            _ => None,
        };
        FlatMask {
            points: outline(&shape, size, size, 1.0),
            analytic,
            soft: Vec::new(),
            feather: 0.0,
            expansion: 0.0,
            opacity: 1.0,
            inverted: false,
            mode,
        }
    }

    #[test]
    fn ellipses_cover_their_area() {
        let mask = flat(
            MaskShape::Ellipse([0.5, 0.5, 0.3, 0.2]),
            100.0,
            MaskMode::Add,
        );
        let area: f64 = coverage(&[mask], 100, 100)
            .unwrap()
            .iter()
            .map(|c| f64::from(*c))
            .sum();
        let exact = std::f64::consts::PI * 30.0 * 20.0;
        assert!((area - exact).abs() / exact < 0.002, "{area} vs {exact}");
    }
}
