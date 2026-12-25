//! Cutting an object out of a picture and following it, as a moving outline.
//!
//! The first frame is an interactive graph cut (Boykov & Jolly 2001) with iterated colour models
//! (GrabCut, Rother et al. 2004): what is known in or out is a hard constraint, every other pixel
//! gets a data cost from the colour models and neighbours a contrast-sensitive smoothness cost, and
//! the minimum s-t cut ([`maxflow`]) is the segmentation. Each next frame warps the matte by optical
//! flow and cuts again in a band around its edge (in the spirit of Video SnapCut, Bai et al. 2009). A
//! subject that went further than that band is first found again by its own pixels ([`moved_by`]), where
//! the flow has lost it ([`flow_lost`]), and the flow then only says what changed of it, with the band
//! wider the further it went.
//! It goes by colour and edges, with nothing to install. A model that finds a thing by its name and
//! follows it is another program's, reached by a `generate` step (a model named `matte`, say),
//! where one is set up.
//!
//! Gauge keeps no matte of its own: what this finds is written as a mask whose outline has keyframes,
//! which merges, reads, and edits like any other, with how soft its edge is at each corner, measured
//! from the picture ([`soft`]).

#![expect(clippy::too_many_arguments, reason = "the cut takes many inputs")]

pub mod gmm;
pub mod matting;
pub mod maxflow;
mod shutter;
mod soft;

use gauge_raster::flow::{block_flow, Flow};
use gauge_raster::Image;
use gmm::Gmm;
use maxflow::{Graph, Segment};
use rayon::prelude::*;

/// Corners in an outline. Every frame's has this many, as a moving mask needs: one on each corner the
/// object's edge turns on the first frame, and the rest evenly between those.
pub const OUTLINE_CORNERS: usize = 40;

/// Hard constraints: 1 = foreground, 2 = background, 0 = free.
const HARD_FG: u8 = 1;
const HARD_BG: u8 = 2;

/// Graph-cut energy weights.
const GAMMA: f64 = 50.0;
const PRIOR: f64 = 1.0;
/// Fixed-point scale of the energies.
const K: f64 = 16.0;
/// A terminal link no cut can afford, which holds a pixel to its side.
const UNBREAKABLE: i64 = 1 << 40;

/// Steps to the half of the 8 neighbours that come later in raster order. The other half are
/// these turned around, and [`around`] gives them after these.
const LATER: [[i64; 2]; 4] = [[1, 0], [0, 1], [1, 1], [-1, 1]];

/// Gaussians in each colour model, and the most colours one is fitted to.
const MIXTURE: usize = 5;
const MOST_FITTED: usize = 24_000;

/// The neighbours of pixel `i` that are in the `w` by `h` frame, as `(k, j)`: the `k`th step of
/// [`LATER`] for `k` below 4 and the `(k - 4)`th turned around above, to pixel `j`.
fn around(i: usize, w: usize, h: usize) -> impl Iterator<Item = (usize, usize)> {
    let (x, y) = ((i % w) as i64, (i / w) as i64);
    let steps = LATER.into_iter().chain(LATER.map(|[dx, dy]| [-dx, -dy]));
    steps.enumerate().filter_map(move |(k, [dx, dy])| {
        let (to_x, to_y) = (x + dx, y + dy);
        let inside = (0..w as i64).contains(&to_x) && (0..h as i64).contains(&to_y);
        inside.then(|| (k, to_y as usize * w + to_x as usize))
    })
}

/// Whether pixel `i` is on the frame's edge.
fn on_border(i: usize, w: usize, h: usize) -> bool {
    let (x, y) = (i % w, i / w);
    x == 0 || y == 0 || x + 1 == w || y + 1 == h
}

/// Squared distance between two colours.
fn colour_gap(a: [f32; 3], b: [f32; 3]) -> f64 {
    let squared = a
        .iter()
        .zip(b)
        .map(|(p, q)| (p - q).powi(2))
        .fold(0.0f32, |sum, v| sum + v);
    f64::from(squared)
}

/// The β of the contrast term (Rother et al. 2004): one over twice the mean squared colour gap
/// between free pixels and their right and lower neighbours.
fn contrast_scale(img: &[[f32; 3]], free: &[bool], w: usize, h: usize) -> f64 {
    let (mut gaps, mut pairs) = (0.0f64, 0.0f64);
    for i in (0..w * h).filter(|i| free[*i]) {
        let right = (i % w + 1 < w).then_some(i + 1);
        let below = (i / w + 1 < h).then_some(i + w);
        for j in [right, below].into_iter().flatten() {
            gaps += colour_gap(img[i], img[j]);
            pairs += 1.0;
        }
    }
    if gaps <= 1e-12 {
        1.0
    } else {
        pairs / (2.0 * gaps)
    }
}

/// What labelling a pixel of colour `c` foreground, and background, costs: −log of each model's
/// density, plus −log of the prior's odds when there is one, weighted.
fn data_costs(c: [f32; 3], fg: &Gmm, bg: &Gmm, prior: Option<(f32, f64)>) -> (f64, f64) {
    let (mut on_fg, mut on_bg) = (fg.cost(c), bg.cost(c));
    if let Some((p, weight)) = prior {
        let p = f64::from(p).clamp(0.02, 0.98);
        on_fg -= weight * p.ln();
        on_bg -= weight * (1.0 - p).ln();
    }
    (on_fg, on_bg)
}

/// An energy in the graph's whole units.
fn units(energy: f64) -> i64 {
    (energy * K).round() as i64
}

/// One min-cut over the `free` pixels; others keep `labels`. `prior`: P(foreground) per pixel
/// and how much it weighs against the colour models.
fn cut(
    img: &[[f32; 3]],
    w: usize,
    h: usize,
    labels: &mut [u8],
    free: &[bool],
    hard: &[u8],
    fg: &Gmm,
    bg: &Gmm,
    prior: Option<(&[f32], f64)>,
) {
    let pixels: Vec<usize> = (0..w * h).filter(|i| free[*i]).collect();
    if pixels.is_empty() {
        return;
    }
    let mut node = vec![None; w * h];
    for (n, i) in pixels.iter().enumerate() {
        node[*i] = Some(n);
    }
    let scale = contrast_scale(img, free, w, h);
    let data: Vec<(f64, f64)> = pixels
        .par_iter()
        .map(|i| data_costs(img[*i], fg, bg, prior.map(|(p, weight)| (p[*i], weight))))
        .collect();
    // A straight neighbour is one away, a diagonal one √2.
    let reach = |k: usize| {
        let [dx, dy] = LATER[k % 4];
        if dx != 0 && dy != 0 {
            GAMMA / std::f64::consts::SQRT_2
        } else {
            GAMMA / 1.0
        }
    };
    let mut graph = Graph::new(pixels.len(), pixels.len() * 4);
    for (n, (&i, &(on_fg, on_bg))) in pixels.iter().zip(&data).enumerate() {
        let (to_source, to_sink) = match hard[i] {
            HARD_FG => (UNBREAKABLE, 0),
            HARD_BG => (0, UNBREAKABLE),
            _ => {
                let least = on_fg.min(on_bg);
                (units(on_bg - least), units(on_fg - least))
            }
        };
        graph.add_tweights(n, to_source, to_sink);
        for (k, j) in around(i, w, h) {
            let falloff = (-(scale * colour_gap(img[i], img[j]))).exp();
            let link = (reach(k) * falloff * K).round() as i32;
            if link <= 0 {
                continue;
            }
            match node[j] {
                // A neighbour that stays as it is: differing from it costs the link.
                None if labels[j] != 0 => graph.add_tweights(n, link.into(), 0),
                None => graph.add_tweights(n, 0, link.into()),
                Some(m) if k < LATER.len() => graph.add_edge(n, m, link, link),
                Some(_) => {}
            }
        }
    }
    graph.maxflow();
    for (n, i) in pixels.into_iter().enumerate() {
        labels[i] = u8::from(graph.segment(n) == Segment::Source);
    }
}

/// Colour samples of the pixels where `sel` holds.
fn samples(img: &[[f32; 3]], sel: impl Fn(usize) -> bool) -> Vec<[f32; 3]> {
    (0..img.len()).filter(|i| sel(*i)).map(|i| img[i]).collect()
}

/// A colour model for what `labels` has in, and one for what it has out.
fn fit_models(img: &[[f32; 3]], labels: &[u8]) -> (Gmm, Gmm) {
    let [inside, outside] = [true, false].map(|wanted| {
        Gmm::fit(
            &samples(img, |i| (labels[i] != 0) == wanted),
            MIXTURE,
            MOST_FITTED,
        )
    });
    (inside, outside)
}

/// Keep the foreground components (8-connected) that touch `seeds`; fill small background
/// holes that touch neither the frame edge nor a background seed.
///
/// Only the box around the foreground is gone through, with the pixels around that box: every piece
/// of foreground and every hole is in it, and background that reaches the pixels around it reaches
/// the frame's edge, as background on the box's edge is taken to.
fn clean(labels: &mut [u8], seeds: &[bool], bg_seeds: &[bool], w: usize, h: usize) {
    let Some((left, top, right, bottom)) = matting::box_of(labels, w, h) else {
        return;
    };
    let (x0, y0) = (left.saturating_sub(1), top.saturating_sub(1));
    let (x1, y1) = ((right + 1).min(w), (bottom + 1).min(h));
    if (x0, y0, x1, y1) == (0, 0, w, h) {
        return clean_all(labels, seeds, bg_seeds, w, h);
    }
    let crop_width = x1 - x0;
    fn within<T: Copy>(
        all: &[T],
        w: usize,
        (x0, y0, x1, y1): (usize, usize, usize, usize),
    ) -> Vec<T> {
        let mut out = Vec::with_capacity((x1 - x0) * (y1 - y0));
        for y in y0..y1 {
            out.extend_from_slice(&all[y * w + x0..y * w + x1]);
        }
        out
    }
    let window = (x0, y0, x1, y1);
    let mut inner = within(labels, w, window);
    clean_all(
        &mut inner,
        &within(seeds, w, window),
        &within(bg_seeds, w, window),
        crop_width,
        y1 - y0,
    );
    for (row, y) in inner.chunks_exact(crop_width).zip(y0..y1) {
        labels[y * w + x0..y * w + x1].copy_from_slice(row);
    }
}

/// [`clean`], going through every pixel of a `w` by `h` matte.
fn clean_all(labels: &mut [u8], seeds: &[bool], bg_seeds: &[bool], w: usize, h: usize) {
    let mut reached = vec![false; w * h];
    // Background pieces that touch neither the frame's edge nor a background seed: holes, once
    // the foreground around them is known to stay.
    let mut in_hole = vec![false; w * h];
    let mut holes: Vec<Vec<usize>> = vec![];
    let mut kept = 0usize;
    for start in 0..w * h {
        if reached[start] {
            continue;
        }
        let label = labels[start];
        let piece = flood(
            start,
            |i| around(i, w, h).map(|(_, j)| j),
            |j| {
                let joins = !reached[j] && labels[j] == label;
                reached[j] |= joins;
                joins
            },
        );
        if label != 0 {
            if piece.iter().any(|i| seeds[*i]) {
                kept += piece.len();
            } else {
                for i in piece {
                    labels[i] = 0;
                }
            }
        } else if !piece.iter().any(|i| bg_seeds[*i] || on_border(*i, w, h)) {
            for i in &piece {
                in_hole[*i] = true;
            }
            holes.push(piece);
        }
    }
    // Fill those smaller than 2 % of the foreground that are walled in on every side by
    // foreground, kept or filled.
    let most = 0.02 * kept as f64;
    for hole in holes {
        let walled_in = hole.iter().all(|i| {
            !on_border(*i, w, h) && around(*i, w, h).all(|(_, j)| labels[j] != 0 || in_hole[j])
        });
        if walled_in && (hole.len() as f64) < most {
            for i in hole {
                labels[i] = 1;
            }
        }
    }
}

/// The piece grown from `start` to the `neighbours` of what it has, through the pixels `joins` takes
/// (it marks what it takes, so that none is taken twice).
fn flood<N: Iterator<Item = usize>>(
    start: usize,
    neighbours: impl Fn(usize) -> N,
    mut joins: impl FnMut(usize) -> bool,
) -> Vec<usize> {
    let mut piece = vec![start];
    joins(start);
    let mut next = 0;
    while let Some(&i) = piece.get(next) {
        next += 1;
        piece.extend(neighbours(i).filter(|j| joins(*j)));
    }
    piece
}

/// The pixels left, right, above and below pixel `i` that are in the `w` by `h` frame.
fn beside(i: usize, w: usize, h: usize) -> impl Iterator<Item = usize> {
    let (x, y) = (i % w, i / w);
    [
        (x > 0).then(|| i - 1),
        (x + 1 < w).then_some(i + 1),
        (y > 0).then(|| i - w),
        (y + 1 < h).then_some(i + w),
    ]
    .into_iter()
    .flatten()
}

/// What is known of the object on the first frame, in fractions of the frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hints {
    /// Points on it.
    pub inside: Vec<[f64; 2]>,
    /// Points off it.
    pub outside: Vec<[f64; 2]>,
    /// A box around it, left, top, right, bottom: nothing outside it is the object.
    pub bbox: Option<[f64; 4]>,
}

/// An object's way through the frames.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FollowedObject {
    /// Its outline in fractions of the frame, one a frame, up to where it was lost, each of
    /// [`OUTLINE_CORNERS`] corners that move one for one from the frame before.
    pub outlines: Vec<Vec<[f64; 2]>>,
    /// How wide its edge's fall-off is at each of those corners, one a frame, as fractions of the
    /// frame's width: 0 where it is hard.
    pub soft: Vec<Vec<f64>>,
    /// How much of the frame it covers, one a frame.
    pub areas: Vec<f64>,
    /// The frame it could no longer be found in.
    pub lost_at: Option<usize>,
}

/// A frame as straight colour, and as the flow reads it.
struct Picture {
    width: usize,
    height: usize,
    rgb: Vec<[f32; 3]>,
    image: Image,
}

impl Picture {
    fn of(width: usize, height: usize, rgba: &[u8]) -> Self {
        let rgb: Vec<[f32; 3]> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| [p[0], p[1], p[2]].map(|v| f32::from(v) / 255.0))
            .collect();
        let mut px = Vec::with_capacity(rgb.len() * 4);
        for c in &rgb {
            px.extend_from_slice(&[c[0], c[1], c[2], 1.0]);
        }
        let image =
            Image::from_px_with(width, height, px, gauge_raster::ColorEncoding::SrgbEncoded);
        Self {
            width,
            height,
            rgb,
            image,
        }
    }
}

/// Pixels within `radius` of any of `points`, in pixels.
fn discs(points: &[[f64; 2]], radius: f64, w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    for point in points {
        let (x0, x1) = (
            (point[0] - radius).floor().max(0.0) as usize,
            ((point[0] + radius).ceil().max(0.0) as usize).min(w),
        );
        let (y0, y1) = (
            (point[1] - radius).floor().max(0.0) as usize,
            ((point[1] + radius).ceil().max(0.0) as usize).min(h),
        );
        for y in y0..y1 {
            for x in x0..x1 {
                let (dx, dy) = (x as f64 + 0.5 - point[0], y as f64 + 0.5 - point[1]);
                if dx.hypot(dy) <= radius {
                    out[y * w + x] = true;
                }
            }
        }
    }
    out
}

/// Shadow-tolerant opponent color coordinates `(r - g, 0.5*(r + g) - b, 0.35 * Y)`:
/// down-weighting luminance keeps cast shadows near road chromaticity while contrasting
/// colored or reflective foreground objects against their immediate border ring.
#[inline]
fn opponent_color(c: [f32; 3]) -> [f64; 3] {
    let r = f64::from(c[0]);
    let g = f64::from(c[1]);
    let b = f64::from(c[2]);
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    [r - g, 0.5 * (r + g) - b, 0.35 * y]
}

/// For box-only GrabCut (`hints.inside` empty, `bbox` given), compute:
/// - `fg_samples`: whole-interior pixels weighted by local border-ring Mahalanobis contrast
///   (so a single contrasting badge/plate at the box center never collapses the foreground GMM),
/// - `bg_samples`: pixels from the immediate local border ring around `bbox` (modeling the
///   actual surrounding ground/shadows rather than distant sky),
/// - `saliency_seeds`: soft spatial support mask of the top-contrast interior pixels for `clean`.
fn box_only_init(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    b: [f64; 4],
    bgs: &[bool],
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<bool>) {
    let bw = (b[2] - b[0]).max(1.0);
    let bh = (b[3] - b[1]).max(1.0);
    let ring_pad = (0.18 * bw.max(bh)).clamp(4.0, 48.0);
    let rx0 = (b[0] - ring_pad).floor().max(0.0) as usize;
    let ry0 = (b[1] - ring_pad).floor().max(0.0) as usize;
    let rx1 = ((b[2] + ring_pad).ceil().max(0.0) as usize).min(w);
    let ry1 = ((b[3] + ring_pad).ceil().max(0.0) as usize).min(h);

    let mut ring_mean = [0.0f64; 3];
    let mut ring_m2 = [0.0f64; 3];
    let mut ring_n = 0usize;
    let mut ring_bg = Vec::new();
    for y in ry0..ry1 {
        for x in rx0..rx1 {
            let idx = y * w + x;
            if !bgs[idx] {
                continue;
            }
            let c = rgb[idx];
            ring_bg.push(c);
            let op = opponent_color(c);
            ring_n += 1;
            let inv = 1.0 / ring_n as f64;
            for k in 0..3 {
                let delta = op[k] - ring_mean[k];
                ring_mean[k] += delta * inv;
                ring_m2[k] += delta * (op[k] - ring_mean[k]);
            }
        }
    }
    let var = if ring_n > 2 {
        ring_m2.map(|m| m / (ring_n - 1) as f64 + 0.015)
    } else {
        [0.05; 3]
    };

    // Score every pixel inside `bbox` by its opponent-space diagonal Mahalanobis distance
    // from the local surrounding ring.
    let bx0 = (b[0].floor().max(0.0) as usize).min(w);
    let by0 = (b[1].floor().max(0.0) as usize).min(h);
    let bx1 = (b[2].ceil().max(0.0) as usize).min(w);
    let by1 = (b[3].ceil().max(0.0) as usize).min(h);
    let core_x0 = b[0] + 0.12 * bw;
    let core_x1 = b[2] - 0.12 * bw;
    let core_y0 = b[1] + 0.12 * bh;
    let core_y1 = b[3] - 0.12 * bh;

    let mut scored: Vec<(usize, f64, bool)> = Vec::new();
    for y in by0..by1 {
        for x in bx0..bx1 {
            let idx = y * w + x;
            if bgs[idx] {
                continue;
            }
            let op = opponent_color(rgb[idx]);
            let d2 = (0..3)
                .map(|k| (op[k] - ring_mean[k]).powi(2) / var[k])
                .sum::<f64>();
            let px = x as f64 + 0.5;
            let py = y as f64 + 0.5;
            let in_core = px >= core_x0 && px <= core_x1 && py >= core_y0 && py <= core_y1;
            scored.push((idx, d2, in_core));
        }
    }

    let mut scores_only: Vec<f64> = scored.iter().map(|&(_, s, _)| s).collect();
    scores_only.sort_by(f64::total_cmp);
    let fg_thresh = scores_only
        .get(scores_only.len() * 35 / 100)
        .copied()
        .unwrap_or(0.0);
    let seed_thresh = scores_only
        .get(scores_only.len() * 75 / 100)
        .copied()
        .unwrap_or(0.0);

    // Whole-box Rother-GrabCut style foreground GMM samples, trimming only the bottom 35%
    // background-like border pixels inside the box when contrast exists.
    let mut fg_samples: Vec<[f32; 3]> = scored
        .iter()
        .filter(|&&(_, s, in_core)| s >= fg_thresh || (in_core && s >= fg_thresh * 0.5))
        .map(|&(idx, _, _)| rgb[idx])
        .collect();
    if fg_samples.len() < 32 {
        fg_samples = scored.iter().map(|&(idx, _, _)| rgb[idx]).collect();
    }

    let mut seeds = vec![false; w * h];
    let mut seed_count = 0usize;
    for &(idx, s, in_core) in &scored {
        if in_core && s >= seed_thresh {
            seeds[idx] = true;
            seed_count += 1;
        }
    }
    if seed_count == 0 {
        for &(idx, _, in_core) in &scored {
            if in_core {
                seeds[idx] = true;
            }
        }
    }

    // Prefer local border-ring background samples so the 5-component BG GMM concentrates on
    // immediate road/shadows/curbs; blend a sparse global subsample if the ring is tiny.
    let bg_samples = if ring_bg.len() >= 128 {
        let mut out = ring_bg;
        let stride = (w * h / 2000).max(1);
        for idx in (0..w * h).step_by(stride) {
            if bgs[idx] {
                out.push(rgb[idx]);
            }
        }
        out
    } else {
        samples(rgb, |i| bgs[i])
    };
    (fg_samples, bg_samples, seeds)
}

/// The first frame's matte from its hints, and the colour models that made it.
fn first_matte(picture: &Picture, hints: &Hints) -> Option<(Vec<u8>, Gmm, Gmm)> {
    let (w, h) = (picture.width, picture.height);
    let pixel = |point: &[f64; 2]| [point[0] * w as f64, point[1] * h as f64];
    let inside: Vec<[f64; 2]> = hints.inside.iter().map(pixel).collect();
    let outside: Vec<[f64; 2]> = hints.outside.iter().map(pixel).collect();
    let bbox = hints.bbox.map(|b| {
        [
            b[0] * w as f64,
            b[1] * h as f64,
            b[2] * w as f64,
            b[3] * h as f64,
        ]
    });
    let box_only = inside.is_empty() && bbox.is_some();
    if inside.is_empty() && bbox.is_none() {
        return None;
    }
    let radius = (w.max(h) as f64 / 80.0).max(2.0);
    let mut fgs = discs(&inside, radius, w, h);
    let mut bgs = discs(&outside, radius, w, h);
    if let Some(b) = bbox {
        for y in 0..h {
            for x in 0..w {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                if px < b[0] || px > b[2] || py < b[1] || py > b[3] {
                    bgs[y * w + x] = true;
                }
            }
        }
    }
    let mut hard: Vec<u8> = fgs
        .iter()
        .zip(&bgs)
        .map(|(f, b)| {
            if *b {
                HARD_BG
            } else if *f {
                HARD_FG
            } else {
                0
            }
        })
        .collect();
    let rgb = &picture.rgb;
    let (fg_samples, mut bg_samples) = if let (true, Some(b)) = (box_only, bbox) {
        let (fg_s, bg_s, sal_seeds) = box_only_init(rgb, w, h, b, &bgs);
        fgs = sal_seeds;
        (fg_s, bg_s)
    } else {
        (
            samples(rgb, |i| hard[i] == HARD_FG),
            samples(rgb, |i| hard[i] == HARD_BG),
        )
    };
    if fg_samples.is_empty() {
        return None;
    }
    if bg_samples.len() < 64 {
        // No word of what it is not: what is far from what it is.
        let distance = matting::distance(&fgs, w, h);
        let far = (4.0 * radius).max(0.25 * w.max(h) as f64) as f32;
        bg_samples = samples(rgb, |i| distance[i] > far);
        if bg_samples.is_empty() {
            bg_samples = samples(rgb, |i| hard[i] != HARD_FG);
        }
    }
    let (mut fg, mut bg) = (
        Gmm::fit(&fg_samples, MIXTURE, MOST_FITTED),
        Gmm::fit(&bg_samples, MIXTURE, MOST_FITTED),
    );
    let mut labels: Vec<u8> = if box_only {
        bgs.iter().map(|b| u8::from(!*b)).collect()
    } else {
        fgs.iter().map(|v| u8::from(*v)).collect()
    };
    for (label, known) in labels.iter_mut().zip(&hard) {
        if *known != 0 {
            *label = u8::from(*known == HARD_FG);
        }
    }
    let free = vec![true; w * h];
    for round in 0..3 {
        cut(rgb, w, h, &mut labels, &free, &hard, &fg, &bg, None);
        if round == 0 && box_only && !labels.contains(&1) {
            // Degenerate zero-contrast fallback: anchor the top-saliency core seeds gently.
            for (h_cell, &seed) in hard.iter_mut().zip(&fgs) {
                if seed && *h_cell == 0 {
                    *h_cell = HARD_FG;
                }
            }
            cut(rgb, w, h, &mut labels, &free, &hard, &fg, &bg, None);
        }
        if round < 2 {
            let (a, b) = fit_models(rgb, &labels);
            if !a.is_empty() && !b.is_empty() {
                (fg, bg) = (a, b);
            }
        }
    }
    clean(&mut labels, &fgs, &bgs, w, h);
    labels.contains(&1).then_some((labels, fg, bg))
}

/// The most a picture is searched at the coarsest, across the longer of its sides.
const COARSEST: usize = 96;
/// How many of a subject's pixels stand for it at any size.
const MOST_READ: usize = 2500;
/// How much better than where it was it must match to have gone anywhere.
const CLEARLY_BETTER: f64 = 0.85;
/// How many bands a subject may go in a frame for the flow alone to keep up, as measured: all of it so
/// far at two, at any size.
const FLOW_KEEPS_UP: f64 = 2.0;
/// How many bands a band may grow to, with how far a subject went.
const MOST_BANDS: f64 = 3.0;

/// A picture at `by` of its size each way, each pixel the mean of those it covers.
fn smaller(rgb: &[[f32; 3]], (w, h): (usize, usize), by: usize) -> (Vec<[f32; 3]>, usize, usize) {
    let (sw, sh) = (w.div_ceil(by), h.div_ceil(by));
    let mut sums = vec![([0.0f32; 3], 0u32); sw * sh];
    for (index, color) in rgb.iter().enumerate() {
        let at = (index / w) / by * sw + (index % w) / by;
        let (sum, count) = &mut sums[at];
        for k in 0..3 {
            sum[k] += color[k];
        }
        *count += 1;
    }
    let out = sums
        .into_iter()
        .map(|(sum, count)| sum.map(|value| value / count.max(1) as f32))
        .collect();
    (out, sw, sh)
}

/// How far the subject in `matte` went from `previous` to `next`, in whole pixels, found by how well its
/// own pixels match anywhere in the frame, and closer at each of a few sizes. Nothing where it matches
/// no better there than where it was, or where it is all but the same.
fn moved_by(previous: &Picture, matte: &[u8], next: &Picture) -> [i64; 2] {
    let (w, h) = (next.width, next.height);
    let mut by = 1;
    while w.max(h) / by > COARSEST {
        by *= 2;
    }
    let mut best = [0i64; 2];
    let mut level = by;
    let mut coarsest = true;
    let mut where_it_was = f64::INFINITY;
    let mut best_cost = f64::INFINITY;
    while level >= 1 {
        let (from, sw, sh) = smaller(&previous.rgb, (w, h), level);
        let (to, _, _) = smaller(&next.rgb, (w, h), level);
        // Its pixels at this size, well inside what is known of it, as few as stand for it.
        let on: Vec<(i64, i64)> = (0..sw * sh)
            .filter(|at| {
                let (x, y) = ((at % sw) * level, (at / sw) * level);
                matte[(y + level / 2).min(h - 1) * w + (x + level / 2).min(w - 1)] != 0
            })
            .map(|at| ((at % sw) as i64, (at / sw) as i64))
            .collect();
        let step = (on.len() / MOST_READ).max(1);
        let read: Vec<(i64, i64)> = on.iter().copied().step_by(step).collect();
        if read.is_empty() {
            return [0, 0];
        }
        let cost = |dx: i64, dy: i64| -> f64 {
            let (mut sum, mut count) = (0.0f64, 0usize);
            for (x, y) in &read {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= sw as i64 || ny >= sh as i64 {
                    continue;
                }
                let a = from[*y as usize * sw + *x as usize];
                let b = to[ny as usize * sw + nx as usize];
                sum += f64::from((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs());
                count += 1;
            }
            // Mostly out of the frame says nothing.
            if count * 2 < read.len() {
                f64::INFINITY
            } else {
                sum / count as f64
            }
        };
        let (reach_x, reach_y, around) = if coarsest {
            (sw as i64, sh as i64, [0i64, 0i64])
        } else {
            (2, 2, [best[0] / level as i64, best[1] / level as i64])
        };
        let tried: Vec<(i64, i64)> = (-reach_y..=reach_y)
            .flat_map(|dy| (-reach_x..=reach_x).map(move |dx| (dx, dy)))
            .collect();
        let (dx, dy, least) = tried
            .par_iter()
            .map(|(dx, dy)| {
                let (dx, dy) = (around[0] + dx, around[1] + dy);
                (dx, dy, cost(dx, dy))
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .unwrap_or((0, 0, f64::INFINITY));
        best = [dx * level as i64, dy * level as i64];
        best_cost = least;
        where_it_was = cost(0, 0);
        coarsest = false;
        level /= 2;
    }
    if best_cost < where_it_was * CLEARLY_BETTER {
        best
    } else {
        [0, 0]
    }
}

/// The band to cut in, in pixels, for a frame of `(w, h)` whose subject went `moved`: wider the further
/// it went, since what lets it go that far blurs and turns it too.
fn band_of((w, h): (usize, usize), moved: [i64; 2]) -> f64 {
    let base = (w.max(h) as f64 / 40.0).max(4.0);
    let went = (moved[0] as f64).hypot(moved[1] as f64);
    (went / 4.0).clamp(base, base * MOST_BANDS)
}

/// A picture's pixels moved by `by`, its edge carrying on past it.
fn shifted_image(image: &Image, by: [i64; 2]) -> Image {
    let (w, h) = (image.w as i64, image.h as i64);
    let src_px = image.pixels();
    let mut px = Vec::with_capacity(image.w * image.h * 4);
    for y in 0..h {
        let fy = (y - by[1]).clamp(0, h - 1);
        for x in 0..w {
            let fx = (x - by[0]).clamp(0, w - 1);
            px.extend_from_slice(&src_px[(fy * w + fx) as usize]);
        }
    }
    Image::from_px_with(image.w, image.h, px, image.encoding)
}

/// How unlike what the flow says it came from a frame's pixels may be, on average under the matte, the
/// three channels added up, before the subject is looked for elsewhere. A subject the flow keeps up with
/// comes to 0.01 to 0.05 on textured footage, turning or growing fast or under a shutter to 0.14, and one
/// it has lost to 0.09 to 0.7, since what its matte sits on then came from where the subject was.
const FLOW_LOST: f64 = 0.08;

/// How many pixels are read for that: a few thousand say it as well as all of them.
const FLOW_READ: usize = 2500;

/// Whether the flow has lost the subject in `matte`, going by how unlike what it says each pixel under
/// the matte came from that pixel is. It takes what a flow already found and less than a millisecond.
fn flow_lost(previous: &Picture, matte: &[u8], next: &Picture, flow: &Flow) -> bool {
    let (w, h) = (next.width, next.height);
    let stride = (((w * h) as f64 / (FLOW_READ * 4) as f64).sqrt() as usize).max(1);
    let (mut sum, mut count) = (0.0f64, 0usize);
    for y in (0..h).step_by(stride) {
        for x in (0..w).step_by(stride) {
            let v = flow.at(x as f64 + 0.5, y as f64 + 0.5);
            let from_x = (x as f64 + 0.5 + f64::from(v[0])).clamp(0.0, w as f64 - 1.0) as usize;
            let from_y = (y as f64 + 0.5 + f64::from(v[1])).clamp(0.0, h as f64 - 1.0) as usize;
            let from = from_y * w + from_x;
            if matte[from] == 0 {
                continue;
            }
            let (a, b) = (next.rgb[y * w + x], previous.rgb[from]);
            sum += f64::from((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs());
            count += 1;
        }
    }
    count > 0 && sum / count as f64 > FLOW_LOST
}

/// The matte warped from the frame before, whose subject went `moved`.
fn warped(previous: &Picture, matte: &[u8], next: &Picture, moved: [i64; 2]) -> Vec<f32> {
    let shifted;
    let from = if moved == [0, 0] {
        &previous.image
    } else {
        shifted = shifted_image(&previous.image, moved);
        &shifted
    };
    let flow = block_flow(&next.image, from, 8, 4);
    warped_by(&flow, matte, (next.width, next.height), moved)
}

/// [`warped`], with its flow already found.
fn warped_by(flow: &Flow, matte: &[u8], (w, h): (usize, usize), moved: [i64; 2]) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    // The flow brings nothing of the matte to a pixel further from it than the flow goes anywhere:
    // only the pixels within that of where the matte went are worked out, and the rest are off it.
    let Some((left, top, right, bottom)) = matting::box_of(matte, w, h) else {
        return out;
    };
    let furthest = flow
        .v
        .iter()
        .flatten()
        .fold(0.0f32, |most, v| most.max(v.abs()));
    let margin = f64::from(furthest).ceil() as i64 + 2;
    let within = |low: usize, high: usize, by: i64, most: usize| {
        let from = (low as i64 + by - margin).clamp(0, most as i64) as usize;
        let to = (high as i64 + by + margin).clamp(0, most as i64) as usize;
        (from, to.max(from))
    };
    let ((x0, x1), (y0, y1)) = (
        within(left, right, moved[0], w),
        within(top, bottom, moved[1], h),
    );
    let source: Vec<f32> = matte.iter().map(|v| f32::from(*v)).collect();
    // With the picture moved to where the subject went, what stayed behind has moved by that much, and
    // a block on the subject's edge may go with that rather than with the subject. Going by such a block
    // reads the matte from where the subject was, which drags it further than a cut in a band can bring
    // it back, so what is nearer to that than to the subject says nothing.
    let (went_x, went_y) = (moved[0] as f64, moved[1] as f64);
    out.par_chunks_mut(w.max(1))
        .enumerate()
        .skip(y0)
        .take(y1 - y0)
        .for_each(|(row, values)| {
            for (column, value) in values.iter_mut().enumerate().skip(x0).take(x1 - x0) {
                let (x, y) = (column as f64 + 0.5, row as f64 + 0.5);
                let v = flow.at(x, y);
                let (vx, vy) = (f64::from(v[0]), f64::from(v[1]));
                let (vx, vy) = if vx.hypot(vy) > (vx - went_x).hypot(vy - went_y) {
                    (0.0, 0.0)
                } else {
                    (vx, vy)
                };
                *value = matting::sample(
                    &source,
                    w,
                    h,
                    x + vx - moved[0] as f64,
                    y + vy - moved[1] as f64,
                );
            }
        });
    out
}

/// Pixels deep inside a matte, more than `radius` from its edge by its `signed` distance, or else the
/// matte itself.
fn core_of(matte: &[u8], signed: &[f32], radius: f64) -> Vec<bool> {
    let core: Vec<bool> = signed.iter().map(|d| f64::from(*d) > radius).collect();
    if core.contains(&true) {
        core
    } else {
        matte.iter().map(|v| *v != 0).collect()
    }
}

/// The next frame's matte from the one before, and how far its subject went, where that is further than
/// a band: the flow keeps up with less, as it has done, and is left to. The search for it (8 of 48 ms a
/// frame at 640x360) only runs where the subject was going fast last frame or the flow has lost it.
fn next_matte(
    previous: &Picture,
    matte: &[u8],
    next: &Picture,
    (fg, bg): (&Gmm, &Gmm),
    was_fast: bool,
) -> (Vec<u8>, [i64; 2]) {
    let (w, h) = (next.width, next.height);
    let base = (w.max(h) as f64 / 40.0).max(4.0);
    let search = || {
        let went = moved_by(previous, matte, next);
        if (went[0] as f64).hypot(went[1] as f64) > base * FLOW_KEEPS_UP {
            went
        } else {
            [0, 0]
        }
    };
    let (moved, soft) = if was_fast {
        let moved = search();
        (moved, warped(previous, matte, next, moved))
    } else {
        let flow = block_flow(&next.image, &previous.image, 8, 4);
        let moved = if flow_lost(previous, matte, next, &flow) {
            search()
        } else {
            [0, 0]
        };
        if moved == [0, 0] {
            (moved, warped_by(&flow, matte, (w, h), moved))
        } else {
            (moved, warped(previous, matte, next, moved))
        }
    };
    let reach = band_of((w, h), moved);
    // A warped matte is uncertain by about the band it is searched in.
    let blurred = matting::gauss(&soft, w, h, (reach / 4.0).max(1.0));
    let mut labels: Vec<u8> = soft.iter().map(|v| u8::from(*v >= 0.5)).collect();
    // How far each pixel is from the warped matte's edge says both where the cut is free and what is
    // deep enough inside to be held to: measured once, and only as far from the matte as either asks.
    let signed = matting::signed_distance_near(&labels, w, h, reach);
    let free: Vec<bool> = signed.iter().map(|d| f64::from(d.abs()) <= reach).collect();
    let seeds = core_of(&labels, &signed, reach);
    let hard = vec![0u8; w * h];
    let prior = (blurred.as_slice(), PRIOR);
    cut(
        &next.rgb,
        w,
        h,
        &mut labels,
        &free,
        &hard,
        fg,
        bg,
        Some(prior),
    );
    clean(&mut labels, &seeds, &vec![false; w * h], w, h);
    (labels, moved)
}

/// The edge of the largest piece of a matte, walked around with the piece on one side, as points
/// on pixel corners.
fn edge_of(matte: &[u8], w: usize, h: usize) -> Vec<[f64; 2]> {
    // Its largest piece.
    let mut piece = vec![0u32; w * h];
    let (mut best, mut best_size, mut pieces) = (0u32, 0usize, 0u32);
    for start in 0..w * h {
        if matte[start] == 0 || piece[start] != 0 {
            continue;
        }
        pieces += 1;
        let size = flood(
            start,
            |i| beside(i, w, h),
            |j| {
                let joins = matte[j] != 0 && piece[j] == 0;
                if joins {
                    piece[j] = pieces;
                }
                joins
            },
        )
        .len();
        if size > best_size {
            (best, best_size) = (pieces, size);
        }
    }
    if best_size == 0 {
        return Vec::new();
    }
    let on = |x: i64, y: i64| {
        x >= 0
            && y >= 0
            && x < w as i64
            && y < h as i64
            && piece[y as usize * w + x as usize] == best
    };
    // The topmost, then leftmost, pixel: its top left corner is on the outer edge.
    let start = piece
        .iter()
        .position(|value| *value == best)
        .unwrap_or_default();
    let (sx, sy) = ((start % w) as i64, (start / w) as i64);
    // Walking along pixel edges with the piece on the right. Directions: 0 right, 1 down, 2 left,
    // 3 up; `at` is a corner.
    let (mut at, mut heading) = ((sx, sy), 0usize);
    let mut edge = Vec::new();
    let limit = 4 * w * h + 4;
    for _ in 0..limit {
        edge.push([at.0 as f64, at.1 as f64]);
        at = match heading {
            0 => (at.0 + 1, at.1),
            1 => (at.0, at.1 + 1),
            2 => (at.0 - 1, at.1),
            _ => (at.0, at.1 - 1),
        };
        if at == (sx, sy) && heading == 3 {
            break;
        }
        // The two pixels ahead of this corner: to the right of the way and to the left of it.
        let (ahead_right, ahead_left) = match heading {
            0 => (on(at.0, at.1), on(at.0, at.1 - 1)),
            1 => (on(at.0 - 1, at.1), on(at.0, at.1)),
            2 => (on(at.0 - 1, at.1 - 1), on(at.0 - 1, at.1)),
            _ => (on(at.0, at.1 - 1), on(at.0 - 1, at.1 - 1)),
        };
        heading = if ahead_left {
            (heading + 3) % 4
        } else if ahead_right {
            heading
        } else {
            (heading + 1) % 4
        };
    }
    edge
}

/// How sharply an edge has to turn, over [`Edge::arm`] to either side, to be a corner of what it goes
/// around: a right angle is well over it, and the steps of a slanted side and the bumps of a cut
/// through texture are well under.
const SHARP_TURN: f64 = 0.7;

/// A closed edge as it is traced, pixel corner by pixel corner, and smoothed so that an outline does
/// not follow every pixel step.
struct Edge<'e> {
    traced: &'e [[f64; 2]],
    smooth: Vec<[f64; 2]>,
    /// How far along the smoothed edge each of its points is, and at the end its whole length.
    lengths: Vec<f64>,
}

impl<'e> Edge<'e> {
    /// `edge`, to be followed by `count` corners; `None` for one with nothing to go around.
    fn of(edge: &'e [[f64; 2]], count: usize) -> Option<Self> {
        let n = edge.len();
        if n < 3 {
            return None;
        }
        // A moving average, about as wide as the spacing asks for, but not so wide as to round a corner away.
        let reach = (n / count / 4).clamp(1, 8);
        let smooth: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let mut sum = [0.0, 0.0];
                for k in 0..=2 * reach {
                    let p = edge[(i + n + k - reach) % n];
                    sum[0] += p[0];
                    sum[1] += p[1];
                }
                let spread = (2 * reach + 1) as f64;
                [sum[0] / spread, sum[1] / spread]
            })
            .collect();
        let mut lengths = Vec::with_capacity(n + 1);
        lengths.push(0.0);
        for i in 0..n {
            let (a, b) = (smooth[i], smooth[(i + 1) % n]);
            lengths.push(lengths[i] + (b[0] - a[0]).hypot(b[1] - a[1]));
        }
        (lengths[n] > 0.0).then_some(Self {
            traced: edge,
            smooth,
            lengths,
        })
    }

    /// The smoothed edge `around` of the way along it.
    fn at(&self, around: f64) -> [f64; 2] {
        let n = self.traced.len();
        let at = around.rem_euclid(1.0) * self.lengths[n];
        let after = self
            .lengths
            .partition_point(|length| *length <= at)
            .clamp(1, n);
        let (from, to) = (self.lengths[after - 1], self.lengths[after]);
        let along = if to > from {
            (at - from) / (to - from)
        } else {
            0.0
        };
        let (a, b) = (self.smooth[after - 1], self.smooth[after % n]);
        [a[0] + (b[0] - a[0]) * along, a[1] + (b[1] - a[1]) * along]
    }

    /// How far to either side a turn is looked at: half the room a corner of `count` has, so that two
    /// corners of the outline can sit on two of the shape's.
    fn arm(&self, count: usize) -> usize {
        (self.traced.len() / count / 2).clamp(6, 12)
    }

    /// Where the edge turns a corner: each as how far around it is and the traced point there, in the
    /// order they come, at most half of `count` of them.
    fn sharp(&self, count: usize) -> Vec<(f64, [f64; 2])> {
        let n = self.traced.len();
        let arm = self.arm(count);
        if n < arm * 4 {
            return Vec::new();
        }
        let turn = |i: usize| {
            let (before, here, after) = (
                self.traced[(i + n - arm) % n],
                self.traced[i],
                self.traced[(i + arm) % n],
            );
            let (a, b) = (
                [here[0] - before[0], here[1] - before[1]],
                [after[0] - here[0], after[1] - here[1]],
            );
            (a[0] * b[1] - a[1] * b[0])
                .atan2(a[0] * b[0] + a[1] * b[1])
                .abs()
        };
        let mut turns: Vec<(f64, usize)> = (0..n)
            .map(|i| (turn(i), i))
            .filter(|(turn, _)| *turn >= SHARP_TURN)
            .collect();
        // The sharpest first, and none within an arm of one already taken: a corner is one place.
        turns.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut taken: Vec<usize> = Vec::new();
        for (_, i) in turns {
            let apart = |other: &usize| {
                let gap = i.abs_diff(*other);
                gap.min(n - gap)
            };
            if taken.len() < count / 2 && taken.iter().all(|other| apart(other) > arm) {
                taken.push(i);
            }
        }
        taken.sort_unstable();
        taken
            .into_iter()
            .map(|i| (self.lengths[i] / self.lengths[n], self.traced[i]))
            .collect()
    }
}

/// Where the corners of an outline sit around an edge: the ones on a corner of the shape, and how many
/// are spread evenly between each of those and the next. The same in every frame, so that corners move
/// one for one.
#[derive(Clone, Debug, Default, PartialEq)]
struct Places {
    /// How many corners there are.
    count: usize,
    /// The place of each corner on a corner of the shape, in order, and how far around it was found.
    sharp: Vec<(usize, f64)>,
}

impl Places {
    /// Places for `count` corners around `edge`: one on each corner it turns, the rest shared out
    /// between them by how long each stretch is.
    fn of(edge: &Edge, count: usize) -> Self {
        let found = edge.sharp(count);
        if found.is_empty() {
            return Self {
                count,
                sharp: Vec::new(),
            };
        }
        // What is left of `count` goes to the stretches by their length, the largest remainders first.
        let spare = count - found.len();
        let stretch =
            |index: usize| (found[(index + 1) % found.len()].0 - found[index].0).rem_euclid(1.0);
        let stretch = |index: usize| {
            if found.len() == 1 {
                1.0
            } else {
                stretch(index)
            }
        };
        let mut between: Vec<usize> = (0..found.len())
            .map(|index| (stretch(index) * spare as f64) as usize)
            .collect();
        let mut order: Vec<usize> = (0..found.len()).collect();
        order.sort_by(|a, b| {
            let rest = |index: usize| (stretch(index) * spare as f64).fract();
            rest(*b).total_cmp(&rest(*a)).then(a.cmp(b))
        });
        let short = spare - between.iter().sum::<usize>();
        for index in order.into_iter().cycle().take(short) {
            between[index] += 1;
        }
        let mut place = 0;
        let sharp = found
            .iter()
            .zip(&between)
            .map(|((around, _), between)| {
                let here = (place, *around);
                place += 1 + between;
                here
            })
            .collect();
        Self { count, sharp }
    }

    /// The corners around `edge`, each sharp one where `sharp` says it is now (how far around, and the
    /// point), the others evenly between; or all of them evenly from `start` where none is sharp.
    fn corners(&self, edge: &Edge, sharp: &[(f64, [f64; 2])], start: f64) -> Vec<[f64; 2]> {
        if self.sharp.is_empty() {
            return (0..self.count)
                .map(|k| edge.at(start + k as f64 / self.count as f64))
                .collect();
        }
        let mut corners = vec![[0.0; 2]; self.count];
        for (index, ((place, _), (around, point))) in self.sharp.iter().zip(sharp).enumerate() {
            let next = (index + 1) % self.sharp.len();
            let between = (self.sharp[next].0 + self.count - place - 1) % self.count;
            let stretch = if self.sharp.len() == 1 {
                1.0
            } else {
                (sharp[next].0 - around).rem_euclid(1.0)
            };
            corners[*place] = *point;
            for step in 1..=between {
                corners[(place + step) % self.count] =
                    edge.at(around + stretch * step as f64 / (between + 1) as f64);
            }
        }
        corners
    }

    /// The corners around the edge they were made for.
    fn first(&self, edge: &Edge) -> Vec<[f64; 2]> {
        let sharp: Vec<(f64, [f64; 2])> = edge.sharp(self.count);
        self.corners(edge, &sharp, 0.0)
    }

    /// The corners around `edge`, another frame's, nearest to those of the frame before, so that each
    /// moves to its own place rather than sliding around the outline. A sharp one goes to the corner
    /// the edge turns nearest to where that puts it, if there is one within its own room.
    fn aligned(&self, edge: &[[f64; 2]], before: &[[f64; 2]]) -> Vec<[f64; 2]> {
        let Some(edge) = Edge::of(edge, self.count) else {
            return Vec::new();
        };
        let tries = self.count * 4;
        // The sharp ones as the frame before spaced them, turned around the edge by `start`.
        let turned = |start: f64| -> Vec<(f64, [f64; 2])> {
            self.sharp
                .iter()
                .map(|(_, around)| (around + start, edge.at(around + start)))
                .collect()
        };
        let mut best = (f64::INFINITY, 0.0);
        for attempt in 0..tries {
            let start = attempt as f64 / tries as f64;
            let cost: f64 = self
                .corners(&edge, &turned(start), start)
                .iter()
                .zip(before)
                .map(|(a, b)| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2))
                .sum();
            if cost < best.0 {
                best = (cost, start);
            }
        }
        let start = best.1;
        if self.sharp.is_empty() {
            return self.corners(&edge, &[], start);
        }
        let found = edge.sharp(self.count);
        let apart = |a: f64, b: f64| {
            let gap = (a - b).rem_euclid(1.0);
            gap.min(1.0 - gap)
        };
        let mut sharp = turned(start);
        for index in 0..sharp.len() {
            // Its own room: less than half the way to the sharp one on either side.
            let room = [index + sharp.len() - 1, index + 1]
                .map(|other| apart(sharp[other % sharp.len()].0, sharp[index].0))
                .into_iter()
                .fold(0.5, f64::min)
                / 2.0;
            let room = if self.sharp.len() == 1 { 0.25 } else { room };
            let nearest = found
                .iter()
                .min_by(|a, b| apart(a.0, sharp[index].0).total_cmp(&apart(b.0, sharp[index].0)));
            if let Some(nearest) = nearest.filter(|nearest| apart(nearest.0, sharp[index].0) < room)
            {
                sharp[index] = *nearest;
            }
        }
        self.corners(&edge, &sharp, start)
    }
}

/// Follow what `hints` point at through `count` frames that `frame` gives as `(width, height, rgba)`.
/// It stops at the frame the object is lost in, and at one `frame` cannot give.
pub fn follow_object(
    count: usize,
    hints: &Hints,
    frame: impl FnMut(usize) -> Option<(usize, usize, Vec<u8>)>,
) -> FollowedObject {
    let traced = trace(count, hints, frame);
    match shutter::fit(&traced.raw, &traced.across, traced.shortest_blur()) {
        Some(shutter) => traced.under_a_shutter(shutter),
        None => traced.by_the_measure(),
    }
}

/// What following an object finds, before saying where its edge is.
struct Traced {
    followed: FollowedObject,
    /// The outline of the cut in each frame, in pixels.
    raw: Vec<Vec<[f64; 2]>>,
    /// What the edge was measured to be at each of its corners.
    across: Vec<Vec<soft::Across>>,
    /// Where its corners sit around its edge.
    places: Places,
    width: usize,
    height: usize,
}

impl Traced {
    /// How long a blur must be to be gone by: a band and a half, below which the measure does as well or
    /// better, as a disk 128 across under a blur of 12 pixels comes within 0.052 of the true alpha by it
    /// and 0.077 by the model.
    fn shortest_blur(&self) -> f64 {
        (self.width.max(self.height) as f64 / 40.0).max(4.0) * 1.5
    }

    fn fraction(&self, corners: &[[f64; 2]]) -> Vec<[f64; 2]> {
        corners
            .iter()
            .map(|c| [c[0] / self.width as f64, c[1] / self.height as f64])
            .collect()
    }

    /// An edge's middle is where the fall-off says, which a cut through a soft edge only comes near.
    fn by_the_measure(mut self) -> FollowedObject {
        for (corners, across) in self.raw.iter().zip(soft::settled(&self.across)) {
            let moved: Vec<[f64; 2]> = corners
                .iter()
                .zip(soft::normals(corners))
                .zip(&across)
                .map(|((at, out), edge)| [at[0] + out[0] * edge.out, at[1] + out[1] * edge.out])
                .collect();
            self.followed.outlines.push(self.fraction(&moved));
            self.followed.soft.push(
                across
                    .iter()
                    .map(|edge| edge.wide / self.width as f64)
                    .collect(),
            );
        }
        self.followed
    }

    /// An edge's middle is where a shutter puts it, given how far the cut was from there.
    fn under_a_shutter(mut self, shutter: shutter::Shutter) -> FollowedObject {
        let (width, height) = (self.width, self.height);
        for ((corners, go), measured) in self
            .raw
            .iter()
            .zip(shutter::going(&self.raw))
            .zip(&self.across)
        {
            let frame = shutter.frame(corners, measured, go);
            let half = shutter.half_covered(corners, &frame, width, height);
            let moved = self.places.aligned(&edge_of(&half, width, height), corners);
            // Nothing is left where a blur is longer than the subject is wide: it stays as it was cut.
            let moved = if moved.is_empty() {
                corners.clone()
            } else {
                moved
            };
            self.followed.soft.push(
                shutter
                    .widths(&moved, &frame)
                    .iter()
                    .map(|wide| wide / width as f64)
                    .collect(),
            );
            self.followed.outlines.push(self.fraction(&moved));
        }
        self.followed
    }
}

/// Cut out what `hints` point at in each of `count` frames.
fn trace(
    count: usize,
    hints: &Hints,
    mut frame: impl FnMut(usize) -> Option<(usize, usize, Vec<u8>)>,
) -> Traced {
    let mut followed = FollowedObject::default();
    let nothing = |followed| Traced {
        followed,
        raw: Vec::new(),
        across: Vec::new(),
        places: Places::default(),
        width: 0,
        height: 0,
    };
    let Some((width, height, rgba)) = frame(0) else {
        return nothing(followed);
    };
    if width == 0 || height == 0 || rgba.len() < width * height * 4 {
        return nothing(followed);
    }
    let (w, h) = (width as f64, height as f64);
    let mut picture = Picture::of(width, height, &rgba);
    let Some((mut matte, fg, bg)) = first_matte(&picture, hints) else {
        followed.lost_at = Some(0);
        return nothing(followed);
    };
    // Where its corners sit is settled on the first frame: on the corners its edge turns, and evenly
    // between them.
    let edge = edge_of(&matte, width, height);
    let Some(places) =
        Edge::of(&edge, OUTLINE_CORNERS).map(|edge| (Places::of(&edge, OUTLINE_CORNERS), edge))
    else {
        followed.lost_at = Some(0);
        return nothing(followed);
    };
    let (places, mut corners) = (places.0.clone(), places.0.first(&places.1));
    let area_of = |matte: &[u8]| matte.iter().filter(|v| **v != 0).count() as f64 / (w * h);
    let mut area = area_of(&matte);
    let mut raw = vec![corners.clone()];
    let mut across = vec![soft::measured(&picture, &matte, &corners)];
    followed.areas.push(area);
    let mut lost_at = None;
    let mut was_fast = false;
    for index in 1..count {
        let Some((frame_w, frame_h, rgba)) = frame(index) else {
            lost_at = Some(index);
            break;
        };
        if (frame_w, frame_h) != (width, height) {
            lost_at = Some(index);
            break;
        }
        let next = Picture::of(width, height, &rgba);
        let (labels, went) = next_matte(&picture, &matte, &next, (&fg, &bg), was_fast);
        was_fast = went != [0, 0];
        let now = area_of(&labels);
        // Its corners go with it, and are matched where it went.
        let before: Vec<[f64; 2]> = corners
            .iter()
            .map(|at| [at[0] + went[0] as f64, at[1] + went[1] as f64])
            .collect();
        let moved = places.aligned(&edge_of(&labels, width, height), &before);
        // A cut that loses the object or spills over it is no longer following it.
        if moved.is_empty() || now < area * 0.5 || now > area * 2.0 {
            lost_at = Some(index);
            break;
        }
        corners = moved;
        area = now;
        matte = labels;
        picture = next;
        raw.push(corners.clone());
        across.push(soft::measured(&picture, &matte, &corners));
        followed.areas.push(area);
    }
    followed.lost_at = lost_at;
    Traced {
        followed,
        raw,
        across,
        places,
        width,
        height,
    }
}

/// The frames of a followed outline that shape its way, within `tolerance` of the frame's width:
/// what to write as keyframes.
pub fn simplified_outlines(outlines: &[Vec<[f64; 2]>], tolerance: f64) -> Vec<usize> {
    let Some(first) = outlines.first() else {
        return Vec::new();
    };
    let mut kept = std::collections::BTreeSet::new();
    for corner in 0..first.len() {
        let points: Vec<crate::Point> = outlines
            .iter()
            .map(|outline| crate::Point {
                x: outline[corner][0],
                y: outline[corner][1],
                confidence: 1.0,
            })
            .collect();
        kept.extend(crate::simplified(&points, tolerance));
    }
    kept.into_iter().collect()
}

/// [`simplified_outlines`] of a followed object, its edge's softness included: that matters less than
/// where its corners are, as a blur is forgiving of its width, so it has four times the room.
pub fn simplified_object(followed: &FollowedObject, tolerance: f64) -> Vec<usize> {
    let mut kept: std::collections::BTreeSet<usize> =
        simplified_outlines(&followed.outlines, tolerance)
            .into_iter()
            .collect();
    for corner in 0..followed.soft.first().map_or(0, Vec::len) {
        let widths: Vec<crate::Point> = followed
            .soft
            .iter()
            .map(|soft| crate::Point {
                x: soft[corner],
                y: 0.0,
                confidence: 1.0,
            })
            .collect();
        kept.extend(crate::simplified(&widths, tolerance * 4.0));
    }
    kept.into_iter().collect()
}

/// The corners of a followed outline that shape it, the same ones in every frame: a mask's corners
/// move one for one between its keyframes, so a corner any frame needs is kept in all of them.
///
/// One is left out when, in every frame, it lies within `tolerance` of the frame's width of the edge
/// between the two kept beside it, and its edge is as soft there as that edge is, which has four times
/// the room (as in [`simplified_object`]). A square followed by forty corners keeps the ones at its
/// corners.
pub fn simplified_corners(followed: &FollowedObject, tolerance: f64) -> Vec<usize> {
    let count = followed.outlines.first().map_or(0, Vec::len);
    if count <= 3 {
        return (0..count).collect();
    }
    // How far corner `at` is from the edge between corners `from` and `to`, in place or in softness,
    // in the frame it is farthest in.
    let off = |from: usize, to: usize, at: usize| {
        followed
            .outlines
            .iter()
            .enumerate()
            .map(|(frame, outline)| {
                let (a, b, p) = (outline[from], outline[to], outline[at]);
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let length = dx * dx + dy * dy;
                let along = if length > 0.0 {
                    (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let place = (a[0] + dx * along - p[0]).hypot(a[1] + dy * along - p[1]);
                let soft = followed.soft.get(frame).map_or(0.0, |soft| {
                    (soft[from] + (soft[to] - soft[from]) * along - soft[at]).abs()
                });
                place.max(soft / 4.0)
            })
            .fold(0.0, f64::max)
    };
    // The worst of the corners strictly between `low` and `high`, where `count` is corner 0 again.
    let worst = |low: usize, high: usize| {
        (low + 1..high)
            .map(|at| (off(low, high % count, at), at))
            .max_by(|a, b| a.0.total_cmp(&b.0))
    };
    // Around from the first corner and the one farthest from it (Ramer-Douglas-Peucker on a closed
    // outline, by the frame a corner is farthest out in).
    let apart = |a: usize, b: usize| {
        followed
            .outlines
            .iter()
            .map(|outline| (outline[a][0] - outline[b][0]).hypot(outline[a][1] - outline[b][1]))
            .fold(0.0, f64::max)
    };
    let far = (1..count)
        .max_by(|a, b| apart(0, *a).total_cmp(&apart(0, *b)))
        .unwrap_or(count / 2);
    let mut keep = vec![false; count];
    keep[0] = true;
    keep[far] = true;
    let mut spans = vec![(0, far), (far, count)];
    while let Some((low, high)) = spans.pop() {
        if let Some((off, at)) = worst(low, high)
            && off > tolerance
        {
            keep[at] = true;
            spans.push((low, at));
            spans.push((at, high));
        }
    }
    // The two it started from were only somewhere to start: each goes if the outline holds without it.
    for start in [0, far] {
        let kept: Vec<usize> = (0..count).filter(|index| keep[*index]).collect();
        if kept.len() <= 3 {
            break;
        }
        let place = kept.iter().position(|index| *index == start).unwrap_or(0);
        let before = kept[(place + kept.len() - 1) % kept.len()];
        let after = kept[(place + 1) % kept.len()];
        // From the one before to the one after, going around through `start`.
        let steps = (after + count - before) % count;
        let holds = (1..steps).all(|step| {
            let at = (before + step) % count;
            off(before, after, at) <= tolerance
        });
        if holds {
            keep[start] = false;
        }
    }
    (0..count).filter(|index| keep[*index]).collect()
}

impl FollowedObject {
    /// The object followed by `corners` of its outline alone.
    pub fn with_corners(&self, corners: &[usize]) -> Self {
        let only = |all: &Vec<Vec<[f64; 2]>>| -> Vec<Vec<[f64; 2]>> {
            all.iter()
                .map(|outline| corners.iter().map(|corner| outline[*corner]).collect())
                .collect()
        };
        Self {
            outlines: only(&self.outlines),
            soft: self
                .soft
                .iter()
                .map(|soft| corners.iter().map(|corner| soft[*corner]).collect())
                .collect(),
            areas: self.areas.clone(),
            lost_at: self.lost_at,
        }
    }
}

#[cfg(test)]
mod tests;
