//! Which pixels of a shot move together: its background, and what moves another way in front of
//! it, as one label a pixel of each sampled frame.
//!
//! A camera that only turns, or that looks at one flat thing, moves the whole picture by a
//! homography, and so does each flat thing that moves by itself. So the shot is read as layers,
//! each a chain of homographies from every frame to the one in the middle (Wang & Adelson,
//! "Representing Moving Images with Layers", 1994):
//!
//! 1. Corners are followed through the frames with Lucas-Kanade.
//! 2. The motion most of them agree on is fitted by RANSAC ([`fit_robustly`]) and taken off, then
//!    the motion most of the rest agree on, and so on. A layer is kept while Torr's GRIC
//!    ([`compute_gric`]) says its points pay for its parameters: a few points that happen to
//!    agree are not a layer.
//! 3. A pixel belongs to the layer whose motion finds it again in the other frames: beside each
//!    frame is set what the others show where a layer's chain puts each of its pixels, the middle
//!    value of them, so that what passes in front in a few frames does not count. Where two
//!    layers both find a pixel, on a wall with nothing on it, it is the background's. A pixel no
//!    layer finds is left unassigned: something that moves and is not flat, or that no point
//!    was followed on.
//! 4. Each frame's labels are settled with a graph cut (Boykov, Veksler & Zabih, "Fast Approximate
//!    Energy Minimization via Graph Cuts", 2001), which takes a label for each pixel that agrees
//!    with its neighbours' unless the picture has an edge between them.
//! 5. A layer whose points do not lie on the pixels it was given is dropped: points that slipped
//!    along a pattern that repeats agree on a motion too, one that finds nothing the background
//!    does not.
//! 6. Steps 3 and 4 are done once more, a layer now shown by the frames that gave the place to it
//!    the first time: what stood in front of a place for most of the shot no longer hides it.
//!
//! What it cannot tell: something of one color that covers a place in half the sampled frames or
//! more looks, there, like a wall that stood still; at the side of the frame a pan leaves
//! behind, a place only one or two frames show has nothing to be compared with; and a pattern
//! that repeats in less than the 11 pixels a point is followed by sends the points astray.

use std::path::{Path, PathBuf};
use std::time::Instant;

use gauge_compose::{ComposeOptions, Compositor, Frame, Pass};
use gauge_model::{Catalog, Time};
use gauge_raster::klt::{track as klt_track, GrayPyramid, LkOpts};
use gauge_raster::plane::Plane;
use gauge_track::camera::compute_gric;
use gauge_track::planar::{corners_inside, fit, fit_robustly, is_plausible_homography, Homography};
use gauge_track::roto::maxflow::{Graph, Segment};
use rayon::prelude::*;
use serde::Serialize;

use crate::camera_track::single_video_project;
use crate::interior_flow::rgba_to_luma_01;
use gauge_media::error::{EngineError, Result};

/// A frame as `(width, height, rgba)`.
pub type Rgba = (usize, usize, Vec<u8>);

/// The label of a pixel no layer accounts for.
pub const UNASSIGNED: u8 = 255;

/// The fewest and the most frames a shot is read from: fewer than three cannot say which of two
/// pictures of a place is the one in front, and the work grows with the square of them.
pub(crate) const FEWEST_FRAMES: usize = 3;
pub(crate) const MOST_FRAMES: usize = 24;
/// The most layers that can be asked for, the background among them.
const MOST_LAYERS: usize = 8;
/// How many points to keep following.
const POINTS_WANTED: usize = 600;
/// How far from the frame's edge a new point starts, in pixels.
const EDGE: f64 = 6.0;
/// How many pixels across the coarsest level of the search is, about: half-resolution levels
/// are put under a frame down to this. The search then reaches as far across a small frame as
/// across a large one, and no level is so coarse that a pattern is a blur in it: on a level
/// with nothing to hold a point, the point goes wherever, and the levels above settle it on the
/// wrong square of a wall of squares.
const COARSEST_ACROSS: usize = 48;
/// How far a point may be from where a homography puts it on the next frame, in pixels.
const STEP_TOLERANCE: f64 = 1.5;
/// How far a point may stray from where a layer's chain carries it over its whole path, in
/// pixels: where GRIC stops counting an error, so a point of a layer is one GRIC counts as its.
const PATH_TOLERANCE: f64 = 2.0;
/// Fewer points than this pin down no homography worth following.
const FEWEST_POINTS: usize = 8;
/// How far the corners of the frame may go before a camera counts as moving, in pixels.
const STILL_WITHIN: f64 = 0.5;

/// What a pixel that no layer finds pays, in levels of 8 bits: a pixel farther than this from
/// what every layer shows for it is left unassigned.
const UNEXPLAINED: f32 = 10.0;
/// What being of a layer other than the background costs, so that the background has what both
/// find. Little, so that the part of a slow layer that is of one color, which a wall of that
/// color standing still would show as well, goes with the layer around it and not to the wall.
const PLANE_BIAS: f32 = 0.5;
/// What a neighbour with another label costs across a flat part of the picture.
const SMOOTHNESS: f32 = 12.0;
/// The share of [`SMOOTHNESS`] that is left across the strongest edges.
const EDGE_FLOOR: f32 = 0.1;
/// Costs are whole numbers in the cut: this many to a level.
const COST_SCALE: f32 = 16.0;
/// What the background costs a pixel where no other frame can say: less than leaving it
/// unassigned, more than a layer that finds it.
const UNTESTED: f32 = 5.0;
/// How many times each label is offered to every pixel.
const SWEEPS: usize = 2;
/// How many times the frames are labelled, each time knowing the labels before.
const ROUNDS: usize = 2;
/// The share of a layer's points that have to lie on its pixels for it to be one.
const HELD: f64 = 0.5;

/// Whether the camera of the shot stood still.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentMode {
    /// The background did not move: its homographies are the identity.
    Static,
    /// The background moved, and every frame is compared after its motion is taken out.
    HomographyCompensated,
}

/// What a layer is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    /// The motion most of the picture has: label 0.
    Background,
    /// Something flat moving another way.
    Plane,
    /// The pixels no layer accounts for: label [`UNASSIGNED`], with no homographies.
    Residual,
}

/// One layer of a shot.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SegmentLayer {
    /// The value its pixels have in the label maps.
    pub index: u8,
    pub kind: LayerKind,
    /// The share of a frame it has, averaged over the frames.
    pub area_mean: f64,
    /// How many followed points moved with it; for the residual, how many moved with nothing.
    pub inliers: usize,
    /// GRIC of the shot's points once this layer was among the layers: lower is a better account.
    pub gric: f64,
    /// For each frame, the homography from its pixels to the reference frame's for what is on
    /// this layer, row by row. Empty for the residual.
    pub homographies_to_ref: Vec<[f64; 9]>,
    /// For each frame, the box around its pixels as `[x0, y0, x1, y1]` in fractions of the
    /// frame; none on a frame it has no pixel of.
    pub bboxes: Vec<Option<[f64; 4]>>,
}

/// The layers of some frames and each frame's label map.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameLayers {
    pub width: usize,
    pub height: usize,
    /// The frame every homography leads to.
    pub ref_frame: usize,
    pub mode: SegmentMode,
    /// How far the border of a frame is from the same pixels of the other frames, as a mean
    /// absolute difference in levels of 8 bits: large when the camera moves.
    pub raw_border_mad: f64,
    /// The same once the background's motion is taken out.
    pub comp_border_mad: f64,
    pub layers: Vec<SegmentLayer>,
    /// A label for each pixel of each frame, row by row: a layer's `index`.
    pub labels: Vec<Vec<u8>>,
}

/// What `gauge world segment` is asked.
#[derive(Clone, Debug)]
pub struct WorldSegmentSpec {
    pub video_path: PathBuf,
    /// How many frames to sample, evenly from `from` to `to`.
    pub max_frames: usize,
    /// The most layers to find, the background among them.
    pub max_layers: usize,
    /// The width the frames are read at, and the label maps written at.
    pub work_width: u32,
    /// Where to start and end in the video, in seconds: its whole length when absent.
    pub from: Option<f64>,
    pub to: Option<f64>,
    /// The rate the sampled frames are numbered at in the answer: the video's own when absent.
    pub frame_rate: Option<f64>,
    /// The folder the label maps go to: `<video name>_segment` when absent.
    pub out_dir: Option<PathBuf>,
    /// Write each label map as a PNG as well, to look at.
    pub png: bool,
}

impl Default for WorldSegmentSpec {
    fn default() -> Self {
        Self {
            video_path: PathBuf::new(),
            max_frames: 12,
            max_layers: 3,
            work_width: 384,
            from: None,
            to: None,
            frame_rate: None,
            out_dir: None,
            png: false,
        }
    }
}

/// What `gauge world segment` prints.
#[derive(Clone, Debug, Serialize)]
pub struct WorldSegmentReport {
    /// The size of the label maps.
    pub width: usize,
    pub height: usize,
    /// The video's frame rate.
    pub fps: f64,
    /// When in the video each sampled frame is.
    pub frame_times_secs: Vec<f64>,
    /// Each sampled frame's number in the video: the frame its time is nearest at the rate
    /// asked for, or at the video's own.
    pub frame_numbers: Vec<i64>,
    pub ref_frame: usize,
    pub mode: SegmentMode,
    pub raw_border_mad: f64,
    pub comp_border_mad: f64,
    pub layers: Vec<SegmentLayer>,
    /// One file a sampled frame, `width * height` bytes, a layer's `index` a pixel.
    pub label_paths: Vec<String>,
    pub elapsed_ms: u64,
}

/// A point's way through consecutive frames from `start`, in pixels.
#[derive(Clone, Debug)]
struct Followed {
    start: usize,
    at: Vec<[f64; 2]>,
}

/// A point being followed: its path, where it is, and how far it just went.
type Live = (usize, [f64; 2], [f64; 2]);

/// New points where the frame has none being followed, when too few are left.
fn look_again(
    picture: &GrayPyramid,
    frame: usize,
    live: &mut Vec<Live>,
    paths: &mut Vec<Followed>,
) {
    if live.len() * 100 >= POINTS_WANTED * 85 {
        return;
    }
    let Some(plane) = picture.levels.first() else {
        return;
    };
    let (w, h) = (plane.w as f64, plane.h as f64);
    let apart = ((w * h / POINTS_WANTED as f64).sqrt() * 0.6).clamp(4.0, 40.0);
    let (columns, rows) = ((w / apart) as usize + 1, (h / apart) as usize + 1);
    let cell = |at: [f64; 2]| {
        let (x, y) = ((at[0] / apart) as usize, (at[1] / apart) as usize);
        y.min(rows - 1) * columns + x.min(columns - 1)
    };
    let mut taken = vec![false; columns * rows];
    for point in live.iter() {
        taken[cell(point.1)] = true;
    }
    let whole = [
        [EDGE, EDGE],
        [w - EDGE, EDGE],
        [w - EDGE, h - EDGE],
        [EDGE, h - EDGE],
    ];
    for at in corners_inside(plane, &whole, POINTS_WANTED) {
        if live.len() >= POINTS_WANTED {
            break;
        }
        let here = cell(at);
        if taken[here] {
            continue;
        }
        taken[here] = true;
        paths.push(Followed {
            start: frame,
            at: vec![at],
        });
        live.push((paths.len() - 1, at, [0.0, 0.0]));
    }
}

/// Corners of detail followed from frame to frame, a lost one ending its path and new ones
/// found where the frame has none. Only those seen on two frames or more are kept.
fn follow_points(pictures: &[GrayPyramid]) -> Vec<Followed> {
    let options = LkOpts {
        radius: 5,
        iterations: 20,
        epsilon: 0.01,
        min_eigen: 1e-4,
        fb_max: 1.0,
    };
    let mut paths = Vec::new();
    let mut live: Vec<Live> = Vec::new();
    let Some(first) = pictures.first() else {
        return paths;
    };
    look_again(first, 0, &mut live, &mut paths);
    for (index, pair) in pictures.windows(2).enumerate() {
        let at: Vec<[f64; 2]> = live.iter().map(|point| point.1).collect();
        let moved: Vec<[f64; 2]> = live.iter().map(|point| point.2).collect();
        let found = klt_track(&pair[0], &pair[1], &at, Some(&moved), &options);
        live = live
            .iter()
            .zip(found)
            .filter_map(|(point, found)| {
                let now = found?;
                paths[point.0].at.push(now);
                Some((point.0, now, [now[0] - point.1[0], now[1] - point.1[1]]))
            })
            .collect();
        look_again(&pair[1], index + 1, &mut live, &mut paths);
    }
    paths.retain(|path| path.at.len() >= 2);
    paths
}

/// A motion some of the points share: a homography from each frame to the next, none where too
/// few of its points were followed across.
#[derive(Clone, Debug)]
struct Motion {
    steps: Vec<Option<Homography>>,
    /// How many points move with it.
    points: usize,
    /// GRIC of all the points once this motion was among those found.
    gric: f64,
}

/// The motions found in a shot's points, the one most of them have first.
#[derive(Clone, Debug)]
struct Motions {
    found: Vec<Motion>,
    /// Which of them each point moves with, if any.
    of: Vec<Option<usize>>,
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// How far `path` is, at each frame after its first, from where `steps` carry it. Across a step
/// that is missing it is taken up again from where it is.
fn strays(path: &Followed, steps: &[Option<Homography>]) -> Vec<f64> {
    let mut carried = path.at[0];
    let mut out = Vec::with_capacity(path.at.len() - 1);
    for (offset, now) in path.at.iter().enumerate().skip(1) {
        match steps[path.start + offset - 1] {
            Some(step) => {
                carried = step.apply(carried);
                out.push(distance(carried, *now));
            }
            None => carried = *now,
        }
    }
    out
}

/// Whether `path` moves with `steps`: it crosses one of them, and never strays as far as
/// [`PATH_TOLERANCE`].
fn moves_with(path: &Followed, steps: &[Option<Homography>]) -> bool {
    let strays = strays(path, steps);
    !strays.is_empty() && strays.iter().all(|stray| *stray < PATH_TOLERANCE)
}

/// The points of `among` seen on both frame `step` and the next: which they are, and where they
/// are on each.
fn seen_across(
    paths: &[Followed],
    among: &[bool],
    step: usize,
) -> (Vec<usize>, Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let (mut which, mut from, mut to) = (Vec::new(), Vec::new(), Vec::new());
    for (index, path) in paths.iter().enumerate() {
        if !among[index] || step < path.start {
            continue;
        }
        let offset = step - path.start;
        if let (Some(a), Some(b)) = (path.at.get(offset), path.at.get(offset + 1)) {
            which.push(index);
            from.push(*a);
            to.push(*b);
        }
    }
    (which, from, to)
}

/// The homography most of `among` agree on across `step`, where enough of them are seen across
/// it and enough agree, and which of them agree.
fn step_most_agree_on(
    paths: &[Followed],
    among: &[bool],
    step: usize,
) -> Option<(Homography, Vec<usize>)> {
    let (which, from, to) = seen_across(paths, among, step);
    if which.len() < FEWEST_POINTS {
        return None;
    }
    let (homography, agreeing) = fit_robustly(&from, &to, STEP_TOLERANCE)?;
    let agreed: Vec<usize> = which
        .iter()
        .zip(&agreeing)
        .filter(|(_, agrees)| **agrees)
        .map(|(index, _)| *index)
        .collect();
    (agreed.len() >= FEWEST_POINTS).then_some((homography, agreed))
}

/// The motion most of the `free` points have, and which of them have it. It starts from the
/// step the most points agree across and is carried out from there a step at a time, each
/// fitted to the points that have moved with it so far; a point is of it while it stays where
/// the steps carry it. Across a step none of its points were followed over, the background
/// (`background`) is what most points there agree on, and anything else has no step.
fn peel(
    paths: &[Followed],
    free: &[bool],
    frames: usize,
    background: bool,
) -> Option<(Vec<Option<Homography>>, Vec<bool>)> {
    let count = frames - 1;
    let mut seed: Option<(usize, Homography, Vec<usize>)> = None;
    for step in 0..count {
        if let Some((homography, agreed)) = step_most_agree_on(paths, free, step)
            && seed
                .as_ref()
                .is_none_or(|(_, _, most)| agreed.len() > most.len())
        {
            seed = Some((step, homography, agreed));
        }
    }
    let (start, homography, agreed) = seed?;
    let mut steps = vec![None; count];
    steps[start] = Some(homography);
    let mut with = vec![false; paths.len()];
    for index in agreed {
        with[index] = true;
    }
    let members = |steps: &[Option<Homography>]| -> Vec<bool> {
        paths
            .iter()
            .zip(free)
            .map(|(path, free)| *free && moves_with(path, steps))
            .collect()
    };
    for step in (start + 1..count).chain((0..start).rev()) {
        let fitted = step_most_agree_on(paths, &with, step).or_else(|| {
            background
                .then(|| step_most_agree_on(paths, free, step))
                .flatten()
        });
        if let Some((homography, _)) = fitted {
            steps[step] = Some(homography);
            with = members(&steps);
        }
    }
    // Once more, to the points that stayed with it the whole way: one that moved almost with it
    // step by step and strayed over the shot is left out of the fit.
    for (step, held) in steps.iter_mut().enumerate() {
        if held.is_none() {
            continue;
        }
        let (which, from, to) = seen_across(paths, &with, step);
        if which.len() >= FEWEST_POINTS
            && let Some(better) = fit(&from, &to)
        {
            *held = Some(better);
        }
    }
    let with = members(&steps);
    (with.iter().filter(|with| **with).count() >= FEWEST_POINTS).then_some((steps, with))
}

/// GRIC of the points under `motions`, each point of the motion in `of`, or of none: every frame
/// a point is followed to is one observation, off by how far it is from where its motion's
/// chain carries it, and a point of no motion is off by more than GRIC counts. A homography has
/// 8 parameters a step and keeps a point on a surface of 2 dimensions.
fn gric_of(paths: &[Followed], motions: &[Vec<Option<Homography>>], of: &[Option<usize>]) -> f64 {
    let mut errors = Vec::new();
    for (path, of) in paths.iter().zip(of) {
        let known = of.map(|motion| strays(path, &motions[motion]));
        let observations = path.at.len() - 1;
        let known = known.unwrap_or_default();
        errors.extend(known.iter().copied());
        errors.extend(std::iter::repeat_n(
            f64::INFINITY,
            observations - known.len(),
        ));
    }
    let steps: usize = motions
        .iter()
        .map(|steps| steps.iter().flatten().count())
        .sum();
    compute_gric(&errors, 2.0, 8.0 * steps as f64)
}

/// The motions the points of a shot have, most points first, up to `most`: each taken off the
/// points left by those before it, and kept only if GRIC is lower with it than without. The
/// first is the background's, kept whatever GRIC says; with no points to tell, it has no steps.
fn peel_motions(paths: &[Followed], frames: usize, most: usize, size: (f64, f64)) -> Motions {
    let mut free = vec![true; paths.len()];
    let mut of: Vec<Option<usize>> = vec![None; paths.len()];
    let mut steps_of: Vec<Vec<Option<Homography>>> = Vec::new();
    let mut found: Vec<Motion> = Vec::new();
    let mut gric = gric_of(paths, &steps_of, &of);
    while found.len() < most {
        let Some((mut steps, with)) = peel(paths, &free, frames, found.is_empty()) else {
            break;
        };
        if found.is_empty() {
            // A background that folds the frame over is no camera's: such a step is left out.
            let far = 0.75 * size.0.max(size.1);
            for step in &mut steps {
                if step.is_some_and(|h| !is_plausible_homography(&h, size.0, size.1, far)) {
                    *step = None;
                }
            }
        }
        let mut tried = of.clone();
        for (index, with) in with.iter().enumerate() {
            if *with {
                tried[index] = Some(found.len());
            }
        }
        steps_of.push(steps);
        let with_it = gric_of(paths, &steps_of, &tried);
        if !found.is_empty() && with_it >= gric {
            steps_of.pop();
            break;
        }
        gric = with_it;
        of = tried;
        for (free, with) in free.iter_mut().zip(&with) {
            *free &= !with;
        }
        found.push(Motion {
            steps: steps_of[found.len()].clone(),
            points: with.iter().filter(|with| **with).count(),
            gric,
        });
    }
    if found.is_empty() {
        found.push(Motion {
            steps: vec![None; frames - 1],
            points: 0,
            gric,
        });
    }
    Motions { found, of }
}

/// A layer's homographies between every frame and the reference frame.
#[derive(Clone, Debug)]
struct Chain {
    to_ref: Vec<Homography>,
    from_ref: Vec<Homography>,
}

impl Chain {
    fn still(frames: usize) -> Self {
        Self {
            to_ref: vec![Homography::IDENTITY; frames],
            from_ref: vec![Homography::IDENTITY; frames],
        }
    }

    /// `steps` composed to the frame in the middle, which halves how far an error in one adds up.
    /// A step that is missing is taken to be as the nearest one that is not: what moved goes on
    /// moving. None if a step cannot be turned back.
    fn of(steps: &[Option<Homography>]) -> Option<Self> {
        let frames = steps.len() + 1;
        let filled: Vec<Homography> = (0..steps.len())
            .map(|step| {
                (0..steps.len())
                    .filter(|other| steps[*other].is_some())
                    .min_by_key(|other| other.abs_diff(step))
                    .and_then(|nearest| steps[nearest])
                    .unwrap_or(Homography::IDENTITY)
            })
            .collect();
        let middle = frames / 2;
        let mut to_ref = vec![Homography::IDENTITY; frames];
        for frame in (0..middle).rev() {
            to_ref[frame] = to_ref[frame + 1].after(&filled[frame]);
        }
        for frame in middle + 1..frames {
            to_ref[frame] = to_ref[frame - 1].after(&filled[frame - 1].inverse()?);
        }
        let from_ref = to_ref
            .iter()
            .map(Homography::inverse)
            .collect::<Option<Vec<_>>>()?;
        Some(Self { to_ref, from_ref })
    }

    /// The farthest a corner of the frame goes on the way to the reference frame, in pixels.
    fn farthest(&self, size: (f64, f64)) -> f64 {
        let corners = [[0.0, 0.0], [size.0, 0.0], [size.0, size.1], [0.0, size.1]];
        self.to_ref
            .iter()
            .flat_map(|h| {
                corners
                    .iter()
                    .map(|corner| distance(h.apply(*corner), *corner))
            })
            .fold(0.0, f64::max)
    }

    /// From a pixel of frame `from` to where the layer is on frame `to`.
    fn between(&self, from: usize, to: usize) -> Homography {
        self.from_ref[to].after(&self.to_ref[from])
    }
}

/// The color of `rgba` at `(x, y)` in pixels, a pixel's middle at its index and a half; none
/// outside the middles of its outermost pixels.
#[inline]
fn color_at(rgba: &[u8], w: usize, h: usize, x: f64, y: f64) -> Option<[f32; 3]> {
    let (x, y) = (x - 0.5, y - 0.5);
    if !(x >= 0.0 && y >= 0.0 && x <= (w - 1) as f64 && y <= (h - 1) as f64) {
        return None;
    }
    let (x0, y0) = ((x as usize).min(w - 2), (y as usize).min(h - 2));
    let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
    let at = (y0 * w + x0) * 4;
    let below = at + w * 4;
    let mut out = [0.0f32; 3];
    for (channel, value) in out.iter_mut().enumerate() {
        let top = f32::from(rgba[at + channel])
            + (f32::from(rgba[at + 4 + channel]) - f32::from(rgba[at + channel])) * fx;
        let bottom = f32::from(rgba[below + channel])
            + (f32::from(rgba[below + 4 + channel]) - f32::from(rgba[below + channel])) * fx;
        *value = top + (bottom - top) * fy;
    }
    Some(out)
}

/// What the other frames show where a layer's chain puts each pixel of one frame.
struct Shown {
    /// The middle value of them, a channel.
    rgb: Vec<f32>,
    /// How many of them have the place in view.
    seen: Vec<u8>,
    /// Where they are frames that gave the place to no layer.
    unsure: Vec<bool>,
}

/// Each frame's labels so far and the layer being looked for, once there are labels: what a layer
/// shows at a place is then taken from the frames where the place was given to it. Where none
/// was, the background is taken from the frames where the place was given to no layer: a wall
/// something stood in front of for most of the shot. A layer in front is not, or something of
/// one color that no layer accounts for would be, to any layer that keeps a pixel inside it from
/// one frame to another, its own. And what such frames show can say that a pixel is the
/// background's, not that it is not: they may all be showing the thing in front.
type Counted<'a> = Option<(&'a [Vec<u8>], u8)>;

/// The middle of each channel of the first `count` of `values`.
#[inline]
fn middle_of(values: &mut [[f32; MOST_FRAMES]; 3], count: usize) -> [f32; 3] {
    let mut middle = [0.0f32; 3];
    for (channel, values) in values.iter_mut().enumerate() {
        let values = &mut values[..count];
        values.sort_unstable_by(f32::total_cmp);
        middle[channel] = values[(count - 1) / 2];
    }
    middle
}

/// The middle of what the frames other than `frame` show at `(x, y)` of it, carried to each by
/// `warps`, how many show it, and whether they are frames that gave the place to no layer.
#[inline]
fn shown_at(
    frames: &[Rgba],
    warps: &[(usize, Homography)],
    x: f64,
    y: f64,
    counted: Counted,
) -> ([f32; 3], u8, bool) {
    let (w, h) = (frames[0].0, frames[0].1);
    // Where the place is the layer's own, or nothing is known yet; and where it is no layer's.
    let mut own = ([[0.0f32; MOST_FRAMES]; 3], 0usize);
    let mut free = ([[0.0f32; MOST_FRAMES]; 3], 0usize);
    for (other, warp) in warps {
        let there = warp.apply([x, y]);
        let Some(color) = color_at(&frames[*other].2, w, h, there[0], there[1]) else {
            continue;
        };
        let into = match counted {
            None => &mut own,
            Some((labels, layer)) => {
                let at = (there[1] as usize).min(h - 1) * w + (there[0] as usize).min(w - 1);
                match labels[*other][at] {
                    label if label == layer => &mut own,
                    UNASSIGNED => &mut free,
                    _ => continue,
                }
            }
        };
        for channel in 0..3 {
            into.0[channel][into.1] = color[channel];
        }
        into.1 += 1;
    }
    let unsure = own.1 == 0 && matches!(counted, Some((_, 0)));
    let (values, seen) = if unsure { &mut free } else { &mut own };
    if *seen == 0 {
        return ([0.0; 3], 0, false);
    }
    (middle_of(values, *seen), *seen as u8, unsure)
}

fn warps_from(chain: &Chain, frame: usize) -> Vec<(usize, Homography)> {
    (0..chain.to_ref.len())
        .filter(|other| *other != frame)
        .map(|other| (other, chain.between(frame, other)))
        .collect()
}

fn shown_elsewhere(frames: &[Rgba], chain: &Chain, frame: usize, counted: Counted) -> Shown {
    let (w, h) = (frames[0].0, frames[0].1);
    let warps = warps_from(chain, frame);
    let mut rgb = vec![0.0f32; w * h * 3];
    let mut seen = vec![0u8; w * h];
    let mut unsure = vec![false; w * h];
    rgb.par_chunks_mut(w * 3)
        .zip(seen.par_chunks_mut(w))
        .zip(unsure.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, ((row, seen), unsure))| {
            for x in 0..w {
                let (middle, count, guessed) =
                    shown_at(frames, &warps, x as f64 + 0.5, y as f64 + 0.5, counted);
                row[x * 3..x * 3 + 3].copy_from_slice(&middle);
                seen[x] = count;
                unsure[x] = guessed;
            }
        });
    Shown { rgb, seen, unsure }
}

/// How far each pixel of `rgba` is from what `shown` has around it, in levels: from the range
/// the 3x3 pixels around it span, a channel, so that a picture half a pixel off its place does
/// not count as another. Infinite where fewer than `fewest` frames show the place, and where
/// those that do are unsure and show something else.
fn off_by(rgba: &[u8], w: usize, h: usize, shown: &Shown, fewest: u8) -> Vec<f32> {
    let mut out = vec![f32::INFINITY; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, value) in row.iter_mut().enumerate() {
            if shown.seen[y * w + x] < fewest {
                continue;
            }
            let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let near = ny * w + nx;
                    if shown.seen[near] < fewest {
                        continue;
                    }
                    for channel in 0..3 {
                        let there = shown.rgb[near * 3 + channel];
                        low[channel] = low[channel].min(there);
                        high[channel] = high[channel].max(there);
                    }
                }
            }
            let mut sum = 0.0;
            for channel in 0..3 {
                let here = f32::from(rgba[(y * w + x) * 4 + channel]);
                sum += (here - high[channel]).max(low[channel] - here).max(0.0);
            }
            let off = sum / 3.0;
            if !(shown.unsure[y * w + x] && off >= UNTESTED) {
                *value = off;
            }
        }
    });
    out
}

/// The mean absolute difference, over the border of every frame, between a pixel and the middle
/// of what the other frames show where `chain` puts it, in levels.
fn border_mad(frames: &[Rgba], chain: &Chain) -> f64 {
    let (w, h) = (frames[0].0, frames[0].1);
    let (margin_x, margin_y) = ((w / 12).max(4), (h / 12).max(4));
    let (sum, count) = (0..frames.len())
        .into_par_iter()
        .map(|frame| {
            let warps = warps_from(chain, frame);
            let rgba = &frames[frame].2;
            let (mut sum, mut count) = (0.0f64, 0usize);
            for y in (0..h).step_by(2) {
                for x in (0..w).step_by(2) {
                    let on_border =
                        x < margin_x || x + margin_x >= w || y < margin_y || y + margin_y >= h;
                    if !on_border {
                        continue;
                    }
                    let (middle, seen, _) =
                        shown_at(frames, &warps, x as f64 + 0.5, y as f64 + 0.5, None);
                    if seen < 2 {
                        continue;
                    }
                    for channel in 0..3 {
                        let here = f32::from(rgba[(y * w + x) * 4 + channel]);
                        sum += f64::from((here - middle[channel]).abs()) / 3.0;
                    }
                    count += 1;
                }
            }
            (sum, count)
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}

/// What a neighbour with another label costs between each pixel and the one to its right, and
/// the one below it: less across an edge of the picture, as GrabCut weighs it (Rother,
/// Kolmogorov & Blake 2004), by how strong the edge is beside the picture's others.
fn neighbour_costs(rgba: &[u8], w: usize, h: usize) -> (Vec<i64>, Vec<i64>) {
    let apart = |a: usize, b: usize| -> f32 {
        (0..3)
            .map(|channel| {
                let d = f32::from(rgba[a * 4 + channel]) - f32::from(rgba[b * 4 + channel]);
                d * d
            })
            .sum()
    };
    let (mut total, mut pairs) = (0.0f64, 0usize);
    for y in 0..h {
        for x in 0..w {
            let at = y * w + x;
            if x + 1 < w {
                total += f64::from(apart(at, at + 1));
                pairs += 1;
            }
            if y + 1 < h {
                total += f64::from(apart(at, at + w));
                pairs += 1;
            }
        }
    }
    let mean = (total / pairs.max(1) as f64) as f32;
    let beta = if mean > 1e-6 { 0.5 / mean } else { 0.0 };
    let cost = |squared: f32| -> i64 {
        let share = EDGE_FLOOR + (1.0 - EDGE_FLOOR) * (-beta * squared).exp();
        (SMOOTHNESS * share * COST_SCALE).round() as i64
    };
    let mut right = vec![0i64; w * h];
    let mut down = vec![0i64; w * h];
    for y in 0..h {
        for x in 0..w {
            let at = y * w + x;
            if x + 1 < w {
                right[at] = cost(apart(at, at + 1));
            }
            if y + 1 < h {
                down[at] = cost(apart(at, at + w));
            }
        }
    }
    (right, down)
}

/// Offer label `offered` to every pixel, and give it to those the whole picture is better off
/// for: one expansion move, as a minimum cut. Whether any pixel took it.
fn offer(
    offered: usize,
    costs: &[Vec<i64>],
    (right, down): (&[i64], &[i64]),
    w: usize,
    labels: &mut [usize],
) -> bool {
    let count = labels.len();
    let mut graph = Graph::new(count, 2 * count);
    let mut take: Vec<i64> = costs[offered].clone();
    // Between neighbours p and q, with a = the cost if both keep theirs, b if only q takes the
    // offered label, c if only p does, and nothing if both do:
    //   a + (c - a) [p takes] - c [q takes] + (b + c - a) [p keeps and q takes],
    // whose last term is an edge of the cut, never negative as the labels' costs are a metric.
    let mut between = |p: usize, q: usize, cost: i64, graph: &mut Graph| {
        let a = if labels[p] != labels[q] { cost } else { 0 };
        let b = if labels[p] != offered { cost } else { 0 };
        let c = if labels[q] != offered { cost } else { 0 };
        take[p] += c - a;
        take[q] -= c;
        if b + c - a > 0 {
            graph.add_edge(p, q, (b + c - a) as i32, 0);
        }
    };
    for at in 0..count {
        if (at + 1) % w != 0 {
            between(at, at + 1, right[at], &mut graph);
        }
        if at + w < count {
            between(at, at + w, down[at], &mut graph);
        }
    }
    for at in 0..count {
        let keep = costs[labels[at]][at];
        let least = keep.min(take[at]);
        graph.add_tweights(at, take[at] - least, keep - least);
    }
    graph.maxflow();
    let mut any = false;
    for (at, label) in labels.iter_mut().enumerate() {
        if *label != offered && graph.segment(at) == Segment::Sink {
            *label = offered;
            any = true;
        }
    }
    any
}

/// A label for each pixel of a frame from how far it is from what each layer shows for it
/// (`off`, the background's first): the label that costs it least, then settled against its
/// neighbours'. The last label, one more than the layers, is that of a pixel none accounts for.
fn labels_of(rgba: &[u8], w: usize, h: usize, off: &[Vec<f32>]) -> Vec<usize> {
    let whole = |cost: f32| (cost * COST_SCALE).round() as i64;
    let most = 3.0 * UNEXPLAINED;
    let mut costs: Vec<Vec<i64>> = off
        .iter()
        .enumerate()
        .map(|(layer, off)| {
            off.iter()
                .map(|off| match (layer, off.is_finite()) {
                    // Where the background cannot be looked for, a pixel is taken to be its.
                    (0, false) => whole(UNTESTED),
                    (0, true) => whole(off.min(most)),
                    (_, false) => whole(most + PLANE_BIAS),
                    (_, true) => whole(off.min(most) + PLANE_BIAS),
                })
                .collect()
        })
        .collect();
    costs.push(vec![whole(UNEXPLAINED); w * h]);
    let mut labels: Vec<usize> = (0..w * h)
        .map(|at| {
            (0..costs.len())
                .min_by_key(|label| costs[*label][at])
                .unwrap_or(0)
        })
        .collect();
    let (right, down) = neighbour_costs(rgba, w, h);
    for _ in 0..SWEEPS {
        let mut any = false;
        // The background last, so that it has what costs the same either way.
        for offered in (0..costs.len()).rev() {
            any |= offer(offered, &costs, (&right, &down), w, &mut labels);
        }
        if !any {
            break;
        }
    }
    labels
}

fn rows_of(h: &Homography) -> [f64; 9] {
    let m = &h.0;
    [
        m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2],
    ]
}

/// The box around the pixels of `labels` that are `index`, in fractions of the frame.
fn box_of(labels: &[u8], w: usize, h: usize, index: u8) -> Option<[f64; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (at, _) in labels
        .iter()
        .enumerate()
        .filter(|(_, label)| **label == index)
    {
        let (x, y) = (at % w, at / w);
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x + 1);
        y1 = y1.max(y + 1);
    }
    (x1 > x0).then(|| {
        [
            x0 as f64 / w as f64,
            y0 as f64 / h as f64,
            x1 as f64 / w as f64,
            y1 as f64 / h as f64,
        ]
    })
}

/// The share of the sightings of the points that move with `motion` that are on pixels labelled
/// `layer`.
fn on_its_pixels(
    paths: &[Followed],
    of: &[Option<usize>],
    motion: usize,
    labels: &[Vec<u8>],
    layer: u8,
    w: usize,
) -> f64 {
    let (mut on, mut all) = (0usize, 0usize);
    for (path, _) in paths.iter().zip(of).filter(|(_, of)| **of == Some(motion)) {
        for (step, at) in path.at.iter().enumerate() {
            let labels = &labels[path.start + step];
            let pixel = at[1].max(0.0) as usize * w + (at[0].max(0.0) as usize).min(w - 1);
            if let Some(label) = labels.get(pixel) {
                all += 1;
                on += usize::from(*label == layer);
            }
        }
    }
    on as f64 / all.max(1) as f64
}

/// The layers of `frames`, all one size and in order of time, up to `max_layers` of them with
/// the background, and a label map for each frame. The same frames give the same answer.
pub fn segment_frame_layers(frames: &[Rgba], max_layers: usize) -> Result<FrameLayers> {
    let count = frames.len();
    if !(FEWEST_FRAMES..=MOST_FRAMES).contains(&count) {
        return Err(EngineError::msg(format!(
            "motion layers are read from {FEWEST_FRAMES} to {MOST_FRAMES} frames, not {count}"
        )));
    }
    let (w, h) = (frames[0].0, frames[0].1);
    if w < 16 || h < 16 {
        return Err(EngineError::msg(format!(
            "frames of {w}x{h} are too small to find motion layers in"
        )));
    }
    if frames
        .iter()
        .any(|(fw, fh, rgba)| (*fw, *fh) != (w, h) || rgba.len() < w * h * 4)
    {
        return Err(EngineError::msg(
            "the frames to find motion layers in are not all one size",
        ));
    }
    let levels = (w.max(h) / COARSEST_ACROSS).max(1).ilog2().clamp(1, 4) as usize;
    let pictures: Vec<GrayPyramid> = frames
        .par_iter()
        .map(|(_, _, rgba)| {
            let plane = Plane {
                w,
                h,
                ch: 1,
                data: rgba_to_luma_01(rgba),
            };
            GrayPyramid::from_plane(plane, levels)
        })
        .collect();
    Ok(layers_of(frames, &follow_points(&pictures), max_layers))
}

/// The layers of `frames` that the points followed through them, `paths`, move with.
fn layers_of(frames: &[Rgba], paths: &[Followed], max_layers: usize) -> FrameLayers {
    let (count, w, h) = (frames.len(), frames[0].0, frames[0].1);
    let size = (w as f64, h as f64);
    let motions = peel_motions(paths, count, max_layers.clamp(1, MOST_LAYERS), size);

    // A motion whose steps cannot be turned back is no layer; the background then stands still.
    let mut chains: Vec<(Chain, usize)> = Vec::new();
    for (index, motion) in motions.found.iter().enumerate() {
        match Chain::of(&motion.steps) {
            Some(chain) => chains.push((chain, index)),
            None if index == 0 => chains.push((Chain::still(count), index)),
            None => {}
        }
    }
    let mode = if chains[0].0.farthest(size) < STILL_WITHIN {
        chains[0].0 = Chain::still(count);
        SegmentMode::Static
    } else {
        SegmentMode::HomographyCompensated
    };
    let raw_border_mad = border_mad(frames, &Chain::still(count));
    let comp_border_mad = match mode {
        SegmentMode::Static => raw_border_mad,
        SegmentMode::HomographyCompensated => border_mad(frames, &chains[0].0),
    };

    let label_frames = |chains: &[(Chain, usize)], known: Option<&[Vec<u8>]>| -> Vec<Vec<u8>> {
        let unassigned = chains.len();
        (0..count)
            .into_par_iter()
            .map(|frame| {
                let rgba = &frames[frame].2;
                let off: Vec<Vec<f32>> = chains
                    .iter()
                    .enumerate()
                    .map(|(layer, (chain, _))| {
                        let counted = known.map(|labels| (labels, layer as u8));
                        let shown = shown_elsewhere(frames, chain, frame, counted);
                        off_by(rgba, w, h, &shown, if known.is_some() { 1 } else { 2 })
                    })
                    .collect();
                labels_of(rgba, w, h, &off)
                    .into_iter()
                    .map(|label| {
                        if label == unassigned {
                            UNASSIGNED
                        } else {
                            label as u8
                        }
                    })
                    .collect()
            })
            .collect()
    };
    // Twice: what a layer shows at a place is first taken from every frame, and then from the
    // frames where the place was the layer's the first time, so that a place something stood in
    // front of for most of the shot is still known by the few frames that show it.
    let mut labels = label_frames(&chains, None);
    // A layer's points lie on its pixels. Points that slipped a square along a pattern that
    // repeats agree on a motion too, but they lie all over the background, which finds their
    // pixels as well as their own chain does and so has them: that is no thing in the picture.
    let found = chains.len();
    let mut layer = 0u8;
    chains.retain(|(_, motion)| {
        layer += 1;
        layer == 1 || on_its_pixels(paths, &motions.of, *motion, &labels, layer - 1, w) >= HELD
    });
    if chains.len() < found {
        labels = label_frames(&chains, None);
    }
    for _ in 1..ROUNDS {
        labels = label_frames(&chains, Some(&labels));
    }

    let area_mean = |index: u8| -> f64 {
        let pixels: usize = labels
            .iter()
            .map(|labels| labels.iter().filter(|label| **label == index).count())
            .sum();
        pixels as f64 / (count * w * h) as f64
    };
    let boxes = |index: u8| -> Vec<Option<[f64; 4]>> {
        labels
            .iter()
            .map(|labels| box_of(labels, w, h, index))
            .collect()
    };
    let mut layers: Vec<SegmentLayer> = chains
        .iter()
        .enumerate()
        .map(|(index, (chain, motion))| SegmentLayer {
            index: index as u8,
            kind: if index == 0 {
                LayerKind::Background
            } else {
                LayerKind::Plane
            },
            area_mean: area_mean(index as u8),
            inliers: motions.found[*motion].points,
            gric: motions.found[*motion].gric,
            homographies_to_ref: chain.to_ref.iter().map(rows_of).collect(),
            bboxes: boxes(index as u8),
        })
        .collect();
    let left = area_mean(UNASSIGNED);
    if left > 0.0 {
        layers.push(SegmentLayer {
            index: UNASSIGNED,
            kind: LayerKind::Residual,
            area_mean: left,
            inliers: paths.len() - layers.iter().map(|layer| layer.inliers).sum::<usize>(),
            gric: motions.found.last().map_or(0.0, |motion| motion.gric),
            homographies_to_ref: Vec::new(),
            bboxes: boxes(UNASSIGNED),
        });
    }
    FrameLayers {
        width: w,
        height: h,
        ref_frame: count / 2,
        mode,
        raw_border_mad,
        comp_border_mad,
        layers,
        labels,
    }
}

/// A label map as a picture to look at: the background black, what is unassigned white, and the
/// layers between them in greys.
fn picture_of(labels: &[u8], w: usize, h: usize, layers: usize) -> Frame {
    let mut rgba = Vec::with_capacity(labels.len() * 4);
    for label in labels {
        let grey = match *label {
            0 => 0,
            UNASSIGNED => 255,
            layer => (usize::from(layer) * 200 / layers.max(2)).min(200) as u8 + 40,
        };
        rgba.extend_from_slice(&[grey, grey, grey, 255]);
    }
    Frame {
        width: w as u32,
        height: h as u32,
        rgba,
    }
}

/// Find the motion layers of the video `spec` names, a path under `base_dir` unless it is
/// absolute, and write a label map for each sampled frame: `labels_0000.u8` and on, each
/// `width * height` bytes with a layer's `index` a pixel.
pub fn segment_video_layers(
    spec: &WorldSegmentSpec,
    base_dir: &Path,
) -> Result<WorldSegmentReport> {
    let started = Instant::now();
    let under = |path: &Path| {
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            base_dir.join(path)
        }
    };
    let video = under(&spec.video_path);
    let project = single_video_project(&video)?;
    let sequence = &project.sequences[0];
    let fps = sequence.rate.fps().max(1.0);
    let frames_in_all = (sequence.duration().seconds() * fps).round().max(1.0) as i64;
    let frame_of = |secs: f64| (secs * fps).round().clamp(0.0, (frames_in_all - 1) as f64) as i64;
    for (name, value) in [("--from", spec.from), ("--to", spec.to)] {
        if value.is_some_and(|secs| !secs.is_finite() || secs < 0.0) {
            return Err(EngineError::msg(format!(
                "{name} is a time in seconds from the start of the video"
            )));
        }
    }
    let first = frame_of(spec.from.unwrap_or(0.0));
    let last = spec.to.map_or(frames_in_all - 1, frame_of).max(first);
    let wanted = spec.max_frames.clamp(FEWEST_FRAMES, MOST_FRAMES) as i64;
    let sampled = wanted.min(last - first + 1);
    if sampled < FEWEST_FRAMES as i64 {
        return Err(EngineError::msg(format!(
            "motion layers need {FEWEST_FRAMES} frames or more, and {} to {} of {} has {sampled}",
            spec.from.unwrap_or(0.0),
            spec.to.map_or("its end".to_owned(), |to| to.to_string()),
            video.display(),
        )));
    }
    let indices: Vec<i64> = (0..sampled)
        .map(|k| first + ((last - first) * k + (sampled - 1) / 2) / (sampled - 1))
        .collect();

    let compositor = Compositor::new(
        &project,
        &Catalog::bundled_arc(),
        &ComposeOptions {
            sequence: Some(sequence.id.as_str().to_owned()),
            pass: Pass::Picture,
            captions: false,
            ..ComposeOptions::default()
        },
    )?;
    let scale =
        (f64::from(spec.work_width.clamp(64, 1024)) / f64::from(sequence.width.max(1))).min(1.0);
    let frame_times_secs: Vec<f64> = indices.iter().map(|index| *index as f64 / fps).collect();
    if spec
        .frame_rate
        .is_some_and(|rate| !rate.is_finite() || rate <= 0.0)
    {
        return Err(EngineError::msg(
            "--frame-rate is a rate in frames a second, above zero",
        ));
    }
    let frame_numbers: Vec<i64> = match spec.frame_rate {
        Some(rate) => frame_times_secs
            .iter()
            .map(|secs| (secs * rate).round_ties_even() as i64)
            .collect(),
        None => indices.clone(),
    };
    let frames: Vec<Rgba> = frame_times_secs
        .iter()
        .map(|secs| {
            let frame = compositor.frame(Time::from_seconds(*secs).unwrap_or(Time::ZERO), scale);
            (frame.width as usize, frame.height as usize, frame.rgba)
        })
        .collect();
    let found = segment_frame_layers(&frames, spec.max_layers)?;

    let folder = match &spec.out_dir {
        Some(folder) => under(folder),
        None => {
            let name = video.file_stem().unwrap_or_default().to_string_lossy();
            base_dir.join(format!("{name}_segment"))
        }
    };
    std::fs::create_dir_all(&folder)?;
    let folder = std::path::absolute(&folder).unwrap_or(folder);
    let mut label_paths = Vec::with_capacity(found.labels.len());
    for (index, labels) in found.labels.iter().enumerate() {
        let path = folder.join(format!("labels_{index:04}.u8"));
        std::fs::write(&path, labels)?;
        if spec.png {
            gauge_render::still::write_png(
                &picture_of(labels, found.width, found.height, found.layers.len()),
                &path.with_extension("png"),
            )?;
        }
        label_paths.push(path.to_string_lossy().into_owned());
    }
    Ok(WorldSegmentReport {
        width: found.width,
        height: found.height,
        fps,
        frame_times_secs,
        frame_numbers,
        ref_frame: found.ref_frame,
        mode: found.mode,
        raw_border_mad: found.raw_border_mad,
        comp_border_mad: found.comp_border_mad,
        layers: found.layers,
        label_paths,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (usize, usize) = (192, 120);

    /// Detail anywhere on a plate, the same every time it is asked, a channel at a time.
    fn texture(x: f64, y: f64, seed: f64) -> [u8; 3] {
        let channel = |seed: f64| {
            let wave =
                |fx: f64, fy: f64, phase: f64| ((x * fx + y * fy) * 0.13 + phase + seed).sin();
            let value = wave(1.0, 0.31, 0.0)
                + wave(-0.42, 1.13, 1.1)
                + 0.7 * wave(2.7, 1.9, 2.3)
                + 0.7 * wave(-1.7, 3.1, 0.7)
                + 0.5 * wave(5.3, -3.7, 4.1)
                + 0.5 * wave(3.3, 6.1, 5.3);
            ((value / 8.8 + 0.5).clamp(0.0, 1.0) * 255.0) as u8
        };
        [channel(seed), channel(seed + 1.3), channel(seed + 2.9)]
    }

    /// A turn by `angle` and a growth by `scale` about `about`, then a move by `by`.
    fn placed(angle: f64, scale: f64, about: [f64; 2], by: [f64; 2]) -> Homography {
        let (cos, sin) = (angle.cos() * scale, angle.sin() * scale);
        Homography([
            [
                cos,
                -sin,
                about[0] - cos * about[0] + sin * about[1] + by[0],
            ],
            [sin, cos, about[1] - sin * about[0] - cos * about[1] + by[1]],
            [0.0, 0.0, 1.0],
        ])
    }

    /// Something flat in front of the background, moving its own way.
    #[derive(Clone, Copy)]
    struct Mover {
        size: [f64; 2],
        /// Where its corner is on the first frame, and how far it goes a frame.
        from: [f64; 2],
        by: [f64; 2],
        /// How far it turns a frame.
        turn: f64,
        /// One color all over, or detail of its own.
        flat: Option<[u8; 3]>,
    }

    impl Mover {
        /// From a pixel of frame `n` to its own plate.
        fn plate(&self, n: usize) -> Homography {
            let t = n as f64;
            placed(
                self.turn * t,
                1.0,
                [self.size[0] / 2.0, self.size[1] / 2.0],
                [self.from[0] + self.by[0] * t, self.from[1] + self.by[1] * t],
            )
            .inverse()
            .expect("a turn and a move turn back")
        }
    }

    /// From a pixel of frame `n` to the background's plate: a camera that pans, turns a little
    /// and pushes in a little.
    fn panning(n: usize) -> Homography {
        let t = n as f64;
        placed(
            0.004 * t,
            1.0 + 0.003 * t,
            [SIZE.0 as f64 / 2.0, SIZE.1 as f64 / 2.0],
            [3.2 * t, -1.1 * t],
        )
    }

    /// A camera that stands still.
    fn standing(_: usize) -> Homography {
        Homography::IDENTITY
    }

    /// A wall with detail all its own.
    fn detailed(x: f64, y: f64) -> [u8; 3] {
        texture(x, y, 0.0)
    }

    /// How far along a [`repeating`] wall is the same again, across and down.
    const REPEAT: f64 = 16.0;

    /// A wall of soft squares, light and dark by turns.
    fn repeating(x: f64, y: f64) -> [u8; 3] {
        let turn = std::f64::consts::TAU / REPEAT;
        let light = (x * turn).sin() * (y * turn).sin();
        [150.0, 130.0, 110.0].map(|middle| (middle + 90.0 * light) as u8)
    }

    /// `count` frames of `wall` as `camera` sees it with `mover` in front, and which pixels of
    /// each are the mover's.
    fn scene_on(
        count: usize,
        camera: fn(usize) -> Homography,
        mover: Option<Mover>,
        wall: fn(f64, f64) -> [u8; 3],
    ) -> (Vec<Rgba>, Vec<Vec<bool>>) {
        let (w, h) = SIZE;
        (0..count)
            .map(|n| {
                let back = camera(n);
                let mut rgba = Vec::with_capacity(w * h * 4);
                let mut truth = Vec::with_capacity(w * h);
                for y in 0..h {
                    for x in 0..w {
                        let at = [x as f64 + 0.5, y as f64 + 0.5];
                        let on = mover.and_then(|mover| {
                            let p = mover.plate(n).apply(at);
                            ((0.0..mover.size[0]).contains(&p[0])
                                && (0.0..mover.size[1]).contains(&p[1]))
                            .then(|| mover.flat.unwrap_or_else(|| texture(p[0], p[1], 4.0)))
                        });
                        truth.push(on.is_some());
                        let color = on.unwrap_or_else(|| {
                            let p = back.apply(at);
                            wall(p[0], p[1])
                        });
                        rgba.extend_from_slice(&[color[0], color[1], color[2], 255]);
                    }
                }
                ((w, h, rgba), truth)
            })
            .unzip()
    }

    /// [`scene_on`] a wall with detail all its own.
    fn scene(
        count: usize,
        camera: fn(usize) -> Homography,
        mover: Mover,
    ) -> (Vec<Rgba>, Vec<Vec<bool>>) {
        scene_on(count, camera, Some(mover), detailed)
    }

    /// `count` points followed without error through `frames` frames: points of a plate, spread
    /// over `span` of it and the same every run, each where `plate` has it on a frame.
    fn followed(
        count: usize,
        frames: usize,
        plate: &dyn Fn(usize) -> Homography,
        span: [f64; 4],
    ) -> Vec<Followed> {
        (0..count)
            .map(|k| {
                let (a, b) = ((k * 37 % 101) as f64 / 101.0, (k * 53 % 89) as f64 / 89.0);
                let on_plate = [span[0] + a * span[2], span[1] + b * span[3]];
                Followed {
                    start: 0,
                    at: (0..frames)
                        .map(|n| {
                            plate(n)
                                .inverse()
                                .expect("a plate turns back")
                                .apply(on_plate)
                        })
                        .collect(),
                }
            })
            .collect()
    }

    /// How much of what is `truth` or is labelled as `is` wants is both, averaged over frames.
    fn overlap(labels: &[Vec<u8>], truth: &[Vec<bool>], is: impl Fn(u8) -> bool) -> f64 {
        let each = labels.iter().zip(truth).map(|(labels, truth)| {
            let (mut both, mut either) = (0usize, 0usize);
            for (label, truth) in labels.iter().zip(truth) {
                both += usize::from(is(*label) && *truth);
                either += usize::from(is(*label) || *truth);
            }
            both as f64 / either.max(1) as f64
        });
        each.sum::<f64>() / labels.len() as f64
    }

    /// The farthest a layer's homographies put `points` of each frame from where `plate` says
    /// they are on the reference frame, in pixels.
    fn farthest_off(
        layer: &SegmentLayer,
        reference: usize,
        plate: impl Fn(usize) -> Homography,
        points: impl Fn(usize) -> Vec<[f64; 2]>,
    ) -> f64 {
        let back = plate(reference).inverse().expect("a plate turns back");
        let mut farthest = 0.0f64;
        for (n, rows) in layer.homographies_to_ref.iter().enumerate() {
            let found = Homography([
                [rows[0], rows[1], rows[2]],
                [rows[3], rows[4], rows[5]],
                [rows[6], rows[7], rows[8]],
            ]);
            let truth = back.after(&plate(n));
            for point in points(n) {
                farthest = farthest.max(distance(found.apply(point), truth.apply(point)));
            }
        }
        farthest
    }

    fn kinds(found: &FrameLayers) -> Vec<(u8, LayerKind)> {
        found
            .layers
            .iter()
            .map(|layer| (layer.index, layer.kind))
            .collect()
    }

    /// A card with detail of its own, sliding and turning slowly in front of a wall a camera
    /// pans across: two flat things, each with its own homography from frame to frame.
    const CARD: Mover = Mover {
        size: [70.0, 50.0],
        from: [30.0, 35.0],
        by: [6.0, 1.5],
        turn: 0.02,
        flat: None,
    };

    #[test]
    fn a_card_moving_in_front_of_a_panned_wall_is_a_layer_of_its_own() {
        let (frames, truth) = scene(8, panning, CARD);
        let found = segment_frame_layers(&frames, 3).expect("layers");
        assert_eq!(
            kinds(&found)[..2],
            [(0, LayerKind::Background), (1, LayerKind::Plane)],
            "the wall and the card"
        );
        let left_over = overlap(&found.labels, &truth, |label| label == UNASSIGNED);
        let unassigned = found.layers.get(2).map_or(0.0, |layer| layer.area_mean);
        assert!(
            found.layers.len() <= 3 && unassigned < 0.002,
            "next to nothing is left over: {unassigned} of the frame ({left_over} on the card)"
        );
        assert_eq!(found.mode, SegmentMode::HomographyCompensated);
        assert_eq!(
            (found.width, found.height, found.ref_frame),
            (SIZE.0, SIZE.1, 4)
        );
        let card = overlap(&found.labels, &truth, |label| label == 1);
        assert!(card > 0.97, "the card's pixels are its layer's: IoU {card}");
        // The pan moves the border by tens of levels, and next to nothing once it is taken out.
        assert!(
            found.raw_border_mad > 20.0 && found.comp_border_mad < 3.0,
            "border difference {} before and {} after",
            found.raw_border_mad,
            found.comp_border_mad
        );
        let corners = |_: usize| {
            let (w, h) = (SIZE.0 as f64, SIZE.1 as f64);
            vec![[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]
        };
        let wall = farthest_off(&found.layers[0], found.ref_frame, panning, corners);
        assert!(
            wall < 0.5,
            "the wall's homographies are the camera's: off by {wall} px"
        );
        let on_card = |n: usize| {
            let onto = CARD.plate(n).inverse().expect("a plate turns back");
            [[0.0, 0.0], [70.0, 0.0], [70.0, 50.0], [0.0, 50.0]]
                .map(|corner| onto.apply(corner))
                .to_vec()
        };
        let card = farthest_off(
            &found.layers[1],
            found.ref_frame,
            |n| CARD.plate(n),
            on_card,
        );
        assert!(
            card < 1.0,
            "the card's homographies are its own motion: off by {card} px"
        );
        for layer in &found.layers[..2] {
            assert_eq!(layer.homographies_to_ref.len(), 8);
            assert_eq!(layer.bboxes.len(), 8);
        }
        assert_eq!(
            found.layers[0].homographies_to_ref[4],
            rows_of(&Homography::IDENTITY)
        );
        let shares: f64 = found.layers.iter().map(|layer| layer.area_mean).sum();
        assert!(
            (shares - 1.0).abs() < 1e-9,
            "every pixel is some layer's: {shares}"
        );
        assert_eq!(
            segment_frame_layers(&frames, 3).expect("layers"),
            found,
            "the same frames give the same layers"
        );
    }

    #[test]
    fn what_moves_with_no_detail_to_follow_is_left_unassigned() {
        // One color all over: no point on it can be followed, so no homography is found for it,
        // and it crosses its own length in three frames, so the wall behind is seen.
        let patch = Mover {
            size: [44.0, 40.0],
            from: [10.0, 40.0],
            by: [19.0, 2.0],
            turn: 0.03,
            flat: Some([230, 60, 40]),
        };
        let (frames, truth) = scene(8, panning, patch);
        let found = segment_frame_layers(&frames, 3).expect("layers");
        assert_eq!(
            kinds(&found),
            [
                (0, LayerKind::Background),
                (UNASSIGNED, LayerKind::Residual)
            ]
        );
        assert!(found.layers[1].homographies_to_ref.is_empty());
        let patch = overlap(&found.labels, &truth, |label| label == UNASSIGNED);
        assert!(
            patch > 0.95,
            "the patch's pixels are the unassigned ones: IoU {patch}"
        );
    }

    #[test]
    fn a_camera_that_stands_still_has_the_identity_for_its_background() {
        let (frames, truth) = scene(6, standing, CARD);
        let found = segment_frame_layers(&frames, 3).expect("layers");
        assert_eq!(found.mode, SegmentMode::Static);
        assert_eq!(found.raw_border_mad, found.comp_border_mad);
        for rows in &found.layers[0].homographies_to_ref {
            assert_eq!(*rows, rows_of(&Homography::IDENTITY));
        }
        let card = overlap(&found.labels, &truth, |label| label != 0);
        assert!(
            card > 0.95,
            "the card is what is not background: IoU {card}"
        );
        assert!(
            segment_frame_layers(&frames[..2], 3).is_err(),
            "two frames cannot say which of two pictures of a place is in front"
        );
    }

    #[test]
    fn a_handful_of_points_that_agree_do_not_pay_for_a_layer() {
        // Points followed without error: 200 with the camera, 60 with the card, and 10 with a
        // third motion. GRIC takes the card's 60 and turns the 10 down: over 7 steps their 70
        // sightings save 4 each, and 56 more parameters cost ln(4 * 1890) each.
        let frames = 8;
        let third = Mover {
            size: [30.0, 30.0],
            from: [120.0, 20.0],
            by: [-4.0, 3.0],
            turn: -0.03,
            flat: None,
        };
        let mut paths = followed(200, frames, &panning, [20.0, 10.0, 170.0, 100.0]);
        paths.extend(followed(
            60,
            frames,
            &|n| CARD.plate(n),
            [0.0, 0.0, 70.0, 50.0],
        ));
        paths.extend(followed(
            10,
            frames,
            &|n| third.plate(n),
            [0.0, 0.0, 30.0, 30.0],
        ));
        let size = (SIZE.0 as f64, SIZE.1 as f64);
        let motions = peel_motions(&paths, frames, 4, size);
        let points: Vec<usize> = motions.found.iter().map(|motion| motion.points).collect();
        assert_eq!(points, [200, 60], "the camera's points and the card's");
        assert_eq!(motions.of.iter().filter(|of| of.is_none()).count(), 10);
        assert!(motions.found[1].gric < motions.found[0].gric);
        // With room for the card only, it is the cap that stops it, and the same two are found.
        assert_eq!(peel_motions(&paths, frames, 2, size).found.len(), 2);
        assert_eq!(peel_motions(&paths, frames, 1, size).found.len(), 1);
    }

    #[test]
    fn a_wall_that_repeats_does_not_send_the_points_astray() {
        // On a level of the search where the squares are a blur, a point goes wherever, and is
        // settled on a square that is not its own: the wall then moves every way at once.
        let (frames, truth) = scene_on(8, panning, Some(CARD), repeating);
        let found = segment_frame_layers(&frames, 3).expect("layers");
        assert_eq!(
            kinds(&found)[..2],
            [(0, LayerKind::Background), (1, LayerKind::Plane)],
            "the wall and the card"
        );
        let corners = |_: usize| {
            let (w, h) = (SIZE.0 as f64, SIZE.1 as f64);
            vec![[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]
        };
        let wall = farthest_off(&found.layers[0], found.ref_frame, panning, corners);
        assert!(
            wall < 0.5,
            "the wall's homographies are the camera's: off by {wall} px"
        );
        let card = overlap(&found.labels, &truth, |label| label == 1);
        assert!(card > 0.97, "the card's pixels are its layer's: IoU {card}");
    }

    #[test]
    fn points_that_slipped_along_a_wall_that_repeats_are_not_a_layer() {
        // Nothing but the wall, and 60 of the points on it slip one square along at the fourth
        // step, then go on with the camera. They agree on a motion and pay for it, but it finds
        // no pixel the camera's does not find as well, so none of them lies on a pixel of its.
        let frames = 8;
        let (pictures, _) = scene_on(frames, panning, None, repeating);
        let slipped = |n: usize| {
            if n < 4 {
                panning(n)
            } else {
                placed(0.0, 1.0, [0.0, 0.0], [-REPEAT, 0.0]).after(&panning(n))
            }
        };
        let mut paths = followed(200, frames, &panning, [20.0, 10.0, 170.0, 100.0]);
        paths.extend(followed(60, frames, &slipped, [40.0, 20.0, 110.0, 70.0]));
        let size = (SIZE.0 as f64, SIZE.1 as f64);
        let points: Vec<usize> = peel_motions(&paths, frames, 3, size)
            .found
            .iter()
            .map(|motion| motion.points)
            .collect();
        assert_eq!(points, [200, 60], "the points that slipped do agree");
        let found = layers_of(&pictures, &paths, 3);
        assert_eq!(kinds(&found)[0], (0, LayerKind::Background));
        assert!(
            found
                .layers
                .iter()
                .all(|layer| layer.kind != LayerKind::Plane),
            "the wall is one layer: {:?}",
            kinds(&found)
        );
        assert!(
            found.layers[0].area_mean > 0.99,
            "and all of the picture: {}",
            found.layers[0].area_mean
        );
    }
}
