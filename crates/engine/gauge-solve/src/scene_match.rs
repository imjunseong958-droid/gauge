//! How well an authored scene reproduces a reference video, with no matte: the measure an author
//! refines a scene against, which of the scene's numbers the picture does not fix, and a fit of
//! the numbers the author leaves to it.
//!
//! The scene splits each frame into regions, one a clip it draws. A scene that matches the
//! reference puts each region over pixels of one look, so the reference's colours cost the fewest
//! bits to say region by region: the code length of the reference under the scene's partition is
//! the loss ([`SceneMatch::bits_per_px`]). That is region competition (Zhu and Yuille 1996) with
//! the regions drawn by a renderer, as region-based pose tracking does it (PWP3D, Prisacariu and
//! Reid 2012); as a code length it needs no weight between a region's fit and its size. Each
//! region's colours are an adaptive code whose Dirichlet prior is the reference's own colours, a
//! region's pseudo-counts [`SHRINK`] of them: a small region is not let off the colours that are
//! rare everywhere (the soft colours of anti-aliased edges), which a flat prior would let it take
//! for less than the region around it pays, and so grow over them. Where the reference's edges
//! are, against where the scene's regions meet, is said beside it in pixels
//! ([`SceneMatch::edge_px`]).
//!
//! What the picture fixes is read off the scene alone ([`unconstrained`]): how far each of a
//! clip's numbers moves what the scene shows (each region's place, extent and size, frame by
//! frame) is a Jacobian, its Gram matrix the Fisher information of those measurements under even
//! pixel noise, and a direction of the clip's numbers it barely sees is one no reference can
//! decide. Distance against size of a thing that fills the frame is the usual one.
//!
//! [`fit_scene`] moves the numbers an author names coarse to fine: the code length leads a draft far
//! off back near, kept only where the edge distance ([`edge_cost`], to the reference's colour
//! edges) and the code length together agree, and their sum then settles it: the edge distance
//! where it can tell scenes apart, the code length within the pixel where it cannot. On
//! authored scenes with known depth both measures tell a scene far off from one near by a wide
//! margin, and neither tells apart versions a pixel or so apart. Each number is held near where
//! the author put it by a Gaussian prior, so a direction the picture does not decide stays as the
//! author placed it rather than drifting along it. A clip the author says stands keeps its bottom
//! where it is as its scale moves, so floor contact, not the loss, holds its height.

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

use gauge_compose::{ComposeOptions, Compositor, Frame, InDepth, Pass, SceneCamera};
use gauge_geom::gauge::GaugeConnection;
use gauge_media::error::{EngineError, Result};
use gauge_model::{Catalog, Clip, Content, Param, Project, Sequence, Time, Value};

use crate::interior_flow::NormalizedLuma;
use crate::proxy::euclidean_dt;

/// The height a scene and its reference are compared at, in pixels.
const MATCH_HEIGHT: f64 = 108.0;
/// The levels each colour channel is put in, eight a channel.
const LEVELS: usize = 8;
/// The colours a region's code tells apart.
const BINS: usize = LEVELS * LEVELS * LEVELS;
/// The pseudo-counts of a region's colour prior, spread as the reference's colours are.
pub const SHRINK: f64 = 32.0;
/// How far an ids-pass colour may be from a clip's and still be that clip's.
const ID_NEAR: i32 = 6;
/// How steep the reference's grey must be (Sobel) for an edge.
const EDGE_STEEP: f64 = 60.0;
/// A direction that moves what the picture shows by less than this, in compared pixels a frame
/// for a step, is one the picture does not fix.
const FLAT_PX: f64 = 0.1;
/// Valid camera field-of-view range (degrees) matching `catalog.rs` `gen=camera@1`.
const MIN_FOV_DEG: f64 = 1.0;
const MAX_FOV_DEG: f64 = 170.0;

/// The numbers of a clip a fit may move: where it is, how it turns (`rotate_x`, `rotate_y`,
/// `rotation`), how big by its scale or by the sizes of what its generator makes (a box's
/// `width`, `height` and `length`, a person's `height`, a shape's `width` and `height`), and a
/// `gen=camera` clip's orientation and lens (`pan`, `tilt`, `roll`, `fov`).
pub const FITTABLE: [&str; 14] = [
    "x", "y", "z", "scale", "rotate_x", "rotate_y", "rotation", "width", "height", "length", "pan",
    "tilt", "roll", "fov",
];

/// The numbers [`unconstrained`] weighs for a clip named to it: where it is, how it turns, and its
/// scale.
pub const WEIGHED: [&str; 5] = ["x", "y", "z", "scale", "rotate_y"];

/// Whether `param` is a size of what a clip's generator makes, which only a clip that says it has.
fn is_size(param: &str) -> bool {
    matches!(param, "width" | "height" | "length")
}

/// Whether `param` is an orientation or lens parameter owned by a `gen=camera` clip.
fn is_camera_param(param: &str) -> bool {
    matches!(param, "pan" | "tilt" | "roll" | "fov")
}

/// Whether `clip` is a `gen=camera` generator clip.
fn is_camera_clip(clip: &Clip) -> bool {
    matches!(&clip.content, Content::Generator { fx, .. } if fx == "camera")
}

/// A step of `param`: about what moves a thing in front of the camera by a pixel at the size the
/// scene is compared at.
fn step_of(param: &str) -> f64 {
    match param {
        "z" => 0.05,
        "scale" | "width" | "height" | "length" => 0.02,
        "rotate_x" | "rotate_y" | "rotation" | "pan" | "tilt" | "roll" | "fov" => 1.0,
        _ => 0.01,
    }
}

/// How far the prior lets `param` go from where the author put it, as one standard deviation.
fn prior_width(param: &str) -> f64 {
    match param {
        "z" => 0.5,
        "scale" => 0.1,
        "width" | "height" | "length" => 0.2,
        "rotate_x" | "rotate_y" | "rotation" | "pan" | "tilt" | "roll" | "fov" => 10.0,
        _ => 0.1,
    }
}

/// What `param` is when a clip does not say it.
fn unset(param: &str) -> f64 {
    match param {
        "scale" => 1.0,
        "fov" => 40.0,
        _ => 0.0,
    }
}

/// `ln Γ(x)` for `x > 0` (Lanczos, g = 7, nine terms: about fifteen digits).
fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        let pi = std::f64::consts::PI;
        return (pi / (pi * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let t = x + G + 0.5;
    let sum = C
        .iter()
        .enumerate()
        .skip(1)
        .fold(C[0], |sum, (i, c)| sum + c / (x + i as f64));
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + sum.ln()
}

/// The reference, as it is compared: each frame's colour bin and distance to its nearest edge,
/// and the colour prior every region's code starts from.
pub struct Reference {
    pub width: usize,
    pub height: usize,
    frames: Vec<ReferenceFrame>,
    /// Each colour's pseudo-count, [`SHRINK`] in all, as the reference's frames have it.
    prior: Vec<f64>,
    /// `ln Γ` of each of `prior`.
    ln_gamma_prior: Vec<f64>,
}

struct ReferenceFrame {
    at: Time,
    bins: Vec<u16>,
    edge_dt: Vec<f64>,
    norm_luma: NormalizedLuma,
}

impl Reference {
    /// Build a [`Reference`] directly from straight-RGBA8 buffers (`width * height * 4` bytes each).
    pub fn from_rgba_frames(width: usize, height: usize, frames: &[(Time, &[u8])]) -> Result<Self> {
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| EngineError::msg("reference frame dimensions overflow"))?;
        let needed_bytes = pixels
            .checked_mul(4)
            .ok_or_else(|| EngineError::msg("reference RGBA buffer size overflows"))?;
        let mut built = Vec::with_capacity(frames.len());
        for (idx, (at, rgba)) in frames.iter().enumerate() {
            if rgba.len() < needed_bytes {
                return Err(EngineError::msg(format!(
                    "reference frame {idx} has {} bytes, expected at least {needed_bytes} for {width}x{height} RGBA",
                    rgba.len()
                )));
            }
            built.push(ReferenceFrame::of(*at, width, height, rgba));
        }
        Ok(Self::of(width, height, built))
    }

    /// The frames of `video` at `times` (sequence times, the video's first frame at 0), read at
    /// `width` by `height`: each the video's frame nearest it, for a sequence whose frames are
    /// `frame_seconds` long.
    pub fn read(
        video: &Path,
        times: &[Time],
        width: usize,
        height: usize,
        frame_seconds: f64,
    ) -> Result<Self> {
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| EngineError::msg("reference frame dimensions overflow"))?;
        let needed_bytes = pixels
            .checked_mul(4)
            .ok_or_else(|| EngineError::msg("reference RGBA buffer size overflows"))?;
        let frames = times
            .iter()
            .map(|at| {
                let from = (at.seconds() - frame_seconds / 2.0).max(0.0);
                let rgba = gauge_media::media::index::small_color_frame(
                    video,
                    from,
                    (width as u32, height as u32),
                )
                .map_err(|error| {
                    EngineError::msg(format!(
                        "the reference has no frame at {:.3} s: is it shorter than the sequence? ({error})",
                        at.seconds()
                    ))
                })?;
                if rgba.len() < needed_bytes {
                    return Err(EngineError::msg(format!(
                        "the reference frame at {:.3} s was truncated ({} < {needed_bytes} bytes)",
                        at.seconds(),
                        rgba.len()
                    )));
                }
                Ok(ReferenceFrame::of(*at, width, height, &rgba))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::of(width, height, frames))
    }

    fn of(width: usize, height: usize, frames: Vec<ReferenceFrame>) -> Self {
        let mut counts = vec![0.0f64; BINS];
        for frame in &frames {
            for bin in &frame.bins {
                counts[usize::from(*bin)] += 1.0;
            }
        }
        let total: f64 = counts.iter().sum();
        let prior: Vec<f64> = counts
            .iter()
            .map(|count| SHRINK * (count + 1.0) / (total + BINS as f64))
            .collect();
        let ln_gamma_prior = prior.iter().map(|alpha| ln_gamma(*alpha)).collect();
        Self {
            width,
            height,
            frames,
            prior,
            ln_gamma_prior,
        }
    }
}

impl ReferenceFrame {
    fn of(at: Time, width: usize, height: usize, rgba: &[u8]) -> Self {
        let rgb: Vec<[u8; 3]> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .take(width * height)
            .map(|px| [px[0], px[1], px[2]])
            .collect();
        let luma: Vec<f32> = rgb
            .iter()
            .map(|[r, g, b]| {
                (0.2126 * f32::from(*r) + 0.7152 * f32::from(*g) + 0.0722 * f32::from(*b))
                    * (1.0 / 255.0)
            })
            .collect();
        let norm_luma = NormalizedLuma::from_luma(&luma, width, height);
        let bins = rgb
            .iter()
            .map(|[r, g, b]| {
                let level = |v: u8| usize::from(v) * LEVELS / 256;
                ((level(*r) * LEVELS + level(*g)) * LEVELS + level(*b)) as u16
            })
            .collect();
        // An edge is where any one colour channel steps (Sobel), so a boundary of two colours of
        // one brightness is an edge too.
        let mut edges = vec![false; width * height];
        for y in 1..height.saturating_sub(1) {
            for x in 1..width.saturating_sub(1) {
                edges[y * width + x] = (0..3).any(|channel| {
                    let at = |dx: isize, dy: isize| {
                        f64::from(
                            rgb[((y as isize + dy) as usize) * width + (x as isize + dx) as usize]
                                [channel],
                        )
                    };
                    let gx = at(1, -1) + 2.0 * at(1, 0) + at(1, 1)
                        - at(-1, -1)
                        - 2.0 * at(-1, 0)
                        - at(-1, 1);
                    let gy = at(-1, 1) + 2.0 * at(0, 1) + at(1, 1)
                        - at(-1, -1)
                        - 2.0 * at(0, -1)
                        - at(1, -1);
                    gx.hypot(gy) >= EDGE_STEEP
                });
            }
        }
        let edge_dt = if edges.iter().any(|edge| *edge) {
            euclidean_dt(width, height, &edges)
        } else {
            vec![f64::INFINITY; width * height]
        };
        Self {
            at,
            bins,
            edge_dt,
            norm_luma,
        }
    }
}

/// How one frame of the scene matches its reference frame.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameMatch {
    pub at: Time,
    /// This frame's share of the loss, in bits a pixel of it: what the reference costs with it
    /// against without it.
    pub bits_per_px: f64,
    /// How far, in pixels of the sequence, the places where the scene's regions meet are from
    /// the reference's nearest edge, on average; none where the scene draws no boundary.
    pub edge_px: Option<f64>,
}

/// How a scene matches its reference over the frames compared.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneMatch {
    pub frames: Vec<FrameMatch>,
    /// The reference's code length under the scene's regions, in bits a pixel: the loss.
    pub bits_per_px: f64,
    /// The mean of the frames' [`FrameMatch::edge_px`].
    pub edge_px: Option<f64>,
    /// The frame that matches least, by its index in `frames`.
    pub worst_frame: usize,
}

/// A scene drawn at the size its reference is compared at.
struct Drawn<'a> {
    project: &'a Project,
    catalog: &'a Catalog,
    sequence: String,
    scale: f64,
    /// Sequence pixels to a compared pixel.
    sequence_px: f64,
}

impl<'a> Drawn<'a> {
    fn new(project: &'a Project, catalog: &'a Catalog, sequence: Option<&str>) -> Result<Self> {
        let seq = gauge_model::program::program_sequence(project, sequence)?;
        let scale = (MATCH_HEIGHT / f64::from(seq.height.max(1))).min(1.0);
        Ok(Self {
            project,
            catalog,
            sequence: seq.id.to_string(),
            scale,
            sequence_px: 1.0 / scale,
        })
    }

    fn compositor(&self, project: &Project) -> Result<Compositor> {
        Ok(Compositor::new(
            project,
            self.catalog,
            &ComposeOptions {
                sequence: Some(self.sequence.clone()),
                pass: Pass::Ids,
                hard_edges: true,
                captions: false,
                ..ComposeOptions::default()
            },
        )?)
    }

    /// The size frames are compared at.
    fn size(&self) -> Result<(usize, usize)> {
        let frame = self.compositor(self.project)?.frame(Time::ZERO, self.scale);
        Ok((frame.width as usize, frame.height as usize))
    }

    /// Each pixel's region at each of `times` in `project`: 0 where nothing is drawn, else 1 and
    /// up, a clip's by the order of the ids the compositor gives, which is the plan's and so the
    /// same however the clips are placed.
    fn regions(&self, project: &Project, times: &[Time]) -> Result<(usize, Vec<Vec<u8>>)> {
        let (clip_ids, labels, _) = self.regions_with_compositor(project, times)?;
        Ok((clip_ids.len() + 1, labels))
    }

    fn regions_with_compositor(
        &self,
        project: &Project,
        times: &[Time],
    ) -> Result<(Vec<String>, Vec<Vec<u8>>, Compositor)> {
        let compositor = self.compositor(project)?;
        let entries = compositor.ids();
        if entries.len() > 254 {
            return Err(EngineError::msg(
                "a scene of more than 254 clips is more than a match tells apart",
            ));
        }
        let clip_ids: Vec<String> = entries.iter().map(|(id, _)| id.clone()).collect();
        let colors: Vec<[u8; 3]> = entries.into_iter().map(|(_, c)| c).collect();
        let labels = times
            .iter()
            .map(|at| region_labels(&compositor.frame(*at, self.scale), &colors))
            .collect();
        Ok((clip_ids, labels, compositor))
    }
}

fn region_labels(frame: &Frame, colors: &[[u8; 3]]) -> Vec<u8> {
    frame
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| {
            colors
                .iter()
                .position(|c| (0..3).all(|i| (i32::from(px[i]) - i32::from(c[i])).abs() <= ID_NEAR))
                .map_or(0, |at| (at + 1) as u8)
        })
        .collect()
}

/// How many pixels of each colour each region holds over `frames` of `labels`: a pixel within one
/// of where its region meets another is half each of the two (the smoothed boundary of PWP3D, as
/// expected counts). A camera, a lens and a codec all spread a colour a pixel or so past its
/// edge; counted whole in either region, those pixels would pay a region to grow over them, and
/// left out of both they would make the right boundary the dearest.
fn partition(
    reference: &Reference,
    regions: usize,
    labels: &[Vec<u8>],
    frames: impl Iterator<Item = usize>,
) -> Vec<f64> {
    let (w, h) = (reference.width, reference.height);
    let mut counts = vec![0.0f64; regions * BINS];
    for f in frames {
        let labels = &labels[f];
        for (i, bin) in reference.frames[f].bins.iter().enumerate() {
            let own = labels[i];
            let (x, y) = (i % w, i / w);
            let mut other = None;
            'near: for dy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for dx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let next = labels[dy * w + dx];
                    if next != own {
                        other = Some(next);
                        break 'near;
                    }
                }
            }
            let bin = usize::from(*bin);
            match other {
                Some(other) => {
                    counts[usize::from(own) * BINS + bin] += 0.5;
                    counts[usize::from(other) * BINS + bin] += 0.5;
                }
                None => counts[usize::from(own) * BINS + bin] += 1.0,
            }
        }
    }
    counts
}

/// The code length of the pixels `counts` holds, in bits: each region's colours an adaptive code
/// with the reference's Dirichlet prior, `ln Γ(n + A) - ln Γ(A) - Σ [ln Γ(c + α) - ln Γ(α)]` nats.
fn code_bits_of(reference: &Reference, counts: &[f64]) -> f64 {
    let mut nats = 0.0;
    for region in counts.as_chunks::<BINS>().0 {
        let size: f64 = region.iter().sum();
        if size == 0.0 {
            continue;
        }
        nats += ln_gamma(size + SHRINK) - ln_gamma(SHRINK);
        for (bin, count) in region.iter().enumerate() {
            if *count > 0.0 {
                nats -= ln_gamma(count + reference.prior[bin]) - reference.ln_gamma_prior[bin];
            }
        }
    }
    nats / std::f64::consts::LN_2
}

/// Past this far from the reference's nearest edge, in compared pixels, a boundary is as wrong as
/// it gets: a stray edge in the reference cannot pull a fit from across the frame.
const EDGE_CAP: f64 = 6.0;

/// How far, on average over every frame, the places where `labels`' regions meet are from the
/// reference's nearest edge, in compared pixels, each capped at [`EDGE_CAP`]: what a fit lowers.
/// Colour edges, a capped distance, and a boundary shared by two regions make it about 0 once the
/// scene sits within a compared pixel of the reference, and no lower for shrinking a clip.
fn edge_cost(reference: &Reference, labels: &[Vec<u8>]) -> f64 {
    let (w, h) = (reference.width, reference.height);
    let mut far = 0.0;
    let mut boundary = 0usize;
    for (frame, labels) in reference.frames.iter().zip(labels) {
        for y in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                let at = y * w + x;
                if [at - 1, at + 1, at - w, at + w]
                    .iter()
                    .any(|&next| labels[next] != labels[at])
                {
                    far += frame.edge_dt[at].min(EDGE_CAP);
                    boundary += 1;
                }
            }
        }
    }
    if boundary == 0 {
        EDGE_CAP
    } else {
        far / boundary as f64
    }
}

/// The reference's code length under `labels`, in bits.
fn code_bits(reference: &Reference, regions: usize, labels: &[Vec<u8>]) -> f64 {
    code_bits_of(
        reference,
        &partition(reference, regions, labels, 0..labels.len()),
    )
}

/// Each frame's share of the code length, and how far the regions' boundaries are from the
/// reference's edges.
fn frame_matches(
    reference: &Reference,
    regions: usize,
    labels: &[Vec<u8>],
    sequence_px: f64,
) -> Vec<FrameMatch> {
    let all = code_bits(reference, regions, labels);
    let (w, h) = (reference.width, reference.height);
    (0..labels.len())
        .map(|f| {
            let without = code_bits_of(
                reference,
                &partition(
                    reference,
                    regions,
                    labels,
                    (0..labels.len()).filter(|g| *g != f),
                ),
            );
            let frame = &reference.frames[f];
            let labels = &labels[f];
            let mut far = 0.0;
            let mut boundary = 0usize;
            for y in 1..h.saturating_sub(1) {
                for x in 1..w.saturating_sub(1) {
                    let at = y * w + x;
                    let here = labels[at];
                    if [at - 1, at + 1, at - w, at + w]
                        .iter()
                        .any(|&next| labels[next] != here)
                        && frame.edge_dt[at].is_finite()
                    {
                        far += frame.edge_dt[at];
                        boundary += 1;
                    }
                }
            }
            FrameMatch {
                at: frame.at,
                bits_per_px: (all - without) / labels.len().max(1) as f64,
                edge_px: (boundary > 0).then(|| far / boundary as f64 * sequence_px),
            }
        })
        .collect()
}

fn scene_match(
    reference: &Reference,
    regions: usize,
    labels: &[Vec<u8>],
    sequence_px: f64,
) -> SceneMatch {
    let frames = frame_matches(reference, regions, labels, sequence_px);
    let pixels: usize = labels.iter().map(Vec::len).sum();
    let edges: Vec<f64> = frames.iter().filter_map(|f| f.edge_px).collect();
    let worst_frame = frames
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.bits_per_px.total_cmp(&b.1.bits_per_px))
        .map_or(0, |(at, _)| at);
    SceneMatch {
        bits_per_px: code_bits(reference, regions, labels) / pixels.max(1) as f64,
        edge_px: (!edges.is_empty()).then(|| edges.iter().sum::<f64>() / edges.len() as f64),
        worst_frame,
        frames,
    }
}

/// The size the scene of `sequence` is compared at, for reading its reference.
pub fn match_size(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
) -> Result<(usize, usize)> {
    Drawn::new(project, catalog, sequence)?.size()
}

/// How the scene of `sequence` matches `reference` (read at [`match_size`]).
pub fn compare_scene(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    reference: &Reference,
) -> Result<SceneMatch> {
    let drawn = Drawn::new(project, catalog, sequence)?;
    let times: Vec<Time> = reference.frames.iter().map(|f| f.at).collect();
    let (regions, labels) = drawn.regions(project, &times)?;
    check_size(reference, &labels)?;
    Ok(scene_match(reference, regions, &labels, drawn.sequence_px))
}

fn check_size(reference: &Reference, labels: &[Vec<u8>]) -> Result<()> {
    if labels
        .iter()
        .any(|l| l.len() != reference.width * reference.height)
    {
        return Err(EngineError::msg(
            "the reference was read at another size than the scene is drawn at",
        ));
    }
    Ok(())
}

/// The reference frame at `at` with where the scene's regions meet drawn over it in red, at
/// the sequence's own size or 540 pixels high, whichever is smaller.
pub fn overlay(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    video: &Path,
    at: Time,
) -> Result<Frame> {
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let scale = (540.0 / f64::from(seq.height.max(1))).min(1.0);
    let compositor = Compositor::new(
        project,
        catalog,
        &ComposeOptions {
            sequence: Some(seq.id.to_string()),
            pass: Pass::Ids,
            hard_edges: true,
            captions: false,
            ..ComposeOptions::default()
        },
    )?;
    let ids = compositor.frame(at, scale);
    let (w, h) = (ids.width as usize, ids.height as usize);
    let colors: Vec<[u8; 3]> = compositor.ids().into_iter().map(|(_, c)| c).collect();
    let labels = region_labels(&ids, &colors);
    let from = (at.seconds() - 0.5 / seq.rate.fps()).max(0.0);
    let mut rgba =
        gauge_media::media::index::small_color_frame(video, from, (ids.width, ids.height))?;
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            if [i - 1, i + 1, i - w, i + w]
                .iter()
                .any(|&next| labels[next] != labels[i])
            {
                rgba[i * 4..i * 4 + 4].copy_from_slice(&[255, 0, 0, 255]);
            }
        }
    }
    Ok(Frame {
        width: ids.width,
        height: ids.height,
        rgba,
    })
}

/// A number of a clip, by the clip's id and the number's name ([`FITTABLE`]).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ClipNumber {
    pub clip: String,
    pub param: String,
}

/// How much one step of a number ([`FITTABLE`]) moves what the picture shows: pixels of the
/// sequence a frame, summed over every region's place, extent and size (root of the sum of
/// squares).
#[derive(Clone, Debug, PartialEq)]
pub struct Sensitivity {
    pub number: ClipNumber,
    pub step: f64,
    pub px_per_step: f64,
}

/// A combination of one clip's numbers the picture barely sees: moving them together by one
/// step changes what it shows by `px_per_step` (pixels of the sequence a frame), so no reference
/// decides it.
#[derive(Clone, Debug, PartialEq)]
pub struct FlatDirection {
    pub clip: String,
    pub px_per_step: f64,
    /// Each number in it, with its weight in steps (the direction is a unit vector).
    pub parts: Vec<(ClipNumber, f64)>,
}

/// What [`unconstrained`] found.
#[derive(Clone, Debug, PartialEq)]
pub struct Weighing {
    pub sensitivities: Vec<Sensitivity>,
    pub flat: Vec<FlatDirection>,
    /// Numbers not weighed: worked out from time, or not numbers.
    pub skipped: Vec<ClipNumber>,
}

fn clip_mut<'a>(project: &'a mut Project, seq_id: &str, id: &str) -> Result<&'a mut Clip> {
    project
        .sequences
        .iter_mut()
        .filter(|s| s.id.as_str() == seq_id)
        .flat_map(|s| s.tracks.iter_mut())
        .flat_map(|t| t.clips.iter_mut())
        .find(|c| c.id.as_str() == id)
        .ok_or_else(|| EngineError::msg(format!("no clip `{id}` in sequence `{seq_id}`")))
}

/// The param that holds `key` of `clip`: its own, else its generator's.
fn param_of<'a>(clip: &'a Clip, key: &str) -> Option<&'a Param> {
    clip.props.get(key).or_else(|| match &clip.content {
        Content::Generator { params, .. } => params.get(key),
        _ => None,
    })
}

/// Valid catalog numeric range `(lo, hi)` for `param`, if bounded.
fn param_bounds(param: &str) -> Option<(f64, f64)> {
    match param {
        "fov" => Some((MIN_FOV_DEG, MAX_FOV_DEG)),
        "pan" | "tilt" | "roll" => Some((-3600.0, 3600.0)),
        "rotate_x" | "rotate_y" | "rotation" => Some((-36_000.0, 36_000.0)),
        "scale" | "width" | "height" | "length" => Some((1e-4, 100.0)),
        _ => None,
    }
}

/// Allowed rigid shift interval `(lo, hi)` for `number` in `seq` so every static value or
/// animated key stays inside [`param_bounds`] when shifted by the same delta.
fn delta_bounds(seq: &Sequence, number: &ClipNumber) -> (f64, f64) {
    let Some((p_lo, p_hi)) = param_bounds(&number.param) else {
        return (f64::NEG_INFINITY, f64::INFINITY);
    };
    let param = clip_of(seq, &number.clip).and_then(|clip| {
        if is_camera_param(&number.param) {
            match &clip.content {
                Content::Generator { params, .. } => params.get(&number.param),
                _ => None,
            }
        } else {
            param_of(clip, &number.param)
        }
    });
    match param {
        None => {
            let base = unset(&number.param);
            (p_lo - base, p_hi - base)
        }
        Some(Param::Static(Value::Number(v))) => (p_lo - *v, p_hi - *v),
        Some(Param::Animated(keys)) => {
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for k in keys {
                if let Value::Number(v) = k.value {
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
            }
            if min_v.is_finite() && max_v.is_finite() {
                let lo = p_lo - min_v;
                let hi = p_hi - max_v;
                if lo <= hi {
                    (lo, hi)
                } else {
                    (0.0, 0.0)
                }
            } else {
                (f64::NEG_INFINITY, f64::INFINITY)
            }
        }
        Some(_) => (0.0, 0.0),
    }
}

/// Whether `number` can be moved (assuming valid camera/clip kind checked by [`check_numbers`]):
/// a number, keys of one, or a place the clip does not say (a size it does not say is not one it
/// has).
fn movable(seq: &Sequence, number: &ClipNumber) -> bool {
    let Some(clip) = clip_of(seq, &number.clip) else {
        return crate::proxy::world_param_movable(seq, &number.clip, &number.param)
            .unwrap_or(false);
    };
    let found = if is_camera_param(&number.param) {
        match &clip.content {
            Content::Generator { params, .. } => params.get(&number.param),
            _ => None,
        }
    } else {
        param_of(clip, &number.param)
    };
    match found {
        None => !is_size(&number.param),
        Some(Param::Static(Value::Number(_))) => true,
        Some(Param::Animated(keys)) => keys.iter().all(|k| matches!(k.value, Value::Number(_))),
        Some(_) => false,
    }
}

/// Apply `delta` to `value`, clamping bounded parameters to their catalog range.
#[inline]
fn apply_param_delta(key: &str, value: &mut f64, delta: f64) {
    *value += delta;
    if let Some((lo, hi)) = param_bounds(key) {
        *value = value.clamp(lo, hi);
    }
}

/// Move `number` of the sequence `seq_id` of `project` by `delta`: every key of a keyed one, the
/// value of a still one, the default of one the clip does not say.
fn shift(project: &mut Project, seq_id: &str, number: &ClipNumber, delta: f64) -> Result<()> {
    let key = number.param.as_str();
    if let Some(seq) = project.sequences.iter_mut().find(|s| s.id == seq_id)
        && clip_of(seq, &number.clip).is_none()
        && let Some(res) =
            crate::proxy::shift_world_param(seq, &number.clip, key, delta, param_bounds(key))
    {
        return res;
    }
    let clip = clip_mut(project, seq_id, &number.clip)?;
    let param = if is_camera_param(key) {
        if let Content::Generator { fx, params, .. } = &mut clip.content
            && fx == "camera"
        {
            if !params.contains_key(key) {
                params.insert(key.to_owned(), Param::Static(Value::Number(unset(key))));
            }
            params.get_mut(key)
        } else {
            return Err(EngineError::msg(format!(
                "`{key}` only applies to a `camera` clip, not `{}`",
                number.clip
            )));
        }
    } else if clip.props.contains_key(key) {
        clip.props.get_mut(key)
    } else if let Content::Generator { params, .. } = &mut clip.content
        && params.contains_key(key)
    {
        params.get_mut(key)
    } else {
        clip.props
            .insert(key.to_owned(), Param::Static(Value::Number(unset(key))));
        clip.props.get_mut(key)
    }
    .expect("the number was found or put there");
    match param {
        Param::Static(Value::Number(value)) => apply_param_delta(key, value, delta),
        Param::Animated(keys) => {
            for keyframe in keys.iter_mut() {
                if let Value::Number(value) = &mut keyframe.value {
                    apply_param_delta(key, value, delta);
                }
            }
        }
        _ => {
            return Err(EngineError::msg(format!(
                "`{key}` of `{}` is not a number or keys of one, so it cannot be moved",
                number.clip
            )));
        }
    }
    Ok(())
}

/// A clip that stands: what holds its bottom where it is as its size moves.
#[derive(Clone, Debug)]
struct Stance {
    clip: String,
    /// Its `height` and `scale` at rest.
    height: f64,
    scale: f64,
    /// How far its pivot (`anchor_y`, clip heights from its middle) is above its bottom, in its
    /// heights.
    lift: f64,
}

/// How `clip` stands: its `height` (which it must have), `scale` and `anchor_y` at rest.
fn stance_of(seq: &Sequence, clip: &str) -> Result<Stance> {
    let found = clip_of(seq, clip);
    if found.is_none()
        && let Some((height, scale)) = crate::proxy::world_stance_height_scale(seq, clip)
    {
        return Ok(Stance {
            clip: clip.to_owned(),
            height,
            scale,
            lift: 0.5,
        });
    }
    let number = |key: &str| {
        found
            .and_then(|c| param_of(c, key))
            .and_then(|p| p.value_at(Time::ZERO).as_number())
    };
    let height = number("height").ok_or_else(|| {
        EngineError::msg(format!(
            "`{clip}` is said to stand but has no `height` to keep its bottom by"
        ))
    })?;
    Ok(Stance {
        clip: clip.to_owned(),
        height,
        scale: number("scale").unwrap_or(1.0),
        lift: 0.5 - number("anchor_y").unwrap_or(0.0),
    })
}

/// The sequence `seq_id` of `project` with each of `numbers` moved by its `deltas`, and each of
/// `standing` whose scale or height moved moved up or down so its bottom stays.
fn moved(
    project: &Project,
    seq_id: &str,
    numbers: &[ClipNumber],
    deltas: &[f64],
    standing: &[Stance],
) -> Result<Project> {
    let mut project = project.clone();
    for (number, delta) in numbers.iter().zip(deltas) {
        if *delta != 0.0 {
            shift(&mut project, seq_id, number, *delta)?;
        }
    }
    for stance in standing {
        let grew = |param: &str| -> f64 {
            numbers
                .iter()
                .zip(deltas)
                .filter(|(n, _)| n.clip == stance.clip && n.param == param)
                .map(|(_, d)| d)
                .sum()
        };
        let (taller, bigger) = (grew("height"), grew("scale"));
        if taller != 0.0 || bigger != 0.0 {
            let reach =
                (stance.height + taller) * (stance.scale + bigger) - stance.height * stance.scale;
            let y = ClipNumber {
                clip: stance.clip.clone(),
                param: "y".to_owned(),
            };
            shift(&mut project, seq_id, &y, -reach * stance.lift)?;
        }
    }
    Ok(project)
}

fn clip_of<'a>(seq: &'a Sequence, id: &str) -> Option<&'a Clip> {
    seq.tracks.iter().find_map(|track| track.clip(id))
}

/// Why `numbers` cannot be weighed or fitted in `seq`, if they cannot.
pub fn check_numbers(numbers: &[ClipNumber], seq: &Sequence) -> std::result::Result<(), String> {
    if numbers.is_empty() {
        return Err("no numbers to weigh or fit".to_owned());
    }
    let mut seen: BTreeSet<(&str, &str)> = BTreeSet::new();
    for number in numbers {
        if !seen.insert((number.clip.as_str(), number.param.as_str())) {
            return Err(format!(
                "duplicate parameter `{}` for clip `{}`",
                number.param, number.clip
            ));
        }
        if !FITTABLE.contains(&number.param.as_str()) {
            return Err(format!(
                "`{}` is not a number a fit moves: it moves {}",
                number.param,
                FITTABLE.join(", ")
            ));
        }
        let is_cam = if let Some(clip) = clip_of(seq, &number.clip) {
            is_camera_clip(clip)
        } else if crate::proxy::world_entity_exists(seq, &number.clip) {
            crate::proxy::is_world_camera(seq, &number.clip)
        } else {
            return Err(format!(
                "no clip `{}` in sequence `{}`",
                number.clip, seq.id
            ));
        };
        if is_camera_param(&number.param) && !is_cam {
            return Err(format!(
                "`{}` only applies to a `camera` clip, not `{}`",
                number.param, number.clip
            ));
        }
        if !movable(seq, number) {
            return Err(format!(
                "`{}` of `{}` is worked out from time or is not a number, so it cannot be moved",
                number.param, number.clip
            ));
        }
    }
    Ok(())
}

/// What the picture shows of each region at each frame, the measurements the numbers are weighed
/// against: its centre, its top, bottom, left and right, and the square root of its area, in
/// compared pixels; none where it does not show.
fn shows(regions: usize, labels: &[Vec<u8>], width: usize) -> Vec<Option<[f64; 7]>> {
    let mut out = Vec::new();
    for labels in labels {
        let mut sums = vec![[0.0f64; 3]; regions];
        let mut boxes = vec![
            [
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY
            ];
            regions
        ];
        for (i, region) in labels.iter().enumerate() {
            let r = usize::from(*region);
            if r == 0 {
                continue;
            }
            let (x, y) = ((i % width) as f64, (i / width) as f64);
            sums[r][0] += 1.0;
            sums[r][1] += x;
            sums[r][2] += y;
            let b = &mut boxes[r];
            b[0] = b[0].min(y);
            b[1] = b[1].max(y);
            b[2] = b[2].min(x);
            b[3] = b[3].max(x);
        }
        for r in 1..regions {
            let [n, sx, sy] = sums[r];
            out.push((n > 0.0).then(|| {
                let b = boxes[r];
                [sx / n, sy / n, b[0], b[1], b[2], b[3], n.sqrt()]
            }));
        }
    }
    out
}

impl Weighing {
    /// Build a [`GaugeConnection`] from all of this weighing's [`Self::flat`] directions over
    /// `numbers` (both single-axis zero-sensitivity modes and coupled cancellations) under the
    /// diagonal step metric $W_k = 1 / s_k^2$ ($s_k = \text{step\_of}(p_k)$).
    ///
    /// Note that `FlatDirection::parts` trims display entries with `|weight| < 0.2`;
    /// [`fit_scene_with_options`] instead builds its connection directly from the untruncated
    /// eigenvectors of the restricted active sub-Gram (`indiv_px >= FLAT_PX`) so only genuine
    /// coupled gauge cancellations are projected out while single-axis null modes stay free.
    pub fn gauge_connection(&self, numbers: &[ClipNumber]) -> GaugeConnection {
        let weight: Vec<f64> = numbers
            .iter()
            .map(|n| {
                let s = step_of(&n.param).max(1e-9);
                1.0 / (s * s)
            })
            .collect();
        let generators = self.flat.iter().map(|dir| {
            let mut col = vec![0.0; numbers.len()];
            for (part_num, w_step) in &dir.parts {
                if let Some(idx) = numbers.iter().position(|n| n == part_num) {
                    col[idx] += *w_step * step_of(&numbers[idx].param);
                }
            }
            col
        });
        GaugeConnection::from_weighted(weight, generators)
    }
}

/// Evaluate the per-parameter silhouette Jacobian, per-clip Fisher Gram eigendecomposition, and a
/// [`GaugeConnection`] capturing genuine **coupled** unobservable gauge cancellations extracted
/// from the restricted active sub-Gram (`indiv_px >= FLAT_PX`, directions with `px < FLAT_PX`
/// where at least two active coordinates each carry `|v_i| >= 0.2`, e.g. viewing-ray `(z, scale)`
/// drift). Single-parameter zero-sensitivity axes (e.g. a sphere's `rotate_y`) are intentionally
/// excluded so coarse steps or interior photometry can still move them.
fn fisher_weighing(
    drawn: &Drawn<'_>,
    project: &Project,
    numbers: &[ClipNumber],
    times: &[Time],
    standing: &[Stance],
    evaluations: Option<&std::cell::Cell<usize>>,
) -> Result<(Vec<Sensitivity>, Vec<FlatDirection>, GaugeConnection)> {
    let (width, _) = drawn.size()?;
    let seq = gauge_model::program::program_sequence(project, Some(drawn.sequence.as_str()))?;
    let frames = times.len().max(1) as f64;
    let n = numbers.len();
    let mut columns: Vec<Vec<f64>> = Vec::with_capacity(n);
    for (k, number) in numbers.iter().enumerate() {
        // Four steps either way, clamped inside valid parameter bounds and normalized by the
        // exact span in step units: a single step moves an edge by about a pixel, which a picture
        // drawn in whole pixels may not show at all.
        let step = step_of(&number.param);
        let reach = 4.0 * step;
        let (d_lo, d_hi) = delta_bounds(seq, number);
        let d_ahead = reach.clamp(d_lo, d_hi);
        let d_behind = (-reach).clamp(d_lo, d_hi);
        let span_steps = (d_ahead - d_behind) / step;
        if !(span_steps > 1e-12 && span_steps.is_finite()) {
            columns.push(Vec::new());
            continue;
        }
        let mut deltas = vec![0.0; n];
        deltas[k] = d_ahead;
        let ahead = moved(project, &drawn.sequence, numbers, &deltas, standing)?;
        deltas[k] = d_behind;
        let behind = moved(project, &drawn.sequence, numbers, &deltas, standing)?;
        if let Some(counter) = evaluations {
            counter.set(counter.get() + 2);
        }
        let (regions_a, labels_a) = drawn.regions(&ahead, times)?;
        let (regions_b, labels_b) = drawn.regions(&behind, times)?;
        let regions = regions_a.max(regions_b);
        let a = shows(regions, &labels_a, width);
        let b = shows(regions, &labels_b, width);
        // A region that shows in one and not the other has no difference to take.
        columns.push(
            a.iter()
                .zip(&b)
                .flat_map(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => {
                        a.iter().zip(b).map(|(a, b)| (a - b) / span_steps).collect()
                    }
                    _ => vec![0.0; 7],
                })
                .collect(),
        );
    }
    let dot = |i: usize, j: usize| -> f64 {
        columns[i]
            .iter()
            .zip(&columns[j])
            .map(|(a, b)| a * b)
            .sum::<f64>()
            / frames
    };
    let sensitivities = numbers
        .iter()
        .enumerate()
        .map(|(k, number)| Sensitivity {
            number: number.clone(),
            step: step_of(&number.param),
            px_per_step: dot(k, k).max(0.0).sqrt() * drawn.sequence_px,
        })
        .collect();
    let clips: BTreeSet<&str> = numbers.iter().map(|n| n.clip.as_str()).collect();
    let mut flat = Vec::new();
    let mut coupled_generators: Vec<Vec<f64>> = Vec::new();
    for clip in clips {
        let own: Vec<usize> = (0..n).filter(|k| numbers[*k].clip == clip).collect();
        let m = own.len();
        let mut gram = vec![0.0; m * m];
        for (i, a) in own.iter().enumerate() {
            for (j, b) in own.iter().enumerate() {
                gram[i * m + j] = dot(*a, *b);
            }
        }
        let (values, vectors) = gauge_geom::linalg::symmetric_eigen(&gram, m);
        for (col, value) in values.iter().enumerate() {
            let px = value.max(0.0).sqrt();
            if px >= FLAT_PX {
                continue;
            }
            let mut parts: Vec<(ClipNumber, f64)> = (0..m)
                .map(|row| (numbers[own[row]].clone(), vectors[row * m + col]))
                .filter(|(_, weight)| weight.abs() >= 0.2)
                .collect();
            parts.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
            flat.push(FlatDirection {
                clip: clip.to_owned(),
                px_per_step: px * drawn.sequence_px,
                parts,
            });
        }
        // Eigendecompose the restricted active sub-Gram (`indiv_px >= FLAT_PX`) so degenerate
        // single-axis null vectors cannot mix into and rotate coupled viewing-ray eigenvectors.
        let active: Vec<usize> = (0..m)
            .filter(|&row| gram[row * m + row].max(0.0).sqrt() >= FLAT_PX)
            .collect();
        let ma = active.len();
        if ma >= 2 {
            let mut sub_gram = vec![0.0; ma * ma];
            for (si, &ri) in active.iter().enumerate() {
                for (sj, &rj) in active.iter().enumerate() {
                    sub_gram[si * ma + sj] = gram[ri * m + rj];
                }
            }
            let (sub_values, sub_vectors) = gauge_geom::linalg::symmetric_eigen(&sub_gram, ma);
            for (col, value) in sub_values.iter().enumerate() {
                let px = value.max(0.0).sqrt();
                if px >= FLAT_PX {
                    continue;
                }
                let active_coupled = (0..ma)
                    .filter(|&row| sub_vectors[row * ma + col].abs() >= 0.2)
                    .count();
                if active_coupled >= 2 {
                    let mut gen_col = vec![0.0; n];
                    for (row, &orig_row) in active.iter().enumerate() {
                        let idx = own[orig_row];
                        gen_col[idx] = sub_vectors[row * ma + col] * step_of(&numbers[idx].param);
                    }
                    coupled_generators.push(gen_col);
                }
            }
        }
    }
    let metric_weight: Vec<f64> = numbers
        .iter()
        .map(|num| {
            let s = step_of(&num.param).max(1e-9);
            1.0 / (s * s)
        })
        .collect();
    let gauge = GaugeConnection::from_weighted(metric_weight, coupled_generators);
    Ok((sensitivities, flat, gauge))
}

/// How much each of `numbers` moves what the scene shows at `times`, and the combinations of each
/// clip's numbers the picture does not fix (see the module). A number worked out from time is
/// skipped and said.
pub fn unconstrained(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    numbers: &[ClipNumber],
    times: &[Time],
) -> Result<Weighing> {
    let drawn = Drawn::new(project, catalog, sequence)?;
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let mut seen: BTreeSet<(&str, &str)> = BTreeSet::new();
    for number in numbers {
        if !seen.insert((number.clip.as_str(), number.param.as_str())) {
            return Err(EngineError::msg(format!(
                "duplicate parameter `{}` for clip `{}`",
                number.param, number.clip
            )));
        }
        if !FITTABLE.contains(&number.param.as_str()) {
            return Err(EngineError::msg(format!(
                "`{}` is not a number a fit moves: it moves {}",
                number.param,
                FITTABLE.join(", ")
            )));
        }
        let is_cam = if let Some(clip) = clip_of(seq, &number.clip) {
            is_camera_clip(clip)
        } else if crate::proxy::world_entity_exists(seq, &number.clip) {
            crate::proxy::is_world_camera(seq, &number.clip)
        } else {
            return Err(EngineError::msg(format!(
                "no clip `{}` in sequence `{}`",
                number.clip, seq.id
            )));
        };
        if is_camera_param(&number.param) && !is_cam {
            return Err(EngineError::msg(format!(
                "`{}` only applies to a `camera` clip, not `{}`",
                number.param, number.clip
            )));
        }
    }
    let (skipped, numbers): (Vec<ClipNumber>, Vec<ClipNumber>) = numbers
        .iter()
        .cloned()
        .partition(|number| !movable(seq, number));
    check_numbers(&numbers, seq).map_err(EngineError::msg)?;
    let (sensitivities, flat, _) = fisher_weighing(&drawn, project, &numbers, times, &[], None)?;
    Ok(Weighing {
        sensitivities,
        flat,
        skipped,
    })
}

/// Near-plane distance matching `gauge_geom::Camera::NEAR` (in frame heights).
const SCENE_NEAR: f64 = 1e-3;

/// Penalty assigned when `photo_weight > 0` and fewer than 4 mutually visible interior material
/// pairs remain observed. Strictly above the maximum possible `NormalizedLuma` Charbonnier value
/// ($\sqrt{6^2 + 0.05^2} - 0.05 \approx 5.9502$) so pushing geometry off-screen can never be
/// preferred over a valid observation.
const MISSING_PHOTO_PENALTY: f64 = 6.0;

/// Transitively close `direct` clip and Layer-P entity IDs downward over parent links in `seq`.
fn affected_clip_ids<'a>(seq: &'a Sequence, direct: &BTreeSet<&'a str>) -> BTreeSet<&'a str> {
    let mut affected = direct.clone();
    loop {
        let mut added = false;
        for track in &seq.tracks {
            for clip in &track.clips {
                if let Some(parent) = clip.parent.as_ref()
                    && affected.contains(parent.as_str())
                    && affected.insert(clip.id.as_str())
                {
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }
    crate::proxy::collect_world_descendants(seq, &mut affected);
    affected
}

/// Inclusive pixel bounding box `(min_x, max_x, min_y, max_y)` of `id` in `labels`, if visible.
fn label_bbox(labels: &[u8], w: usize, h: usize, id: u8) -> Option<(usize, usize, usize, usize)> {
    if w == 0 || h == 0 || labels.len() < w.saturating_mul(h) {
        return None;
    }
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;
    for y in 0..h {
        let row = &labels[y * w..(y + 1) * w];
        for (x, &lbl) in row.iter().enumerate() {
            if lbl == id {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    (min_x <= max_x && min_y <= max_y).then_some((min_x, max_x, min_y, max_y))
}

/// Project a world point `p` (in frame heights) through `cam` to pixel coordinates `(u_px, v_px)`
/// where pixel `(0, 0)` has center `(0.5, 0.5)`, returning `(u_px, v_px, ray_dist, unit_ray_dir)`.
#[inline]
fn project_scene_cam(
    cam: &SceneCamera,
    p: [f64; 3],
    w: usize,
    h: usize,
) -> Option<(f64, f64, f64, [f64; 3])> {
    let d = [p[0] - cam.eye[0], p[1] - cam.eye[1], p[2] - cam.eye[2]];
    let z = d[0] * cam.forward[0] + d[1] * cam.forward[1] + d[2] * cam.forward[2];
    if !(z > SCENE_NEAR && z.is_finite()) {
        return None;
    }
    let dist_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let dist = dist_sq.sqrt();
    if !(dist > SCENE_NEAR && dist.is_finite()) {
        return None;
    }
    let aspect = (w as f64 / h.max(1) as f64).max(1e-6);
    let rx = d[0] * cam.right[0] + d[1] * cam.right[1] + d[2] * cam.right[2];
    let ry = d[0] * cam.down[0] + d[1] * cam.down[1] + d[2] * cam.down[2];
    let u = 0.5 + (rx / z) * cam.focal_norm / aspect;
    let v = 0.5 + (ry / z) * cam.focal_norm;
    if !(u.is_finite() && v.is_finite()) {
        return None;
    }
    let inv = 1.0 / dist;
    Some((
        u * w as f64,
        v * h as f64,
        dist,
        [d[0] * inv, d[1] * inv, d[2] * inv],
    ))
}

#[inline]
fn tri_normal(corners: &[[f64; 3]], [i0, i1, i2]: [u32; 3]) -> Option<[f64; 3]> {
    let p0 = *corners.get(i0 as usize)?;
    let p1 = *corners.get(i1 as usize)?;
    let p2 = *corners.get(i2 as usize)?;
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if !(len > 1e-12 && len.is_finite()) {
        return None;
    }
    Some([n[0] / len, n[1] / len, n[2] / len])
}

#[inline]
fn is_strictly_interior_label(
    labels: &[u8],
    w: usize,
    h: usize,
    u_px: f64,
    v_px: f64,
    id: u8,
) -> bool {
    if w < 3
        || h < 3
        || labels.len() < w.saturating_mul(h)
        || !u_px.is_finite()
        || !v_px.is_finite()
        || u_px < 1.0
        || v_px < 1.0
        || u_px >= (w - 1) as f64
        || v_px >= (h - 1) as f64
    {
        return false;
    }
    let ux = u_px.floor() as usize;
    let uy = v_px.floor() as usize;
    for row_y in (uy - 1)..=(uy + 1) {
        let row = row_y * w;
        for col_x in (ux - 1)..=(ux + 1) {
            if labels[row + col_x] != id {
                return false;
            }
        }
    }
    true
}

/// Exact Möller–Trumbore ray-triangle hit returning `(t, [b0, b1, b2])` for hits whose forward
/// depth `t * dot(dir, forward)` exceeds [`SCENE_NEAR`].
#[inline]
fn ray_tri_bary(
    origin: [f64; 3],
    dir: [f64; 3],
    forward: [f64; 3],
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
) -> Option<(f64, [f64; 3])> {
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let h = [
        dir[1] * e2[2] - dir[2] * e2[1],
        dir[2] * e2[0] - dir[0] * e2[2],
        dir[0] * e2[1] - dir[1] * e2[0],
    ];
    let det = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = [origin[0] - p0[0], origin[1] - p0[1], origin[2] - p0[2]];
    let b1 = (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]) * inv_det;
    if !(-1e-6..=1.0 + 1e-6).contains(&b1) {
        return None;
    }
    let q = [
        s[1] * e1[2] - s[2] * e1[1],
        s[2] * e1[0] - s[0] * e1[2],
        s[0] * e1[1] - s[1] * e1[0],
    ];
    let b2 = (dir[0] * q[0] + dir[1] * q[1] + dir[2] * q[2]) * inv_det;
    if b2 < -1e-6 || b1 + b2 > 1.0 + 1e-6 {
        return None;
    }
    let t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv_det;
    let z_fwd = t * (dir[0] * forward[0] + dir[1] * forward[1] + dir[2] * forward[2]);
    if t > 0.0 && t.is_finite() && z_fwd > SCENE_NEAR {
        let b1c = b1.clamp(0.0, 1.0);
        let b2c = b2.clamp(0.0, 1.0 - b1c);
        Some((t, [1.0 - b1c - b2c, b1c, b2c]))
    } else {
        None
    }
}

/// Unit camera ray through pixel coordinate `(u_px, v_px)` (`(0.5, 0.5)` is pixel `(0, 0)` center).
#[inline]
fn unproject_scene_ray(
    cam: &SceneCamera,
    u_px: f64,
    v_px: f64,
    w: usize,
    h: usize,
) -> Option<[f64; 3]> {
    if w == 0 || h == 0 || !(cam.focal_norm > 1e-9 && cam.focal_norm.is_finite()) {
        return None;
    }
    let aspect = (w as f64 / h as f64).max(1e-6);
    let sx = (u_px / w as f64 - 0.5) * aspect / cam.focal_norm;
    let sy = (v_px / h as f64 - 0.5) / cam.focal_norm;
    let d = [0, 1, 2].map(|a| cam.forward[a] + sx * cam.right[a] + sy * cam.down[a]);
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if !(len > 1e-12 && len.is_finite()) {
        return None;
    }
    Some([d[0] / len, d[1] / len, d[2] / len])
}

/// Multi-frame Lagrangian interior photometric consistency residual across consecutive frames of
/// `reference` using [`NormalizedLuma`] and BVH self-occlusion checks on [`Compositor::in_depth`].
///
/// For low/medium-poly clips (`<= 128` triangles, including large walls, floors, cards, boxes, and
/// rooms), extracts visible material points `(tri, b0, b1, b2)` on an adaptive screen-space grid
/// over each clip's visible label bounding box so both small props and full-frame planes receive
/// even interior anchor coverage. For denser meshes (`> 128` triangles), tracks strided triangle
/// centroids with BVH occlusion gating. Returns mean Charbonnier difference in normalized-luma
/// units, or `None` when fewer than 4 mutually visible interior material pairs are observed.
fn photo_consistency_cost(
    (seq, compositor): (&Sequence, &Compositor),
    reference: &Reference,
    times: &[Time],
    clip_ids: &[String],
    labels: &[Vec<u8>],
    target_clips: &BTreeSet<&str>,
    include_all_clips: bool,
) -> Option<f64> {
    if times.len() < 2 || reference.frames.len() != times.len() || labels.len() != times.len() {
        return None;
    }
    let (w, h) = (reference.width, reference.height);
    if w < 4 || h < 4 {
        return None;
    }
    let worlds: Vec<_> = times.iter().map(|t| compositor.in_depth(*t)).collect();
    let cams: Vec<Option<SceneCamera>> = times
        .iter()
        .map(|t| {
            compositor
                .camera_at(*t)
                .map(|c| crate::proxy::scene_camera_in_frame_heights(seq, c))
        })
        .collect();
    const EPS: f64 = 0.05;
    let mut sum = 0.0f64;
    let mut count = 0usize;

    let mut score_pair = |u0: f64,
                          v0: f64,
                          ray0: [f64; 3],
                          n0: [f64; 3],
                          n1: [f64; 3],
                          p1: [f64; 3],
                          cam1: &SceneCamera,
                          c1: &InDepth,
                          labels1: &[u8],
                          label: u8,
                          luma0: &NormalizedLuma,
                          luma1: &NormalizedLuma| {
        let Some((u1, v1, d1, ray1)) = project_scene_cam(cam1, p1, w, h) else {
            return;
        };
        let side0 = -(n0[0] * ray0[0] + n0[1] * ray0[1] + n0[2] * ray0[2]);
        let side1 = -(n1[0] * ray1[0] + n1[1] * ray1[1] + n1[2] * ray1[2]);
        if side0.abs() < 0.1 || side1.abs() < 0.1 || side0 * side1 <= 0.0 {
            return;
        }
        if !is_strictly_interior_label(labels1, w, h, u1, v1, label) {
            return;
        }
        if d1 > 2e-3 && c1.meets(cam1.eye, ray1, d1 - 2e-3).is_some() {
            return;
        }
        let (Some((i0, _, _)), Some((i1, _, _))) = (
            luma0.sample_with_grad(u0, v0),
            luma1.sample_with_grad(u1, v1),
        ) else {
            return;
        };
        let diff = i1 - i0;
        sum += (diff * diff + EPS * EPS).sqrt() - EPS;
        count += 1;
    };

    for f in 0..(times.len() - 1) {
        let (Some(cam0), Some(cam1)) = (cams[f], cams[f + 1]) else {
            continue;
        };
        let luma0 = &reference.frames[f].norm_luma;
        let luma1 = &reference.frames[f + 1].norm_luma;
        for c0 in &worlds[f].clips {
            if !include_all_clips && !target_clips.contains(c0.clip.as_str()) {
                continue;
            }
            let Some(reg_idx) = clip_ids.iter().position(|id| id == &c0.clip) else {
                continue;
            };
            let label = (reg_idx + 1) as u8;
            let Some(c1): Option<&InDepth> = worlds[f + 1].clips.iter().find(|c| c.clip == c0.clip)
            else {
                continue;
            };
            let tris0 = c0.triangles();
            let tris1 = c1.triangles();
            if tris0.is_empty()
                || tris0.len() != tris1.len()
                || c0.corners.len() != c1.corners.len()
            {
                continue;
            }
            if tris0.len() <= 128 {
                let Some((min_x, max_x, min_y, max_y)) = label_bbox(&labels[f], w, h, label) else {
                    continue;
                };
                let bw = max_x - min_x + 1;
                let bh = max_y - min_y + 1;
                let stride_x = bw.div_ceil(14).max(1);
                let stride_y = bh.div_ceil(10).max(1);
                let y_start = (min_y + stride_y / 2).max(1);
                let y_end = max_y.min(h.saturating_sub(2));
                let x_start = (min_x + stride_x / 2).max(1);
                let x_end = max_x.min(w.saturating_sub(2));
                let mut y = y_start;
                while y <= y_end {
                    let mut x = x_start;
                    while x <= x_end {
                        let u0 = x as f64 + 0.5;
                        let v0 = y as f64 + 0.5;
                        if is_strictly_interior_label(&labels[f], w, h, u0, v0, label)
                            && let Some(ray0) = unproject_scene_ray(&cam0, u0, v0, w, h)
                        {
                            let mut best_t = f64::INFINITY;
                            let mut best_hit: Option<(usize, [f64; 3])> = None;
                            for (ti, &tri) in tris0.iter().enumerate() {
                                let (Some(&p0), Some(&p1), Some(&p2)) = (
                                    c0.corners.get(tri[0] as usize),
                                    c0.corners.get(tri[1] as usize),
                                    c0.corners.get(tri[2] as usize),
                                ) else {
                                    continue;
                                };
                                if let Some((t, bw)) =
                                    ray_tri_bary(cam0.eye, ray0, cam0.forward, p0, p1, p2)
                                    && t < best_t
                                {
                                    best_t = t;
                                    best_hit = Some((ti, bw));
                                }
                            }
                            if let Some((ti, [b0, b1, b2])) = best_hit {
                                let tri = tris0[ti];
                                if tri == tris1[ti]
                                    && let (Some(n0), Some(n1)) =
                                        (tri_normal(&c0.corners, tri), tri_normal(&c1.corners, tri))
                                {
                                    let [a, b, c] =
                                        [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                                    let p1 = [0, 1, 2].map(|ax| {
                                        b0 * c1.corners[a][ax]
                                            + b1 * c1.corners[b][ax]
                                            + b2 * c1.corners[c][ax]
                                    });
                                    score_pair(
                                        u0,
                                        v0,
                                        ray0,
                                        n0,
                                        n1,
                                        p1,
                                        &cam1,
                                        c1,
                                        &labels[f + 1],
                                        label,
                                        luma0,
                                        luma1,
                                    );
                                }
                            }
                        }
                        x += stride_x;
                    }
                    y += stride_y;
                }
            } else {
                let stride = (tris0.len() / 96).max(1);
                let bw = 1.0 / 3.0;
                for ti in (0..tris0.len()).step_by(stride) {
                    let tri = tris0[ti];
                    if tri != tris1[ti] {
                        continue;
                    }
                    let (Some(n0), Some(n1)) =
                        (tri_normal(&c0.corners, tri), tri_normal(&c1.corners, tri))
                    else {
                        continue;
                    };
                    let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                    let p0 = [0, 1, 2]
                        .map(|ax| bw * (c0.corners[a][ax] + c0.corners[b][ax] + c0.corners[c][ax]));
                    let p1 = [0, 1, 2]
                        .map(|ax| bw * (c1.corners[a][ax] + c1.corners[b][ax] + c1.corners[c][ax]));
                    let Some((u0, v0, d0, ray0)) = project_scene_cam(&cam0, p0, w, h) else {
                        continue;
                    };
                    if !is_strictly_interior_label(&labels[f], w, h, u0, v0, label) {
                        continue;
                    }
                    if d0 > 2e-3 && c0.meets(cam0.eye, ray0, d0 - 2e-3).is_some() {
                        continue;
                    }
                    score_pair(
                        u0,
                        v0,
                        ray0,
                        n0,
                        n1,
                        p1,
                        &cam1,
                        c1,
                        &labels[f + 1],
                        label,
                        luma0,
                        luma1,
                    );
                }
            }
        }
    }

    (count >= 4).then(|| sum / count as f64)
}

/// Tuning knobs for [`fit_scene_with_options`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneFitOptions {
    /// Weight of the Gaussian prior holding each number near where the author placed it, in pixels
    /// of edge distance per [`prior_width`] move (default `0.01`).
    pub prior: f64,
    /// Weight of the multi-frame interior [`NormalizedLuma`] photometric consistency term
    /// (default `0.0`). Values `> 0` (typically `0.5..=4.0`) couple interior texture parallax and
    /// rotation consistency into the search when `reference` contains at least 2 frames.
    pub photo_weight: f64,
    /// Maximum scene evaluations in the coarse search; the fine search adds half as many again
    /// (default `600`).
    pub max_evals: usize,
}

impl Default for SceneFitOptions {
    fn default() -> Self {
        Self {
            prior: 0.01,
            photo_weight: 0.0,
            max_evals: 600,
        }
    }
}

/// What [`fit_scene`] did: the match before and after, each number's move, and an edit script
/// that makes the moves.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneFit {
    pub before: SceneMatch,
    pub after: SceneMatch,
    /// The project with the moves made.
    pub fitted: Project,
    /// Each number, with how far the fit moved it.
    pub moves: Vec<(ClipNumber, f64)>,
    pub script: String,
    /// Number of coupled Fisher nullspace directions projected horizontally via [`GaugeConnection`].
    pub gauge_rank: usize,
    /// Multi-frame interior photometric residual before fitting (present when `photo_weight > 0`
    /// and at least 4 interior surface pairs are visible).
    pub photo_before: Option<f64>,
    /// Multi-frame interior photometric residual after fitting (present when `photo_weight > 0`
    /// and at least 4 interior surface pairs are visible).
    pub photo_after: Option<f64>,
    pub evaluations: usize,
    pub elapsed_ms: u64,
}

/// Largest `alpha in [0, 1]` such that `deltas[i] + alpha * move_vec[i]` stays within `bounds[i]`
/// for every coordinate `i`. Uniform scaling preserves exact horizontality
/// `G^T W (alpha * move_vec) == 0` when a projected move meets a parameter bound.
fn clip_step_scale(deltas: &[f64], move_vec: &[f64], bounds: &[(f64, f64)]) -> f64 {
    let mut alpha = 1.0f64;
    for ((&d, &m), &(lo, hi)) in deltas.iter().zip(move_vec).zip(bounds) {
        if m > 0.0 && hi.is_finite() {
            let avail = (hi - d).max(0.0);
            if m > avail {
                alpha = alpha.min(avail / m);
            }
        } else if m < 0.0 && lo.is_finite() {
            let avail = (d - lo).max(0.0);
            if -m > avail {
                alpha = alpha.min(avail / -m);
            }
        }
    }
    alpha.clamp(0.0, 1.0)
}

/// A pattern search over moves of `numbers` from `start`, lowering `cost`, until each number's step
/// is below an eighth of its [`step_of`] or `evaluations` reaches `budget`: each number's own step,
/// from four [`step_of`], doubled after a move that lowers the cost and halved after one that does
/// not either way (Rosenbrock's rule), so a number far from where it should be gets there in a few
/// moves and one that is close settles. When `gauge` is `(conn, gamma)` with non-trivial `conn`
/// and `gamma > 0`, each trial move is damped-projected onto the horizontal Ehresmann subspace
/// (`(I - gamma * P_vert) step`) and uniformly scaled by [`clip_step_scale`] to remain inside
/// `bounds` without violating horizontality.
#[expect(
    clippy::too_many_arguments,
    reason = "internal search kernel accepts explicit bounds, gauge, cached start cost, and budget"
)]
fn pattern_search(
    numbers: &[ClipNumber],
    start: &[f64],
    bounds: &[(f64, f64)],
    gauge: Option<(&GaugeConnection, f64)>,
    initial_cost: Option<f64>,
    cost: impl Fn(&[f64]) -> Result<f64>,
    evaluations: &std::cell::Cell<usize>,
    budget: usize,
) -> Result<Vec<f64>> {
    let n = numbers.len();
    let mut deltas = start.to_vec();
    let mut best = match initial_cost {
        Some(value) => value,
        None => {
            if evaluations.get() >= budget {
                return Ok(deltas);
            }
            cost(&deltas)?
        }
    };
    let mut steps: Vec<f64> = numbers.iter().map(|n| 4.0 * step_of(&n.param)).collect();
    let floor: Vec<f64> = numbers.iter().map(|n| step_of(&n.param) / 8.0).collect();
    let ceiling: Vec<f64> = numbers.iter().map(|n| 64.0 * step_of(&n.param)).collect();
    let mut signs = vec![1.0; n];
    'search: while steps.iter().zip(&floor).any(|(s, f)| s >= f) {
        for k in 0..n {
            if steps[k] < floor[k] {
                continue;
            }
            let mut moved_k = false;
            for sign in [signs[k], -signs[k]] {
                if evaluations.get() >= budget {
                    break 'search;
                }
                let mut move_vec = vec![0.0; n];
                move_vec[k] = sign * steps[k];
                if let Some((conn, gamma)) = gauge
                    && !conn.is_trivial()
                    && gamma > 0.0
                {
                    conn.project_step_damped(&mut move_vec, gamma);
                    let max_component = move_vec.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
                    if max_component <= 1e-12 * steps[k] {
                        break;
                    }
                }
                let alpha = clip_step_scale(&deltas, &move_vec, bounds);
                if alpha <= 1e-9 {
                    continue;
                }
                if alpha < 1.0 {
                    for v in &mut move_vec {
                        *v *= alpha;
                    }
                }
                let trial: Vec<f64> = deltas
                    .iter()
                    .zip(&move_vec)
                    .zip(bounds)
                    .map(|((d, m), &(lo, hi))| (d + m).clamp(lo, hi))
                    .collect();
                let value = cost(&trial)?;
                if value < best {
                    best = value;
                    deltas = trial;
                    signs[k] = sign;
                    moved_k = true;
                    break;
                }
            }
            steps[k] = if moved_k {
                (steps[k] * 2.0).min(ceiling[k])
            } else {
                steps[k] / 2.0
            };
        }
    }
    Ok(deltas)
}

/// Move `numbers` of the scene of `sequence` to match `reference`, coarse to fine: see
/// [`fit_scene_with_options`].
#[expect(
    clippy::too_many_arguments,
    reason = "each is a part of what a fit is asked"
)]
pub fn fit_scene(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    numbers: &[ClipNumber],
    standing: &[String],
    reference: &Reference,
    prior: f64,
    max_evals: usize,
) -> Result<SceneFit> {
    fit_scene_with_options(
        project,
        catalog,
        sequence,
        numbers,
        standing,
        reference,
        SceneFitOptions {
            prior,
            photo_weight: 0.0,
            max_evals,
        },
    )
}

/// Move `numbers` of the scene of `sequence` to match `reference`, coarse to fine: a search on the
/// code length a pixel first, of where things are and how they turn alone (deferring size, `fov`,
/// and any coordinate coupled to them in the initial Fisher [`GaugeConnection`]), kept only where
/// it lowers the edge distance ([`edge_cost`]) (and optional interior photometric consistency)
/// too, then a search on the edge distance (plus optional `photo_weight` multi-frame
/// normalized-luma consistency), projected off coupled unobservable Fisher nullspace directions
/// via [`GaugeConnection`] (`gamma = 1.0` for silhouette-only fits, `gamma = 0.5` when
/// `photo_weight > 0` across multiple frames). Each number is held to where it is by a Gaussian
/// prior of weight `options.prior` (pixels of edge distance for a move of one [`prior_width`]; the
/// coarse search, in bits a pixel, holds it a hundredth as hard, so a draft far off can travel);
/// each search is a [`pattern_search`], the coarse one of at most `options.max_evals` scenes and
/// the fine one of half as many again. A keyed number moves as a whole, every key alike; each clip
/// of `standing` keeps its bottom where it is as its scale moves.
pub fn fit_scene_with_options(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    numbers: &[ClipNumber],
    standing: &[String],
    reference: &Reference,
    options: SceneFitOptions,
) -> Result<SceneFit> {
    let started = Instant::now();
    let prior = if options.prior.is_finite() && options.prior >= 0.0 {
        options.prior
    } else {
        0.0
    };
    let photo_weight = if options.photo_weight.is_finite() && options.photo_weight > 0.0 {
        options.photo_weight
    } else {
        0.0
    };
    let max_evals = options.max_evals;
    let fine_budget = max_evals.saturating_add(max_evals / 2);
    let drawn = Drawn::new(project, catalog, sequence)?;
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    check_numbers(numbers, seq).map_err(EngineError::msg)?;
    let standing: Vec<Stance> = standing
        .iter()
        .map(|clip| stance_of(seq, clip))
        .collect::<Result<_>>()?;
    let times: Vec<Time> = reference.frames.iter().map(|f| f.at).collect();
    let direct_clips: BTreeSet<&str> = numbers.iter().map(|n| n.clip.as_str()).collect();
    let target_clips = affected_clip_ids(seq, &direct_clips);
    let moves_camera = target_clips.iter().any(|id| {
        clip_of(seq, id).is_some_and(is_camera_clip) || crate::proxy::is_world_camera(seq, id)
    });
    let use_photo = photo_weight > 0.0 && times.len() >= 2;
    let evaluations = std::cell::Cell::new(0usize);
    let held = |deltas: &[f64]| -> f64 {
        numbers
            .iter()
            .zip(deltas)
            .map(|(number, delta)| (delta / prior_width(&number.param)).powi(2))
            .sum()
    };

    let n = numbers.len();
    let bounds: Vec<(f64, f64)> = numbers.iter().map(|num| delta_bounds(seq, num)).collect();
    let has_multi_param_clip = direct_clips
        .iter()
        .any(|id| numbers.iter().filter(|num| num.clip == *id).count() >= 2);

    // Each scene drawn once a search asks for it: `(bits_per_px, edge_cost, Option<photo_cost>)`.
    let measure_raw = |deltas: &[f64]| -> Result<(f64, f64, Option<f64>)> {
        evaluations.set(evaluations.get() + 1);
        let scene = moved(project, &drawn.sequence, numbers, deltas, &standing)?;
        let (clip_ids, labels, comp) = drawn.regions_with_compositor(&scene, &times)?;
        check_size(reference, &labels)?;
        let regions = clip_ids.len() + 1;
        let pixels: usize = labels.iter().map(Vec::len).sum();
        let raw_photo = if use_photo {
            photo_consistency_cost(
                (seq, &comp),
                reference,
                &times,
                &clip_ids,
                &labels,
                &target_clips,
                moves_camera,
            )
        } else {
            None
        };
        Ok((
            code_bits(reference, regions, &labels) / pixels.max(1) as f64,
            edge_cost(reference, &labels),
            raw_photo,
        ))
    };
    let pack_eval = |(bits, edges, raw_photo): (f64, f64, Option<f64>)| -> (f64, f64, f64) {
        let photo = if use_photo {
            raw_photo.unwrap_or(MISSING_PHOTO_PENALTY)
        } else {
            0.0
        };
        (bits, edges, photo)
    };
    let measure =
        |deltas: &[f64]| -> Result<(f64, f64, f64)> { Ok(pack_eval(measure_raw(deltas)?)) };

    // What the fine search lowers: edge distance, within-pixel code length, and optional interior
    // multi-frame photometric residual.
    let settled = |(bits, edges, photo): (f64, f64, f64)| edges + bits + photo_weight * photo;
    let still = vec![0.0; n];
    let still_raw = measure_raw(&still)?;
    let base_photo = still_raw.2;
    let still_eval = pack_eval(still_raw);

    // Estimate the initial coupled Fisher gauge connection at `still` when the budget covers
    // `2 * n` central differences with room left for search evaluations. Reused directly by the
    // fine search whenever the coarse stage keeps `still`.
    let initial_gauge = if has_multi_param_clip
        && max_evals >= 4 * n
        && evaluations.get().saturating_add(2 * n + 2) <= fine_budget
    {
        let (_, _, conn) = fisher_weighing(
            &drawn,
            project,
            numbers,
            &times,
            &standing,
            Some(&evaluations),
        )?;
        conn
    } else {
        GaugeConnection::trivial(n)
    };

    // Coarse: the code length leads a scene far off back near; what it reaches is kept only if
    // the settled objective (edge distance + code length + optional photometry) agrees.
    // Defer sizes, `fov`, and any coordinate coupled to them in `initial_gauge` so the unprojected
    // coarse pass cannot slide along a viewing-ray fiber (e.g. moving `z` while `scale` waits).
    let mut deferred = vec![false; n];
    for (k, num) in numbers.iter().enumerate() {
        if matches!(
            num.param.as_str(),
            "scale" | "width" | "height" | "length" | "fov"
        ) {
            deferred[k] = true;
        }
    }
    loop {
        let mut added = false;
        for basis_vec in initial_gauge.basis() {
            let touches_deferred = (0..n).any(|j| {
                deferred[j] && (basis_vec[j].abs() / step_of(&numbers[j].param).max(1e-9)) >= 0.2
            });
            if touches_deferred {
                for k in 0..n {
                    if !deferred[k]
                        && (basis_vec[k].abs() / step_of(&numbers[k].param).max(1e-9)) >= 0.2
                    {
                        deferred[k] = true;
                        added = true;
                    }
                }
            }
        }
        if !added {
            break;
        }
    }
    let placing: Vec<usize> = (0..n).filter(|&k| !deferred[k]).collect();
    let spread = |placed: &[f64]| -> Vec<f64> {
        let mut deltas = vec![0.0; n];
        for (k, delta) in placing.iter().zip(placed) {
            deltas[*k] = *delta;
        }
        deltas
    };
    let placed: Vec<ClipNumber> = placing.iter().map(|k| numbers[*k].clone()).collect();
    let placed_bounds: Vec<(f64, f64)> = placing.iter().map(|&k| bounds[k]).collect();
    let coarse_init = still_eval.0 + 0.25 * photo_weight * still_eval.2;
    let best_coarse = std::cell::RefCell::new((coarse_init, still.clone(), still_eval));
    let coarse = if placed.is_empty() {
        still.clone()
    } else {
        spread(&pattern_search(
            &placed,
            &vec![0.0; placed.len()],
            &placed_bounds,
            None,
            Some(coarse_init),
            |placed| {
                let deltas = spread(placed);
                let ev = measure(&deltas)?;
                let score = ev.0 + 0.25 * photo_weight * ev.2 + prior / 100.0 * held(&deltas);
                let mut best = best_coarse.borrow_mut();
                if score < best.0 {
                    *best = (score, deltas, ev);
                }
                Ok(score)
            },
            &evaluations,
            max_evals,
        )?)
    };
    let (start, start_eval) = if coarse != still {
        let (_, best_deltas, best_ev) = best_coarse.into_inner();
        let coarse_eval = if best_deltas == coarse {
            best_ev
        } else {
            measure(&coarse)?
        };
        if settled(coarse_eval) < settled(still_eval) {
            (coarse, coarse_eval)
        } else {
            (still.clone(), still_eval)
        }
    } else {
        (still.clone(), still_eval)
    };
    // Recompute the coupled Fisher gauge connection at `start` only if the coarse pass moved.
    let gauge = if start == still {
        initial_gauge
    } else if has_multi_param_clip
        && max_evals >= 4 * n
        && evaluations.get().saturating_add(2 * n + 2) <= fine_budget
    {
        let start_scene = moved(project, &drawn.sequence, numbers, &start, &standing)?;
        let (_, _, conn) = fisher_weighing(
            &drawn,
            &start_scene,
            numbers,
            &times,
            &standing,
            Some(&evaluations),
        )?;
        conn
    } else {
        initial_gauge
    };
    let gauge_rank = gauge.rank();
    let gauge_gamma = if use_photo { 0.5 } else { 1.0 };
    // Fine: settled objective from `start`, projected off coupled Fisher nullspace directions via
    // `GaugeConnection` (exact `gamma = 1.0` for silhouette-only, damped `gamma = 0.5` when
    // multi-frame photometry is active), with half as many scenes again.
    let deltas = pattern_search(
        numbers,
        &start,
        &bounds,
        (!gauge.is_trivial()).then_some((&gauge, gauge_gamma)),
        Some(settled(start_eval)),
        |deltas| {
            let from_start: Vec<f64> = deltas.iter().zip(&start).map(|(d, s)| d - s).collect();
            Ok(settled(measure(deltas)?) + prior * held(&from_start))
        },
        &evaluations,
        fine_budget,
    )?;
    let before = compare_scene(project, catalog, sequence, reference)?;
    let fitted = moved(project, &drawn.sequence, numbers, &deltas, &standing)?;
    let after = compare_scene(&fitted, catalog, sequence, reference)?;
    let photo_after = if use_photo {
        let (ids, labels, comp) = drawn.regions_with_compositor(&fitted, &times)?;
        check_size(reference, &labels)?;
        photo_consistency_cost(
            (seq, &comp),
            reference,
            &times,
            &ids,
            &labels,
            &target_clips,
            moves_camera,
        )
    } else {
        None
    };
    let moves: Vec<(ClipNumber, f64)> = numbers.iter().cloned().zip(deltas).collect();
    let mut said = numbers.to_vec();
    for stance in &standing {
        let y = ClipNumber {
            clip: stance.clip.clone(),
            param: "y".to_owned(),
        };
        if !said.contains(&y) {
            said.push(y);
        }
    }
    let script = edit_script(&fitted, &drawn.sequence, &said)?;
    Ok(SceneFit {
        before,
        after,
        fitted,
        moves,
        script,
        gauge_rank,
        photo_before: base_photo,
        photo_after,
        evaluations: evaluations.get(),
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

/// `param` with each number it holds to four places, as a script writes it.
fn rounded(param: &Param) -> Param {
    let round = |value: &Value| match value {
        Value::Number(v) => Value::Number((v * 10_000.0).round() / 10_000.0 + 0.0),
        other => other.clone(),
    };
    match param {
        Param::Static(value) => Param::Static(round(value)),
        Param::Animated(keys) => Param::Animated(
            keys.iter()
                .map(|key| {
                    let mut key = key.clone();
                    key.value = round(&key.value);
                    key
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

/// `set` lines, one a clip, that give each clip of `numbers` its numbers as `project` has them.
fn edit_script(project: &Project, seq_id: &str, numbers: &[ClipNumber]) -> Result<String> {
    let seq = project
        .sequences
        .iter()
        .find(|s| s.id.as_str() == seq_id)
        .ok_or_else(|| EngineError::msg(format!("no sequence `{seq_id}`")))?;
    let mut lines: Vec<String> = Vec::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut emitted_world = false;
    for clip_id in numbers.iter().map(|n| n.clip.as_str()) {
        if !seen.insert(clip_id) {
            continue;
        }
        let Some(clip) = clip_of(seq, clip_id) else {
            if !emitted_world && crate::proxy::world_entity_exists(seq, clip_id) {
                emitted_world = true;
                let op = gauge_model::Op::SetWorld {
                    sequence: seq.id.clone(),
                    world: seq.world.clone(),
                };
                lines.push(gauge_lang::print_op(project, Catalog::builtin(), &op));
            }
            continue;
        };
        let mut said: BTreeSet<&str> = BTreeSet::new();
        let words: Vec<String> = numbers
            .iter()
            .filter(|n| n.clip == clip_id && said.insert(n.param.as_str()))
            .filter_map(|n| {
                let param = param_of(clip, &n.param)?;
                Some(format!(
                    "{}={}",
                    n.param,
                    gauge_lang::print_param(&rounded(param), seq.rate)
                ))
            })
            .collect();
        if !words.is_empty() {
            lines.push(format!("set {clip_id} {}", words.join(" ")));
        }
    }
    Ok(lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_colours(w: usize, h: usize, at: usize) -> Vec<u8> {
        let mut rgba = Vec::new();
        for _y in 0..h {
            for x in 0..w {
                rgba.extend(if x < at {
                    [200, 30, 30, 255]
                } else {
                    [30, 30, 200, 255]
                });
            }
        }
        rgba
    }

    /// A region that keeps to pixels of one colour costs fewer bits than one that straddles two:
    /// the loss prefers the partition that follows the picture, from either side, beyond the
    /// pixel either side of a boundary that is shared between its two regions.
    #[test]
    fn a_partition_along_the_colours_costs_less_than_one_across_them() {
        let (w, h) = (16, 8);
        let reference = Reference::of(
            w,
            h,
            vec![ReferenceFrame::of(Time::ZERO, w, h, &two_colours(w, h, 8))],
        );
        let split = |at: usize| -> Vec<Vec<u8>> {
            vec![(0..w * h).map(|i| u8::from(i % w >= at)).collect()]
        };
        let along = code_bits(&reference, 2, &split(8));
        for across in [3, 4, 6, 10, 12, 13] {
            assert!(along < code_bits(&reference, 2, &split(across)), "{across}");
        }
    }

    #[test]
    fn ln_gamma_is_the_log_of_the_factorial_one_below() {
        let mut factorial = 1.0f64;
        for n in 1..20u32 {
            assert!(
                (ln_gamma(f64::from(n)) - factorial.ln()).abs() < 1e-9,
                "{n}"
            );
            factorial *= f64::from(n);
        }
        assert!((ln_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-9);
    }

    fn render_ref(project: &Project, catalog: &Catalog, times: &[Time]) -> Reference {
        let drawn = Drawn::new(project, catalog, Some("s1")).expect("drawn");
        let comp = Compositor::new(
            project,
            catalog,
            &ComposeOptions {
                sequence: Some("s1".to_owned()),
                pass: Pass::Picture,
                captions: false,
                ..ComposeOptions::default()
            },
        )
        .expect("comp");
        let frames: Vec<(Time, Vec<u8>)> = times
            .iter()
            .map(|&at| (at, comp.frame(at, drawn.scale).rgba))
            .collect();
        let (w, h) = drawn.size().expect("size");
        let borrowed: Vec<(Time, &[u8])> = frames.iter().map(|(t, b)| (*t, b.as_slice())).collect();
        Reference::from_rgba_frames(w, h, &borrowed).expect("ref")
    }

    #[test]
    fn expanded_fittable_validates_camera_params_clamps_fov_and_fits_rotation() {
        let catalog = Catalog::builtin();
        let make = |cam_fov: f64, card_rot: f64| {
            let src = format!(
                "gauge 1\nproject name=\"cam\"\nsequence s1 rate=12 size=192x108\n  \
                 track V1 video\n    clip bg gen=shape@1 at=0f dur=6f\n      \
                 set width=20 height=20 fill=#223344 three_d=true z=8\n  \
                 track V2 video\n    clip card gen=shape@1 at=0f dur=6f\n      \
                 set width=0.9 height=0.35 fill=#e0c030 three_d=true rotation={card_rot} z=1.5\n  \
                 track V3 video\n    clip cam gen=camera@1 at=0f dur=6f\n      \
                 set fov={cam_fov}\n"
            );
            gauge_lang::parse_document(&src, catalog)
                .expect("parse")
                .project
        };
        let truth = make(40.0, 22.0);
        let seq = &truth.sequences[0];
        // Truncated RGBA buffer must fail cleanly instead of panicking.
        assert!(Reference::from_rgba_frames(4, 4, &[(Time::ZERO, &[0u8; 12])]).is_err());
        // Duplicate (clip, param) must fail validation.
        let dup_err = check_numbers(
            &[
                ClipNumber {
                    clip: "card".to_owned(),
                    param: "x".to_owned(),
                },
                ClipNumber {
                    clip: "card".to_owned(),
                    param: "x".to_owned(),
                },
            ],
            seq,
        )
        .expect_err("duplicate (clip, param) must fail");
        assert!(dup_err.contains("duplicate"), "{dup_err}");
        // Camera params must be rejected on non-camera clips by both check_numbers and unconstrained.
        for bad_param in ["pan", "tilt", "roll", "fov"] {
            let bad = [ClipNumber {
                clip: "card".to_owned(),
                param: bad_param.to_owned(),
            }];
            let err = check_numbers(&bad, seq).expect_err("camera param on shape clip must fail");
            assert!(err.contains("camera"), "{err}");
            let u_err = unconstrained(&truth, catalog, Some("s1"), &bad, &[Time::ZERO])
                .expect_err("unconstrained must reject camera param on shape clip");
            assert!(u_err.to_string().contains("camera"), "{u_err}");
        }
        // Shifting fov beyond [1, 170] clamps cleanly.
        let mut clamped = make(10.0, 0.0);
        shift(
            &mut clamped,
            "s1",
            &ClipNumber {
                clip: "cam".to_owned(),
                param: "fov".to_owned(),
            },
            -50.0,
        )
        .expect("shift");
        let fov_low = param_of(clip_of(&clamped.sequences[0], "cam").unwrap(), "fov")
            .unwrap()
            .value_at(Time::ZERO)
            .as_number()
            .unwrap();
        assert_eq!(fov_low, MIN_FOV_DEG);

        // Fit card `rotation` and camera `fov` from perturbed start.
        let times = [Time::ZERO];
        let reference = render_ref(&truth, catalog, &times);
        let start_rot = make(40.0, 4.0);
        let fit_rot = fit_scene(
            &start_rot,
            catalog,
            Some("s1"),
            &[ClipNumber {
                clip: "card".to_owned(),
                param: "rotation".to_owned(),
            }],
            &[],
            &reference,
            0.005,
            120,
        )
        .expect("fit rotation");
        let rot_by = fit_rot.moves[0].1;
        assert!(
            (rot_by - 18.0).abs() < 4.5,
            "expected rotation delta near +18 deg, got {rot_by}"
        );
        assert!(fit_rot.script.contains("rotation="), "{}", fit_rot.script);

        let start_fov = make(56.0, 22.0);
        let fit_fov = fit_scene(
            &start_fov,
            catalog,
            Some("s1"),
            &[ClipNumber {
                clip: "cam".to_owned(),
                param: "fov".to_owned(),
            }],
            &[],
            &reference,
            0.005,
            120,
        )
        .expect("fit fov");
        let fov_by = fit_fov.moves[0].1;
        assert!(
            (fov_by + 16.0).abs() < 5.0,
            "expected fov delta near -16 deg, got {fov_by}"
        );
        assert!(fit_fov.script.contains("fov="), "{}", fit_fov.script);
    }

    #[test]
    fn coupled_z_scale_nullspace_is_projected_horizontally_in_fit_scene() {
        let catalog = Catalog::builtin();
        let src = "gauge 1\nproject name=\"gauge\"\nsequence s1 rate=12 size=192x108\n  \
             track V1 video\n    clip bg gen=shape@1 at=0f dur=6f\n      \
             set width=20 height=20 fill=#223344 three_d=true z=9\n  \
             track V2 video\n    clip card gen=shape@1 at=0f dur=6f\n      \
             set width=0.8 height=0.8 fill=#e0d040 three_d=true x=0 y=0 z=1.5 scale=1.0\n";
        let project = gauge_lang::parse_document(src, catalog)
            .expect("parse")
            .project;
        let times = [Time::ZERO];
        let numbers = vec![
            ClipNumber {
                clip: "card".to_owned(),
                param: "z".to_owned(),
            },
            ClipNumber {
                clip: "card".to_owned(),
                param: "scale".to_owned(),
            },
        ];
        let weighing =
            unconstrained(&project, catalog, Some("s1"), &numbers, &times).expect("unconstrained");
        let conn = weighing.gauge_connection(&numbers);
        assert_eq!(conn.rank(), 1, "expected 1D (z, scale) viewing-ray fiber");

        let reference = render_ref(&project, catalog, &times);
        let fit = fit_scene_with_options(
            &project,
            catalog,
            Some("s1"),
            &numbers,
            &[],
            &reference,
            SceneFitOptions {
                prior: 0.0,
                photo_weight: 0.0,
                max_evals: 60,
            },
        )
        .expect("fit with gauge");
        assert_eq!(fit.gauge_rank, 1, "expected gauge_rank=1 on centered card");
        let deltas: Vec<f64> = fit.moves.iter().map(|(_, d)| *d).collect();
        assert!(
            conn.vertical_step_norm_sq(&deltas) < 1e-6,
            "expected zero drift along projective nullspace, got deltas={deltas:?}"
        );

        // Fit the verified rank-1 state (`z=1.5, scale=1.0`) directly through the public
        // `fit_scene_with_options` API against a larger reference card (`scale=1.25`): because `z`
        // is coupled to deferred `scale` in the initial Fisher connection, the coarse pass defers
        // both and the fine horizontal pass must move BOTH `z` (closer) and `scale` (larger) while
        // staying strictly orthogonal (`vertical_step_norm_sq < 1e-20`) to the viewing-ray fiber.
        let larger = gauge_lang::parse_document(&src.replace("scale=1.0", "scale=1.25"), catalog)
            .expect("parse")
            .project;
        let larger_ref = render_ref(&larger, catalog, &times);
        let drawn = Drawn::new(&project, catalog, Some("s1")).expect("drawn");
        let (_, _, exact_conn) =
            fisher_weighing(&drawn, &project, &numbers, &times, &[], None).expect("weigh");
        assert_eq!(exact_conn.rank(), 1);
        let moved_fit = fit_scene_with_options(
            &project,
            catalog,
            Some("s1"),
            &numbers,
            &[],
            &larger_ref,
            SceneFitOptions {
                prior: 0.0,
                photo_weight: 0.0,
                max_evals: 80,
            },
        )
        .expect("public horizontal fit");
        assert_eq!(moved_fit.gauge_rank, 1);
        let moved_deltas: Vec<f64> = moved_fit.moves.iter().map(|(_, d)| *d).collect();
        assert!(
            moved_deltas[0] < -1e-3 && moved_deltas[1] > 1e-3,
            "expected z closer (<0) and scale larger (>0) along horizontal slice, got {moved_deltas:?}"
        );
        assert!(
            exact_conn.vertical_step_norm_sq(&moved_deltas) < 1e-20,
            "expected exact horizontal invariance, got vert_sq={}",
            exact_conn.vertical_step_norm_sq(&moved_deltas)
        );
    }

    #[test]
    fn multiframe_photo_weight_recovers_depth_of_fullframe_textured_plane() {
        let catalog = Catalog::builtin();
        // A huge flat card fills the entire frame at all depths z in [0.5, 4.0], so silhouette
        // edges and region code length are completely blind to z. A sideways-translating camera
        // creates exact interior parallax on an aperiodic pattern that `photo_weight > 0`
        // resolves uniquely back to true z=1.5.
        let make = |plane_z: f64| {
            let src = format!(
                "gauge 1\nproject name=\"parallax\"\nsequence s1 rate=12 size=192x108\n  \
                 track V1 video\n    clip wall gen=shape@1 at=0f dur=6f\n      \
                 set width=14 height=10 fill=#808080 three_d=true x=0 y=0 z={plane_z}\n  \
                 track V2 video\n    clip cam gen=camera@1 at=0f dur=6f\n      \
                 set x={{0f:-0.35 5f:0.35}} fov=45\n"
            );
            gauge_lang::parse_document(&src, catalog)
                .expect("parse")
                .project
        };
        let truth = make(1.5);
        let times = [
            Time::ZERO,
            Time::from_flicks(5 * truth.sequences[0].rate.frame_duration().flicks()),
        ];
        let drawn = Drawn::new(&truth, catalog, Some("s1")).expect("drawn");
        let (w, h) = drawn.size().expect("size");
        let aspect = w as f64 / h as f64;
        let comp = Compositor::new(
            &truth,
            catalog,
            &ComposeOptions {
                sequence: Some("s1".to_owned()),
                pass: Pass::Picture,
                captions: false,
                ..ComposeOptions::default()
            },
        )
        .expect("comp");
        // Aperiodic multi-scale asymmetric Gaussian features on the world plane z = 1.5 (avoids
        // periodic cycle-skipping across the 0.70-unit camera baseline).
        const BLOBS: [(f64, f64, f64, f64); 10] = [
            (-1.35, -0.55, 0.28, 0.45),
            (-0.72, 0.48, 0.22, -0.45),
            (-0.18, -0.32, 0.34, -0.42),
            (0.24, 0.14, 0.20, 0.48),
            (0.85, -0.42, 0.26, 0.44),
            (1.28, 0.52, 0.30, -0.46),
            (-0.95, -0.05, 0.18, 0.40),
            (0.55, 0.62, 0.24, -0.40),
            (-0.42, 0.72, 0.25, 0.42),
            (1.10, -0.02, 0.19, -0.44),
        ];
        let paint_frame = |at: Time| -> Vec<u8> {
            let cam = comp.camera_at(at).expect("cam");
            let mut rgba = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let u = (x as f64 + 0.5) / w as f64;
                    let v = (y as f64 + 0.5) / h as f64;
                    let sx = (u - 0.5) * aspect / cam.focal_norm;
                    let sy = (v - 0.5) / cam.focal_norm;
                    let dir =
                        [0, 1, 2].map(|a| cam.forward[a] + sx * cam.right[a] + sy * cam.down[a]);
                    let t_hit = (1.5 - cam.eye[2]) / dir[2];
                    let wx = cam.eye[0] + t_hit * dir[0];
                    let wy = cam.eye[1] + t_hit * dir[1];
                    let mut pat = 0.5;
                    for (bx, by, sigma, amp) in BLOBS {
                        let dx = wx - bx;
                        let dy = wy - by;
                        pat += amp * (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
                    }
                    let px = (pat.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let i = (y * w + x) * 4;
                    rgba[i..i + 4].copy_from_slice(&[px, px, px, 255]);
                }
            }
            rgba
        };
        let f0 = paint_frame(times[0]);
        let f1 = paint_frame(times[1]);
        let reference =
            Reference::from_rgba_frames(w, h, &[(times[0], &f0), (times[1], &f1)]).expect("ref");

        let wrong = make(2.4);
        let nums = [ClipNumber {
            clip: "wall".to_owned(),
            param: "z".to_owned(),
        }];
        let fit = fit_scene_with_options(
            &wrong,
            catalog,
            Some("s1"),
            &nums,
            &[],
            &reference,
            SceneFitOptions {
                prior: 0.0,
                photo_weight: 2.0,
                max_evals: 80,
            },
        )
        .expect("fit with photo_weight");
        let p_before = fit.photo_before.expect("photo_before");
        let p_after = fit.photo_after.expect("photo_after");
        assert!(
            p_after < p_before * 0.25,
            "expected multi-frame photometric residual to collapse: before={p_before:.4} after={p_after:.4}"
        );
        let fitted_z = 2.4 + fit.moves[0].1;
        assert!(
            (fitted_z - 1.5).abs() < 0.08,
            "expected wall z recovered near 1.5 from parallax photometry, got {fitted_z:.4}"
        );
    }
}
