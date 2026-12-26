//! What shows of each clip on a frame: where it is, how much of the frame
//! it has, and what is in front of it.
//!
//! A scene written as text, clips in depth under a camera, can be wrong in
//! ways its text does not show: a floor drawn over what stands on it, a
//! subject gone past the frame's edge, a wall with its back to the camera.
//! This reads a frame as an eye would, without one. It draws the frame's ids
//! pass ([`gauge_compose::Pass::Ids`]), which says which clip each pixel is
//! of, and then each clip by itself, the others made clear, which says where
//! that clip would be with nothing before it. What the two differ by is what
//! hides it.
//!
//! A pixel is not always of one clip. Along an edge two share it, and a clip
//! of thin strokes, a title or a post far off, may have no pixel to itself on
//! a frame this small: each is part its color and part the color of what is
//! behind it. So a clip is read by how much of each pixel it has. Drawn
//! alone, that is how much of its color the pixel is lit with. On the frame,
//! it is by the order the clips on the pixel are in there, which is the order
//! that makes the pixel's color when each is laid over those behind it. A
//! stroke over a floor is then before the floor, by as much of the pixel as
//! the stroke covers, and is not hidden by it. A color tells a few clips'
//! order and not many's: where more than five that let light through share a
//! pixel, the order is the nearest of those tried ([`MOST_ORDERS`]).
//!
//! It is of the clips of one sequence, a nested sequence being one clip, on a
//! small frame, so it reads to about a hundredth of the frame. Every clip that
//! draws is read, whichever track it is on. That is a frame drawn for each,
//! and they are drawn side by side, as many at once as there are cores, so a
//! scene of some tens of clips is read in a fraction of a second.

use gauge_compose::{ComposeOptions, Compositor, Frame, Pass};
use gauge_media::error::Result;
use gauge_model::{Catalog, Param, Project, Time, Value};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The height of the frames read, in pixels, where the sequence is as tall.
const HEIGHT: f64 = 216.0;

/// How far a byte of a pixel may be from a clip's color and still be that clip's.
const NEAR: u8 = 6;

/// How little of what is behind gets through the clips laid on a pixel for it
/// to be left out of the pixel.
const THROUGH: f32 = 1.0 / 64.0;

/// The most orders tried for the clips on one pixel, which is enough for
/// every order of five that let light through over one that lets none.
const MOST_ORDERS: usize = 512;

/// The most clips read on a frame. A scene blocked out by hand has some tens,
/// and each is a small frame to draw and to hold: this is there against a
/// frame of many hundreds, and where there are more the highest tracks' are
/// the ones read, a scene being stacked from what is behind up to its subject.
/// Fewer are read where the ids pass has not a color for each, which is in a
/// program of more than [`gauge_compose::ID_COLORS`] clips: see
/// [`Showing::unread`].
pub const MOST_CLIPS: usize = 256;

/// The most frames drawn at once, each being some megabytes while it is drawn.
const MOST_AT_ONCE: usize = 8;

/// What shows of one clip on a frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Shown {
    pub clip: String,
    /// Where it would be with nothing before it: left, top, right, bottom,
    /// in shares of the frame. `None` when none of it is in the frame.
    pub at: Option<[f64; 4]>,
    /// The share of the frame it would have with nothing before it.
    pub area: f64,
    /// The share of the frame it has, as the frame is drawn.
    pub shows: f64,
    /// The share of it that other clips hide.
    pub hidden: f64,
    /// Which clips hide it, and the share of it each hides, the most first.
    pub by: Vec<(String, f64)>,
    /// The edges of the frame it reaches: `left`, `top`, `right`, `bottom`.
    /// A clip that reaches one may go on past it.
    pub edges: Vec<&'static str>,
    /// How opaque it is, where that is not wholly: a clip that lets what is
    /// behind it through has that much less of each pixel it is on, and so of
    /// the frame.
    pub opacity: Option<f64>,
}

/// What shows on a frame of a sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct Showing {
    /// The clips that draw at that moment, from the lowest track up.
    pub clips: Vec<Shown>,
    /// The share of the frame no clip that is read has.
    pub empty: f64,
    /// Clips left out, from the lowest track up: those past [`MOST_CLIPS`],
    /// counting from the highest track down, and any whose color in the ids
    /// pass is also that of a clip on a higher track, which a frame cannot
    /// tell from it: the pass's colors come round after
    /// [`gauge_compose::ID_COLORS`] clips of a program. They are left out of
    /// the frame that is read as well, so what is said of the others is as if
    /// these were not there.
    pub unread: Vec<String>,
}

fn compositor(project: &Project, catalog: &Catalog, sequence: &str) -> Result<Compositor> {
    Ok(Compositor::new(
        project,
        catalog,
        &ComposeOptions {
            sequence: Some(sequence.to_owned()),
            pass: Pass::Ids,
            ..ComposeOptions::default()
        },
    )?)
}

/// `project` with the clips or world entities of its sequence `id` that `which` picks made clear:
/// they draw nothing, and still move what is parented to them.
fn with_clear(project: &Project, id: &str, which: impl Fn(&str) -> bool) -> Project {
    let mut cleared = project.clone();
    let own = cleared
        .sequences
        .iter_mut()
        .find(|sequence| sequence.id == id)
        .expect("`showing` takes `id` from a sequence of this project");
    for clip in own
        .tracks
        .iter_mut()
        .flat_map(|track| &mut track.clips)
        .filter(|clip| which(clip.id.as_str()))
    {
        clip.props
            .insert("opacity".to_owned(), Param::Static(Value::Number(0.0)));
    }
    if let Some(world) = own.world.as_mut() {
        if let Some(phys) = world.physics.as_deref_mut() {
            for dom in &mut phys.domains {
                match dom {
                    gauge_model::world::PhysicsDomainSpec::VisualMesh { id, props, .. }
                        if which(id.as_str()) =>
                    {
                        props.get_or_insert_with(Box::default).opacity = Some(0.0);
                    }
                    gauge_model::world::PhysicsDomainSpec::VisualText { id, opacity, .. }
                        if which(id.as_str()) =>
                    {
                        *opacity = 0.0;
                    }
                    _ => {}
                }
            }
            for src in &mut phys.media_sources {
                if which(src.id.as_str()) {
                    src.enabled = false;
                }
            }
            phys.annotations
                .retain(|a| !(which(a.domain.as_str()) && a.port == "opacity"));
        }
        if let Some(out) = world.output.as_deref_mut() {
            for ov in &mut out.overlays {
                if which(ov.id.as_str()) {
                    ov.opacity = 0.0;
                }
            }
        }
    }
    cleared
}

fn rounded(share: f64) -> f64 {
    (share * 1000.0).round() / 1000.0
}

/// A pixel's color as light, which is what a pixel that clips share is a sum of.
fn light(color: &[u8]) -> [f32; 3] {
    let table = gauge_color::srgb_u8_to_linear_table();
    std::array::from_fn(|channel| table[usize::from(color[channel])])
}

/// Whether a pixel is `color`.
fn is(pixel: &[u8], color: &[u8; 3]) -> bool {
    color.iter().zip(pixel).all(|(a, b)| a.abs_diff(*b) <= NEAR)
}

/// Whether a pixel is of no clip.
fn dark(pixel: &[u8]) -> bool {
    pixel[..3].iter().all(|channel| *channel <= NEAR)
}

/// One clip drawn alone, the others clear.
struct Alone {
    /// Its place among the colors.
    place: usize,
    /// Its color as light.
    light: [f32; 3],
    /// How much of each pixel it reaches it would have with nothing before
    /// it, from 0 to 1, row by row. It has none of any other pixel, and they
    /// are not kept: a scene is mostly of clips that are small on the frame.
    cover: Vec<f32>,
    /// The pixels it reaches: left, top, right, bottom. `None` when it has none.
    reach: Option<[usize; 4]>,
}

impl Alone {
    /// `frame` read as the clip of `color`, which is all it holds.
    fn read(frame: &Frame, place: usize, color: &[u8; 3]) -> Self {
        let own = light(color);
        let whole: f32 = own.iter().map(|channel| channel * channel).sum();
        let w = (frame.width as usize).max(1);
        let mut reach: Option<[usize; 4]> = None;
        let cover: Vec<f32> = frame
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .map(|(index, pixel)| {
                if dark(pixel) {
                    return 0.0;
                }
                let (x, y) = (index % w, index / w);
                let [left, top, right, bottom] = reach.get_or_insert([x, y, x + 1, y + 1]);
                *left = (*left).min(x);
                *top = (*top).min(y);
                *right = (*right).max(x + 1);
                *bottom = (*bottom).max(y + 1);
                if is(pixel, color) {
                    return 1.0;
                }
                // Part its color and part nothing: as much of its color as is there.
                let along: f32 = light(pixel).iter().zip(own).map(|(a, b)| a * b).sum();
                (along / whole).clamp(0.0, 1.0)
            })
            .collect();
        let cover = match reach {
            Some([left, top, right, bottom]) => cover
                .chunks_exact(w)
                .take(bottom)
                .skip(top)
                .flat_map(|row| &row[left..right])
                .copied()
                .collect(),
            None => Vec::new(),
        };
        Self {
            place,
            light: own,
            cover,
            reach,
        }
    }

    /// How much of the pixel at `x` across and `y` down it would have with
    /// nothing before it.
    fn cover(&self, x: usize, y: usize) -> f32 {
        let Some([left, top, right, bottom]) = self.reach else {
            return 0.0;
        };
        if x < left || x >= right || y < top || y >= bottom {
            return 0.0;
        }
        self.cover[(y - top) * (right - left) + x - left]
    }
}

/// The clips on one pixel, and the order they are in there.
struct Order<'a> {
    alone: &'a [Alone],
    /// The clips that would be on the pixel, by their place in `alone`, each
    /// with how much of the pixel it would have.
    here: &'a [(usize, f32)],
    /// The pixel as the frame has it, as the root of its light, in which one
    /// byte is as far from the next for a dark pixel as for a bright one.
    pixel: [f32; 3],
    tried: usize,
    laid: Vec<usize>,
    /// How far the nearest order yet is from the pixel, and that order.
    best: (f32, Vec<usize>),
}

impl<'a> Order<'a> {
    /// The order the clips `here` are in on a pixel of `color`, the nearest
    /// first, by their places in `here`: of their orders, the one that comes
    /// nearest that color when each clip is laid over those behind it. A clip
    /// behind those that let nothing through is left out, being in no order
    /// there. The orders are tried from `here` as it is given, which matters
    /// where there are more than are tried: the highest track first is the
    /// likeliest.
    fn of(alone: &'a [Alone], here: &'a [(usize, f32)], color: &[u8]) -> Vec<usize> {
        let mut order = Order {
            alone,
            here,
            pixel: light(color).map(f32::sqrt),
            tried: 0,
            laid: Vec::with_capacity(here.len()),
            best: (f32::INFINITY, Vec::new()),
        };
        order.lay([0.0; 3], 1.0);
        order.best.1
    }

    /// Tries every order of the clips not yet laid, behind those that are:
    /// those have made `light` of the pixel, and let `through` of what is
    /// behind them.
    fn lay(&mut self, light: [f32; 3], through: f32) {
        if through < THROUGH || self.laid.len() == self.here.len() {
            self.tried += 1;
            let miss: f32 = light
                .iter()
                .zip(self.pixel)
                .map(|(made, is)| (made.sqrt() - is).powi(2))
                .sum();
            if miss < self.best.0 {
                self.best = (miss, self.laid.clone());
            }
            return;
        }
        for next in 0..self.here.len() {
            if self.tried >= MOST_ORDERS {
                return;
            }
            if self.laid.contains(&next) {
                continue;
            }
            let (clip, cover) = self.here[next];
            let share = through * cover;
            let own = self.alone[clip].light;
            self.laid.push(next);
            self.lay(
                std::array::from_fn(|channel| light[channel] + share * own[channel]),
                through - share,
            );
            self.laid.pop();
        }
    }
}

/// What shows of each clip of `sequence` (the first when `None`) of `project`
/// at sequence time `at`. Media is read from where the project's paths say,
/// so resolve them first.
pub fn showing(project: &Project, sequence: Option<&str>, at: Time) -> Result<Showing> {
    showing_with_catalog(project, Catalog::bundled(), sequence, at)
}

/// [`showing`] using an explicit project-scoped `catalog`.
pub fn showing_with_catalog(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    at: Time,
) -> Result<Showing> {
    let target = gauge_model::program::program_sequence(project, sequence)?;
    let id = target.id.to_string();
    let whole = compositor(project, catalog, &id)?;
    let colors = whole.ids();
    let scale = (HEIGHT / f64::from(target.height.max(1))).min(1.0);

    // The clips and Layer-P/E entities of the sequence that draw now, from the lowest track up,
    // each with its place among the colors and optional non-opaque opacity.
    struct DrawItem {
        id: String,
        place: usize,
        opacity: Option<f64>,
    }
    let mut drawing: Vec<DrawItem> = target
        .tracks
        .iter()
        .filter(|track| track.enabled)
        .flat_map(|track| &track.clips)
        .filter(|clip| clip.enabled && clip.start <= at && at < clip.end())
        .filter_map(|clip| {
            let place = colors
                .iter()
                .position(|(told, _)| *told == clip.id.as_str())?;
            let opacity = clip
                .props
                .get("opacity")
                .and_then(|opacity| opacity.value_at(clip.time_at(at)).as_number())
                .filter(|opacity| *opacity < 0.999);
            Some(DrawItem {
                id: clip.id.to_string(),
                place,
                opacity,
            })
        })
        .collect();
    for name in whole.showing(at) {
        if drawing.iter().any(|item| item.id == name) {
            continue;
        }
        let Some(place) = colors.iter().position(|(told, _)| *told == name.as_str()) else {
            continue;
        };
        let opacity = world_entity_opacity(target, &name).filter(|o| *o < 0.999);
        drawing.push(DrawItem {
            id: name,
            place,
            opacity,
        });
    }
    // Those read, taken from the highest track down: as many as are read at
    // most, each with a color no clip above it has. Two of one color are one
    // clip to a frame, so the lower is left out, of the frame as well.
    let (mut read, mut unread) = (Vec::new(), Vec::new());
    for item in drawing.into_iter().rev() {
        let its_own = read
            .iter()
            .all(|taken: &DrawItem| !is(&colors[taken.place].1, &colors[item.place].1));
        if read.len() < MOST_CLIPS && its_own {
            read.push(item);
        } else {
            unread.push(item);
        }
    }
    read.reverse();
    unread.reverse();
    let whole = if unread.is_empty() {
        whole
    } else {
        let out = |entity: &str| unread.iter().any(|left| left.id == entity);
        compositor(&with_clear(project, &id, out), catalog, &id)?
    };

    let one = |item: &DrawItem| -> Result<Alone> {
        // The frame with the others clear: they still move what is parented to them.
        let others_clear = with_clear(project, &id, |other| other != item.id.as_str());
        let there = compositor(&others_clear, catalog, &id)?.frame(at, scale);
        Ok(Alone::read(&there, item.place, &colors[item.place].1))
    };
    // Each clip alone is a frame of its own that waits on no other, so they are
    // drawn side by side, and beside the frame of them all, which the first
    // drawer starts with. A drawer is a thread that is a pool of one: a
    // frame's own loops then run on the thread that draws it, and a frame is
    // one core's work. Not tasks of the pool those loops share, where a thread
    // that waits on a loop takes up another frame while the one it is in is
    // half drawn, and would wait for good on a lock that one holds, of what
    // is kept between frames. And not plain threads, from which every loop of
    // a small frame is handed to that pool and waited for.
    let drawers = std::thread::available_parallelism()
        .map_or(2, usize::from)
        .min(MOST_AT_ONCE)
        .min(read.len() + 1);
    let next = AtomicUsize::new(0);
    let draw = |first: bool| {
        let frame = first.then(|| whole.frame(at, scale));
        let mut alone = Vec::new();
        loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            let Some(item) = read.get(index) else {
                return (frame, alone);
            };
            alone.push((index, one(item)));
        }
    };
    type Drawn = (Option<Frame>, Vec<(usize, Result<Alone>)>);
    let drawn: Vec<Drawn> = std::thread::scope(|scope| {
        let draw = &draw;
        let drawers: Vec<_> = (0..drawers)
            .map(|drawer| {
                scope.spawn(move || {
                    let draw = || draw(drawer == 0);
                    match rayon::ThreadPoolBuilder::new().num_threads(1).build() {
                        Ok(of_one) => of_one.install(draw),
                        Err(_) => draw(),
                    }
                })
            })
            .collect();
        drawers
            .into_iter()
            .map(|drawer| {
                drawer
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    });
    let (mut frame, mut alone) = (None, Vec::with_capacity(read.len()));
    for (whole, clips) in drawn {
        frame = frame.or(whole);
        alone.extend(clips);
    }
    let frame = frame.expect("`drawers` is at least 1, and the first draws the frame");
    // In the clips' order, whichever drawer drew each.
    alone.sort_by_key(|(index, _)| *index);
    let alone = alone
        .into_iter()
        .map(|(_, alone)| alone)
        .collect::<Result<Vec<Alone>>>()?;
    let pixels = (frame.width * frame.height).max(1) as usize;
    let empty = frame
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| dark(*pixel))
        .count();

    // How much of the frame's pixels each clip has, and how much of what it
    // would have each other clip takes by being before it, in pixels.
    let mut seen = vec![0.0f64; alone.len()];
    let mut hidden_by = vec![vec![0.0f64; colors.len()]; alone.len()];
    let mut here: Vec<(usize, f32)> = Vec::with_capacity(alone.len());
    let mut before: Vec<(usize, f32)> = Vec::with_capacity(alone.len());
    let across = (frame.width as usize).max(1);
    for (index, pixel) in frame.rgba.as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = (index % across, index / across);
        // The highest track first, which is the nearest where no depth says otherwise.
        here.clear();
        here.extend(alone.iter().enumerate().rev().filter_map(|(clip, alone)| {
            let cover = alone.cover(x, y);
            (cover > 0.0).then_some((clip, cover))
        }));
        if here.is_empty() {
            continue;
        }
        // A pixel of one clip's color is that clip's, where that clip is, and
        // all else there is behind it. A clip that is read before any other
        // of that color: no two that are read share one, and a clip elsewhere
        // in the program may.
        let front = alone
            .iter()
            .find(|alone| alone.cover(x, y) > 0.0 && is(pixel, &colors[alone.place].1))
            .map(|alone| alone.place)
            .or_else(|| {
                colors
                    .iter()
                    .position(|(_, color)| is(pixel, color))
                    .filter(|front| alone.iter().all(|alone| alone.place != *front))
            });
        if let Some(front) = front {
            for (clip, cover) in &here {
                if alone[*clip].place == front {
                    seen[*clip] += f64::from(*cover);
                } else {
                    hidden_by[*clip][front] += f64::from(*cover);
                }
            }
            continue;
        }
        // A pixel of no one color is shared: each clip on it has what those
        // before it let through, and they hide the rest of it.
        let order = Order::of(&alone, &here, pixel);
        let mut hide = |clip: usize, cover: f32, before: &[(usize, f32)]| {
            for (place, share) in before {
                hidden_by[clip][*place] += f64::from(cover * share);
            }
        };
        let mut through = 1.0f32;
        before.clear();
        for laid in &order {
            let (clip, cover) = here[*laid];
            seen[clip] += f64::from(cover * through);
            hide(clip, cover, &before);
            before.push((alone[clip].place, cover * through));
            through -= cover * through;
        }
        for (at, (clip, cover)) in here.iter().enumerate() {
            if !order.contains(&at) {
                hide(*clip, *cover, &before);
            }
        }
    }

    let (w, h) = (frame.width.max(1) as f64, frame.height.max(1) as f64);
    let mut clips = Vec::with_capacity(read.len());
    for (((item, alone), seen), hidden_by) in read.iter().zip(&alone).zip(seen).zip(hidden_by) {
        let area: f64 = alone.cover.iter().map(|cover| f64::from(*cover)).sum();
        let share = |count: f64| rounded(count / pixels as f64);
        let of_it = |count: f64| {
            if area > 0.0 {
                rounded(count / area)
            } else {
                0.0
            }
        };
        let mut by: Vec<(String, f64)> = hidden_by
            .iter()
            .enumerate()
            .filter(|(_, count)| **count > 0.0 && **count * 50.0 >= area)
            .map(|(other, count)| (colors[other].0.clone(), of_it(*count)))
            .collect();
        by.sort_by(|a, b| b.1.total_cmp(&a.1));
        let opacity = item.opacity;
        let mut edges = Vec::new();
        if let Some([left, top, right, bottom]) = alone.reach {
            for (reached, name) in [
                (left == 0, "left"),
                (top == 0, "top"),
                (right == frame.width as usize, "right"),
                (bottom == frame.height as usize, "bottom"),
            ] {
                if reached {
                    edges.push(name);
                }
            }
        }
        clips.push(Shown {
            clip: item.id.clone(),
            at: alone.reach.map(|[left, top, right, bottom]| {
                [
                    rounded(left as f64 / w),
                    rounded(top as f64 / h),
                    rounded(right as f64 / w),
                    rounded(bottom as f64 / h),
                ]
            }),
            area: share(area),
            shows: share(seen),
            hidden: of_it(hidden_by.iter().sum()),
            by,
            edges,
            opacity,
        });
    }
    Ok(Showing {
        clips,
        empty: rounded(empty as f64 / pixels as f64),
        unread: unread.into_iter().map(|item| item.id).collect(),
    })
}

fn world_entity_opacity(seq: &gauge_model::Sequence, id: &str) -> Option<f64> {
    let world = seq.world.as_ref()?;
    if let Some(phys) = world.physics.as_deref() {
        for dom in &phys.domains {
            match dom {
                gauge_model::world::PhysicsDomainSpec::VisualMesh { id: did, props, .. }
                    if did == id =>
                {
                    return props.as_deref().and_then(|p| p.opacity);
                }
                gauge_model::world::PhysicsDomainSpec::VisualText {
                    id: did, opacity, ..
                } if did == id => {
                    return Some(*opacity);
                }
                _ => {}
            }
        }
    }
    if let Some(out) = world.output.as_deref()
        && let Some(ov) = out.overlays.iter().find(|ov| ov.id == id)
    {
        return Some(ov.opacity);
    }
    None
}

/// Semantic framing & collision report for one frame, solving LLM "blind framing".
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct FrameInspection {
    pub sequence: String,
    pub frame: i64,
    pub seconds: f64,
    pub empty: f64,
    pub clips: Vec<InspectedClip>,
    pub issues: Vec<FramingIssue>,
}

/// Per-clip screen-space telemetry returned by [`inspect_frame`].
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct InspectedClip {
    pub clip: String,
    pub role: &'static str,
    /// `[left, top, right, bottom]` in normalized `[0, 1]` frame coordinates, or `None` if off-frame.
    pub bbox: Option<[f64; 4]>,
    /// Estimated head/face region `[left, top, right, bottom]` for 3D character/mesh clips.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub head_bbox: Option<[f64; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub headroom: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_fill_h: Option<f64>,
    pub area: f64,
    pub shows: f64,
    pub hidden: f64,
    pub clipped_edges: Vec<&'static str>,
    pub off_frame: bool,
    pub occluded_by: Vec<(String, f64)>,
}

/// Actionable spatial/framing issue detected on a frame without neural rendering.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct FramingIssue {
    pub kind: &'static str,
    pub severity: &'static str,
    pub clips: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlap: Option<f64>,
    pub message: String,
    pub suggestion: String,
}

fn rect_intersection_area(a: [f64; 4], b: [f64; 4]) -> f64 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    w * h
}

fn rect_area(r: [f64; 4]) -> f64 {
    ((r[2] - r[0]).max(0.0)) * ((r[3] - r[1]).max(0.0))
}

fn clip_role(clip: &gauge_model::Clip) -> &'static str {
    match &clip.content {
        gauge_model::Content::Generator { fx, .. } => match fx.as_str() {
            "mesh" => "mesh",
            "title" => "title",
            "shape" => "shape",
            "particles" => "particles",
            _ => "generator",
        },
        gauge_model::Content::Caption { .. } => "caption",
        gauge_model::Content::Media { .. } => "media",
        gauge_model::Content::Sequence { .. } => "sequence",
    }
}

/// Inspect a frame's screen-space layout, off-frame clipping, headroom, and text/subtitle-vs-face
/// collisions in JSON-ready structured form, including 3D subjects inside active nested sequences.
pub fn inspect_frame(
    project: &Project,
    sequence: Option<&str>,
    at: Time,
) -> Result<FrameInspection> {
    inspect_frame_with_catalog(project, Catalog::bundled(), sequence, at)
}

/// [`inspect_frame`] using an explicit project-scoped `catalog`.
pub fn inspect_frame_with_catalog(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    at: Time,
) -> Result<FrameInspection> {
    let seq = match sequence {
        Some(id) => project.sequence(id).ok_or_else(|| {
            gauge_media::error::EngineError::msg(format!("sequence `{id}` not found"))
        })?,
        None => project
            .sequences
            .first()
            .ok_or_else(|| gauge_media::error::EngineError::msg("project has no sequences"))?,
    };
    let shown = showing_with_catalog(project, catalog, Some(seq.id.as_str()), at)?;
    let mut inspection = analyze_showing(seq, &shown, at);

    // Propagate 3D `mesh` subjects from active nested `Content::Sequence` clips (depth 1) so
    // `gauge inspect main --at ...` sees face/subject bboxes beneath top-level `pills`/titles.
    let mut nested_meshes = Vec::new();
    for track in &seq.tracks {
        if !track.enabled || track.kind != gauge_model::TrackKind::Video {
            continue;
        }
        for clip in &track.clips {
            if !clip.enabled || at < clip.start || at >= clip.end() {
                continue;
            }
            let gauge_model::Content::Sequence {
                sequence: child_id,
                source_in,
                ..
            } = &clip.content
            else {
                continue;
            };
            let Some(child_seq) = project.sequence(child_id.as_str()) else {
                continue;
            };
            let has_mesh = child_seq.tracks.iter().any(|t| {
                t.enabled
                    && t.clips.iter().any(|c| {
                        c.enabled
                            && matches!(&c.content, gauge_model::Content::Generator { fx, .. } if fx == "mesh")
                    })
            });
            if !has_mesh {
                continue;
            }
            let local_t = Time::from_flicks((at.flicks() - clip.start.flicks()).max(0));
            let child_dur = child_seq.duration();
            let raw_child_t = Time::from_flicks(source_in.flicks() + local_t.flicks());
            let child_t = if child_dur.flicks() > 0 && raw_child_t >= child_dur {
                let fd = child_seq.rate.frame_duration().flicks().max(1);
                Time::from_flicks((child_dur.flicks() - fd).max(0))
            } else {
                raw_child_t.max(Time::ZERO)
            };
            let Ok(child_shown) =
                showing_with_catalog(project, catalog, Some(child_id.as_str()), child_t)
            else {
                continue;
            };
            let child_insp = analyze_showing(child_seq, &child_shown, child_t);
            let px = clip
                .props
                .get("x")
                .and_then(|p| p.value_at(local_t).as_number())
                .unwrap_or(0.0);
            let py = clip
                .props
                .get("y")
                .and_then(|p| p.value_at(local_t).as_number())
                .unwrap_or(0.0);
            let ps = clip
                .props
                .get("scale")
                .and_then(|p| p.value_at(local_t).as_number())
                .unwrap_or(1.0);
            let map_rect = |[l, t, r, b]: [f64; 4]| -> [f64; 4] {
                let tx = |u: f64| rounded((0.5 + (u - 0.5) * ps + px).clamp(0.0, 1.0));
                let ty = |v: f64| rounded((0.5 + (v - 0.5) * ps + py).clamp(0.0, 1.0));
                [tx(l), ty(t), tx(r), ty(b)]
            };
            for mut cm in child_insp.clips.into_iter().filter(|c| c.role == "mesh") {
                cm.clip = format!("{}/{}", clip.id, cm.clip);
                cm.bbox = cm.bbox.map(map_rect);
                cm.head_bbox = cm.head_bbox.map(map_rect);
                if let Some([_, t, _, b]) = cm.bbox {
                    cm.headroom = Some(rounded(t));
                    cm.frame_fill_h = Some(rounded((b - t).max(0.0)));
                }
                nested_meshes.push(cm);
            }
        }
    }
    if !nested_meshes.is_empty() {
        let start_idx = inspection.clips.len();
        inspection.clips.extend(nested_meshes);
        append_text_subject_issues(
            &inspection.clips,
            &inspection.clips[start_idx..],
            &mut inspection.issues,
        );
    }
    Ok(inspection)
}

/// Analyze an already-computed [`Showing`] pass for semantic framing telemetry and issues
/// without re-rendering any frame.
pub fn analyze_showing(seq: &gauge_model::Sequence, shown: &Showing, at: Time) -> FrameInspection {
    let frame = seq.rate.frames_round(at);
    let seconds = (at.seconds() * 1000.0).round() / 1000.0;

    let mut inspected = Vec::with_capacity(shown.clips.len());
    let mut issues = Vec::new();

    for entry in &shown.clips {
        let role = seq
            .tracks
            .iter()
            .flat_map(|t| &t.clips)
            .find(|c| c.id.as_str() == entry.clip)
            .map(clip_role)
            .or_else(|| world_entity_role(seq, &entry.clip))
            .unwrap_or("clip");
        let off_frame = entry.at.is_none() || entry.area <= 0.0;
        let (head_bbox, headroom, frame_fill_h) = if role == "mesh" {
            if let Some([l, t, r, b]) = entry.at {
                let w = (r - l).max(0.0);
                let h = (b - t).max(0.0);
                let hb = [
                    rounded(l + 0.225 * w),
                    rounded(t),
                    rounded(r - 0.225 * w),
                    rounded(t + 0.28 * h),
                ];
                (Some(hb), Some(rounded(t)), Some(rounded(h)))
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        };

        if off_frame {
            issues.push(FramingIssue {
                kind: "off_frame",
                severity: "warning",
                clips: vec![entry.clip.clone()],
                overlap: None,
                message: format!("clip `{}` ({role}) is completely outside the frame", entry.clip),
                suggestion: if role == "mesh" {
                    format!(
                        "aim camera with `look_at={} framing=medium headroom=0.10` or check clip `x`/`y`/`z`",
                        entry.clip
                    )
                } else {
                    format!("check `x`/`y`/`scale` on `{}` so it sits within the frame", entry.clip)
                },
            });
        } else if role == "mesh" && entry.edges.contains(&"top") {
            issues.push(FramingIssue {
                kind: "head_clipped",
                severity: "warning",
                clips: vec![entry.clip.clone()],
                overlap: None,
                message: format!(
                    "3D subject `{}` touches the top frame edge (headroom={:.3}); face/head may be clipped",
                    entry.clip,
                    headroom.unwrap_or(0.0)
                ),
                suggestion: format!(
                    "set `look_at={} framing=closeup headroom=0.10` (or `medium`/`full`) on the camera clip",
                    entry.clip
                ),
            });
        } else if entry.area < 0.85 && entry.hidden >= 0.70 {
            let blocker = entry
                .by
                .first()
                .map(|(id, _)| id.as_str())
                .unwrap_or("another clip");
            issues.push(FramingIssue {
                kind: "heavily_occluded",
                severity: "warning",
                clips: vec![entry.clip.clone(), blocker.to_owned()],
                overlap: Some(entry.hidden),
                message: format!(
                    "clip `{}` ({role}) is {:.0}% hidden by `{blocker}`",
                    entry.clip,
                    entry.hidden * 100.0
                ),
                suggestion: format!(
                    "adjust track order, `z` depth, or position of `{}` / `{blocker}`",
                    entry.clip
                ),
            });
        }

        inspected.push(InspectedClip {
            clip: entry.clip.clone(),
            role,
            bbox: entry.at,
            head_bbox,
            headroom,
            frame_fill_h,
            area: entry.area,
            shows: entry.shows,
            hidden: entry.hidden,
            clipped_edges: entry.edges.clone(),
            off_frame,
            occluded_by: entry.by.clone(),
        });
    }

    // Active Layer-E subtitle overlays not already captured by the ID pass.
    if let Some(out) = seq.world.as_ref().and_then(|w| w.output.as_deref()) {
        for ov in &out.overlays {
            if !ov.enabled
                || ov.opacity <= 0.0
                || ov.kind != gauge_model::world::OverlayKind::Subtitle
                || !ov.is_active_at(at.flicks())
                || inspected.iter().any(|c| c.clip == ov.id)
            {
                continue;
            }
            let bbox = if ov.rect_norm == [0.0, 0.0, 1.0, 1.0] {
                [0.10, 0.78, 0.90, 0.94]
            } else {
                [
                    ov.rect_norm[0].clamp(0.0, 1.0),
                    ov.rect_norm[1].clamp(0.0, 1.0),
                    (ov.rect_norm[0] + ov.rect_norm[2]).clamp(0.0, 1.0),
                    (ov.rect_norm[1] + ov.rect_norm[3]).clamp(0.0, 1.0),
                ]
            };
            let area = rounded(rect_area(bbox));
            inspected.push(InspectedClip {
                clip: ov.id.clone(),
                role: "caption",
                bbox: Some(bbox),
                head_bbox: None,
                headroom: None,
                frame_fill_h: None,
                area,
                shows: area,
                hidden: 0.0,
                clipped_edges: Vec::new(),
                off_frame: false,
                occluded_by: Vec::new(),
            });
        }
    }

    // Active subtitle-track captions (drawn in standard lower-third band `[0.10, 0.78, 0.90, 0.94]`).
    for track in &seq.tracks {
        if track.kind != gauge_model::TrackKind::Subtitle || !track.enabled {
            continue;
        }
        for clip in &track.clips {
            if !clip.enabled || at < clip.start || at >= clip.end() {
                continue;
            }
            inspected.push(InspectedClip {
                clip: clip.id.to_string(),
                role: "caption",
                bbox: Some([0.10, 0.78, 0.90, 0.94]),
                head_bbox: None,
                headroom: None,
                frame_fill_h: None,
                area: 0.128,
                shows: 0.128,
                hidden: 0.0,
                clipped_edges: Vec::new(),
                off_frame: false,
                occluded_by: Vec::new(),
            });
        }
    }

    // Pairwise semantic overlap checks: text/captions vs 3D character faces & subjects.
    append_text_subject_issues(&inspected, &inspected, &mut issues);

    FrameInspection {
        sequence: seq.id.to_string(),
        frame,
        seconds,
        empty: shown.empty,
        clips: inspected,
        issues,
    }
}

fn world_entity_role(seq: &gauge_model::Sequence, id: &str) -> Option<&'static str> {
    use gauge_model::world::{OverlayKind, PhysicsDomainSpec as PD};
    let world = seq.world.as_ref()?;
    if let Some(phys) = world.physics.as_deref() {
        for dom in &phys.domains {
            if dom.id() == id {
                return Some(match dom {
                    PD::VisualText { .. } => "title",
                    _ => "mesh",
                });
            }
        }
        if phys.media_sources.iter().any(|m| m.id == id) {
            return Some("media");
        }
    }
    if let Some(out) = world.output.as_deref()
        && let Some(ov) = out.overlays.iter().find(|ov| ov.id == id)
    {
        return Some(match ov.kind {
            OverlayKind::Title => "title",
            OverlayKind::Subtitle => "caption",
            OverlayKind::Shape => "shape",
            OverlayKind::Particles => "particles",
            OverlayKind::Hud
            | OverlayKind::Graphic
            | OverlayKind::Vector
            | OverlayKind::SoundViz
            | OverlayKind::Solid
            | OverlayKind::Mask => "media",
        });
    }
    None
}

fn append_text_subject_issues(
    all_clips: &[InspectedClip],
    subjects: &[InspectedClip],
    issues: &mut Vec<FramingIssue>,
) {
    for text_clip in all_clips
        .iter()
        .filter(|c| matches!(c.role, "title" | "caption"))
    {
        let Some(tb) = text_clip.bbox else { continue };
        let t_area = rect_area(tb);
        if t_area <= 1e-6 {
            continue;
        }
        for subject in subjects.iter().filter(|c| c.role == "mesh") {
            if let Some(hb) = subject.head_bbox {
                let h_area = rect_area(hb);
                let inter = rect_intersection_area(tb, hb);
                if h_area > 1e-6 && inter / h_area > 0.03 {
                    let frac = rounded(inter / h_area);
                    issues.push(FramingIssue {
                        kind: "text_overlaps_face",
                        severity: "warning",
                        clips: vec![text_clip.clip.clone(), subject.clip.clone()],
                        overlap: Some(frac),
                        message: format!(
                            "{} `{}` overlaps {:.0}% of `{}`'s head/face region",
                            text_clip.role,
                            text_clip.clip,
                            frac * 100.0,
                            subject.clip
                        ),
                        suggestion: format!(
                            "shift `{}` vertically away from [{:.2}, {:.2}] or adjust camera `headroom`/`frame_x`",
                            text_clip.clip, hb[1], hb[3]
                        ),
                    });
                    continue;
                }
            }
            if let Some(sb) = subject.bbox {
                let inter = rect_intersection_area(tb, sb);
                let frac = rounded(inter / t_area);
                if frac > 0.25 {
                    issues.push(FramingIssue {
                        kind: "text_overlaps_subject",
                        severity: "info",
                        clips: vec![text_clip.clip.clone(), subject.clip.clone()],
                        overlap: Some(frac),
                        message: format!(
                            "{} `{}` covers {:.0}% over subject `{}`",
                            text_clip.role,
                            text_clip.clip,
                            frac * 100.0,
                            subject.clip
                        ),
                        suggestion: format!(
                            "consider moving `{}` to a clear band or setting camera `avoid=\"{}\"`",
                            text_clip.clip, text_clip.clip
                        ),
                    });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
    use gauge_geom::lie::Se3;
    use gauge_model::time::FLICKS_PER_SECOND;
    use gauge_model::world::{
        ObserverCut, OutputGraph, OutputOverlay, OverlayKind, PhysicsDomainSpec, PhysicsSystem,
        SensorDecl, SensorKind, World,
    };
    use gauge_model::{ColorSpace, Id, Rate, Sequence};

    fn trackless_layer_p_project() -> Project {
        let box_geo = |size: [f64; 3]| {
            Some(GeoGraphSpec {
                nodes: vec![GeoNode {
                    id: "seed".to_owned(),
                    op: GeoOp::SeedBox {
                        size,
                        divs: [1, 1, 1],
                    },
                }],
                output: "seed".to_owned(),
            })
        };
        let mut phys = PhysicsSystem::default();
        phys.domains.push(PhysicsDomainSpec::VisualMesh {
            id: "floor".into(),
            asset_path: None,
            geo_graph: box_geo([4.0, 0.2, 4.0]),
            pose: Se3::from_translation([0.0, -0.6, -2.5]),
            scale: [1.0, 1.0, 1.0],
            is_environment_shell: false,
            material_override: None,
            props: None,
        });
        phys.domains.push(PhysicsDomainSpec::VisualMesh {
            id: "hero".into(),
            asset_path: None,
            geo_graph: box_geo([0.6, 0.6, 0.6]),
            pose: Se3::from_translation([0.0, -0.2, -2.5]),
            scale: [1.0, 1.0, 1.0],
            is_environment_shell: false,
            material_override: None,
            props: None,
        });
        phys.sensors.push(SensorDecl {
            id: "cam0".into(),
            kind: SensorKind::Camera,
            pose: Se3::from_translation([0.0, 0.2, 1.5]),
            mount_domain: None,
            width: Some(640),
            height: Some(360),
            fov_y_deg: Some(45.0),
            toric: None,
        });
        let mut out = OutputGraph::default();
        out.cuts.push(ObserverCut {
            id: "c0".into(),
            observer_id: "cam0".into(),
            out_start_flicks: 0,
            world_start_flicks: 0,
            duration_flicks: FLICKS_PER_SECOND,
            ..ObserverCut::default()
        });
        out.overlays.push(OutputOverlay {
            id: "sub0".into(),
            kind: OverlayKind::Subtitle,
            start_flicks: 0,
            duration_flicks: FLICKS_PER_SECOND,
            text: Some("Hello world".into()),
            ..OutputOverlay::default()
        });
        let mut world = World::metric_y_up();
        world.physics = Some(Box::new(phys));
        world.output = Some(Box::new(out));
        let seq = Sequence {
            id: Id::new("main").unwrap(),
            name: "main".into(),
            rate: Rate::new(24, 1).unwrap(),
            drop_frame: false,
            width: 640,
            height: 360,
            sample_rate: 48_000,
            color: ColorSpace::Rec709,
            start: Time::ZERO,
            metres: None,
            tracks: Vec::new(),
            markers: Vec::new(),
            warp: None,
            world: Some(world),
        };
        Project {
            name: "trackless".into(),
            media: Vec::new(),
            sequences: vec![seq],
            retired: Default::default(),
        }
    }

    #[test]
    fn trackless_layer_p_world_works_across_shows_stands_proxy_and_scene_match() {
        let proj = trackless_layer_p_project();
        let insp = inspect_frame(&proj, Some("main"), Time::ZERO).expect("inspect_frame");
        assert!(insp
            .clips
            .iter()
            .any(|c| c.clip == "hero" && c.role == "mesh"));
        assert!(insp
            .clips
            .iter()
            .any(|c| c.clip == "floor" && c.role == "mesh"));
        assert!(insp
            .clips
            .iter()
            .any(|c| c.clip == "sub0" && c.role == "caption"));

        let stood = crate::stands::standing(&proj, Some("main"), &[Time::ZERO]).expect("standing");
        assert_eq!(stood.ground.as_deref(), Some("floor"));
        let hero = stood
            .clips
            .iter()
            .find(|c| c.clip == "hero")
            .expect("hero stood");
        assert_eq!(hero.runs[0].how, crate::stands::How::Rests);
        assert_eq!(hero.runs[0].on.as_deref(), Some("floor"));

        let cov = crate::proxy::novel_coverage(&proj, Some("main"), Time::ZERO, 2.5)
            .expect("novel_coverage");
        assert_eq!(cov.views.len(), 5);
        assert!(cov.views[0].covered > 0.05);

        let nums = vec![
            crate::scene_match::ClipNumber {
                clip: "hero".into(),
                param: "x".into(),
            },
            crate::scene_match::ClipNumber {
                clip: "cam0".into(),
                param: "fov".into(),
            },
        ];
        crate::scene_match::check_numbers(&nums, &proj.sequences[0]).expect("check_numbers");
    }
}
