//! What a shot hands a model, read from footage: where a thing goes
//! (`moves=<clip>`), as a clip that follows a point of the picture, and the
//! matte of a thing (`render … matte=<clip>`), as a mask that holds to it as
//! it moves and changes shape.
//!
//! A person asks for either in a shot's graph, on a picture of the clip's
//! first frame: a point for the clip to follow, or points on what to cut out.
//! An agent follows the same with `look` (`track`) and runs the line it is
//! given with `edit`. Both write the keys the one way, here.

use crate::ShotError;
use gauge_engine::render::still::Frame;
use gauge_model::{ClipAt, Project};
use gauge_track::{Followed, FollowedObject, Hints};
use std::cell::Cell;

/// The most frames followed at a time.
pub const MOST_FRAMES: i64 = 1800;

/// How far a followed point may stray from the keyframes it is written with, in pixels of the frame
/// it was followed on: finer than that is the tracker's own jitter.
pub const POINT_TOLERANCE: f64 = 0.5;

/// How far an object's outline may leave a straight way between two keyframes, in pixels of the
/// frame it was cut in. A cut is of whole pixels, so its edge is known to half a pixel either way:
/// one that goes 3.2 pixels a frame is cut 3, 3, 3, 3 and 4 pixels on, 0.8 off a straight way, and
/// at half a pixel four frames of every five were keyframes.
pub const OUTLINE_TOLERANCE: f64 = 1.0;

/// The widest a frame is drawn to be followed on.
pub const WIDTH: f64 = 960.0;

/// The most of the frame a thing may cover for a clip to follow its middle.
pub const MOST_OF_FRAME: f64 = 0.2;

/// The name of the mask that cuts a followed object out of its clip.
pub const MASK: &str = "object";

/// A followed point as keyframes of a clip's `x` and `y`, from the middle of the frame as a
/// clip's are, with the frames kept. Frame `index` of what was followed is written as frame
/// `index + offset` of the clip, and `width` is how many pixels wide it was followed on.
pub fn point_keys(followed: &Followed, offset: i64, width: f64) -> (Vec<usize>, String, String) {
    let kept = gauge_track::simplified(&followed.points, POINT_TOLERANCE / width);
    let keys = |value: &dyn Fn(usize) -> f64| {
        let words: Vec<String> = kept
            .iter()
            .map(|index| format!("{}f:{:.5}", *index as i64 + offset, value(*index)))
            .collect();
        format!("{{{}}}", words.join(" "))
    };
    let x = keys(&|index| followed.points[index].x - 0.5);
    let y = keys(&|index| followed.points[index].y - 0.5);
    (kept, x, y)
}

/// A followed object as the keyframes of a mask's `points=`.
#[derive(Clone, Debug, PartialEq)]
pub struct Outline {
    /// The object, with only the corners that shape it.
    pub followed: FollowedObject,
    /// The frames of it that are keyframes.
    pub kept: Vec<usize>,
    /// The keyframes, as `mask <clip> add <name> points=` takes them.
    pub points: String,
}

/// The outline of `followed` as few corners as shape it, the same ones in every keyframe as a
/// mask's must be, and then the frames those corners need: a square followed by forty corners
/// through four seconds was 95 keyframes of forty, 48 KB of outline. `offset` and `width` are as
/// for [`point_keys`]; `pixels` is how wide the picture the mask goes on is, which how soft an
/// edge is is said in, and said only of an object that has one.
pub fn outline(followed: &FollowedObject, offset: i64, width: f64, pixels: f64) -> Outline {
    let followed = followed.with_corners(&gauge_track::simplified_corners(
        followed,
        POINT_TOLERANCE / width,
    ));
    let kept = gauge_track::simplified_object(&followed, OUTLINE_TOLERANCE / width);
    let rounded = |value: f64| (value * 10_000.0).round() / 10_000.0;
    let softly =
        |frame: usize, corner: usize| (followed.soft[frame][corner] * pixels * 10.0).round() / 10.0;
    let any_soft = followed
        .soft
        .iter()
        .flatten()
        .any(|soft| soft * pixels >= 0.05);
    let words: Vec<String> = kept
        .iter()
        .map(|index| {
            let corners: Vec<String> = followed.outlines[*index]
                .iter()
                .enumerate()
                .map(|(at, corner)| {
                    let (x, y) = (rounded(corner[0]), rounded(corner[1]));
                    if any_soft {
                        format!("{x},{y},{}", softly(*index, at))
                    } else {
                        format!("{x},{y}")
                    }
                })
                .collect();
            format!("{}f:{}", *index as i64 + offset, corners.join(";"))
        })
        .collect();
    Outline {
        points: format!("{{{}}}", words.join(" ")),
        followed,
        kept,
    }
}

#[derive(Clone, Debug)]
enum WorldTargetKind {
    VisualMesh,
    VisualText,
    MediaSource,
    Overlay,
}

#[derive(Clone, Debug)]
enum Target {
    Legacy(ClipAt),
    World {
        sequence: usize,
        id: String,
        kind: WorldTargetKind,
    },
}

impl Target {
    fn sequence_index(&self) -> usize {
        match self {
            Self::Legacy(at) => at.sequence,
            Self::World { sequence, .. } => *sequence,
        }
    }

    fn locate(project: &Project, id: &str) -> Option<Self> {
        for (sequence, seq) in project.sequences.iter().enumerate() {
            let Some(world) = &seq.world else {
                continue;
            };
            if let Some(phys) = &world.physics {
                for dom in &phys.domains {
                    match dom {
                        gauge_model::world::PhysicsDomainSpec::VisualMesh { id: did, .. }
                            if did == id =>
                        {
                            return Some(Self::World {
                                sequence,
                                id: did.clone(),
                                kind: WorldTargetKind::VisualMesh,
                            });
                        }
                        gauge_model::world::PhysicsDomainSpec::VisualText { id: did, .. }
                            if did == id =>
                        {
                            return Some(Self::World {
                                sequence,
                                id: did.clone(),
                                kind: WorldTargetKind::VisualText,
                            });
                        }
                        _ => {}
                    }
                }
                if phys.media_sources.iter().any(|m| m.id == id) {
                    return Some(Self::World {
                        sequence,
                        id: id.to_owned(),
                        kind: WorldTargetKind::MediaSource,
                    });
                }
            }
            if let Some(out) = &world.output
                && out.overlays.iter().any(|o| o.id == id)
            {
                return Some(Self::World {
                    sequence,
                    id: id.to_owned(),
                    kind: WorldTargetKind::Overlay,
                });
            }
        }
        project.locate(id).map(Self::Legacy)
    }
}

/// How many pixels wide the picture of `target` is: its media's, or its sequence's.
fn picture_width(project: &Project, target: &Target) -> f64 {
    let own = match target {
        Target::Legacy(at) => match &project.clip_at(*at).content {
            gauge_model::Content::Media { media, .. } => project
                .media(media.as_str())
                .and_then(|media| media.video.as_ref())
                .map(|video| f64::from(video.width)),
            _ => None,
        },
        Target::World {
            sequence,
            id,
            kind: WorldTargetKind::MediaSource,
        } => project.sequences[*sequence]
            .world
            .as_ref()
            .and_then(|w| w.physics.as_ref())
            .and_then(|p| p.media_sources.iter().find(|m| m.id == *id))
            .and_then(|m| {
                project
                    .media(&m.media_path)
                    .or_else(|| project.media.iter().find(|cand| cand.path == m.media_path))
            })
            .and_then(|media| media.video.as_ref())
            .map(|video| f64::from(video.width)),
        Target::World { .. } => None,
    };
    own.unwrap_or(f64::from(project.sequences[target.sequence_index()].width))
}

/// What a clip is read from footage for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum For {
    /// Where it goes: it follows a point of the picture under it. The clip itself is not drawn
    /// while the point is followed, or what was followed would be the clip.
    Moves,
    /// Its matte: a mask cuts out of it what it shows. The mask it has from an earlier cut is
    /// not on it while it is cut again, and no other clip of its sequence is drawn.
    Matte,
}

/// What was read for a clip: the line that sets it, to run as an edit of the project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
    pub script: String,
    /// How many frames it was followed through, and how many of them are keyframes.
    pub frames: usize,
    pub keyframes: usize,
    /// The frame of the clip it was lost on, where it was.
    pub lost_at: Option<usize>,
    /// Whether what a clip follows is the middle of a thing cut out, and not a point of it.
    pub as_a_thing: bool,
}

impl Read {
    /// What to tell whoever asked, beside the edit: a thing lost before the clip ends is not
    /// followed to it.
    pub fn says(&self) -> String {
        let what = if self.as_a_thing {
            "the middle of the thing there, "
        } else {
            ""
        };
        match self.lost_at {
            Some(frame) => format!(
                "{what}followed through {} frames and lost on frame {frame}: the rest of the clip is as it was left there",
                self.frames
            ),
            None => format!(
                "{what}followed through {} frames, {} of them keyframes",
                self.frames, self.keyframes
            ),
        }
    }
}

/// The frames of clip `clip` as its sequence shows them for `what`. The project is one whose
/// media say where their files are (`gauge_runtime::resolve_media_paths`), here and below.
struct Seen<'a, G> {
    drawer: gauge_engine::render::still::Compositor,
    target: Target,
    /// The clip's first frame on its sequence, how many frames it runs for, and what its
    /// sequence is drawn at.
    first: i64,
    count: usize,
    scale: f64,
    rate: gauge_model::Rate,
    /// Asked before each frame is drawn, and what it gives held until the frame is.
    drawing: &'a dyn Fn() -> Option<G>,
    /// A frame was not let be drawn, so what was read is not the clip's whole run.
    stopped: Cell<bool>,
}

impl<'a, G> Seen<'a, G> {
    fn of(
        project: &Project,
        catalog: &gauge_model::Catalog,
        clip: &str,
        what: For,
        drawing: &'a dyn Fn() -> Option<G>,
    ) -> Result<Self, ShotError> {
        let target = Target::locate(project, clip)
            .ok_or_else(|| ShotError::NoClip(project.no_clip(clip)))?;
        let seq_idx = target.sequence_index();
        let mut seen = project.clone();
        let sequence = &project.sequences[seq_idx];
        let rate = sequence.rate;
        let frame = rate.frame_duration().flicks().max(1);
        let (first, count) = match &target {
            Target::Legacy(at) => {
                let found = seen.clip_at_mut(*at);
                match what {
                    For::Moves => found.enabled = false,
                    For::Matte => {
                        found.masks.retain(|mask| mask.name.as_str() != MASK);
                        let id = found.id.clone();
                        for other in seen.sequences[at.sequence]
                            .tracks
                            .iter_mut()
                            .flat_map(|track| &mut track.clips)
                            .filter(|other| other.id != id)
                        {
                            other.enabled = false;
                        }
                    }
                }
                let orig = project.clip_at(*at);
                (
                    orig.start.flicks().div_euclid(frame),
                    orig.duration.flicks().div_euclid(frame).max(1),
                )
            }
            Target::World { id, kind, .. } => {
                let seen_seq = &mut seen.sequences[seq_idx];
                match what {
                    For::Moves => {
                        if let Some(world) = &mut seen_seq.world {
                            if let Some(phys) = &mut world.physics {
                                for dom in &mut phys.domains {
                                    match dom {
                                        gauge_model::world::PhysicsDomainSpec::VisualMesh {
                                            id: did,
                                            props,
                                            ..
                                        } if did == id => {
                                            props.get_or_insert_with(Default::default).enabled =
                                                Some(false);
                                        }
                                        gauge_model::world::PhysicsDomainSpec::VisualText {
                                            id: did,
                                            enabled,
                                            ..
                                        } if did == id => *enabled = false,
                                        _ => {}
                                    }
                                }
                                for src in &mut phys.media_sources {
                                    if src.id == *id {
                                        src.enabled = false;
                                    }
                                }
                            }
                            if let Some(out) = &mut world.output {
                                for ov in &mut out.overlays {
                                    if ov.id == *id {
                                        ov.enabled = false;
                                    }
                                }
                            }
                        }
                    }
                    For::Matte => {
                        for other in seen_seq
                            .tracks
                            .iter_mut()
                            .flat_map(|track| &mut track.clips)
                        {
                            other.enabled = false;
                        }
                        if let Some(world) = &mut seen_seq.world {
                            if let Some(phys) = &mut world.physics {
                                for dom in &mut phys.domains {
                                    match dom {
                                        gauge_model::world::PhysicsDomainSpec::VisualMesh {
                                            id: did,
                                            props,
                                            ..
                                        } if did != id => {
                                            props.get_or_insert_with(Default::default).enabled =
                                                Some(false);
                                        }
                                        gauge_model::world::PhysicsDomainSpec::VisualText {
                                            id: did,
                                            enabled,
                                            ..
                                        } if did != id => *enabled = false,
                                        _ => {}
                                    }
                                }
                                for src in &mut phys.media_sources {
                                    if src.id != *id {
                                        src.enabled = false;
                                    }
                                }
                            }
                            if let Some(out) = &mut world.output {
                                for ov in &mut out.overlays {
                                    if ov.id == *id {
                                        ov.masks.retain(|mask| mask.name.as_str() != MASK);
                                    } else {
                                        ov.enabled = false;
                                    }
                                }
                            }
                        }
                    }
                }
                match kind {
                    WorldTargetKind::Overlay => {
                        let ov = sequence
                            .world
                            .as_ref()
                            .and_then(|w| w.output.as_ref())
                            .and_then(|o| o.overlays.iter().find(|ov| ov.id == *id));
                        let start = ov.map_or(0, |o| o.start_flicks);
                        let dur =
                            ov.map_or_else(|| sequence.duration().flicks(), |o| o.duration_flicks);
                        (start.div_euclid(frame), dur.div_euclid(frame).max(1))
                    }
                    WorldTargetKind::MediaSource => {
                        let src = sequence
                            .world
                            .as_ref()
                            .and_then(|w| w.physics.as_ref())
                            .and_then(|p| p.media_sources.iter().find(|m| m.id == *id));
                        let start = src.map_or(0, |m| m.start_flicks);
                        let dur = src
                            .and_then(|m| m.duration_flicks)
                            .unwrap_or_else(|| sequence.duration().flicks());
                        (start.div_euclid(frame), dur.div_euclid(frame).max(1))
                    }
                    WorldTargetKind::VisualMesh | WorldTargetKind::VisualText => {
                        (0, sequence.duration().flicks().div_euclid(frame).max(1))
                    }
                }
            }
        };
        if count > MOST_FRAMES {
            return Err(format!(
                "`{clip}` runs for {count} frames, and at most {MOST_FRAMES} are followed at a time: cut it where the shot ends"
            ).into());
        }
        let drawer = gauge_engine::render::still::drawer_with_catalog(
            &seen,
            catalog,
            Some(sequence.id.as_str()),
        )
        .map_err(ShotError::from)?;
        Ok(Self {
            drawer,
            target,
            first,
            count: count as usize,
            scale: (WIDTH / f64::from(sequence.width.max(1))).min(1.0),
            rate,
            drawing,
            stopped: Cell::new(false),
        })
    }

    /// Frame `index` of the clip, whatever `drawing` says.
    fn draw(&self, index: usize) -> Frame {
        self.drawer
            .frame(self.rate.time_of(self.first + index as i64), self.scale)
    }

    /// Frame `index` of the clip; none once `drawing` lets no frame begin.
    fn frame(&self, index: usize) -> Option<Frame> {
        let Some(_drawing) = (self.drawing)() else {
            self.stopped.set(true);
            return None;
        };
        Some(self.draw(index))
    }

    /// The frames as a follower reads them. It takes one it is not given for where the clip is
    /// lost, so what it followed is looked at only while nothing [`Self::stopped`] it.
    fn read(&self) -> impl FnMut(usize) -> Option<(usize, usize, Vec<u8>)> + '_ {
        |index| {
            let frame = self.frame(index)?;
            Some((frame.width as usize, frame.height as usize, frame.rgba))
        }
    }

    fn stopped(&self) -> bool {
        self.stopped.get()
    }

    fn width(&self, project: &Project) -> f64 {
        f64::from(project.sequences[self.target.sequence_index()].width.max(1)) * self.scale
    }
}

/// The picture a person points at for `what`: the sequence of `clip` on the clip's first frame,
/// as it is followed. It is one frame, drawn before this returns: whoever keeps frames from
/// being drawn does so around the call.
pub fn picture(project: &Project, clip: &str, what: For) -> Result<Frame, ShotError> {
    picture_with_catalog(project, gauge_model::Catalog::bundled(), clip, what)
}

/// [`picture`] using an explicit project-scoped `catalog`.
pub fn picture_with_catalog(
    project: &Project,
    catalog: &gauge_model::Catalog,
    clip: &str,
    what: For,
) -> Result<Frame, ShotError> {
    Ok(Seen::of(project, catalog, clip, what, &|| Some(()))?.draw(0))
}

fn within(points: &[[f64; 2]]) -> Result<(), ShotError> {
    if points
        .iter()
        .flatten()
        .all(|value| (0.0..=1.0).contains(value))
    {
        Ok(())
    } else {
        Err("a point runs 0 to 1 across the frame and down it".into())
    }
}

/// Have `clip` follow the point of its sequence's picture that is at `point` on the clip's first
/// frame, 0 to 1 across the frame and down it, for as long as the clip runs: its `x` and `y`,
/// keyed. What reads where the clip goes (`moves=<clip>`) then reads where that point went.
///
/// A clip is followed through as many as [`MOST_FRAMES`] frames, each drawn in this process,
/// so whoever asks says when one may be: `drawing` is asked before each frame, and what it
/// gives is held until the frame is drawn. Once it gives nothing no more of them are drawn and
/// there is nothing read (`None`): a clip followed part of its way is no answer.
pub fn moves<G>(
    project: &Project,
    clip: &str,
    point: [f64; 2],
    drawing: impl Fn() -> Option<G>,
) -> Result<Option<Read>, ShotError> {
    moves_with_catalog(
        project,
        gauge_model::Catalog::bundled(),
        clip,
        point,
        drawing,
    )
}

/// [`moves`] using an explicit project-scoped `catalog`.
pub fn moves_with_catalog<G>(
    project: &Project,
    catalog: &gauge_model::Catalog,
    clip: &str,
    point: [f64; 2],
    drawing: impl Fn() -> Option<G>,
) -> Result<Option<Read>, ShotError> {
    within(&[point])?;
    let seen = Seen::of(project, catalog, clip, For::Moves, &drawing)?;
    let mut followed = gauge_track::follow(seen.count, point, seen.read());
    if seen.stopped() {
        return Ok(None);
    }
    let mut as_a_thing = false;
    // A point is followed by the detail around it, and a thing of one colour, a ball, has none:
    // where the point cannot be followed at all, the thing it is on is cut out and followed by
    // its middle. A point that was followed and then lost is kept as far as it went: what is
    // cut out there is as likely the wall behind it.
    if followed.points.len() < 2 {
        let cut = gauge_track::follow_object(
            seen.count,
            &Hints {
                inside: vec![point],
                ..Hints::default()
            },
            seen.read(),
        );
        if seen.stopped() {
            return Ok(None);
        }
        // A floor or a wall is cut out as readily as a ball, and its middle is no place of
        // anything: only what is small in the frame is a thing that goes somewhere.
        if cut.areas.iter().all(|area| *area <= MOST_OF_FRAME) {
            followed = middles(&cut);
            as_a_thing = true;
        }
    }
    if followed.points.len() < 2 {
        return Err(format!(
            "nothing to follow at {:.3}, {:.3} on the first frame of `{clip}`: point at something with detail, such as a corner or a mark, or at a thing that stands out from what is behind it",
            point[0], point[1]
        ).into());
    }
    let (kept, x, y) = point_keys(&followed, 0, seen.width(project));
    Ok(Some(Read {
        script: format!("set {clip} x={x} y={y}"),
        frames: followed.points.len(),
        keyframes: kept.len(),
        lost_at: followed.lost_at,
        as_a_thing,
    }))
}

/// A followed object as a followed point: the middle of the box around it on each frame, up to
/// the frame it is somewhere else altogether on. What is cut out by colour can let go of a thing
/// and take up another of its colour, and a thing does not go further in a frame than it is
/// wide and tall together.
fn middles(object: &FollowedObject) -> Followed {
    let mut followed = Followed {
        points: Vec::new(),
        lost_at: object.lost_at,
    };
    let mut before: Option<([f64; 2], f64)> = None;
    for (index, outline) in object.outlines.iter().enumerate() {
        let over = |axis: usize| {
            outline
                .iter()
                .map(|corner| corner[axis])
                .fold((f64::MAX, f64::MIN), |(low, high), value| {
                    (low.min(value), high.max(value))
                })
        };
        let ((left, right), (top, bottom)) = (over(0), over(1));
        let middle = [(left + right) / 2.0, (top + bottom) / 2.0];
        let reach = (right - left) + (bottom - top);
        let jumped = before.is_some_and(|(was, reached)| {
            (middle[0] - was[0]).hypot(middle[1] - was[1]) > reached.max(reach)
        });
        if outline.is_empty() || jumped {
            followed.lost_at = Some(index);
            break;
        }
        before = Some((middle, reach));
        followed.points.push(gauge_track::Point {
            x: middle[0],
            y: middle[1],
            confidence: 1.0,
        });
    }
    followed
}

/// Cut out of `clip` the thing its sequence's picture shows at `inside` on the clip's first
/// frame, and not at `outside`, as a mask that holds to it for as long as the clip runs. What
/// draws the clip's matte (`render … matte=<clip>`) then draws that thing in white. It goes by
/// colour and edges; an agent can pick a trained model with `look`. Its frames are drawn while
/// `drawing` lets them begin, as those of [`moves`] are, and nothing is read once it does not.
pub fn matte<G>(
    project: &Project,
    clip: &str,
    inside: &[[f64; 2]],
    outside: &[[f64; 2]],
    drawing: impl Fn() -> Option<G>,
) -> Result<Option<Read>, ShotError> {
    matte_with_catalog(
        project,
        gauge_model::Catalog::bundled(),
        clip,
        inside,
        outside,
        drawing,
    )
}

/// [`matte`] using an explicit project-scoped `catalog`.
pub fn matte_with_catalog<G>(
    project: &Project,
    catalog: &gauge_model::Catalog,
    clip: &str,
    inside: &[[f64; 2]],
    outside: &[[f64; 2]],
    drawing: impl Fn() -> Option<G>,
) -> Result<Option<Read>, ShotError> {
    if inside.is_empty() {
        return Err("point at what to cut out: at least one point on it".into());
    }
    within(inside)?;
    within(outside)?;
    let seen = Seen::of(project, catalog, clip, For::Matte, &drawing)?;
    let hints = Hints {
        inside: inside.to_vec(),
        outside: outside.to_vec(),
        bbox: None,
    };
    let followed = gauge_track::follow_object(seen.count, &hints, seen.read());
    if seen.stopped() {
        return Ok(None);
    }
    if followed.outlines.is_empty() {
        return Err(format!(
            "nothing was cut out at those points on the first frame of `{clip}`: point at the thing itself, and off it at what is taken for it"
        ).into());
    }
    let cut = outline(
        &followed,
        0,
        seen.width(project),
        picture_width(project, &seen.target),
    );
    // The mask it has from a cut before is set anew; any other mask stays.
    let has_mask = match &seen.target {
        Target::Legacy(at) => project
            .clip_at(*at)
            .masks
            .iter()
            .any(|mask| mask.name.as_str() == MASK),
        Target::World {
            sequence,
            id,
            kind: WorldTargetKind::Overlay,
        } => project.sequences[*sequence]
            .world
            .as_ref()
            .and_then(|w| w.output.as_ref())
            .and_then(|o| o.overlays.iter().find(|ov| ov.id == *id))
            .is_some_and(|ov| ov.masks.iter().any(|mask| mask.name.as_str() == MASK)),
        Target::World { .. } => false,
    };
    let verb = if has_mask { "set" } else { "add" };
    Ok(Some(Read {
        script: format!("mask {clip} {verb} {MASK} points={}", cut.points),
        frames: cut.followed.outlines.len(),
        keyframes: cut.kept.len(),
        lost_at: cut.followed.lost_at,
        as_a_thing: false,
    }))
}

/// Where a clip in depth is put, by its own numbers, for the corners of its picture to land on a
/// followed surface: its middle across and down the frame, turned in the frame and in depth,
/// slanted along its width, and scaled across and down, at `z=0` before a camera left where it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InDepth {
    /// In frame widths and heights from the frame's middle, as `x` and `y` are.
    pub x: f64,
    pub y: f64,
    /// In degrees, as `rotation`, `rotate_x`, and `rotate_y` are.
    pub rotation: f64,
    pub rotate_x: f64,
    pub rotate_y: f64,
    /// In degrees, as `skew` is with `skew_axis=0`.
    pub skew: f64,
    pub scale_x: f64,
    pub scale_y: f64,
}

/// [`InDepth`] for a picture that fills `picture` pixels of a frame of `frame` pixels, fitted to
/// it, for its upper left, upper right, lower right, and lower left corners to land on `quad`'s, in
/// shares of the frame. A plane seen by a camera puts any four corners somewhere, so the distance
/// of one is not in them: its middle is at `z=0`, where a picture is its own size, and how large it
/// is says the rest. Four corners need not be a rectangle's seen in depth, and a slant along the
/// picture makes up the difference. None for corners no plane puts there, as three in a line are.
pub fn in_depth(quad: [[f64; 2]; 4], picture: (f64, f64), frame: (f64, f64)) -> Option<InDepth> {
    let (wide, high) = frame;
    let fov = gauge_model::Catalog::builtin()
        .fx("camera")
        .and_then(|camera| camera.find("fov"))
        .and_then(|fov| fov.default.as_number())
        .unwrap_or(40.0);
    // How far the camera is from what is at `z=0`, in pixels of the frame.
    let distance = high / 2.0 / (fov.to_radians() / 2.0).tan();
    let (across, down) = (picture.0 / 2.0, picture.1 / 2.0);
    let corners = [
        [-across, -down],
        [across, -down],
        [across, down],
        [-across, down],
    ];
    // The plane's picture to the frame, from the frame's middle: the 3 × 3 map that takes each corner
    // where it lands, its last number 1.
    let mut rows = [[0.0; 9]; 8];
    for (index, ([u, v], [qx, qy])) in corners.iter().zip(quad).enumerate() {
        let (x, y) = ((qx - 0.5) * wide, (qy - 0.5) * high);
        rows[2 * index] = [*u, *v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x, x];
        rows[2 * index + 1] = [0.0, 0.0, 0.0, *u, *v, 1.0, -u * y, -v * y, y];
    }
    let [a, b, c, d, e, f, g, h] = solved(rows)?;
    // Its columns, once the camera's distance is taken out of them: where a pixel across and a pixel
    // down the picture go in the world, and where its middle is from the camera.
    let first = [a, d, g * distance];
    let second = [b, e, h * distance];
    let facing = unit(crossed(first, second))?;
    // Turned in depth as `rotate_x` then `rotate_y` turn a clip to face that way.
    let pitch = (-facing[1]).atan2(facing[0].hypot(facing[2]));
    let yaw = facing[0].atan2(facing[2]);
    // The picture's own ways across and down, so turned, and the two columns in their terms: the
    // flat placing that the turn takes into depth.
    let turned = |way: [f64; 3]| gauge_geom::place::turned(way, pitch, yaw);
    let (right, below) = (turned([1.0, 0.0, 0.0]), turned([0.0, 1.0, 0.0]));
    let flat = |column: [f64; 3]| [dotted(column, right), dotted(column, below)];
    let (first, second) = (flat(first), flat(second));
    // Turned in the frame, then slanted and scaled: the first column is the width turned, and the
    // second, turned back, is what the slant leans over and the height.
    let roll = first[1].atan2(first[0]);
    let scale_x = first[0].hypot(first[1]);
    let (sin, cos) = roll.sin_cos();
    let (lean, scale_y) = (
        second[0] * cos + second[1] * sin,
        -second[0] * sin + second[1] * cos,
    );
    if !(scale_x > 1e-9 && scale_y > 1e-9) {
        return None;
    }
    let skew = (lean / scale_y).atan().to_degrees();
    if skew.abs() > 85.0 {
        return None;
    }
    Some(InDepth {
        x: c / wide,
        y: f / high,
        rotation: roll.to_degrees(),
        rotate_x: pitch.to_degrees(),
        rotate_y: yaw.to_degrees(),
        skew,
        scale_x,
        scale_y,
    })
}

/// The line that puts `clip` in depth on a followed surface, keyframed at the frames kept of
/// `quads`, frame `index` of what was followed written as frame `index + offset` of the clip; none
/// where no plane puts a frame's corners where they were followed. Its turns go the short way from
/// each keyframe to the next.
pub fn depth_script(
    clip: &str,
    quads: &[[[f64; 2]; 4]],
    kept: &[usize],
    offset: i64,
    picture: (f64, f64),
    frame: (f64, f64),
) -> Option<String> {
    let placed: Vec<(i64, InDepth)> = kept
        .iter()
        .map(|index| {
            Some((
                *index as i64 + offset,
                in_depth(quads[*index], picture, frame)?,
            ))
        })
        .collect::<Option<_>>()?;
    let rounded = |value: f64, places: i32| {
        let by = 10f64.powi(places);
        (value * by).round() / by
    };
    let keys = |name: &str, of: &dyn Fn(&InDepth) -> f64, turn: bool, places: i32| {
        let mut before: Option<f64> = None;
        let words: Vec<String> = placed
            .iter()
            .map(|(at, depth)| {
                let mut value = of(depth);
                if let (true, Some(before)) = (turn, before) {
                    value -= 360.0 * ((value - before) / 360.0).round();
                }
                before = Some(value);
                format!("{at}f:{}", rounded(value, places))
            })
            .collect();
        format!("{name}={{{}}}", words.join(" "))
    };
    Some(format!(
        "set {clip} three_d=true z=0 scale=1 anchor_x=0 anchor_y=0 skew_axis=0 {} {} {} {} {} {} {} {}",
        keys("x", &|depth| depth.x, false, 5),
        keys("y", &|depth| depth.y, false, 5),
        keys("rotation", &|depth| depth.rotation, true, 3),
        keys("rotate_x", &|depth| depth.rotate_x, true, 3),
        keys("rotate_y", &|depth| depth.rotate_y, true, 3),
        keys("skew", &|depth| depth.skew, false, 3),
        keys("scale_x", &|depth| depth.scale_x, false, 5),
        keys("scale_y", &|depth| depth.scale_y, false, 5),
    ))
}

/// The eight numbers that meet eight equations, each a row of their factors and what it comes
/// to; none where they do not say them.
fn solved(mut rows: [[f64; 9]; 8]) -> Option<[f64; 8]> {
    for column in 0..8 {
        let pivot =
            (column..8).max_by(|a, b| rows[*a][column].abs().total_cmp(&rows[*b][column].abs()))?;
        if rows[pivot][column].abs() < 1e-12 {
            return None;
        }
        rows.swap(column, pivot);
        for row in 0..8 {
            if row != column {
                let by = rows[row][column] / rows[column][column];
                for at in column..9 {
                    rows[row][at] -= by * rows[column][at];
                }
            }
        }
    }
    Some(std::array::from_fn(|row| rows[row][8] / rows[row][row]))
}

fn dotted(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn scaled(a: [f64; 3], by: f64) -> [f64; 3] {
    a.map(|value| value * by)
}

fn unit(a: [f64; 3]) -> Option<[f64; 3]> {
    let long = length(a);
    (long > 1e-12).then(|| scaled(a, 1.0 / long))
}

fn crossed(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
