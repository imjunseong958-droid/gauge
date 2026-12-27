//! The project model.
//!
//! Times are offsets on exact `Flicks`. Timecode (`Media::start`, `Sequence::start`) is added
//! only when presenting or reading text. Every visual, acoustic, and physical entity lives in
//! Layer-P [`World::physics`] and every editorial cut, kernel op, or overlay lives in Layer-E
//! [`World::output`].

use crate::catalog::{Catalog, Domain};
use crate::id::{Id, IdGen};
use crate::time::{Rate, Time};
use crate::value::{Interp, Param};
use crate::world::World;
use gauge_color::ColorSpace;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub type Params = BTreeMap<String, Param>;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Project {
    pub name: String,
    pub media: Vec<Media>,
    pub sequences: Vec<Sequence>,
    /// Ids that named something which no longer exists. They are never
    /// allocated or claimed again, so a stale reference cannot silently
    /// address a different item.
    pub retired: BTreeSet<Id>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Media {
    pub id: Id,
    pub path: String,
    /// Picture rate, or the timecode rate of audio-only media.
    pub rate: Rate,
    pub drop_frame: bool,
    /// Timecode of the first frame.
    pub start: Time,
    pub duration: Time,
    pub video: Option<VideoInfo>,
    pub audio: Option<AudioInfo>,
    pub reel: Option<String>,
    /// The recipe file its steps were written in before the document held them
    /// (`recipe="shots/open.gaugerecipe"`, named from the project's folder). Nothing
    /// is made from it: `gauge carry`, or an agent's `edit` with `carry`, reads it
    /// once to write those steps under the media's line, and takes `recipe=` off.
    /// A media that names one has no `steps`: validation refuses the two together.
    pub recipe: Option<String>,
    /// How its file is made, where Gauge or a model makes it: the steps written
    /// under its line, in the order they run ([`crate::making`]). A media
    /// that is footage has none.
    pub steps: Vec<crate::making::Step>,
    /// Another recording of what this one recorded, and where this one begins in it: a camera
    /// and a recorder beside it, or the cameras of a multicam.
    pub sync: Option<Synced>,
}

/// That a media is a recording of the same thing as another, and how the two line up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Synced {
    /// The other recording.
    pub with: Id,
    /// How far into the other this one begins; negative where this one began first.
    pub at: Time,
}

impl Media {
    pub fn supports(&self, domain: Domain) -> bool {
        match domain {
            Domain::Video => self.video.is_some(),
            Domain::Audio => self.audio.is_some(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    /// The picture carries transparency, which compositing keeps.
    pub alpha: bool,
    /// Bits per component the file holds.
    pub bits: u8,
    /// How its code values become light. Log footage rarely says so itself.
    pub color: ColorSpace,
}

impl Default for VideoInfo {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            alpha: false,
            bits: 8,
            color: ColorSpace::Rec709,
        }
    }
}

impl VideoInfo {
    /// Whether its code values mean something other than what 8-bit sRGB pictures mean, so that
    /// showing them as they are would be wrong: HDR, log, and wide gamut.
    pub fn needs_converting(&self) -> bool {
        !matches!(self.color, ColorSpace::Rec709 | ColorSpace::Srgb)
    }

    /// Whether drawing it should keep more than 8 bits of it.
    pub fn is_deep(&self) -> bool {
        self.bits > 8 || self.needs_converting()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioInfo {
    pub channels: u16,
    pub sample_rate: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sequence {
    pub id: Id,
    pub name: String,
    pub rate: Rate,
    pub drop_frame: bool,
    pub width: u32,
    pub height: u32,
    pub sample_rate: u32,
    /// What it is finished in: Rec.709, or an HDR signal.
    pub color: ColorSpace,
    /// Timecode of the first frame, conventionally 01:00:00:00.
    pub start: Time,
    /// How many metres a frame height of its world is ([`Sequence::metres_per_frame_height`]);
    /// none for a sequence that does not say.
    pub metres: Option<f64>,
    /// The sequence's 4D physical world (Layer-P) and thin functional output graph (Layer-E)
    /// ([`crate::world`]); none for an empty sequence.
    pub world: Option<World>,
    /// Optional non-monotone stratified observer-to-world time warp (bullet-time freeze, rewind,
    /// or piecewise speed ramp) authored directly on the sequence.
    pub warp: Option<crate::TimeWarp>,
}

impl Sequence {
    /// How many metres a frame height of its world is: what it says, and 1 where it says
    /// nothing.
    pub fn metres_per_frame_height(&self) -> f64 {
        self.metres.unwrap_or(1.0)
    }

    /// Whether a guide of only what a model films has anything of it to draw: an enabled
    /// Layer-P `VisualMesh` marked `filmed=true` (or a domain/media source tagged `filmed=true`
    /// via annotation).
    pub fn draws_filmed(&self) -> bool {
        let Some(phys) = self.world.as_ref().and_then(|w| w.physics.as_deref()) else {
            return false;
        };
        let tagged_filmed = |id: &str| {
            phys.annotations
                .iter()
                .any(|a| a.domain == id && a.tags.get("filmed").is_some_and(|v| v == "true"))
        };
        phys.domains.iter().any(|d| match d {
            crate::world::PhysicsDomainSpec::VisualMesh { id, props, .. } => {
                let enabled = props.as_deref().and_then(|p| p.enabled).unwrap_or(true);
                let filmed =
                    props.as_deref().and_then(|p| p.filmed).unwrap_or(false) || tagged_filmed(id);
                enabled && filmed
            }
            crate::world::PhysicsDomainSpec::VisualText { id, enabled, .. } => {
                *enabled && tagged_filmed(id)
            }
            _ => false,
        }) || phys
            .media_sources
            .iter()
            .any(|ms| ms.enabled && tagged_filmed(&ms.id))
    }

    /// The sequence as a guide of only what a model films is drawn from (`only=filmed`):
    /// without the domains such a guide leaves out, except parents needed to place kept domains.
    /// What changes in what is left out changes nothing of the guide.
    pub fn only_filmed(&self) -> Self {
        let mut sequence = self.clone();
        if let Some(world) = sequence.world.as_mut() {
            if let Some(phys) = world.physics.as_deref_mut() {
                use crate::world::PhysicsDomainSpec as D;
                let tagged_filmed: std::collections::HashSet<String> = phys
                    .annotations
                    .iter()
                    .filter(|a| a.tags.get("filmed").is_some_and(|v| v == "true"))
                    .map(|a| a.domain.clone())
                    .collect();
                let mut parent_map: std::collections::HashMap<String, String> =
                    std::collections::HashMap::new();
                let mut filmed_ids: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                for d in &phys.domains {
                    match d {
                        D::VisualMesh { id, props, .. } => {
                            if let Some(p) = props.as_deref().and_then(|p| p.parent.as_ref()) {
                                parent_map.insert(id.clone(), p.clone());
                            }
                            if props.as_deref().and_then(|p| p.filmed).unwrap_or(false)
                                || tagged_filmed.contains(id)
                            {
                                filmed_ids.insert(id.clone());
                            }
                        }
                        D::VisualText { id, parent, .. } => {
                            if let Some(p) = parent {
                                parent_map.insert(id.clone(), p.clone());
                            }
                            if tagged_filmed.contains(id) {
                                filmed_ids.insert(id.clone());
                            }
                        }
                        _ => {}
                    }
                }
                let mut keep_parents: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                for id in &filmed_ids {
                    let mut cur = parent_map.get(id);
                    let mut seen = 0usize;
                    while let Some(p) = cur {
                        if seen >= 16 || !keep_parents.insert(p.clone()) {
                            break;
                        }
                        seen += 1;
                        cur = parent_map.get(p);
                    }
                }
                phys.domains.retain_mut(|d| match d {
                    D::VisualMesh { id, props, .. } => {
                        if filmed_ids.contains(id) {
                            true
                        } else if keep_parents.contains(id) {
                            props.get_or_insert_with(Default::default).opacity = Some(0.0);
                            true
                        } else {
                            false
                        }
                    }
                    D::VisualText { id, opacity, .. } => {
                        if filmed_ids.contains(id) {
                            true
                        } else if keep_parents.contains(id) {
                            *opacity = 0.0;
                            true
                        } else {
                            false
                        }
                    }
                    _ => true,
                });
                phys.media_sources.retain(|ms| {
                    matches!(
                        ms.kind,
                        crate::world::MediaSourceKind::AudioBed
                            | crate::world::MediaSourceKind::AcousticTransducer
                    ) || tagged_filmed.contains(&ms.id)
                });
            }
            if let Some(graph) = world.output.as_deref_mut() {
                graph.overlays.clear();
            }
        }
        sequence
    }

    /// Total sequence duration from its Layer-P/E [`World`].
    pub fn duration(&self) -> Time {
        self.world
            .as_ref()
            .map(|w| Time::from_flicks(w.duration_flicks()))
            .unwrap_or(Time::ZERO)
    }
}

/// What footage shows when its frames do not fall on the sequence's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Retime {
    /// The frame showing at that moment.
    #[default]
    Frames,
    /// The two frames around it, cross-faded.
    Blend,
    /// The two frames around it, moved along the motion between them and cross-faded.
    Flow,
}

impl Retime {
    pub const fn id(self) -> &'static str {
        match self {
            Self::Frames => "frames",
            Self::Blend => "blend",
            Self::Flow => "flow",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        [Self::Frames, Self::Blend, Self::Flow]
            .into_iter()
            .find(|retime| retime.id() == id)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Effect {
    pub fx: Id,
    /// The effect's version, as documents name it (`blur.gaussian@1`).
    pub version: u32,
    pub enabled: bool,
    pub params: Params,
}

/// A mask on a picture or Layer-E overlay. It shows the picture inside its outline
/// (or, by its mode, outside it, or only where it overlaps the masks
/// before it), and effects can read its outline by name.
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    /// Unique among the owner's masks.
    pub name: Id,
    pub shape: MaskShape,
    pub mode: MaskMode,
    pub inverted: bool,
    /// Feather, opacity, and expansion (`Catalog::mask_props`); absent
    /// means default.
    pub params: Params,
}

impl Mask {
    pub fn new(name: Id, shape: MaskShape) -> Self {
        Self {
            name,
            shape,
            mode: MaskMode::Add,
            inverted: false,
            params: Params::new(),
        }
    }
}

/// A mask's outline, in fractions of the picture: 0, 0 is its top
/// left corner and 1, 1 its bottom right.
#[derive(Clone, Debug, PartialEq)]
pub enum MaskShape {
    /// Left, top, right, bottom.
    Rect([f64; 4]),
    /// Center x and y, then the radius across (a fraction of the width)
    /// and down (of the height).
    Ellipse([f64; 4]),
    /// Corners in order. An open outline cuts nothing; effects still read
    /// it as a path. `soft` says how many picture pixels wide the edge's fall-off is at each corner,
    /// over the mask's `feather`, going evenly from one to the next; empty is none.
    Polygon {
        points: Vec<[f64; 2]>,
        closed: bool,
        soft: Vec<f64>,
    },
    /// An outline that changes over time: outlines of one kind, with the same corners, at times
    /// relative to the start. Before the first and after the last the nearest one holds.
    Moving(Vec<OutlineKey>),
}

/// An outline at a time relative to the start, and how it moves toward the next.
#[derive(Clone, Debug, PartialEq)]
pub struct OutlineKey {
    pub at: Time,
    pub shape: MaskShape,
    pub interp: Interp,
}

impl MaskShape {
    /// The outline at time `at`.
    pub fn at(&self, at: Time) -> Cow<'_, Self> {
        let Self::Moving(keys) = self else {
            return Cow::Borrowed(self);
        };
        let next = keys.partition_point(|key| key.at <= at);
        match (next.checked_sub(1).map(|i| &keys[i]), keys.get(next)) {
            (None, Some(first)) => Cow::Borrowed(&first.shape),
            (Some(last), None) => Cow::Borrowed(&last.shape),
            (Some(left), Some(right)) => {
                let across = (at - left.at).flicks() as f64 / (right.at - left.at).flicks() as f64;
                let along = left.interp.curve(across);
                let mix = |a: f64, b: f64| a + (b - a) * along;
                Cow::Owned(match (&left.shape, &right.shape) {
                    (Self::Rect(a), Self::Rect(b)) => {
                        Self::Rect(std::array::from_fn(|i| mix(a[i], b[i])))
                    }
                    (Self::Ellipse(a), Self::Ellipse(b)) => {
                        Self::Ellipse(std::array::from_fn(|i| mix(a[i], b[i])))
                    }
                    (
                        Self::Polygon {
                            points: a,
                            closed,
                            soft: from,
                        },
                        Self::Polygon {
                            points: b,
                            soft: to,
                            ..
                        },
                    ) if a.len() == b.len() => {
                        let soft_at =
                            |soft: &[f64], corner: usize| soft.get(corner).copied().unwrap_or(0.0);
                        Self::Polygon {
                            points: a
                                .iter()
                                .zip(b)
                                .map(|(a, b)| [mix(a[0], b[0]), mix(a[1], b[1])])
                                .collect(),
                            closed: *closed,
                            soft: if from.is_empty() && to.is_empty() {
                                Vec::new()
                            } else {
                                (0..a.len())
                                    .map(|corner| mix(soft_at(from, corner), soft_at(to, corner)))
                                    .collect()
                            },
                        }
                    }
                    _ => left.shape.clone(),
                })
            }
            (None, None) => Cow::Owned(Self::Rect([0.0; 4])),
        }
    }

    /// Split a moving mask outline at `at`, inserting the evaluated outline at the
    /// cut on both sides (splitting cubic/named easings via De Casteljau just as `Param::split`).
    pub fn split(&self, at: Time) -> (Self, Self) {
        let Self::Moving(keys) = self else {
            return (self.clone(), self.clone());
        };
        let value = self.at(at).into_owned();
        let before = keys.iter().rev().find(|key| key.at <= at);
        let after = keys.iter().find(|key| key.at > at);
        let interp = before.map_or(Interp::Linear, |key| key.interp);
        let cut = match (before, after) {
            (Some(left), Some(right)) if left.at < at => {
                let span = (right.at - left.at).flicks() as f64;
                Some(interp.split((at - left.at).flicks() as f64 / span))
            }
            _ => None,
        };
        let boundary = |at, interp| OutlineKey {
            at,
            shape: value.clone(),
            interp,
        };
        let mut left: Vec<_> = keys.iter().filter(|key| key.at < at).cloned().collect();
        if let (Some((head, _)), Some(last)) = (cut, left.last_mut()) {
            last.interp = head;
        }
        left.push(boundary(at, interp));
        let tail_interp = cut.map_or(interp, |(_, tail)| tail);
        let mut right = vec![boundary(Time::ZERO, tail_interp)];
        right.extend(keys.iter().filter(|key| key.at > at).map(|key| OutlineKey {
            at: key.at - at,
            ..key.clone()
        }));
        (Self::Moving(left), Self::Moving(right))
    }

    /// Whether it encloses something: an open outline only gives effects a path.
    pub fn is_closed(&self) -> bool {
        match self {
            Self::Polygon { closed, .. } => *closed,
            Self::Rect(_) | Self::Ellipse(_) => true,
            Self::Moving(keys) => keys.first().is_none_or(|key| key.shape.is_closed()),
        }
    }

    /// What is wrong with it, for a document to be told.
    pub fn problem(&self) -> Option<&'static str> {
        let fine = |values: &[f64]| values.iter().all(|value| value.is_finite());
        match self {
            Self::Rect(r) if !fine(r) || r[2] <= r[0] || r[3] <= r[1] => {
                Some("a rectangle needs its right past its left and its bottom below its top")
            }
            Self::Ellipse(e) if !fine(e) || e[2] <= 0.0 || e[3] <= 0.0 => {
                Some("an ellipse needs radii above 0")
            }
            Self::Polygon { points, closed, .. }
                if !fine(points.as_flattened()) || points.len() < if *closed { 3 } else { 2 } =>
            {
                Some("an outline needs 3 corners, or 2 points when open")
            }
            Self::Polygon {
                closed: false,
                soft,
                ..
            } if !soft.is_empty() => Some("an open outline has no edge to soften"),
            Self::Polygon { points, soft, .. }
                if !soft.is_empty()
                    && (soft.len() != points.len()
                        || soft.iter().any(|soft| !(0.0..=10_000.0).contains(soft))) =>
            {
                Some("a corner's softness is 0 to 10000 pixels, on every corner")
            }
            Self::Moving(keys) => {
                if keys.windows(2).any(|pair| pair[0].at >= pair[1].at) {
                    return Some("an outline's keyframes need increasing times");
                }
                let same =
                    keys.windows(2)
                        .all(|pair| match (&pair[0].shape, &pair[1].shape) {
                            (Self::Rect(_), Self::Rect(_))
                            | (Self::Ellipse(_), Self::Ellipse(_)) => true,
                            (
                                Self::Polygon {
                                    points: a,
                                    closed: x,
                                    ..
                                },
                                Self::Polygon {
                                    points: b,
                                    closed: y,
                                    ..
                                },
                            ) => a.len() == b.len() && x == y,
                            _ => false,
                        });
                if !same {
                    return Some(
                        "an outline's keyframes need one kind of outline, with the same corners",
                    );
                }
                if keys.iter().any(|key| matches!(key.shape, Self::Moving(_))) {
                    return Some("an outline's keyframes hold outlines, not more keyframes");
                }
                keys.iter().find_map(|key| key.shape.problem()).or(keys
                    .is_empty()
                    .then_some("an outline's keyframes need at least one"))
            }
            _ => None,
        }
    }
}

/// How a mask combines with the masks before it, as After Effects'.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MaskMode {
    #[default]
    Add,
    Subtract,
    Intersect,
    Lighten,
    Darken,
    Difference,
    /// Cuts nothing; a path only effects read.
    None,
}

impl MaskMode {
    pub const ALL: [Self; 7] = [
        Self::Add,
        Self::Subtract,
        Self::Intersect,
        Self::Lighten,
        Self::Darken,
        Self::Difference,
        Self::None,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Subtract => "subtract",
            Self::Intersect => "intersect",
            Self::Lighten => "lighten",
            Self::Darken => "darken",
            Self::Difference => "difference",
            Self::None => "none",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.name() == text)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Align {
    #[default]
    Center,
    /// Begins at the cut.
    Start,
    /// Ends at the cut.
    End,
}

impl Align {
    pub const ALL: [Self; 3] = [Self::Center, Self::Start, Self::End];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Center => "center",
            Self::Start => "start",
            Self::End => "end",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|align| align.name() == text)
    }
}

impl Project {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    pub fn media(&self, id: &str) -> Option<&Media> {
        self.media.iter().find(|media| media.id == id)
    }

    /// Whether `with`, or a media it is lined up with in turn, is `media`: lining `media` up
    /// with it would go round.
    pub fn sync_comes_back(&self, media: &Id, with: &Id) -> bool {
        let mut on = Some(with);
        for _ in 0..=self.media.len() {
            let Some(id) = on else {
                return false;
            };
            if id == media {
                return true;
            }
            let next = self.media(id.as_str());
            on = next
                .and_then(|next| next.sync.as_ref())
                .map(|sync| &sync.with);
        }
        // Others go round among themselves, and never reach it.
        false
    }

    /// The recording a media is lined up with in the end, through each it names in turn, and
    /// how far into that one it begins: itself at 0 for a media that names none. Two media with
    /// one such recording are recordings of one thing, and a moment of the one is the moment of
    /// the other that is as far into it. None for an id that is no media's, or for media that
    /// name each other in a ring, which validation refuses.
    pub fn synced_to(&self, id: &str) -> Option<(&Id, Time)> {
        let mut media = self.media(id)?;
        let mut at = Time::ZERO;
        for _ in 0..self.media.len() {
            let Some(sync) = &media.sync else {
                return Some((&media.id, at));
            };
            at += sync.at;
            media = self.media(sync.with.as_str())?;
        }
        None
    }

    /// Make the paths a document keeps relative to its project absolute
    /// against `directory`: media files, recipe files, making-step files, and world assets.
    pub fn resolve_paths(&mut self, _catalog: &Catalog, directory: &Path) {
        let resolve = |path: &mut String| {
            if !path.is_empty() && Path::new(path.as_str()).is_relative() {
                *path = directory.join(path.as_str()).to_string_lossy().into_owned();
            }
        };
        for media in &mut self.media {
            resolve(&mut media.path);
            if let Some(recipe) = &mut media.recipe {
                resolve(recipe);
            }
            for step in &mut media.steps {
                step.rename(|named, path| {
                    if named == crate::making::Named::File
                        && !path.is_empty()
                        && Path::new(path).is_relative()
                    {
                        Some(directory.join(path).to_string_lossy().into_owned())
                    } else {
                        None
                    }
                });
            }
        }
        let mut resolve_world = |path: &mut String| {
            if !path.is_empty() && Path::new(path.as_str()).is_relative() {
                *path = directory.join(path.as_str()).to_string_lossy().into_owned();
            }
        };
        let media_ids: Vec<String> = self
            .media
            .iter()
            .map(|m| m.id.as_str().to_owned())
            .collect();
        for sequence in &mut self.sequences {
            if let Some(world) = &mut sequence.world {
                world.resolve_paths_skipping_media(&mut resolve_world, |id| {
                    media_ids.iter().any(|known| known == id)
                });
            }
        }
    }

    pub fn sequence(&self, id: &str) -> Option<&Sequence> {
        self.sequences.iter().find(|sequence| sequence.id == id)
    }

    pub fn sequence_index(&self, id: &str) -> Option<usize> {
        self.sequences.iter().position(|sequence| sequence.id == id)
    }

    /// Every id in the project-wide namespace.
    pub fn ids(&self) -> impl Iterator<Item = &Id> {
        let media = self.media.iter().map(|media| &media.id);
        let sequences = self.sequences.iter().map(|sequence| &sequence.id);
        media.chain(sequences)
    }

    /// An allocator that skips every live and retired id.
    pub fn id_gen(&self) -> IdGen {
        let mut ids = IdGen::new(self.ids());
        for id in &self.retired {
            ids.retire(id);
        }
        ids
    }

    /// Retire every id in `before` that this project no longer uses, and
    /// forget retirements of ids that are live again (as after an undo).
    pub fn retire_missing<'a>(&mut self, before: impl IntoIterator<Item = &'a Id>) {
        let live: std::collections::HashSet<Id> = self.ids().cloned().collect();
        for id in before {
            if !live.contains(id) {
                self.retired.insert(id.clone());
            }
        }
        self.retired.retain(|id| !live.contains(id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frames(n: i64) -> Time {
        Rate::FPS_24.time_of(n)
    }

    #[test]
    fn split_preserves_curved_mask_shape_across_repeated_cuts() {
        let shape = MaskShape::Moving(vec![
            OutlineKey {
                at: frames(0),
                shape: MaskShape::Rect([0.0, 0.0, 0.2, 0.2]),
                interp: Interp::parse("0.3,1.3,0.7,0.9").unwrap(),
            },
            OutlineKey {
                at: frames(56),
                shape: MaskShape::Rect([0.5, 0.5, 1.0, 1.0]),
                interp: Interp::Linear,
            },
        ]);
        let (_, mid) = shape.split(frames(35));
        let (_, tail) = mid.split(frames(16));
        let MaskShape::Rect(was) = shape.at(frames(55)).into_owned() else {
            unreachable!()
        };
        let MaskShape::Rect(is) = tail.at(frames(4)).into_owned() else {
            unreachable!()
        };
        for (a, b) in was.into_iter().zip(is) {
            assert!((a - b).abs() < 1e-3, "rect mismatch: {was:?} vs {is:?}");
        }
    }
}
