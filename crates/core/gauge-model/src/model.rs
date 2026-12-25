//! The project model.
//!
//! Times are offsets. A clip's `start` counts from the first frame of its
//! sequence, `source_in` from the first frame of its media, and a keyframe's
//! `at` from the first frame of its clip. Timecode (`Media::start`,
//! `Sequence::start`) is added only when presenting or reading text.

use crate::catalog::{Catalog, Domain, ParamType};
use crate::id::{Id, IdGen};
use crate::speed::Speed;
use crate::time::{Rate, Time};
use crate::time_map::TimeMap;
use crate::value::{Interp, Param, Value};
use crate::world::{EntityRole, World};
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
    /// Where sound tracks are mixed before the sequence's own mix.
    pub buses: Vec<Bus>,
    pub tracks: Vec<Track>,
    pub markers: Vec<Marker>,
    /// What the 4D world its clips are keeps beyond what they say ([`crate::world`]); none
    /// for a sequence that holds no world, or one whose clips say all of it.
    pub world: Option<World>,
    /// Optional non-monotone stratified observer-to-world time warp (bullet-time freeze, rewind,
    /// or piecewise speed ramp) authored directly on the sequence.
    pub warp: Option<crate::TimeWarp>,
    /// Optional musical tempo map (`beat -> Time` / `Flicks`) aligning MIDI clips and beat-synced
    /// automation onto the sequence's exact integer `Flicks` clock.
    pub tempo: Option<TempoSpec>,
}

/// One piecewise-constant tempo point on a musical [`TempoSpec`] (`beat >= 0`, `bpm > 0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TempoPoint {
    pub beat: f64,
    pub bpm: f64,
}

/// Musical tempo clock on a [`Sequence`], bridging quarter-note beats to exact `Flicks` (`Time`).
#[derive(Clone, Debug, PartialEq)]
pub struct TempoSpec {
    pub points: Vec<TempoPoint>,
}

impl Default for TempoSpec {
    fn default() -> Self {
        Self::constant(120.0)
    }
}

impl TempoSpec {
    pub fn constant(bpm: f64) -> Self {
        Self {
            points: vec![TempoPoint {
                beat: 0.0,
                bpm: if bpm.is_finite() && bpm > 0.0 {
                    bpm
                } else {
                    120.0
                },
            }],
        }
    }

    /// Sorted, deduplicated positive tempo points starting at beat 0.
    pub fn normalized(&self) -> Vec<TempoPoint> {
        let mut pts: Vec<TempoPoint> = self
            .points
            .iter()
            .copied()
            .filter(|p| p.beat.is_finite() && p.bpm.is_finite() && p.bpm > 0.0 && p.beat >= 0.0)
            .collect();
        pts.sort_by(|a, b| a.beat.total_cmp(&b.beat));
        let mut dedup: Vec<TempoPoint> = Vec::with_capacity(pts.len().max(1));
        for pt in pts {
            if let Some(last) = dedup.last_mut()
                && (last.beat - pt.beat).abs() <= 1e-12
            {
                last.bpm = pt.bpm;
                continue;
            }
            dedup.push(pt);
        }
        if dedup.is_empty() {
            dedup.push(TempoPoint {
                beat: 0.0,
                bpm: 120.0,
            });
        } else if dedup[0].beat > 0.0 {
            let first_bpm = dedup[0].bpm;
            dedup.insert(
                0,
                TempoPoint {
                    beat: 0.0,
                    bpm: first_bpm,
                },
            );
        }
        dedup
    }

    /// Convert a musical beat position into elapsed seconds from sequence start.
    pub fn beat_to_seconds(&self, beat: f64) -> f64 {
        if !beat.is_finite() || beat <= 0.0 {
            return 0.0;
        }
        let pts = self.normalized();
        let mut acc_sec = 0.0;
        for i in 0..pts.len() {
            let cur = pts[i];
            let next_beat = pts.get(i + 1).map_or(f64::INFINITY, |p| p.beat);
            if beat <= next_beat {
                acc_sec += (beat - cur.beat) * (60.0 / cur.bpm);
                return acc_sec;
            }
            acc_sec += (next_beat - cur.beat) * (60.0 / cur.bpm);
        }
        acc_sec
    }

    /// Convert a musical beat position into exact `Flicks` (`Time`).
    pub fn beat_to_time(&self, beat: f64) -> Time {
        Time::from_seconds(self.beat_to_seconds(beat)).unwrap_or(Time::ZERO)
    }

    /// Invert elapsed seconds back into musical quarter-note beats.
    pub fn seconds_to_beat(&self, seconds: f64) -> f64 {
        if !seconds.is_finite() || seconds <= 0.0 {
            return 0.0;
        }
        let pts = self.normalized();
        let mut acc_sec = 0.0;
        for i in 0..pts.len() {
            let cur = pts[i];
            if let Some(next) = pts.get(i + 1) {
                let seg_sec = (next.beat - cur.beat) * (60.0 / cur.bpm);
                if seconds <= acc_sec + seg_sec {
                    return cur.beat + (seconds - acc_sec) * (cur.bpm / 60.0);
                }
                acc_sec += seg_sec;
            } else {
                return cur.beat + (seconds - acc_sec) * (cur.bpm / 60.0);
            }
        }
        0.0
    }

    /// Invert a `Time` offset into musical quarter-note beats.
    pub fn time_to_beat(&self, time: Time) -> f64 {
        self.seconds_to_beat(time.seconds())
    }
}

/// Auxiliary send from a sound track or bus into another bus (parallel routing, e.g. reverb/delay).
#[derive(Clone, Debug, PartialEq)]
pub struct AudioSend {
    pub to: Id,
    /// Send level in dB (`-96..=24`), keyframed from the sequence's start.
    pub level: Param,
    /// When true, taps the source signal before its own gain/pan fader.
    pub pre_fader: bool,
}

impl AudioSend {
    pub fn new(to: Id, level_db: f64) -> Self {
        Self {
            to,
            level: Param::Static(Value::Number(level_db)),
            pre_fader: false,
        }
    }

    pub fn pre(to: Id, level_db: f64) -> Self {
        Self {
            to,
            level: Param::Static(Value::Number(level_db)),
            pre_fader: true,
        }
    }
}

/// Sound tracks mixed together, then through gain, pan, and effects of their own, on to another bus
/// or the sequence's mix.
#[derive(Clone, Debug, PartialEq)]
pub struct Bus {
    pub id: Id,
    pub name: Option<String>,
    /// The bus it feeds; `None` for the sequence's mix.
    pub to: Option<Id>,
    /// Parallel auxiliary sends into other buses.
    pub sends: Vec<AudioSend>,
    /// Gain and pan (`Catalog::props(Domain::Audio)`), keyframed from the sequence's start.
    pub params: Params,
    pub effects: Vec<Effect>,
}

impl Bus {
    pub fn new(id: Id) -> Self {
        Self {
            id,
            name: None,
            to: None,
            sends: Vec::new(),
            params: Params::new(),
            effects: Vec::new(),
        }
    }
}

impl Sequence {
    /// How many metres a frame height of its world is: what it says, and 1 where it says
    /// nothing.
    pub fn metres_per_frame_height(&self) -> f64 {
        self.metres.unwrap_or(1.0)
    }

    /// Whether every clip in this sequence is purely procedural (generators, captions,
    /// single-frame stills, or recursively procedural nested sequences), so transition handles
    /// can safely hold boundary frames without running out of finite media footage.
    pub fn is_procedural(&self, project: &Project) -> bool {
        fn check(seq: &Sequence, project: &Project, seen: &mut Vec<Id>) -> bool {
            if seen.contains(&seq.id) {
                return false;
            }
            seen.push(seq.id.clone());
            let mut has_any = false;
            for track in &seq.tracks {
                for clip in &track.clips {
                    has_any = true;
                    match &clip.content {
                        Content::Generator { .. } | Content::Caption { .. } => {}
                        Content::Media { media, .. } => {
                            let is_still = project.media(media.as_str()).is_some_and(|m| {
                                m.audio.is_none() && m.duration <= m.rate.time_of(1)
                            });
                            if !is_still {
                                seen.pop();
                                return false;
                            }
                        }
                        Content::Sequence { sequence, .. } => {
                            let Some(inner) = project.sequence(sequence.as_str()) else {
                                seen.pop();
                                return false;
                            };
                            if !check(inner, project, seen) {
                                seen.pop();
                                return false;
                            }
                        }
                    }
                }
            }
            seen.pop();
            has_any
        }
        check(self, project, &mut Vec::new())
    }

    /// The clips a guide of only what a model films leaves out (`only=filmed`): those of its
    /// picture tracks that show which draw and which no model films. A clip on a hidden
    /// track draws nothing itself, and stays for the light or the effect that reads it.
    fn left_out_of_filmed(&self) -> impl Iterator<Item = &Clip> {
        self.tracks
            .iter()
            .filter(|track| track.kind == TrackKind::Video && track.enabled)
            .flat_map(|track| &track.clips)
            .filter(|clip| clip.draws() && !clip.filmed())
    }

    /// Whether a guide of only what a model films has anything of it to draw: a clip of a
    /// picture track that shows which is on, draws, and which a model films.
    pub fn draws_filmed(&self) -> bool {
        self.tracks
            .iter()
            .filter(|track| track.kind == TrackKind::Video && track.enabled)
            .flat_map(|track| &track.clips)
            .any(|clip| clip.enabled && clip.draws() && clip.filmed())
    }

    /// The sequence as a guide of only what a model films is drawn from (`only=filmed`):
    /// without the clips such a guide leaves out, but for one a clip that stays moves with,
    /// which places it. What changes in a clip left out changes nothing of the guide.
    pub fn only_filmed(&self) -> Self {
        let mut out: std::collections::HashSet<&Id> =
            self.left_out_of_filmed().map(|clip| &clip.id).collect();
        // What stays may move with one left out, and that one with another.
        let parent_of = |id: &Id| {
            self.tracks
                .iter()
                .flat_map(|track| &track.clips)
                .find(|clip| clip.id == *id)
                .and_then(|clip| clip.parent.as_ref())
        };
        let stays: Vec<&Id> = self
            .tracks
            .iter()
            .flat_map(|track| &track.clips)
            .filter(|clip| !out.contains(&clip.id))
            .map(|clip| &clip.id)
            .collect();
        for id in stays {
            let mut next = parent_of(id);
            while let Some(parent) = next {
                if !out.remove(parent) {
                    break;
                }
                next = parent_of(parent);
            }
        }
        let out: std::collections::HashSet<Id> = out.into_iter().cloned().collect();
        let mut sequence = self.clone();
        for track in &mut sequence.tracks {
            track.clips.retain(|clip| !out.contains(&clip.id));
        }
        sequence
    }

    /// The end of the last clip on any track.
    pub fn duration(&self) -> Time {
        self.tracks
            .iter()
            .filter_map(|track| track.clips.last())
            .map(Clip::end)
            .max()
            .unwrap_or(Time::ZERO)
    }

    pub fn track(&self, id: &str) -> Option<&Track> {
        self.tracks.iter().find(|track| track.id == id)
    }

    pub fn bus(&self, id: &str) -> Option<&Bus> {
        self.buses.iter().find(|bus| bus.id == id)
    }

    /// Its buses in topological order — every bus before every bus it feeds via `to` or `sends`.
    /// Any buses participating in a cycle (which validation refuses) come last.
    pub fn buses_in_order(&self) -> Vec<&Bus> {
        let mut order: Vec<&Bus> = Vec::with_capacity(self.buses.len());
        let mut left: Vec<&Bus> = self.buses.iter().collect();
        while !left.is_empty() {
            let (ready, rest): (Vec<&Bus>, Vec<&Bus>) = left.iter().partition(|bus| {
                !left.iter().any(|other| {
                    other.to.as_ref() == Some(&bus.id) || other.sends.iter().any(|s| s.to == bus.id)
                })
            });
            if ready.is_empty() {
                order.extend(rest);
                break;
            }
            order.extend(ready);
            left = rest;
        }
        order
    }

    pub fn marker(&self, id: &str) -> Option<&Marker> {
        self.markers.iter().find(|marker| marker.id == id)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrackKind {
    Video,
    Audio,
    Subtitle,
}

impl TrackKind {
    pub const ALL: [Self; 3] = [Self::Video, Self::Audio, Self::Subtitle];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Subtitle => "subtitle",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == text)
    }

    pub const fn domain(self) -> Option<Domain> {
        match self {
            Self::Video => Some(Domain::Video),
            Self::Audio => Some(Domain::Audio),
            Self::Subtitle => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub id: Id,
    pub kind: TrackKind,
    pub name: Option<String>,
    pub enabled: bool,
    pub locked: bool,
    pub muted: bool,
    /// When true on any sound track in a sequence, only soloed sound tracks are heard.
    pub solo: bool,
    /// What the track carries, for grouping, stems, and the timeline's
    /// role colours: one of [`TRACK_ROLES`] or free text. `None` means the
    /// kind's default ([`Track::role_or_default`]).
    pub role: Option<String>,
    /// Ripple edits on other tracks move this track's clips too, keeping it
    /// in sync with them. Off, the track holds still unless the edit is on
    /// it. Absent from a document means on.
    pub sync_locked: bool,
    /// The bus a sound track feeds; `None` for the sequence's mix.
    pub bus: Option<Id>,
    /// Parallel auxiliary sends from a sound track into named buses.
    pub sends: Vec<AudioSend>,
    /// Track-level intrinsic audio properties (`gain`, `pan`), keyframed from sequence start.
    pub params: Params,
    /// Track-level insert audio effects applied to the sum of the track's clips before sends/bus.
    pub effects: Vec<Effect>,
    /// Ordered by start and never overlapping.
    pub clips: Vec<Clip>,
    pub transitions: Vec<Transition>,
}

/// The track roles every surface knows by name. A role may also be any
/// other word or phrase.
pub const TRACK_ROLES: [&str; 5] = ["video", "titles", "dialogue", "music", "effects"];

/// A role as a track keeps it: trimmed, a known role in its own spelling
/// whatever the case written, and `None` for nothing. `Err` for text that
/// is not one line.
pub fn track_role(text: &str) -> Result<Option<String>, &'static str> {
    let role = text.trim();
    if role.is_empty() {
        return Ok(None);
    }
    if role.chars().any(char::is_control) {
        return Err("a track role is one line of text");
    }
    Ok(Some(
        TRACK_ROLES
            .iter()
            .find(|known| known.eq_ignore_ascii_case(role))
            .map_or_else(|| role.to_owned(), |known| (*known).to_owned()),
    ))
}

impl Track {
    pub fn new(id: Id, kind: TrackKind) -> Self {
        Self {
            id,
            kind,
            name: None,
            enabled: true,
            locked: false,
            muted: false,
            solo: false,
            role: None,
            sync_locked: true,
            bus: None,
            sends: Vec::new(),
            params: Params::new(),
            effects: Vec::new(),
            clips: Vec::new(),
            transitions: Vec::new(),
        }
    }

    /// The track's role, or the one its kind implies: `video` for picture,
    /// `dialogue` for sound, and none for subtitles.
    pub fn role_or_default(&self) -> Option<&str> {
        self.role.as_deref().or(match self.kind {
            TrackKind::Video => Some("video"),
            TrackKind::Audio => Some("dialogue"),
            TrackKind::Subtitle => None,
        })
    }

    pub fn clip(&self, id: &str) -> Option<&Clip> {
        self.clips.iter().find(|clip| clip.id == id)
    }

    pub fn clip_index(&self, id: &str) -> Option<usize> {
        self.clips.iter().position(|clip| clip.id == id)
    }

    /// Whether `[from, to)` holds no clip other than those in `ignore`.
    pub fn is_free(&self, from: Time, to: Time, ignore: &[&Id]) -> bool {
        self.clips
            .iter()
            .filter(|clip| !ignore.contains(&&clip.id))
            .all(|clip| clip.end() <= from || clip.start >= to)
    }

    /// O(log C) equivalent of [`Self::is_free`] when `self.clips` is sorted and non-overlapping.
    pub(crate) fn is_free_sorted(&self, from: Time, to: Time, ignore: &[&Id]) -> bool {
        let start = self.clips.partition_point(|clip| clip.end() <= from);
        for clip in &self.clips[start..] {
            if clip.start >= to {
                break;
            }
            if !ignore.contains(&&clip.id) {
                return false;
            }
        }
        true
    }

    /// Insert keeping start order. The caller guarantees no overlap.
    pub fn insert_sorted(&mut self, clip: Clip) {
        let _ = self.insert_sorted_index(clip);
    }

    /// Insert keeping start order and return the inserted clip's index.
    pub(crate) fn insert_sorted_index(&mut self, clip: Clip) -> usize {
        if self
            .clips
            .last()
            .is_none_or(|last| last.start <= clip.start)
        {
            let index = self.clips.len();
            self.clips.push(clip);
            return index;
        }
        let index = self
            .clips
            .partition_point(|other| other.start <= clip.start);
        self.clips.insert(index, clip);
        index
    }

    pub fn transition(&self, id: &str) -> Option<&Transition> {
        self.transitions
            .iter()
            .find(|transition| transition.id == id)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub id: Id,
    pub start: Time,
    pub duration: Time,
    pub content: Content,
    pub enabled: bool,
    pub name: Option<String>,
    pub link: Option<Id>,
    /// The clip of the same sequence this one moves with: its position, scale, and rotation
    /// apply on top of this clip's own.
    pub parent: Option<Id>,
    /// The clip of the same sequence this one follows in time: it starts so long after that
    /// one starts (or before), which is how a document writes where it is
    /// (`at=c9.start+12f`), it moves when an edit moves that one, and a ripple edit neither
    /// cuts nor moves it for where it is itself. A title over a shot follows the shot, and
    /// music under a whole scene its first.
    pub follows: Option<Id>,
    /// What a clip of footage shows between the frames of its file.
    pub retime: Retime,
    /// On a clip of a nested sequence, the one track of it that shows or is heard, as a cut of a
    /// multicam sequence shows one camera.
    pub angle: Option<Id>,
    /// What it is to the 4D world it is in: a thing in front, or part of the background.
    pub role: EntityRole,
    /// Intrinsic properties from the catalog; absent means default.
    pub props: Params,
    /// Masks on a picture clip, combined in order.
    pub masks: Vec<Mask>,
    pub effects: Vec<Effect>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Content {
    Media {
        media: Id,
        source_in: Time,
        speed: Speed,
    },
    /// A nested sequence, as used for reels and compound clips.
    Sequence {
        sequence: Id,
        source_in: Time,
        speed: Speed,
    },
    Generator {
        fx: Id,
        /// The generator's version, as documents name it (`title@1`).
        version: u32,
        params: Params,
    },
    Caption {
        text: String,
    },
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

impl Clip {
    pub fn new(id: Id, content: Content, start: Time, duration: Time) -> Self {
        let role = EntityRole::unsaid(id.as_str(), &content);
        Self {
            id,
            start,
            duration,
            content,
            enabled: true,
            name: None,
            link: None,
            parent: None,
            follows: None,
            retime: Retime::default(),
            angle: None,
            role,
            props: Params::new(),
            masks: Vec::new(),
            effects: Vec::new(),
        }
    }

    pub fn mask(&self, name: &str) -> Option<&Mask> {
        self.masks.iter().find(|mask| mask.name == name)
    }

    pub fn end(&self) -> Time {
        self.start + self.duration
    }

    /// Whether it is in depth, as the compositor places it: it says `three_d=true`, or it
    /// is a mesh, which is in depth whether it says so or not.
    pub fn in_depth(&self) -> bool {
        matches!(
            self.props.get("three_d"),
            Some(Param::Static(Value::Bool(true)))
        ) || matches!(&self.content, Content::Generator { fx, .. } if fx.as_str() == "mesh")
    }

    /// Whether a model films it (`filmed=true`).
    pub fn filmed(&self) -> bool {
        matches!(
            self.props.get("filmed"),
            Some(Param::Static(Value::Bool(true)))
        )
    }

    /// What a model is told it is, over the part of a guide it shows in (`prompt="…"`):
    /// its own words, which a step's prompt says of the whole shot. None where it says none.
    pub fn prompt(&self) -> Option<&str> {
        match self.props.get("prompt") {
            Some(Param::Static(Value::Text(words))) if !words.trim().is_empty() => {
                Some(words.trim())
            }
            _ => None,
        }
    }

    /// Whether it draws a picture: not a null, a camera, a light, a signal, or an audio generator,
    /// which draw nothing, nor a caption, which its sequence burns in.
    pub fn draws(&self) -> bool {
        match &self.content {
            Content::Generator { fx, .. } => {
                !matches!(fx.as_str(), "null" | "camera" | "light" | crate::SIGNAL)
                    && !fx.as_str().starts_with("audio.")
            }
            Content::Caption { .. } => false,
            Content::Media { .. } | Content::Sequence { .. } => true,
        }
    }

    pub fn speed(&self) -> &Speed {
        match &self.content {
            Content::Media { speed, .. } | Content::Sequence { speed, .. } => speed,
            Content::Generator { .. } | Content::Caption { .. } => Speed::normal(),
        }
    }

    /// The clip's own time at `at` of its sequence, which its keyframes, masks and effects are
    /// read at: how long after its first frame, and negative before it.
    pub fn time_at(&self, at: Time) -> Time {
        at - self.start
    }

    /// The time of its sequence at the clip's own time `time`: the inverse of
    /// [`Clip::time_at`].
    pub fn sequence_time(&self, time: Time) -> Time {
        self.start + time
    }

    /// How the clip maps the time of its sequence onto its media or nested sequence. `None` for
    /// generators and captions, which play no source.
    pub fn time_map(&self) -> Option<TimeMap<'_>> {
        match &self.content {
            Content::Media {
                source_in, speed, ..
            }
            | Content::Sequence {
                source_in, speed, ..
            } => Some(TimeMap::new(self.start, self.duration, *source_in, speed)),
            Content::Generator { .. } | Content::Caption { .. } => None,
        }
    }

    /// The source interval `[in, out)` for media and nested-sequence clips.
    pub fn source_range(&self) -> Option<(Time, Time)> {
        Some(self.time_map()?.range())
    }

    /// Where on its sequence this clip plays `source`, a time on its media or
    /// nested sequence: past either edge, where it would play it. `None` for
    /// generators and captions.
    pub fn played_at(&self, source: Time) -> Option<Time> {
        Some(self.time_map()?.played_at(source))
    }

    /// What this clip plays at `time` on its sequence, a time on its media
    /// or nested sequence: past either edge, what it would play. The
    /// inverse of [`Clip::played_at`].
    pub fn source_at(&self, time: Time) -> Option<Time> {
        Some(self.time_map()?.source(time))
    }

    /// How long `handle` of unused source lasts before the clip's first frame, at the speed it
    /// would play there.
    pub fn time_before(&self, handle: Time) -> Time {
        -self.speed().time_for(-handle)
    }

    /// How long `handle` of unused source lasts after the clip's last frame, at the speed it would
    /// play there.
    pub fn time_after(&self, handle: Time) -> Time {
        let speed = self.speed();
        match speed.constant() {
            Some(ratio) => ratio.timeline_span(handle),
            None => speed.time_for(speed.played(self.duration) + handle) - self.duration,
        }
    }

    fn source_in_mut(&mut self) -> Option<&mut Time> {
        match &mut self.content {
            Content::Media { source_in, .. } | Content::Sequence { source_in, .. } => {
                Some(source_in)
            }
            Content::Generator { .. } | Content::Caption { .. } => None,
        }
    }

    /// Every parameter whose keyframes are relative to this clip.
    fn params_mut(&mut self) -> impl Iterator<Item = &mut Param> {
        let content = match &mut self.content {
            Content::Generator { params, .. } => Some(params.values_mut()),
            _ => None,
        };
        self.props
            .values_mut()
            .chain(self.effects.iter_mut().flat_map(|e| e.params.values_mut()))
            .chain(self.masks.iter_mut().flat_map(|m| m.params.values_mut()))
            .chain(content.into_iter().flatten())
    }

    /// Move the first frame by `delta`: positive removes material from the
    /// head, negative reveals it. Source and keyframes follow the content.
    pub fn move_head(&mut self, delta: Time) {
        let played = self.speed().played(delta);
        let reverse = self.speed().is_reverse();
        self.start += delta;
        self.duration -= delta;
        if !reverse && let Some(source_in) = self.source_in_mut() {
            *source_in += played;
        }
        if let Content::Media { speed, .. } | Content::Sequence { speed, .. } = &mut self.content {
            speed.shift(-delta);
        }
        for param in self.params_mut() {
            *param = param.shifted(-delta);
        }
        for mask in &mut self.masks {
            mask.shape.shift(-delta);
        }
    }

    /// Move the frame after the last by `delta`: positive reveals material,
    /// negative removes it.
    pub fn move_tail(&mut self, delta: Time) {
        let speed = self.speed();
        let reverse = speed.is_reverse();
        let played = speed.played(self.duration + delta) - speed.played(self.duration);
        self.duration += delta;
        if reverse && let Some(source_in) = self.source_in_mut() {
            *source_in -= played;
        }
    }

    /// Show source material `delta` of timeline later (slip).
    pub fn slip(&mut self, delta: Time) {
        let span = self.speed().played(delta);
        let reverse = self.speed().is_reverse();
        if let Some(source_in) = self.source_in_mut() {
            *source_in += if reverse { -span } else { span };
        }
    }

    /// Split at clip-relative `offset`. `self` keeps the head and the tail
    /// is returned with `id`, sharing nothing but the content reference.
    pub fn split_off(&mut self, offset: Time, id: Id) -> Clip {
        let mut tail = self.clone();
        tail.id = id;
        tail.move_head(offset);
        let split_params = |head: &mut Clip, tail: &mut Clip| {
            for (name, param) in head.props.iter_mut() {
                let (left, right) = param.split(offset);
                *param = left;
                tail.props.insert(name.clone(), right);
            }
            for (head_fx, tail_fx) in head.effects.iter_mut().zip(tail.effects.iter_mut()) {
                for (name, param) in head_fx.params.iter_mut() {
                    let (left, right) = param.split(offset);
                    *param = left;
                    tail_fx.params.insert(name.clone(), right);
                }
            }
            for (head_mask, tail_mask) in head.masks.iter_mut().zip(tail.masks.iter_mut()) {
                let (left_shape, right_shape) = head_mask.shape.split(offset);
                head_mask.shape = left_shape;
                tail_mask.shape = right_shape;
                for (name, param) in head_mask.params.iter_mut() {
                    let (left, right) = param.split(offset);
                    *param = left;
                    tail_mask.params.insert(name.clone(), right);
                }
            }
            if let (
                Content::Generator { params: head, .. },
                Content::Generator { params: tail, .. },
            ) = (&mut head.content, &mut tail.content)
            {
                for (name, param) in head.iter_mut() {
                    let (left, right) = param.split(offset);
                    *param = left;
                    tail.insert(name.clone(), right);
                }
            }
        };
        split_params(self, &mut tail);
        self.move_tail(-(self.duration - offset));
        tail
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

/// A mask on a clip's picture. It shows the picture inside its outline
/// (or, by its mode, outside it, or only where it overlaps the masks
/// before it), and effects can read its outline by name.
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    /// Unique among the clip's masks.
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

/// A mask's outline, in fractions of the clip's picture: 0, 0 is its top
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
    /// An outline that changes over the clip: outlines of one kind, with the same corners, at times
    /// relative to the clip's start. Before the first and after the last the nearest one holds.
    Moving(Vec<OutlineKey>),
}

/// An outline at a time relative to the start of its clip, and how it moves toward the next.
#[derive(Clone, Debug, PartialEq)]
pub struct OutlineKey {
    pub at: Time,
    pub shape: MaskShape,
    pub interp: Interp,
}

impl MaskShape {
    /// The outline at clip time `at`.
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
                        // A key that says nothing of it says 0.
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

    /// Split a moving mask outline at clip-relative `at`, inserting the evaluated outline at the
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

    /// Move its keyframes by `delta`, as when a clip's head is trimmed.
    fn shift(&mut self, delta: Time) {
        if let Self::Moving(keys) = self {
            for key in keys {
                key.at += delta;
            }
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

/// A transition across the cut between two adjacent clips on one track.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    pub id: Id,
    pub from: Id,
    pub to: Id,
    pub fx: Id,
    /// The transition's version, as documents name it (`dissolve@1`).
    pub version: u32,
    pub duration: Time,
    pub align: Align,
    pub params: Params,
}

impl Transition {
    /// Portions before and after the cut. Centered transitions with an odd
    /// frame count put the extra frame after the cut.
    pub fn split_at_cut(&self, rate: Rate) -> (Time, Time) {
        match self.align {
            Align::Start => (Time::ZERO, self.duration),
            Align::End => (self.duration, Time::ZERO),
            Align::Center => {
                let before = rate.time_of(rate.frames_floor(self.duration) / 2);
                (before, self.duration - before)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MarkerColor {
    Red,
    Orange,
    Yellow,
    Green,
    Cyan,
    Blue,
    Purple,
    Pink,
    White,
}

impl MarkerColor {
    pub const ALL: [Self; 9] = [
        Self::Red,
        Self::Orange,
        Self::Yellow,
        Self::Green,
        Self::Cyan,
        Self::Blue,
        Self::Purple,
        Self::Pink,
        Self::White,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Red => "red",
            Self::Orange => "orange",
            Self::Yellow => "yellow",
            Self::Green => "green",
            Self::Cyan => "cyan",
            Self::Blue => "blue",
            Self::Purple => "purple",
            Self::Pink => "pink",
            Self::White => "white",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|color| color.name() == text)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Marker {
    pub id: Id,
    pub at: Time,
    pub duration: Time,
    pub name: Option<String>,
    pub color: Option<MarkerColor>,
    pub note: Option<String>,
}

/// Where a clip lives: sequence, track, and clip indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClipAt {
    pub sequence: usize,
    pub track: usize,
    pub clip: usize,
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
    /// against `directory`: media files and the files clips' effects and generators read
    /// (`ParamType::File`).
    pub fn resolve_paths(&mut self, catalog: &Catalog, directory: &Path) {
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
        // A file a generator reads, as a mesh's.
        let generators = self
            .sequences
            .iter_mut()
            .flat_map(|sequence| sequence.tracks.iter_mut())
            .flat_map(|track| track.clips.iter_mut())
            .filter_map(|clip| match &mut clip.content {
                Content::Generator { fx, params, .. } => Some((fx, params)),
                _ => None,
            });
        for (fx, params) in generators {
            let Some(fx) = catalog.fx(fx.as_str()) else {
                continue;
            };
            for (name, param) in params.iter_mut() {
                let file = fx
                    .find(name)
                    .is_some_and(|def| matches!(def.ty, ParamType::File(_)));
                if let (true, Param::Static(Value::Text(path))) = (file, param) {
                    resolve(path);
                }
            }
        }
        let clip_effects = self
            .sequences
            .iter_mut()
            .flat_map(|sequence| sequence.tracks.iter_mut())
            .flat_map(|track| track.clips.iter_mut())
            .flat_map(|clip| clip.effects.iter_mut());
        let resolve_fx = |effect: &mut Effect| {
            let Some(fx) = catalog.fx(effect.fx.as_str()) else {
                return;
            };
            for (name, param) in &mut effect.params {
                let file = fx
                    .find(name)
                    .is_some_and(|def| matches!(def.ty, ParamType::File(_)));
                if let (true, Param::Static(Value::Text(path))) = (file, param) {
                    resolve(path);
                }
            }
        };
        for effect in clip_effects {
            resolve_fx(effect);
        }
        for sequence in &mut self.sequences {
            if let Some(world) = &mut sequence.world {
                for light in &mut world.auto_lights {
                    if let Some(said) = &mut light.said
                        && let Some(image) = &mut said.image
                    {
                        resolve(image);
                    }
                }
            }
            for bus in &mut sequence.buses {
                for effect in &mut bus.effects {
                    resolve_fx(effect);
                }
            }
            for track in &mut sequence.tracks {
                for effect in &mut track.effects {
                    resolve_fx(effect);
                }
                for transition in &mut track.transitions {
                    if let Some(fx) = catalog.fx(transition.fx.as_str()) {
                        for (name, param) in &mut transition.params {
                            let file = fx
                                .find(name)
                                .is_some_and(|def| matches!(def.ty, ParamType::File(_)));
                            if let (true, Param::Static(Value::Text(path))) = (file, param) {
                                resolve(path);
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn sequence(&self, id: &str) -> Option<&Sequence> {
        self.sequences.iter().find(|sequence| sequence.id == id)
    }

    pub fn sequence_index(&self, id: &str) -> Option<usize> {
        self.sequences.iter().position(|sequence| sequence.id == id)
    }

    /// What to say of a clip that is not there: its name, and a name it could be a slip for.
    pub fn no_clip(&self, id: &str) -> String {
        let names = self
            .sequences
            .iter()
            .flat_map(|sequence| &sequence.tracks)
            .flat_map(|track| &track.clips)
            .map(|clip| clip.id.as_str());
        match crate::catalog::nearest(id, names) {
            Some(near) => format!("no clip `{id}`; did you mean `{near}`?"),
            None => format!("no clip `{id}`"),
        }
    }

    pub fn locate(&self, clip: &str) -> Option<ClipAt> {
        self.sequences.iter().enumerate().find_map(|(s, sequence)| {
            sequence.tracks.iter().enumerate().find_map(|(t, track)| {
                track.clip_index(clip).map(|c| ClipAt {
                    sequence: s,
                    track: t,
                    clip: c,
                })
            })
        })
    }

    pub fn clip(&self, id: &str) -> Option<&Clip> {
        self.locate(id).map(|at| self.clip_at(at))
    }

    pub fn clip_at(&self, at: ClipAt) -> &Clip {
        &self.sequences[at.sequence].tracks[at.track].clips[at.clip]
    }

    pub fn clip_at_mut(&mut self, at: ClipAt) -> &mut Clip {
        &mut self.sequences[at.sequence].tracks[at.track].clips[at.clip]
    }

    /// Every id in the project-wide namespace, including link groups.
    pub fn ids(&self) -> impl Iterator<Item = &Id> {
        let media = self.media.iter().map(|media| &media.id);
        let sequences = self.sequences.iter().flat_map(|sequence| {
            let markers = sequence.markers.iter().map(|marker| &marker.id);
            let tracks = sequence.tracks.iter().flat_map(|track| {
                let clips = track
                    .clips
                    .iter()
                    .flat_map(|clip| std::iter::once(&clip.id).chain(clip.link.as_ref()));
                clips.chain(track.transitions.iter().map(|transition| &transition.id))
            });
            std::iter::once(&sequence.id).chain(markers).chain(tracks)
        });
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
    use crate::time::Ratio;
    use crate::value::{Keyframe, Value};

    fn frames(n: i64) -> Time {
        Rate::FPS_24.time_of(n)
    }

    fn media_clip(speed: &str) -> Clip {
        Clip::new(
            Id::new("c1").unwrap(),
            Content::Media {
                media: Id::new("m1").unwrap(),
                source_in: frames(100),
                speed: Ratio::parse(speed).unwrap().into(),
            },
            frames(10),
            frames(48),
        )
    }

    /// A clip from source frame 100 that slows from 2 to 1/2 over 48 frames, or the reverse of that.
    fn ramped(reverse: bool) -> Clip {
        let sign = if reverse { "-" } else { "" };
        let key = |at: i64, speed: &str| crate::speed::RampKey {
            at: frames(at),
            speed: Ratio::parse(&format!("{sign}{speed}")).unwrap(),
            interp: Interp::Linear,
        };
        let mut clip = media_clip("1");
        let Content::Media { speed, .. } = &mut clip.content else {
            unreachable!();
        };
        *speed = Speed::ramp(vec![key(0, "2"), key(48, "0.5")]).unwrap();
        clip
    }

    /// What each frame of `clips` plays, one after another on the sequence.
    fn plays(clips: &[&Clip], from: i64, to: i64) -> Vec<i64> {
        (from..to)
            .map(|frame| {
                let time = frames(frame);
                let clip = clips
                    .iter()
                    .find(|clip| clip.start <= time && time < clip.end())
                    .expect("a clip shows");
                clip.source_at(time).unwrap().flicks()
            })
            .collect()
    }

    fn close(a: &[i64], b: &[i64]) {
        assert_eq!(a.len(), b.len());
        for (frame, (a, b)) in a.iter().zip(b).enumerate() {
            assert!((a - b).abs() <= 2, "frame {frame}: {a} against {b}");
        }
    }

    #[test]
    fn a_split_ramp_plays_what_it_played_on_both_sides() {
        for reverse in [false, true] {
            let whole = ramped(reverse);
            let before = plays(&[&whole], 10, 58);
            for at in [1, 7, 12, 30, 47] {
                let mut head = whole.clone();
                let tail = head.split_off(frames(at), Id::new("c2").unwrap());
                assert_eq!(head.end(), tail.start);
                close(&plays(&[&head, &tail], 10, 58), &before);
                // Their sources meet.
                let (head_range, tail_range) =
                    (head.source_range().unwrap(), tail.source_range().unwrap());
                if reverse {
                    assert!((tail_range.1 - head_range.0).abs().flicks() <= 2);
                } else {
                    assert!((head_range.1 - tail_range.0).abs().flicks() <= 2);
                }
            }
        }
    }

    #[test]
    fn split_keeps_source_continuity_and_animation() {
        let mut head = media_clip("1");
        head.props.insert(
            "opacity".into(),
            Param::Animated(vec![
                Keyframe {
                    at: frames(0),
                    value: Value::Number(0.0),
                    interp: Interp::Linear,
                },
                Keyframe {
                    at: frames(48),
                    value: Value::Number(1.0),
                    interp: Interp::Linear,
                },
            ]),
        );
        let tail = head.split_off(frames(12), Id::new("c2").unwrap());
        assert_eq!(head.end(), tail.start);
        assert_eq!(
            head.source_range().unwrap().1,
            tail.source_range().unwrap().0
        );
        assert_eq!(
            tail.props["opacity"].value_at(frames(0)),
            Value::Number(0.25)
        );
        assert_eq!(
            head.props["opacity"].value_at(frames(12)),
            Value::Number(0.25)
        );

        let mut reverse = media_clip("-1");
        let reverse_tail = reverse.split_off(frames(12), Id::new("c3").unwrap());
        assert_eq!(reverse.source_range(), Some((frames(136), frames(148))));
        assert_eq!(
            reverse_tail.source_range(),
            Some((frames(100), frames(136)))
        );
    }

    #[test]
    fn split_preserves_animated_mask_shape_and_params_across_cut() {
        let mut head = media_clip("1");
        let mut mask_params = Params::new();
        mask_params.insert(
            "feather".into(),
            Param::Animated(vec![
                Keyframe {
                    at: frames(0),
                    value: Value::Number(0.0),
                    interp: Interp::Linear,
                },
                Keyframe {
                    at: frames(48),
                    value: Value::Number(24.0),
                    interp: Interp::Linear,
                },
            ]),
        );
        head.masks.push(Mask {
            name: Id::new("m1").unwrap(),
            shape: MaskShape::Moving(vec![
                OutlineKey {
                    at: frames(0),
                    shape: MaskShape::Rect([0.0, 0.0, 0.5, 0.5]),
                    interp: Interp::Linear,
                },
                OutlineKey {
                    at: frames(48),
                    shape: MaskShape::Rect([0.5, 0.5, 1.0, 1.0]),
                    interp: Interp::Linear,
                },
            ]),
            mode: MaskMode::Add,
            inverted: false,
            params: mask_params,
        });

        let original_shape_mid = head.masks[0].shape.at(frames(12)).into_owned();
        let original_shape_late = head.masks[0].shape.at(frames(36)).into_owned();
        let tail = head.split_off(frames(12), Id::new("c2").unwrap());

        assert_eq!(
            head.masks[0].shape.at(frames(12)).as_ref(),
            &original_shape_mid
        );
        assert_eq!(
            tail.masks[0].shape.at(frames(0)).as_ref(),
            &original_shape_mid
        );
        assert_eq!(
            tail.masks[0].shape.at(frames(24)).as_ref(),
            &original_shape_late
        );
        assert_eq!(
            head.masks[0].params["feather"].value_at(frames(12)),
            Value::Number(6.0)
        );
        assert_eq!(
            tail.masks[0].params["feather"].value_at(frames(0)),
            Value::Number(6.0)
        );
        assert_eq!(
            tail.masks[0].params["feather"].value_at(frames(24)),
            Value::Number(18.0)
        );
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
