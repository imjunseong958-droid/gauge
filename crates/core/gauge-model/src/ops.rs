//! Edit operations.
//!
//! Every change to a project is a list of operations applied atomically: the
//! whole list succeeds or the project is unchanged. Operations use NLE
//! semantics. Ripple edits act on every unlocked, sync-locked track (and on
//! the tracks they edit) so picture and sound stay in sync, and linked clips
//! (a picture clip and its sound) move, trim, split, slip, and delete
//! together.

use crate::catalog::Catalog;
use crate::diag::Diagnostic;
use crate::id::{Id, IdGen};
use crate::making::Step;
use crate::model::{
    Align, AudioSend, Clip, ClipAt, Content, Effect, MarkerColor, Mask, MaskMode, MaskShape, Media,
    Params, Project, Sequence, Synced, TempoSpec, TrackKind, Transition,
};
use crate::speed::Speed;
use crate::time::{Rate, Time};
use crate::time_warp::TimeWarp;
use crate::validate::errors;
use crate::value::Param;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

mod clip;
mod follow;
mod lookup;
mod media;
mod sequence;
mod timeline;
mod trim;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Edge {
    In,
    Out,
}

/// A clip to be placed by `Insert` or `Overwrite`. Effects are added
/// afterwards with `FxAdd`.
#[derive(Clone, Debug, PartialEq)]
pub struct NewClip {
    pub id: Option<Id>,
    pub content: Content,
    pub name: Option<String>,
    pub props: Params,
}

impl NewClip {
    pub fn new(content: Content) -> Self {
        Self {
            id: None,
            content,
            name: None,
            props: Params::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ClipChange {
    /// An intrinsic property or a generator parameter; `None` restores the
    /// default.
    Param(String, Option<Param>),
    Name(Option<String>),
    Enabled(bool),
    Caption(String),
    /// The clip it moves with, or none.
    Parent(Option<Id>),
    Retime(crate::Retime),
    /// The one track of a nested sequence it shows; `None` for all of them.
    Angle(Option<Id>),
    /// What it is to the 4D world it is in.
    Role(crate::world::EntityRole),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SequenceChange {
    pub name: Option<String>,
    pub rate: Option<Rate>,
    pub size: Option<(u32, u32)>,
    pub sample_rate: Option<u32>,
    pub color: Option<crate::ColorSpace>,
    /// Start timecode and whether it is drop-frame.
    pub start: Option<(Time, bool)>,
    /// How many metres a frame height is; `Some(None)` leaves it unsaid.
    pub metres: Option<Option<f64>>,
    /// Musical tempo map (`Some(None)` clears it).
    pub tempo: Option<Option<TempoSpec>>,
    /// Non-linear observer-to-world time warp (`Some(None)` clears it).
    pub warp: Option<Option<TimeWarp>>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackChange {
    pub name: Option<Option<String>>,
    pub enabled: Option<bool>,
    pub locked: Option<bool>,
    pub muted: Option<bool>,
    pub solo: Option<bool>,
    /// `Some(None)` sends it to the sequence's mix.
    pub bus: Option<Option<Id>>,
    /// Track-level audio properties (`gain`, `pan`); `None` resets a property.
    pub params: Vec<(String, Option<Param>)>,
}

/// What [`Op::SetBus`] changes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BusChange {
    pub name: Option<Option<String>>,
    /// `Some(None)` sends it to the sequence's mix.
    pub to: Option<Option<Id>>,
    /// `None` resets a property.
    pub params: Vec<(String, Option<Param>)>,
}

/// A change to a bus's or audio track's insert effects, with [`Op::BusFx`] or [`Op::TrackFx`].
#[derive(Clone, Debug, PartialEq)]
pub enum BusFx {
    Add {
        effect: Effect,
        index: Option<usize>,
    },
    Set {
        index: usize,
        enabled: Option<bool>,
        params: Vec<(String, Option<Param>)>,
    },
    Remove {
        index: usize,
    },
}

/// Which mixer channel owns an auxiliary send mutated by [`Op::SetSend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SendTarget {
    Track(Id),
    Bus(Id),
}

/// A change to a track's or bus's auxiliary sends, with [`Op::SetSend`].
#[derive(Clone, Debug, PartialEq)]
pub enum SendChange {
    /// Add or replace the auxiliary send targeting `send.to`.
    Set(AudioSend),
    /// Remove the auxiliary send targeting `to`.
    Remove(Id),
    /// Clear all auxiliary sends on the target.
    Clear,
}

/// A track's role and sync lock, set with [`Op::SetTrackRole`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackRoleChange {
    /// `Some(None)` clears the role back to the kind's default.
    pub role: Option<Option<String>>,
    pub sync_locked: Option<bool>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MarkerChange {
    pub at: Option<Time>,
    pub duration: Option<Time>,
    pub name: Option<Option<String>>,
    pub color: Option<Option<MarkerColor>>,
    pub note: Option<Option<String>>,
}

/// One edit. Times are sequence offsets (`at`, `from`, `to`) or signed
/// timeline deltas (`delta`), already on the sequence's frame grid.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    AddMedia(Media),
    /// Point media at another path, keeping everything else it records.
    RelinkMedia {
        media: Id,
        path: String,
    },
    /// Swap the file behind the media with this `id` for the one described:
    /// its path, rate, timecode, duration, streams, reel, and recipe. Clips keep
    /// their timing; the edit is refused, naming them, when a clip no longer
    /// fits (its source range, a stream its track needs, transition
    /// handles). The steps that say how the media is made stay as they are:
    /// they change by their own operations.
    ReplaceMedia(Media),
    RemoveMedia {
        media: Id,
    },
    /// Say that a media is a recording of the same thing as another, and where it begins in
    /// it, or with none that it is lined up with nothing.
    SyncMedia {
        media: Id,
        sync: Option<Synced>,
    },
    /// Write a step of how a media's file is made ([`crate::making`]): the
    /// last of its steps, or the one that becomes step `index`, from 0.
    AddStep {
        media: Id,
        index: Option<usize>,
        step: Step,
    },
    /// Have step `index` of a media's making, from 0, be `step`.
    SetStep {
        media: Id,
        index: usize,
        step: Step,
    },
    /// Take step `index`, from 0, out of a media's making.
    RemoveStep {
        media: Id,
        index: usize,
    },
    /// Add an empty sequence; tracks follow with `AddTrack`.
    AddSequence(Sequence),
    SetSequence {
        sequence: Id,
        change: SequenceChange,
    },
    RemoveSequence {
        sequence: Id,
    },
    /// Have a sequence's world keep `world` beyond what its clips say, or nothing
    /// ([`crate::world`]).
    SetWorld {
        sequence: Id,
        world: Option<crate::world::World>,
    },
    AddBus {
        sequence: Id,
        bus: crate::model::Bus,
    },
    SetBus {
        sequence: Id,
        bus: Id,
        change: BusChange,
    },
    /// Remove a bus. What fed it goes to where it went.
    RemoveBus {
        sequence: Id,
        bus: Id,
    },
    BusFx {
        sequence: Id,
        bus: Id,
        change: BusFx,
    },
    /// Edit insert audio effects on a sound track (reusing [`BusFx`]).
    TrackFx {
        sequence: Id,
        track: Id,
        change: BusFx,
    },
    /// Add, update, remove, or clear parallel auxiliary sends on a sound track or bus.
    SetSend {
        sequence: Id,
        target: SendTarget,
        change: SendChange,
    },
    AddTrack {
        sequence: Id,
        id: Id,
        kind: TrackKind,
        index: Option<usize>,
    },
    SetTrack {
        sequence: Id,
        track: Id,
        change: TrackChange,
    },
    RemoveTrack {
        sequence: Id,
        track: Id,
    },
    /// Set a track's role and whether ripple edits elsewhere move it.
    SetTrackRole {
        sequence: Id,
        track: Id,
        change: TrackRoleChange,
    },
    /// Open `duration` at `at` on the target tracks and every unlocked,
    /// sync-locked track, then place one clip per target track. Several
    /// targets are linked.
    Insert {
        sequence: Id,
        at: Time,
        duration: Time,
        targets: Vec<(Id, NewClip)>,
    },
    /// Replace whatever occupies `[at, at + duration)` on each target track.
    Overwrite {
        sequence: Id,
        at: Time,
        duration: Time,
        targets: Vec<(Id, NewClip)>,
    },
    /// Remove clips, leaving gaps.
    Delete {
        clips: Vec<Id>,
    },
    /// Remove clips and close the gap on their tracks and every unlocked,
    /// sync-locked track.
    RippleDelete {
        clips: Vec<Id>,
    },
    /// Clear a range, leaving a gap. `None` tracks means every unlocked track.
    Lift {
        sequence: Id,
        from: Time,
        to: Time,
        tracks: Option<Vec<Id>>,
    },
    /// Cut a range out and close it.
    Extract {
        sequence: Id,
        from: Time,
        to: Time,
        tracks: Option<Vec<Id>>,
    },
    Trim {
        clip: Id,
        edge: Edge,
        delta: Time,
        ripple: bool,
    },
    /// Move the cut after `clip`, trimming both sides: on every track its linked clips end with
    /// it, or `alone` on its own, which leaves theirs where it is, as a J or an L cut does.
    Roll {
        clip: Id,
        delta: Time,
        alone: bool,
    },
    Slip {
        clip: Id,
        delta: Time,
    },
    Slide {
        clip: Id,
        delta: Time,
    },
    Split {
        clip: Id,
        at: Time,
        tail: Option<Id>,
    },
    Blade {
        sequence: Id,
        at: Time,
        tracks: Option<Vec<Id>>,
    },
    Move {
        clip: Id,
        track: Option<Id>,
        delta: Time,
    },
    Set {
        clip: Id,
        changes: Vec<ClipChange>,
    },
    /// Change speed, keeping the source range and changing the duration.
    Speed {
        clip: Id,
        speed: Speed,
    },
    FxAdd {
        clip: Id,
        effect: Effect,
        index: Option<usize>,
    },
    FxSet {
        clip: Id,
        index: usize,
        enabled: Option<bool>,
        params: Vec<(String, Option<Param>)>,
    },
    FxRemove {
        clip: Id,
        index: usize,
    },
    FxMove {
        clip: Id,
        index: usize,
        to: usize,
    },
    /// Add a mask at `index` (the end when absent) of a picture clip's masks.
    MaskAdd {
        clip: Id,
        mask: Mask,
        index: Option<usize>,
    },
    /// Change a mask's outline, mode, inversion, or properties (`None`
    /// resets a property).
    MaskSet {
        clip: Id,
        name: Id,
        shape: Option<MaskShape>,
        mode: Option<MaskMode>,
        inverted: Option<bool>,
        params: Vec<(String, Option<Param>)>,
    },
    MaskRemove {
        clip: Id,
        name: Id,
    },
    AddTransition {
        id: Option<Id>,
        from: Id,
        to: Id,
        fx: Id,
        version: u32,
        duration: Time,
        align: Align,
        params: Params,
    },
    SetTransition {
        id: Id,
        duration: Option<Time>,
        align: Option<Align>,
        params: Vec<(String, Option<Param>)>,
    },
    RemoveTransition {
        id: Id,
    },
    AddMarker {
        sequence: Id,
        id: Option<Id>,
        at: Time,
        duration: Time,
        name: Option<String>,
        color: Option<MarkerColor>,
        note: Option<String>,
    },
    SetMarker {
        id: Id,
        change: MarkerChange,
    },
    RemoveMarker {
        id: Id,
    },
    Link {
        clips: Vec<Id>,
        group: Option<Id>,
    },
    Unlink {
        clips: Vec<Id>,
    },
    /// Have clips, and the clips linked to them, follow `to` ([`Clip::follows`]): they stay
    /// where they are, and from then on move when it moves.
    Attach {
        clips: Vec<Id>,
        to: Id,
    },
    /// Have clips, and the clips linked to them, follow nothing.
    Detach {
        clips: Vec<Id>,
    },
}

/// What an applied list of operations did beyond its literal request.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// Clips that exist now and did not before, including split tails.
    pub created: Vec<Id>,
    /// Clips that existed before and do not now.
    pub removed: Vec<Id>,
    /// Consequences worth telling the editor, such as dropped transitions.
    pub notes: Vec<String>,
}

/// Why a list of operations was not applied.
#[derive(Clone, Debug, PartialEq)]
pub struct Rejected {
    /// The failing operation, or `None` when the final project was invalid.
    pub op: Option<usize>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Apply `ops` in order. On success returns the new project; on failure the
/// input is untouched. Validation errors already present in `project` do
/// not block an edit, but new ones do. Ids that stop naming anything are
/// added to `Project::retired`.
pub fn apply(
    project: &Project,
    catalog: &Catalog,
    ops: &[Op],
) -> Result<(Project, Report), Rejected> {
    let mut steps = Steps::new(project, catalog);
    for op in ops {
        steps.step(op)?;
    }
    steps.finish()
}

/// Operations applied one at a time, for a caller that reads the project
/// between them: what each one names is there to be looked at as it stood
/// when that operation ran. [`apply`] is every step, then
/// [`Steps::finish`].
pub struct Steps<'a> {
    from: &'a Project,
    editor: Editor<'a>,
    done: usize,
}

impl<'a> Steps<'a> {
    pub fn new(project: &'a Project, catalog: &'a Catalog) -> Self {
        let mut ids = IdGen::default();
        let mut unique_ids = true;
        let mut clip_index = HashMap::new();
        let mut media_index: HashMap<Id, usize> = HashMap::with_capacity(project.media.len());
        let mut link_members: HashMap<Id, HashSet<Id>> = HashMap::new();
        let mut followers_of: HashMap<Id, HashSet<Id>> = HashMap::new();
        let mut children_of: HashMap<Id, HashSet<Id>> = HashMap::new();
        let mut transition_index: HashMap<Id, (usize, usize, usize)> = HashMap::new();
        let mut transitions_by_clip: HashMap<Id, Vec<Id>> = HashMap::new();
        let mut sorted_non_overlapping = true;
        let mut needs_initial_follow_housekeep = false;
        let mut needs_initial_parent_housekeep = false;
        let mut needs_initial_transition_housekeep = false;
        let mut needs_initial_link_housekeep = false;

        for (m_idx, media) in project.media.iter().enumerate() {
            if project.retired.contains(&media.id) || !ids.reserve(&media.id) {
                unique_ids = false;
            }
            media_index.entry(media.id.clone()).or_insert(m_idx);
        }
        let mut link_sequences: HashMap<&Id, HashSet<usize>> = HashMap::new();
        for (s, sequence) in project.sequences.iter().enumerate() {
            if project.retired.contains(&sequence.id) || !ids.reserve(&sequence.id) {
                unique_ids = false;
            }
            for marker in &sequence.markers {
                if project.retired.contains(&marker.id) || !ids.reserve(&marker.id) {
                    unique_ids = false;
                }
            }
            for (t, track) in sequence.tracks.iter().enumerate() {
                for (tr_idx, transition) in track.transitions.iter().enumerate() {
                    if project.retired.contains(&transition.id) || !ids.reserve(&transition.id) {
                        unique_ids = false;
                    }
                    transition_index
                        .entry(transition.id.clone())
                        .or_insert((s, t, tr_idx));
                    transitions_by_clip
                        .entry(transition.from.clone())
                        .or_default()
                        .push(transition.id.clone());
                    if transition.to != transition.from {
                        transitions_by_clip
                            .entry(transition.to.clone())
                            .or_default()
                            .push(transition.id.clone());
                    }
                }
                let mut prev_end: Option<Time> = None;
                for (c, clip) in track.clips.iter().enumerate() {
                    if project.retired.contains(&clip.id) || !ids.reserve(&clip.id) {
                        unique_ids = false;
                    }
                    if !clip.duration.is_positive() || prev_end.is_some_and(|end| clip.start < end)
                    {
                        sorted_non_overlapping = false;
                    }
                    prev_end = Some(clip.end());
                    clip_index.entry(clip.id.clone()).or_insert(ClipAt {
                        sequence: s,
                        track: t,
                        clip: c,
                    });
                    if let Some(followed) = &clip.follows {
                        followers_of
                            .entry(followed.clone())
                            .or_default()
                            .insert(clip.id.clone());
                    }
                    if let Some(parent) = &clip.parent {
                        children_of
                            .entry(parent.clone())
                            .or_default()
                            .insert(clip.id.clone());
                    }
                    if let Some(link) = &clip.link {
                        link_members
                            .entry(link.clone())
                            .or_default()
                            .insert(clip.id.clone());
                        link_sequences.entry(link).or_default().insert(s);
                    }
                }
            }
        }
        for (link, seqs) in &link_sequences {
            if project.retired.contains(*link) || !ids.reserve(link) {
                unique_ids = false;
            }
            if seqs.len() > 1 || link_members.get(*link).is_none_or(|m| m.len() < 2) {
                needs_initial_link_housekeep = true;
            }
        }
        if !unique_ids {
            needs_initial_follow_housekeep = !followers_of.is_empty();
            needs_initial_parent_housekeep = !children_of.is_empty();
            needs_initial_transition_housekeep = !transition_index.is_empty();
            needs_initial_link_housekeep = !link_members.is_empty();
        } else {
            for (followed, followers) in &followers_of {
                let followed_seq = clip_index.get(followed).map(|at| at.sequence);
                if followed_seq.is_none()
                    || followers.iter().any(|follower| {
                        clip_index.get(follower).map(|at| at.sequence) != followed_seq
                    })
                {
                    needs_initial_follow_housekeep = true;
                    break;
                }
            }
            for (parent, children) in &children_of {
                let parent_seq = clip_index.get(parent).map(|at| at.sequence);
                if parent_seq.is_none()
                    || children
                        .iter()
                        .any(|child| clip_index.get(child).map(|at| at.sequence) != parent_seq)
                {
                    needs_initial_parent_housekeep = true;
                    break;
                }
            }
            'transitions: for (s, sequence) in project.sequences.iter().enumerate() {
                for (t, track) in sequence.tracks.iter().enumerate() {
                    let clips = &track.clips;
                    for transition in &track.transitions {
                        let from = clip_index
                            .get(&transition.from)
                            .filter(|at| at.sequence == s && at.track == t)
                            .map(|at| at.clip);
                        let to = clip_index
                            .get(&transition.to)
                            .filter(|at| at.sequence == s && at.track == t)
                            .map(|at| at.clip);
                        let meets = matches!((from, to), (Some(a), Some(b)) if b == a + 1 && clips[a].end() == clips[b].start);
                        if !meets {
                            needs_initial_transition_housekeep = true;
                            break 'transitions;
                        }
                    }
                }
            }
        }
        for retired in &project.retired {
            ids.retire(retired);
        }

        Self {
            from: project,
            editor: Editor {
                project: project.clone(),
                catalog,
                ids,
                notes: Vec::new(),
                followed: follow::Followed::new(),
                clip_index,
                media_index,
                link_members,
                followers_of,
                children_of,
                transition_index,
                transitions_by_clip,
                unique_ids,
                sorted_non_overlapping,
                needs_initial_follow_housekeep,
                needs_initial_parent_housekeep,
                needs_initial_transition_housekeep,
                needs_initial_link_housekeep,
                step_clips_removed: false,
                step_links_changed: false,
                step_full_transition_check: false,
                step_removed_ids: Vec::new(),
                step_touched_links: Vec::new(),
                step_dirty_transitions: Vec::new(),
            },
            done: 0,
        }
    }

    /// The project as the operations so far leave it. It is checked as a
    /// whole only by [`Steps::finish`].
    pub fn project(&self) -> &Project {
        &self.editor.project
    }

    /// O(1) indexed lookup of a clip's current coordinates in [`Self::project`].
    pub fn locate(&self, clip: &str) -> Option<ClipAt> {
        self.editor.locate_clip(clip)
    }

    /// O(1) indexed lookup of a transition's `(sequence, track, index)` in [`Self::project`].
    pub fn locate_transition(&self, transition: &str) -> Option<(usize, usize, usize)> {
        self.editor.locate_transition_pos(transition)
    }

    /// Apply the next operation. One that is refused leaves the steps of
    /// no further use.
    pub fn step(&mut self, op: &Op) -> Result<(), Rejected> {
        let editor = &mut self.editor;
        editor.begin_step();
        let needs_before_ids = !editor.unique_ids || matches!(op, Op::RemoveSequence { .. });
        let before_ids =
            needs_before_ids.then(|| editor.project.ids().cloned().collect::<Vec<_>>());
        if !editor.unique_ids && editor.has_followers() && op.may_remove_clips() {
            editor.followed = editor.followed();
        } else {
            editor.followed.clear();
        }
        editor.apply(op).map_err(|diagnostic| Rejected {
            op: Some(self.done),
            diagnostics: vec![diagnostic],
        })?;
        editor.housekeep();
        if let Some(before) = before_ids {
            let live: HashSet<&Id> = editor.project.ids().collect();
            let gone: Vec<Id> = before
                .iter()
                .filter(|id| !live.contains(id))
                .cloned()
                .collect();
            editor.forget_in_worlds(&gone);
            editor.project.retire_missing(&before);
            editor.ids = editor.project.id_gen();
        } else {
            let gone = editor.step_removed_ids.clone();
            editor.forget_in_worlds(&gone);
            editor.retire_step_ids();
        }
        self.done += 1;
        Ok(())
    }

    /// The project every step made and what they did, when they leave no
    /// error the project did not start with.
    pub fn finish(self) -> Result<(Project, Report), Rejected> {
        let Self { from, editor, .. } = self;
        let before: HashSet<(&'static str, Option<Id>)> = errors(from, editor.catalog)
            .into_iter()
            .map(|d| (d.code, d.entity))
            .collect();
        let introduced: Vec<_> = errors(&editor.project, editor.catalog)
            .into_iter()
            .filter(|d| !before.contains(&(d.code, d.entity.clone())))
            .collect();
        if !introduced.is_empty() {
            return Err(Rejected {
                op: None,
                diagnostics: introduced,
            });
        }
        let old: HashSet<&Id> = clip_ids(from).collect();
        let new: HashSet<&Id> = clip_ids(&editor.project).collect();
        let mut report = Report {
            created: clip_ids(&editor.project)
                .filter(|id| !old.contains(id))
                .cloned()
                .collect(),
            removed: clip_ids(from)
                .filter(|id| !new.contains(id))
                .cloned()
                .collect(),
            notes: editor.notes,
        };
        report.created.sort();
        report.removed.sort();
        Ok((editor.project, report))
    }
}

fn clip_ids(project: &Project) -> impl Iterator<Item = &Id> {
    project
        .sequences
        .iter()
        .flat_map(|s| &s.tracks)
        .flat_map(|t| &t.clips)
        .map(|c| &c.id)
}

type Outcome<T = ()> = Result<T, Diagnostic>;

fn fail(code: &'static str, message: impl Into<String>) -> Diagnostic {
    Diagnostic::error(code, message)
}

impl Op {
    /// Whether this operation can remove an existing clip from any sequence.
    fn may_remove_clips(&self) -> bool {
        matches!(
            self,
            Self::Overwrite { .. }
                | Self::Delete { .. }
                | Self::RippleDelete { .. }
                | Self::Lift { .. }
                | Self::Extract { .. }
                | Self::RemoveSequence { .. }
        )
    }
}

struct Editor<'a> {
    project: Project,
    catalog: &'a Catalog,
    ids: IdGen,
    notes: Vec<String>,
    /// Where each removed clip that another follows stood before removal.
    followed: follow::Followed,
    /// Clip id -> current `(sequence, track, clip)` index; kept in sync on every clip/track/seq edit.
    clip_index: HashMap<Id, ClipAt>,
    /// Media id -> current index in `project.media`.
    media_index: HashMap<Id, usize>,
    /// Inverted indexes maintained incrementally in O(1) per relation edit when `unique_ids` holds:
    /// - `link_members`: link group id -> member clip ids
    /// - `followers_of`: followed clip id -> follower clip ids
    /// - `children_of`: parent clip id -> direct child clip ids
    /// - `transition_index`: transition id -> `(sequence, track, transition_idx)`
    /// - `transitions_by_clip`: clip id -> incident transition ids (`from` or `to`)
    link_members: HashMap<Id, HashSet<Id>>,
    followers_of: HashMap<Id, HashSet<Id>>,
    children_of: HashMap<Id, HashSet<Id>>,
    transition_index: HashMap<Id, (usize, usize, usize)>,
    transitions_by_clip: HashMap<Id, Vec<Id>>,
    /// True when the initial project had unique live IDs disjoint from `retired`.
    unique_ids: bool,
    /// True when every track's clips are sorted by start and non-overlapping.
    sorted_non_overlapping: bool,
    /// Pre-existing broken invariants in `from` that must be swept on the first step.
    needs_initial_follow_housekeep: bool,
    needs_initial_parent_housekeep: bool,
    needs_initial_transition_housekeep: bool,
    needs_initial_link_housekeep: bool,
    /// Per-step dirty state populated by `Editor::apply` and consumed by `housekeep`/`retire_step_ids`.
    step_clips_removed: bool,
    step_links_changed: bool,
    step_full_transition_check: bool,
    step_removed_ids: Vec<Id>,
    step_touched_links: Vec<Id>,
    step_dirty_transitions: Vec<Id>,
}

impl Editor<'_> {
    fn begin_step(&mut self) {
        self.step_clips_removed = false;
        self.step_links_changed = false;
        self.step_full_transition_check = false;
        self.step_removed_ids.clear();
        self.step_touched_links.clear();
        self.step_dirty_transitions.clear();
    }

    pub(super) fn locate_clip(&self, clip: &str) -> Option<ClipAt> {
        self.clip_index.get(clip).copied()
    }

    pub(super) fn locate_transition_pos(&self, id: &str) -> Option<(usize, usize, usize)> {
        if self.unique_ids {
            return self.transition_index.get(id).copied();
        }
        for (s, sequence) in self.project.sequences.iter().enumerate() {
            for (t, track) in sequence.tracks.iter().enumerate() {
                if let Some(index) = track.transitions.iter().position(|tr| tr.id.as_str() == id) {
                    return Some((s, t, index));
                }
            }
        }
        None
    }

    pub(super) fn lookup_media(&self, media: &str) -> Option<&Media> {
        if self.unique_ids {
            self.media_index
                .get(media)
                .and_then(|&idx| self.project.media.get(idx))
        } else {
            self.project.media(media)
        }
    }

    pub(super) fn has_followers(&self) -> bool {
        !self.unique_ids || !self.followers_of.is_empty()
    }

    pub(super) fn is_track_free(
        &self,
        s: usize,
        t: usize,
        from: Time,
        to: Time,
        ignore: &[&Id],
    ) -> bool {
        let track = &self.project.sequences[s].tracks[t];
        if self.sorted_non_overlapping {
            track.is_free_sorted(from, to, ignore)
        } else {
            track.is_free(from, to, ignore)
        }
    }

    pub(super) fn mark_clip_layout_changed(&mut self, clip_id: &Id) {
        if let Some(trs) = self.transitions_by_clip.get(clip_id) {
            self.step_dirty_transitions.extend(trs.iter().cloned());
        }
    }

    fn index_clip_relations(&mut self, clip: &Clip) {
        if let Some(link) = &clip.link {
            self.link_members
                .entry(link.clone())
                .or_default()
                .insert(clip.id.clone());
        }
        if let Some(followed) = &clip.follows {
            self.followers_of
                .entry(followed.clone())
                .or_default()
                .insert(clip.id.clone());
        }
        if let Some(parent) = &clip.parent {
            self.children_of
                .entry(parent.clone())
                .or_default()
                .insert(clip.id.clone());
        }
    }

    fn unindex_clip_relations(&mut self, clip: &Clip) {
        if let Some(link) = &clip.link {
            remove_set_member(&mut self.link_members, link, &clip.id);
        }
        if let Some(followed) = &clip.follows {
            remove_set_member(&mut self.followers_of, followed, &clip.id);
        }
        if let Some(parent) = &clip.parent {
            remove_set_member(&mut self.children_of, parent, &clip.id);
        }
    }

    pub(super) fn set_clip_link(&mut self, at: ClipAt, new_link: Option<Id>) {
        let clip_id = self.clip(at).id.clone();
        let old_link = self.project.clip_at_mut(at).link.clone();
        if old_link == new_link {
            return;
        }
        self.project.clip_at_mut(at).link = new_link.clone();
        if let Some(old) = old_link {
            remove_set_member(&mut self.link_members, &old, &clip_id);
            self.step_touched_links.push(old);
            self.step_links_changed = true;
        }
        if let Some(new) = new_link {
            self.link_members.entry(new).or_default().insert(clip_id);
        }
    }

    pub(super) fn set_clip_follows(&mut self, at: ClipAt, new_follows: Option<Id>) {
        let clip_id = self.clip(at).id.clone();
        let old_follows = self.project.clip_at_mut(at).follows.clone();
        if old_follows == new_follows {
            return;
        }
        self.project.clip_at_mut(at).follows = new_follows.clone();
        if let Some(old) = old_follows {
            remove_set_member(&mut self.followers_of, &old, &clip_id);
        }
        if let Some(new) = new_follows {
            self.followers_of.entry(new).or_default().insert(clip_id);
        }
    }

    pub(super) fn set_clip_parent(&mut self, at: ClipAt, new_parent: Option<Id>) {
        let clip_id = self.clip(at).id.clone();
        let old_parent = self.project.clip_at_mut(at).parent.clone();
        if old_parent == new_parent {
            return;
        }
        self.project.clip_at_mut(at).parent = new_parent.clone();
        if let Some(old) = old_parent {
            remove_set_member(&mut self.children_of, &old, &clip_id);
        }
        if let Some(new) = new_parent {
            self.children_of.entry(new).or_default().insert(clip_id);
        }
    }

    pub(super) fn add_transition_indexed(&mut self, s: usize, t: usize, transition: Transition) {
        let idx = self.project.sequences[s].tracks[t].transitions.len();
        self.transition_index
            .insert(transition.id.clone(), (s, t, idx));
        self.transitions_by_clip
            .entry(transition.from.clone())
            .or_default()
            .push(transition.id.clone());
        if transition.to != transition.from {
            self.transitions_by_clip
                .entry(transition.to.clone())
                .or_default()
                .push(transition.id.clone());
        }
        self.project.sequences[s].tracks[t]
            .transitions
            .push(transition);
    }

    pub(super) fn remove_transition_at(&mut self, s: usize, t: usize, idx: usize) -> Transition {
        let tr = self.project.sequences[s].tracks[t].transitions.remove(idx);
        self.transition_index.remove(&tr.id);
        remove_vec_member(&mut self.transitions_by_clip, &tr.from, &tr.id);
        if tr.to != tr.from {
            remove_vec_member(&mut self.transitions_by_clip, &tr.to, &tr.id);
        }
        let transitions = &self.project.sequences[s].tracks[t].transitions;
        for (i, other) in transitions.iter().enumerate().skip(idx) {
            self.transition_index.insert(other.id.clone(), (s, t, i));
        }
        tr
    }

    pub(super) fn retarget_transitions_from(
        &mut self,
        s: usize,
        t: usize,
        old_from: &Id,
        new_from: &Id,
    ) {
        if !self.unique_ids {
            for transition in &mut self.project.sequences[s].tracks[t].transitions {
                if transition.from == *old_from {
                    transition.from = new_from.clone();
                }
            }
            self.rebuild_transition_indexes();
            self.step_full_transition_check = true;
            return;
        }
        let Some(candidates) = self.transitions_by_clip.get(old_from).cloned() else {
            return;
        };
        for tr_id in candidates {
            let Some(&(ts, tt, idx)) = self.transition_index.get(&tr_id) else {
                continue;
            };
            if ts != s || tt != t {
                continue;
            }
            let transition = &mut self.project.sequences[s].tracks[t].transitions[idx];
            if transition.from != *old_from {
                continue;
            }
            let to_matches_old = transition.to == *old_from;
            let to_matches_new = transition.to == *new_from;
            transition.from = new_from.clone();
            if !to_matches_old {
                remove_vec_member(&mut self.transitions_by_clip, old_from, &tr_id);
            }
            if !to_matches_new {
                let entry = self
                    .transitions_by_clip
                    .entry(new_from.clone())
                    .or_default();
                if !entry.contains(&tr_id) {
                    entry.push(tr_id.clone());
                }
            }
            self.step_dirty_transitions.push(tr_id);
        }
    }

    pub(super) fn insert_clip(&mut self, s: usize, t: usize, clip: Clip) -> usize {
        self.index_clip_relations(&clip);
        let id = clip.id.clone();
        let idx = self.project.sequences[s].tracks[t].insert_sorted_index(clip);
        let clips = &self.project.sequences[s].tracks[t].clips;
        if self.sorted_non_overlapping {
            let cur = &clips[idx];
            let overlaps_prev = idx
                .checked_sub(1)
                .is_some_and(|prev| clips[prev].end() > cur.start);
            let overlaps_next = clips
                .get(idx + 1)
                .is_some_and(|next| cur.end() > next.start);
            if overlaps_prev || overlaps_next {
                self.sorted_non_overlapping = false;
                self.step_full_transition_check = true;
            }
        }
        if !self.unique_ids {
            self.rebuild_clip_index();
        } else if idx + 1 == clips.len() {
            self.clip_index.insert(
                id.clone(),
                ClipAt {
                    sequence: s,
                    track: t,
                    clip: idx,
                },
            );
        } else {
            self.reindex_track(s, t, idx);
        }
        self.mark_clip_layout_changed(&id);
        idx
    }

    pub(super) fn insert_clip_at(&mut self, s: usize, t: usize, idx: usize, clip: Clip) {
        self.index_clip_relations(&clip);
        let id = clip.id.clone();
        self.project.sequences[s].tracks[t].clips.insert(idx, clip);
        self.reindex_track(s, t, idx);
        self.mark_clip_layout_changed(&id);
    }

    pub(super) fn remove_clip_at(&mut self, s: usize, t: usize, idx: usize, retire: bool) -> Clip {
        let track_id = if retire {
            Some(self.project.sequences[s].tracks[t].id.clone())
        } else {
            None
        };
        let clip = self.project.sequences[s].tracks[t].clips.remove(idx);
        if self.unique_ids {
            self.clip_index.remove(&clip.id);
            self.reindex_track(s, t, idx);
        } else {
            self.rebuild_clip_index();
        }
        self.mark_clip_layout_changed(&clip.id);
        if retire {
            if self.unique_ids && self.followers_of.contains_key(&clip.id) {
                let track_id = track_id.expect("captured before removing clip");
                self.followed
                    .entry(clip.id.clone())
                    .or_insert((track_id, clip.start));
            }
            self.unindex_clip_relations(&clip);
            self.step_clips_removed = true;
            self.step_removed_ids.push(clip.id.clone());
            if let Some(link) = &clip.link {
                self.step_touched_links.push(link.clone());
                self.step_links_changed = true;
            }
        }
        clip
    }

    pub(super) fn reindex_track(&mut self, s: usize, t: usize, from: usize) {
        if !self.unique_ids {
            self.rebuild_clip_index();
            return;
        }
        let clips = &self.project.sequences[s].tracks[t].clips;
        for (c, clip) in clips.iter().enumerate().skip(from) {
            self.clip_index.insert(
                clip.id.clone(),
                ClipAt {
                    sequence: s,
                    track: t,
                    clip: c,
                },
            );
        }
    }

    pub(super) fn rebuild_clip_index(&mut self) {
        self.clip_index.clear();
        for (s, sequence) in self.project.sequences.iter().enumerate() {
            for (t, track) in sequence.tracks.iter().enumerate() {
                for (c, clip) in track.clips.iter().enumerate() {
                    self.clip_index.entry(clip.id.clone()).or_insert(ClipAt {
                        sequence: s,
                        track: t,
                        clip: c,
                    });
                }
            }
        }
    }

    pub(super) fn rebuild_transition_indexes(&mut self) {
        self.transition_index.clear();
        self.transitions_by_clip.clear();
        for (s, sequence) in self.project.sequences.iter().enumerate() {
            for (t, track) in sequence.tracks.iter().enumerate() {
                for (idx, tr) in track.transitions.iter().enumerate() {
                    self.transition_index
                        .entry(tr.id.clone())
                        .or_insert((s, t, idx));
                    self.transitions_by_clip
                        .entry(tr.from.clone())
                        .or_default()
                        .push(tr.id.clone());
                    if tr.to != tr.from {
                        self.transitions_by_clip
                            .entry(tr.to.clone())
                            .or_default()
                            .push(tr.id.clone());
                    }
                }
            }
        }
    }

    pub(super) fn rebuild_all_indexes(&mut self) {
        self.clip_index.clear();
        self.link_members.clear();
        self.followers_of.clear();
        self.children_of.clear();
        self.transition_index.clear();
        self.transitions_by_clip.clear();
        for (s, sequence) in self.project.sequences.iter().enumerate() {
            for (t, track) in sequence.tracks.iter().enumerate() {
                for (idx, tr) in track.transitions.iter().enumerate() {
                    self.transition_index
                        .entry(tr.id.clone())
                        .or_insert((s, t, idx));
                    self.transitions_by_clip
                        .entry(tr.from.clone())
                        .or_default()
                        .push(tr.id.clone());
                    if tr.to != tr.from {
                        self.transitions_by_clip
                            .entry(tr.to.clone())
                            .or_default()
                            .push(tr.id.clone());
                    }
                }
                for (c, clip) in track.clips.iter().enumerate() {
                    self.clip_index.entry(clip.id.clone()).or_insert(ClipAt {
                        sequence: s,
                        track: t,
                        clip: c,
                    });
                    if let Some(link) = &clip.link {
                        self.link_members
                            .entry(link.clone())
                            .or_default()
                            .insert(clip.id.clone());
                    }
                    if let Some(followed) = &clip.follows {
                        self.followers_of
                            .entry(followed.clone())
                            .or_default()
                            .insert(clip.id.clone());
                    }
                    if let Some(parent) = &clip.parent {
                        self.children_of
                            .entry(parent.clone())
                            .or_default()
                            .insert(clip.id.clone());
                    }
                }
            }
        }
    }

    fn rebuild_link_index(&mut self) {
        self.link_members.clear();
        for sequence in &self.project.sequences {
            for clip in sequence.tracks.iter().flat_map(|t| &t.clips) {
                if let Some(link) = &clip.link {
                    self.link_members
                        .entry(link.clone())
                        .or_default()
                        .insert(clip.id.clone());
                }
            }
        }
    }

    fn rebuild_parent_index(&mut self) {
        self.children_of.clear();
        for sequence in &self.project.sequences {
            for clip in sequence.tracks.iter().flat_map(|t| &t.clips) {
                if let Some(parent) = &clip.parent {
                    self.children_of
                        .entry(parent.clone())
                        .or_default()
                        .insert(clip.id.clone());
                }
            }
        }
    }

    /// What the sequences' worlds keep of clips that no longer exist goes with them.
    fn forget_in_worlds(&mut self, gone: &[Id]) {
        if gone.is_empty() || self.project.sequences.iter().all(|s| s.world.is_none()) {
            return;
        }
        let live: HashSet<Id> = self.project.ids().cloned().collect();
        let gone: Vec<&Id> = gone.iter().filter(|id| !live.contains(*id)).collect();
        for world in self
            .project
            .sequences
            .iter_mut()
            .filter_map(|sequence| sequence.world.as_mut())
        {
            for id in &gone {
                world.forget(id);
            }
        }
    }

    fn retire_step_ids(&mut self) {
        for id in self.step_removed_ids.drain(..) {
            self.ids.retire(&id);
            self.project.retired.insert(id);
        }
    }
    fn apply(&mut self, op: &Op) -> Outcome {
        match op {
            Op::AddMedia(media) => self.add_media(media),
            Op::RelinkMedia { media, path } => self.relink_media(media, path),
            Op::ReplaceMedia(media) => self.replace_media(media),
            Op::RemoveMedia { media } => self.remove_media(media),
            Op::SyncMedia { media, sync } => self.sync_media(media, sync.as_ref()),
            Op::AddStep { media, index, step } => self.add_step(media, *index, step),
            Op::SetStep { media, index, step } => self.set_step(media, *index, step),
            Op::RemoveStep { media, index } => self.remove_step(media, *index),
            Op::AddSequence(sequence) => self.add_sequence(sequence),
            Op::SetSequence { sequence, change } => self.set_sequence(sequence, change),
            Op::RemoveSequence { sequence } => self.remove_sequence(sequence),
            Op::SetWorld { sequence, world } => self.set_world(sequence, world.as_ref()),
            Op::AddTrack {
                sequence,
                id,
                kind,
                index,
            } => self.add_track(sequence, id, *kind, *index),
            Op::SetTrack {
                sequence,
                track,
                change,
            } => self.set_track(sequence, track, change),
            Op::AddBus { sequence, bus } => self.add_bus(sequence, bus),
            Op::SetBus {
                sequence,
                bus,
                change,
            } => self.set_bus(sequence, bus, change),
            Op::RemoveBus { sequence, bus } => self.remove_bus(sequence, bus),
            Op::BusFx {
                sequence,
                bus,
                change,
            } => self.bus_fx(sequence, bus, change),
            Op::TrackFx {
                sequence,
                track,
                change,
            } => self.track_fx(sequence, track, change),
            Op::SetSend {
                sequence,
                target,
                change,
            } => self.set_send(sequence, target, change),
            Op::SetTrackRole {
                sequence,
                track,
                change,
            } => self.set_track_role(sequence, track, change),
            Op::RemoveTrack { sequence, track } => self.remove_track(sequence, track),
            Op::Insert {
                sequence,
                at,
                duration,
                targets,
            } => self.place(sequence, *at, *duration, targets, true),
            Op::Overwrite {
                sequence,
                at,
                duration,
                targets,
            } => self.place(sequence, *at, *duration, targets, false),
            Op::Delete { clips } => self.delete(clips),
            Op::RippleDelete { clips } => self.ripple_delete(clips),
            Op::Lift {
                sequence,
                from,
                to,
                tracks,
            } => self.clear(sequence, *from, *to, tracks.as_deref(), false),
            Op::Extract {
                sequence,
                from,
                to,
                tracks,
            } => self.clear(sequence, *from, *to, tracks.as_deref(), true),
            Op::Trim {
                clip,
                edge,
                delta,
                ripple,
            } => self.trim(clip, *edge, *delta, *ripple),
            Op::Roll { clip, delta, alone } => self.roll(clip, *delta, *alone),
            Op::Slip { clip, delta } => self.slip(clip, *delta),
            Op::Slide { clip, delta } => self.slide(clip, *delta),
            Op::Split { clip, at, tail } => self.split(clip, *at, tail.as_ref()),
            Op::Blade {
                sequence,
                at,
                tracks,
            } => self.blade(sequence, *at, tracks.as_deref()),
            Op::Move { clip, track, delta } => self.move_clip(clip, track.as_ref(), *delta),
            Op::Set { clip, changes } => self.set(clip, changes),
            Op::Speed { clip, speed } => self.speed(clip, speed),
            Op::FxAdd {
                clip,
                effect,
                index,
            } => self.fx_add(clip, effect, *index),
            Op::FxSet {
                clip,
                index,
                enabled,
                params,
            } => self.fx_set(clip, *index, *enabled, params),
            Op::FxRemove { clip, index } => self.fx_remove(clip, *index),
            Op::FxMove { clip, index, to } => self.fx_move(clip, *index, *to),
            Op::MaskAdd { clip, mask, index } => self.mask_add(clip, mask, *index),
            Op::MaskSet {
                clip,
                name,
                shape,
                mode,
                inverted,
                params,
            } => self.mask_set(clip, name, shape.as_ref(), *mode, *inverted, params),
            Op::MaskRemove { clip, name } => self.mask_remove(clip, name),
            Op::AddTransition {
                id,
                from,
                to,
                fx,
                version,
                duration,
                align,
                params,
            } => self.add_transition(
                id.as_ref(),
                from,
                to,
                (fx, *version),
                *duration,
                *align,
                params,
            ),
            Op::SetTransition {
                id,
                duration,
                align,
                params,
            } => self.set_transition(id, *duration, *align, params),
            Op::RemoveTransition { id } => self.remove_transition(id),
            Op::AddMarker {
                sequence,
                id,
                at,
                duration,
                name,
                color,
                note,
            } => self.add_marker(sequence, id.as_ref(), (*at, *duration), name, *color, note),
            Op::SetMarker { id, change } => self.set_marker(id, change),
            Op::RemoveMarker { id } => self.remove_marker(id),
            Op::Link { clips, group } => self.link(clips, group.as_ref()),
            Op::Unlink { clips } => self.unlink(clips),
            Op::Attach { clips, to } => self.attach(clips, to),
            Op::Detach { clips } => self.detach(clips),
        }
    }

    /// Drop transitions whose clips no longer meet, link groups left with a single clip, and
    /// parents that no longer exist, and give what followed a clip that is gone another to
    /// follow.
    fn housekeep(&mut self) {
        let initial_follow = std::mem::take(&mut self.needs_initial_follow_housekeep);
        if initial_follow || (!self.unique_ids && self.step_clips_removed) {
            let followed = std::mem::take(&mut self.followed);
            self.refollow(&followed);
        } else if !self.followed.is_empty() {
            let followed = std::mem::take(&mut self.followed);
            self.refollow_incremental(&followed);
        }

        let initial_tr = std::mem::take(&mut self.needs_initial_transition_housekeep);
        let full_tr = initial_tr
            || self.step_full_transition_check
            || !self.unique_ids
            || !self.sorted_non_overlapping;
        if full_tr {
            self.step_dirty_transitions.clear();
            let has_any = !self.transition_index.is_empty()
                || !self.unique_ids
                || self
                    .project
                    .sequences
                    .iter()
                    .flat_map(|s| &s.tracks)
                    .any(|t| !t.transitions.is_empty());
            if has_any {
                let unique_ids = self.unique_ids;
                let clip_index = &self.clip_index;
                let notes = &mut self.notes;
                let removed_ids = &mut self.step_removed_ids;
                let mut removed_any = false;
                for (s, sequence) in self.project.sequences.iter_mut().enumerate() {
                    for (t, track) in sequence.tracks.iter_mut().enumerate() {
                        if track.transitions.is_empty() {
                            continue;
                        }
                        let clips = &track.clips;
                        track.transitions.retain(|transition| {
                            let (from, to) = if unique_ids {
                                (
                                    clip_index
                                        .get(&transition.from)
                                        .filter(|at| at.sequence == s && at.track == t)
                                        .map(|at| at.clip),
                                    clip_index
                                        .get(&transition.to)
                                        .filter(|at| at.sequence == s && at.track == t)
                                        .map(|at| at.clip),
                                )
                            } else {
                                (
                                    clips.iter().position(|c| c.id == transition.from),
                                    clips.iter().position(|c| c.id == transition.to),
                                )
                            };
                            let meets = matches!((from, to), (Some(a), Some(b)) if b == a + 1 && clips[a].end() == clips[b].start);
                            if !meets {
                                notes.push(format!(
                                    "removed transition `{}`: `{}` and `{}` no longer meet",
                                    transition.id, transition.from, transition.to
                                ));
                                removed_ids.push(transition.id.clone());
                                removed_any = true;
                            }
                            meets
                        });
                    }
                }
                if removed_any {
                    self.rebuild_transition_indexes();
                }
            }
        } else if !self.step_dirty_transitions.is_empty() {
            let dirty = std::mem::take(&mut self.step_dirty_transitions);
            let mut seen = HashSet::with_capacity(dirty.len());
            let mut broken: Vec<(usize, usize, usize)> = Vec::new();
            for tr_id in dirty {
                if !seen.insert(tr_id.clone()) {
                    continue;
                }
                let Some(&(s, t, idx)) = self.transition_index.get(&tr_id) else {
                    continue;
                };
                let track = &self.project.sequences[s].tracks[t];
                let transition = &track.transitions[idx];
                let from = self
                    .clip_index
                    .get(&transition.from)
                    .filter(|at| at.sequence == s && at.track == t)
                    .map(|at| at.clip);
                let to = self
                    .clip_index
                    .get(&transition.to)
                    .filter(|at| at.sequence == s && at.track == t)
                    .map(|at| at.clip);
                let meets = matches!((from, to), (Some(a), Some(b)) if b == a + 1 && track.clips[a].end() == track.clips[b].start);
                if !meets {
                    broken.push((s, t, idx));
                }
            }
            if !broken.is_empty() {
                broken.sort_unstable();
                for &(s, t, idx) in &broken {
                    let transition = &self.project.sequences[s].tracks[t].transitions[idx];
                    self.notes.push(format!(
                        "removed transition `{}`: `{}` and `{}` no longer meet",
                        transition.id, transition.from, transition.to
                    ));
                    self.step_removed_ids.push(transition.id.clone());
                }
                if broken.len() == 1 {
                    let (s, t, idx) = broken[0];
                    self.remove_transition_at(s, t, idx);
                } else {
                    let mut by_track: BTreeMap<(usize, usize), HashSet<usize>> = BTreeMap::new();
                    for (s, t, idx) in broken {
                        by_track.entry((s, t)).or_default().insert(idx);
                    }
                    for ((s, t), drop_indices) in by_track {
                        let transitions = &mut self.project.sequences[s].tracks[t].transitions;
                        let mut pos = 0usize;
                        transitions.retain(|tr| {
                            let drop = drop_indices.contains(&pos);
                            pos += 1;
                            if drop {
                                self.transition_index.remove(&tr.id);
                                remove_vec_member(&mut self.transitions_by_clip, &tr.from, &tr.id);
                                if tr.to != tr.from {
                                    remove_vec_member(
                                        &mut self.transitions_by_clip,
                                        &tr.to,
                                        &tr.id,
                                    );
                                }
                            }
                            !drop
                        });
                        for (i, tr) in transitions.iter().enumerate() {
                            self.transition_index.insert(tr.id.clone(), (s, t, i));
                        }
                    }
                }
            }
        }

        let initial_link = std::mem::take(&mut self.needs_initial_link_housekeep);
        if initial_link || !self.unique_ids {
            if initial_link
                || !self.link_members.is_empty()
                || self.step_links_changed
                || self.step_clips_removed
            {
                let mut live_links: HashSet<Id> = HashSet::new();
                let mut cleared_links: Vec<Id> = Vec::new();
                for sequence in &mut self.project.sequences {
                    let mut counts = BTreeMap::<Id, usize>::new();
                    for clip in sequence.tracks.iter().flat_map(|t| &t.clips) {
                        if let Some(link) = &clip.link {
                            *counts.entry(link.clone()).or_default() += 1;
                        }
                    }
                    for clip in sequence.tracks.iter_mut().flat_map(|t| &mut t.clips) {
                        if clip.link.as_ref().is_some_and(|link| counts[link] < 2) {
                            if let Some(link) = clip.link.take() {
                                cleared_links.push(link);
                            }
                        } else if let Some(link) = &clip.link {
                            live_links.insert(link.clone());
                        }
                    }
                }
                for link in cleared_links
                    .into_iter()
                    .chain(self.step_touched_links.drain(..))
                {
                    if !live_links.contains(&link) {
                        self.step_removed_ids.push(link);
                    }
                }
                self.rebuild_link_index();
            } else {
                self.step_touched_links.clear();
            }
        } else if self.step_links_changed {
            let touched = std::mem::take(&mut self.step_touched_links);
            let mut seen = HashSet::with_capacity(touched.len());
            for link in touched {
                if !seen.insert(link.clone()) {
                    continue;
                }
                let Some(members) = self.link_members.get(&link) else {
                    self.step_removed_ids.push(link);
                    continue;
                };
                if members.is_empty() {
                    self.link_members.remove(&link);
                    self.step_removed_ids.push(link);
                    continue;
                }
                // Count per sequence to match full housekeeping even for cross-sequence groups.
                let mut by_seq: HashMap<usize, Vec<(Id, ClipAt)>> = HashMap::new();
                for clip_id in members {
                    if let Some(at) = self.locate_clip(clip_id.as_str()) {
                        by_seq
                            .entry(at.sequence)
                            .or_default()
                            .push((clip_id.clone(), at));
                    }
                }
                let mut singletons: Vec<(Id, ClipAt)> = Vec::new();
                let mut any_kept = false;
                for (_, seq_members) in by_seq {
                    if seq_members.len() < 2 {
                        singletons.extend(seq_members);
                    } else {
                        any_kept = true;
                    }
                }
                for (clip_id, at) in singletons {
                    self.project.clip_at_mut(at).link = None;
                    remove_set_member(&mut self.link_members, &link, &clip_id);
                }
                if !any_kept {
                    self.link_members.remove(&link);
                    self.step_removed_ids.push(link);
                }
            }
        } else {
            self.step_touched_links.clear();
        }

        let initial_parent = std::mem::take(&mut self.needs_initial_parent_housekeep);
        if initial_parent || (!self.unique_ids && self.step_clips_removed) {
            if self.unique_ids {
                let clip_index = &self.clip_index;
                let mut changed = false;
                for (s, sequence) in self.project.sequences.iter_mut().enumerate() {
                    for clip in sequence.tracks.iter_mut().flat_map(|t| &mut t.clips) {
                        if clip.parent.as_ref().is_some_and(|id| {
                            !clip_index.get(id).is_some_and(|at| at.sequence == s)
                        }) {
                            self.notes.push(format!(
                                "`{}` no longer moves with `{}`, which is gone",
                                clip.id,
                                clip.parent.as_ref().map_or("", Id::as_str)
                            ));
                            clip.parent = None;
                            changed = true;
                        }
                    }
                }
                if changed {
                    self.rebuild_parent_index();
                }
            } else {
                for sequence in &mut self.project.sequences {
                    let clips: BTreeSet<Id> = sequence
                        .tracks
                        .iter()
                        .flat_map(|track| &track.clips)
                        .map(|clip| clip.id.clone())
                        .collect();
                    for clip in sequence.tracks.iter_mut().flat_map(|t| &mut t.clips) {
                        if clip.parent.as_ref().is_some_and(|id| !clips.contains(id)) {
                            self.notes.push(format!(
                                "`{}` no longer moves with `{}`, which is gone",
                                clip.id,
                                clip.parent.as_ref().map_or("", Id::as_str)
                            ));
                            clip.parent = None;
                        }
                    }
                }
            }
        } else if self.step_clips_removed && !self.children_of.is_empty() {
            let mut orphaned: Vec<(ClipAt, Id, Id)> = Vec::new();
            for removed in &self.step_removed_ids {
                let Some(children) = self.children_of.remove(removed) else {
                    continue;
                };
                for child_id in children {
                    if let Some(at) = self.locate_clip(child_id.as_str()) {
                        orphaned.push((at, child_id, removed.clone()));
                    }
                }
            }
            if !orphaned.is_empty() {
                orphaned.sort_by_key(|(at, _, _)| (at.sequence, at.track, at.clip));
                for (at, child_id, parent_id) in orphaned {
                    self.notes.push(format!(
                        "`{child_id}` no longer moves with `{parent_id}`, which is gone"
                    ));
                    self.project.clip_at_mut(at).parent = None;
                }
            }
        }
    }
}

fn remove_set_member(map: &mut HashMap<Id, HashSet<Id>>, key: &Id, member: &Id) {
    let empty = if let Some(set) = map.get_mut(key) {
        set.remove(member);
        set.is_empty()
    } else {
        false
    };
    if empty {
        map.remove(key);
    }
}

fn remove_vec_member(map: &mut HashMap<Id, Vec<Id>>, key: &Id, member: &Id) {
    let empty = if let Some(list) = map.get_mut(key) {
        list.retain(|id| id != member);
        list.is_empty()
    } else {
        false
    };
    if empty {
        map.remove(key);
    }
}
