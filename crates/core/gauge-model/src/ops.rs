//! Edit operations.
//!
//! Every change to a project is a list of operations applied atomically: the
//! whole list succeeds or the project is unchanged.

use crate::catalog::Catalog;
use crate::diag::Diagnostic;
use crate::id::{Id, IdGen};
use crate::making::Step;
use crate::model::{Media, Project, Sequence, Synced};
use crate::time::{Rate, Time};
use crate::time_warp::TimeWarp;
use crate::validate::errors;
use std::collections::HashSet;

mod lookup;
mod media;
mod sequence;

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
    /// Non-linear observer-to-world time warp (`Some(None)` clears it).
    pub warp: Option<Option<TimeWarp>>,
}

/// One edit applied to a [`Project`].
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    AddMedia(Media),
    /// Point media at another path, keeping everything else it records.
    RelinkMedia {
        media: Id,
        path: String,
    },
    /// Swap the file behind the media with this `id` for the one described:
    /// its path, rate, timecode, duration, streams, reel, and recipe. The steps
    /// that say how the media is made stay as they are: they change by their own
    /// operations.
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
    /// Add an empty sequence; its Layer-P/E world follows with `SetWorld` or `Output`.
    AddSequence(Sequence),
    SetSequence {
        sequence: Id,
        change: SequenceChange,
    },
    RemoveSequence {
        sequence: Id,
    },
    /// Set or clear a sequence's 4D world ([`crate::world::World`]).
    SetWorld {
        sequence: Id,
        world: Option<crate::world::World>,
    },
    /// Granular mutation on a sequence's Layer-E [`crate::world::OutputGraph`] (preserves Layer-P digest).
    Output {
        sequence: Id,
        edit: crate::world::OutputEdit,
    },
}

/// What an applied list of operations did beyond its literal request.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// Entities created by the operations.
    pub created: Vec<Id>,
    /// Entities removed by the operations.
    pub removed: Vec<Id>,
    /// Consequences worth telling the caller.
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
        for media in &project.media {
            if project.retired.contains(&media.id) || !ids.reserve(&media.id) {
                unique_ids = false;
            }
        }
        for sequence in &project.sequences {
            if project.retired.contains(&sequence.id) || !ids.reserve(&sequence.id) {
                unique_ids = false;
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
                unique_ids,
                step_removed_ids: Vec::new(),
            },
            done: 0,
        }
    }

    /// The project as the operations so far leave it. It is checked as a
    /// whole only by [`Steps::finish`].
    pub fn project(&self) -> &Project {
        &self.editor.project
    }

    /// Apply the next operation. One that is refused leaves the steps of
    /// no further use.
    pub fn step(&mut self, op: &Op) -> Result<(), Rejected> {
        let editor = &mut self.editor;
        editor.step_removed_ids.clear();
        let needs_before_ids = !editor.unique_ids || matches!(op, Op::RemoveSequence { .. });
        let before_ids =
            needs_before_ids.then(|| editor.project.ids().cloned().collect::<Vec<_>>());
        editor.apply(op).map_err(|diagnostic| Rejected {
            op: Some(self.done),
            diagnostics: vec![diagnostic],
        })?;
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
        let report = Report {
            created: Vec::new(),
            removed: Vec::new(),
            notes: editor.notes,
        };
        Ok((editor.project, report))
    }
}

type Outcome<T = ()> = Result<T, Diagnostic>;

fn fail(code: &'static str, message: impl Into<String>) -> Diagnostic {
    Diagnostic::error(code, message)
}

struct Editor<'a> {
    project: Project,
    catalog: &'a Catalog,
    ids: IdGen,
    notes: Vec<String>,
    unique_ids: bool,
    step_removed_ids: Vec<Id>,
}

impl Editor<'_> {
    /// Remove stale references in sequence worlds when project-level ids are retired.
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
            Op::Output { sequence, edit } => self.edit_output(sequence, edit),
        }
    }
}
