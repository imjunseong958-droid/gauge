//! Edits to sequences and their Layer-P/E worlds.

use super::{fail, Editor, Outcome, SequenceChange};
use crate::id::Id;
use crate::model::Sequence;
use crate::world::World;

impl Editor<'_> {
    pub(super) fn add_sequence(&mut self, sequence: &Sequence) -> Outcome {
        if sequence.world.is_some() {
            return Err(fail(
                "sequence.not_empty",
                "add the sequence empty, then set its world",
            ));
        }
        self.claim(&sequence.id).map_err(|mut error| {
            if error.code == "id.taken" {
                error.message = format!(
                    "{}; `sequence set {} …` changes the one there is",
                    error.message, sequence.id
                );
            }
            error
        })?;
        self.project.sequences.push(sequence.clone());
        Ok(())
    }

    pub(super) fn set_sequence(&mut self, sequence: &Id, change: &SequenceChange) -> Outcome {
        let s = self.sequence(sequence)?;
        let target = &mut self.project.sequences[s];
        if let Some(rate) = change.rate {
            // The start keeps the timecode it reads, unless a new one is given.
            if rate != target.rate && change.start.is_none() {
                (target.start, target.drop_frame) = crate::time::restate_timecode(
                    target.start,
                    target.rate,
                    target.drop_frame,
                    rate,
                );
            }
            target.rate = rate;
        }
        if let Some(name) = &change.name {
            target.name.clone_from(name);
        }
        if let Some((width, height)) = change.size {
            target.width = width;
            target.height = height;
        }
        target.sample_rate = change.sample_rate.unwrap_or(target.sample_rate);
        target.color = change.color.unwrap_or(target.color);
        if let Some((start, drop_frame)) = change.start {
            target.start = start;
            target.drop_frame = drop_frame;
        }
        target.metres = change.metres.unwrap_or(target.metres);
        if let Some(warp) = &change.warp {
            target.warp.clone_from(warp);
        }
        Ok(())
    }

    pub(super) fn set_world(&mut self, sequence: &Id, world: Option<&World>) -> Outcome {
        let s = self.sequence(sequence)?;
        self.project.sequences[s].world = world.cloned();
        Ok(())
    }

    pub(super) fn edit_output(
        &mut self,
        sequence: &Id,
        edit: &crate::world::OutputEdit,
    ) -> Outcome {
        let s = self.sequence(sequence)?;
        let world = self.project.sequences[s]
            .world
            .get_or_insert_with(World::metric_y_up);
        world.output_mut().apply_edit(edit);
        if world
            .output
            .as_deref()
            .is_some_and(crate::OutputGraph::is_empty)
        {
            world.output = None;
        }
        Ok(())
    }

    pub(super) fn remove_sequence(&mut self, sequence: &Id) -> Outcome {
        let s = self.sequence(sequence)?;
        let rendered_by: Vec<String> = self
            .project
            .media
            .iter()
            .filter(|m| {
                m.steps.iter().any(|step| {
                    matches!(step, crate::making::Step::Render { sequence: seq, .. } if seq == sequence.as_str())
                })
            })
            .map(|m| m.id.to_string())
            .collect();
        if !rendered_by.is_empty() {
            return Err(fail(
                "sequence.in_use",
                format!(
                    "sequence `{sequence}` is rendered by media {}",
                    rendered_by.join(", ")
                ),
            ));
        }
        self.project.sequences.remove(s);
        self.step_removed_ids.push(sequence.clone());
        Ok(())
    }
}
