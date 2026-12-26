//! Edits to sequences and what they hold besides clips: their tracks and markers.

use super::{
    fail, ChannelFx, Editor, MarkerChange, Outcome, SequenceChange, TrackChange, TrackRoleChange,
};
use crate::id::Id;
use crate::model::{Content, Effect, Marker, MarkerColor, Sequence, Track, TrackKind};
use crate::time::Time;
use crate::world::World;

/// Apply a [`ChannelFx`] mutation to an audio track's effect stack.
fn apply_fx_change(
    effects: &mut Vec<Effect>,
    owner: &Id,
    code: &'static str,
    change: &ChannelFx,
) -> Outcome {
    let missing = |index: &usize| fail(code, format!("`{owner}` has no effect {}", index + 1));
    match change {
        ChannelFx::Add { effect, index } => {
            let index = index.unwrap_or(effects.len()).min(effects.len());
            effects.insert(index, effect.clone());
        }
        ChannelFx::Set {
            index,
            enabled,
            params,
        } => {
            let effect = effects.get_mut(*index).ok_or_else(|| missing(index))?;
            effect.enabled = enabled.unwrap_or(effect.enabled);
            for (name, value) in params {
                match value {
                    Some(value) => effect.params.insert(name.clone(), value.clone()),
                    None => effect.params.remove(name),
                };
            }
        }
        ChannelFx::Remove { index } => {
            if *index >= effects.len() {
                return Err(missing(index));
            }
            effects.remove(*index);
        }
    }
    Ok(())
}

/// A role as a track keeps it ([`crate::model::track_role`]).
fn track_role(role: Option<&str>) -> Outcome<Option<String>> {
    crate::model::track_role(role.unwrap_or_default())
        .map_err(|message| fail("track.role", message))
}

impl Editor<'_> {
    pub(super) fn add_sequence(&mut self, sequence: &Sequence) -> Outcome {
        if !sequence.tracks.is_empty() || !sequence.markers.is_empty() || sequence.world.is_some() {
            return Err(fail(
                "sequence.not_empty",
                "add the sequence empty, then add tracks",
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
            if rate != target.rate
                && (target.tracks.iter().any(|t| !t.clips.is_empty()) || !target.markers.is_empty())
            {
                return Err(fail(
                    "sequence.conform",
                    format!("sequence `{sequence}` has content; changing its rate needs a conform"),
                ));
            }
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
        let nested_in: Vec<String> = self
            .project
            .sequences
            .iter()
            .flat_map(|s| &s.tracks)
            .flat_map(|t| &t.clips)
            .filter(
                |c| matches!(&c.content, Content::Sequence { sequence: n, .. } if n == sequence),
            )
            .map(|c| c.id.to_string())
            .collect();
        if !nested_in.is_empty() {
            return Err(fail(
                "sequence.in_use",
                format!(
                    "sequence `{sequence}` is nested in {}",
                    nested_in.join(", ")
                ),
            ));
        }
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
        self.rebuild_all_indexes();
        self.step_clips_removed = true;
        self.step_links_changed = true;
        self.step_full_transition_check = true;
        Ok(())
    }

    pub(super) fn track_fx(&mut self, sequence: &Id, track: &Id, change: &ChannelFx) -> Outcome {
        let s = self.sequence(sequence)?;
        let t = self.track(s, track)?;
        let found = &mut self.project.sequences[s].tracks[t];
        apply_fx_change(&mut found.effects, track, "track.effect", change)
    }

    pub(super) fn add_track(
        &mut self,
        sequence: &Id,
        id: &Id,
        kind: TrackKind,
        index: Option<usize>,
    ) -> Outcome {
        let s = self.sequence(sequence)?;
        if self.project.sequences[s].track(id.as_str()).is_some() {
            return Err(fail(
                "track.duplicate",
                format!("track `{id}` already exists"),
            ));
        }
        let tracks = &mut self.project.sequences[s].tracks;
        let len_before = tracks.len();
        let index = index.unwrap_or(len_before).min(len_before);
        tracks.insert(index, Track::new(id.clone(), kind));
        if index < len_before {
            self.rebuild_all_indexes();
        }
        Ok(())
    }

    pub(super) fn set_track(&mut self, sequence: &Id, track: &Id, change: &TrackChange) -> Outcome {
        let s = self.sequence(sequence)?;
        let t = self.track(s, track)?;
        let track = &mut self.project.sequences[s].tracks[t];
        if let Some(name) = &change.name {
            track.name.clone_from(name);
        }
        track.enabled = change.enabled.unwrap_or(track.enabled);
        track.locked = change.locked.unwrap_or(track.locked);
        track.muted = change.muted.unwrap_or(track.muted);
        track.solo = change.solo.unwrap_or(track.solo);
        for (name, value) in &change.params {
            match value {
                Some(value) => track.params.insert(name.clone(), value.clone()),
                None => track.params.remove(name),
            };
        }
        Ok(())
    }

    pub(super) fn remove_track(&mut self, sequence: &Id, track: &Id) -> Outcome {
        let s = self.sequence(sequence)?;
        let t = self.track(s, track)?;
        let found = &self.project.sequences[s].tracks[t];
        if !found.clips.is_empty() {
            return Err(fail(
                "track.not_empty",
                format!(
                    "track {track} still has {} clips; delete them first",
                    found.clips.len()
                ),
            ));
        }
        let removed = self.project.sequences[s].tracks.remove(t);
        for tr in &removed.transitions {
            self.step_removed_ids.push(tr.id.clone());
        }
        if t < self.project.sequences[s].tracks.len() || !removed.transitions.is_empty() {
            self.rebuild_all_indexes();
        }
        Ok(())
    }

    pub(super) fn set_track_role(
        &mut self,
        sequence: &Id,
        track: &Id,
        change: &TrackRoleChange,
    ) -> Outcome {
        let s = self.sequence(sequence)?;
        let t = self.track(s, track)?;
        let role = match &change.role {
            Some(role) => Some(track_role(role.as_deref())?),
            None => None,
        };
        let track = &mut self.project.sequences[s].tracks[t];
        if let Some(role) = role {
            track.role = role;
        }
        track.sync_locked = change.sync_locked.unwrap_or(track.sync_locked);
        Ok(())
    }

    pub(super) fn add_marker(
        &mut self,
        sequence: &Id,
        id: Option<&Id>,
        (at, duration): (Time, Time),
        name: &Option<String>,
        color: Option<MarkerColor>,
        note: &Option<String>,
    ) -> Outcome {
        let s = self.sequence(sequence)?;
        self.aligned(s, at, "marker")?;
        self.aligned(s, duration, "marker duration")?;
        let id = match id {
            Some(id) => {
                self.claim(id)?;
                id.clone()
            }
            None => self.ids.next("mk"),
        };
        let markers = &mut self.project.sequences[s].markers;
        let index = markers.partition_point(|m| m.at <= at);
        markers.insert(
            index,
            Marker {
                id,
                at,
                duration,
                name: name.clone(),
                color,
                note: note.clone(),
            },
        );
        Ok(())
    }

    pub(super) fn set_marker(&mut self, id: &Id, change: &MarkerChange) -> Outcome {
        let (s, index) = self.marker(id)?;
        for time in [change.at, change.duration].into_iter().flatten() {
            self.aligned(s, time, "marker")?;
        }
        let markers = &mut self.project.sequences[s].markers;
        let marker = &mut markers[index];
        marker.at = change.at.unwrap_or(marker.at);
        marker.duration = change.duration.unwrap_or(marker.duration);
        if let Some(name) = &change.name {
            marker.name.clone_from(name);
        }
        if let Some(color) = change.color {
            marker.color = color;
        }
        if let Some(note) = &change.note {
            marker.note.clone_from(note);
        }
        markers.sort_by_key(|m| m.at);
        Ok(())
    }

    pub(super) fn remove_marker(&mut self, id: &Id) -> Outcome {
        let (s, index) = self.marker(id)?;
        self.project.sequences[s].markers.remove(index);
        self.step_removed_ids.push(id.clone());
        Ok(())
    }
}
