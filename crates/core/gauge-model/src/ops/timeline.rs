//! Edits that place, remove, cut, move, and link clips, and the primitives they and the trims
//! are built from: splitting clips, and opening, closing, and clearing time on tracks.

use super::{fail, Editor, NewClip, Outcome};
use crate::id::Id;
use crate::model::{Clip, ClipAt};
use crate::time::Time;
use std::collections::{BTreeMap, HashSet};

impl Editor<'_> {
    // ---- primitives -------------------------------------------------------

    /// Split each `(track, clip)` at `at`. Tails of clips that were linked
    /// together are linked together in a new group, and with them what was
    /// linked to them that is not cut and starts at or after `at`: the
    /// picture of a sound that came in before it, which goes with the part
    /// of that sound under it and not with the part before.
    fn split_all(
        &mut self,
        s: usize,
        members: &[(usize, Id)],
        at: Time,
        named: Option<(Id, Id)>,
    ) -> Vec<Id> {
        if members.is_empty() {
            return Vec::new();
        }
        let mut tails_by_group: BTreeMap<Id, Vec<Id>> = BTreeMap::new();
        let mut tails = Vec::with_capacity(members.len());
        for (t, id) in members {
            let tail_id = match &named {
                Some((clip, tail)) if clip == id => tail.clone(),
                _ => self.ids.next("c"),
            };
            let c = if self.unique_ids {
                self.find(id).clip
            } else {
                self.project.sequences[s].tracks[*t]
                    .clip_index(id.as_str())
                    .expect(
                        "each member was read from its track, and splitting a clip keeps its id",
                    )
            };
            let track = &mut self.project.sequences[s].tracks[*t];
            let offset = at - track.clips[c].start;
            let mut tail = track.clips[c].split_off(offset, tail_id.clone());
            if let Some(group) = tail.link.take() {
                tails_by_group
                    .entry(group)
                    .or_default()
                    .push(tail_id.clone());
            }
            self.retarget_transitions_from(s, *t, id, &tail_id);
            self.mark_clip_layout_changed(id);
            self.insert_clip_at(s, *t, c + 1, tail);
            // The tail is the same thing of the world as the head, for the rest of its time.
            if let Some(world) = self.project.sequences[s].world.as_mut() {
                world.split(id, &tail_id);
            }
            tails.push(tail_id);
        }
        // Once every one is cut, so that the tail of a follower cut with the clip it follows
        // is there to follow that clip's tail.
        if self.has_followers() {
            for ((_, head), tail) in members.iter().zip(&tails) {
                self.follow_tail(s, head, tail, at);
            }
        }
        for (group, mut after) in tails_by_group {
            self.step_touched_links.push(group.clone());
            self.step_links_changed = true;
            // The heads start before the cut, so what else of the group starts from it on
            // was not cut.
            if self.unique_ids {
                if let Some(group_clips) = self.link_members.get(&group) {
                    for id in group_clips {
                        if let Some(pos) = self.locate_clip(id.as_str())
                            && pos.sequence == s
                            && self.clip(pos).start >= at
                        {
                            after.push(id.clone());
                        }
                    }
                }
            } else {
                after.extend(
                    self.project.sequences[s]
                        .tracks
                        .iter()
                        .flat_map(|track| &track.clips)
                        .filter(|clip| clip.link.as_ref() == Some(&group) && clip.start >= at)
                        .map(|clip| clip.id.clone()),
                );
            }
            if after.len() < 2 {
                continue;
            }
            let link = self.ids.next("L");
            for clip in after {
                let at = self.find(&clip);
                self.set_clip_link(at, Some(link.clone()));
            }
        }
        tails
    }

    /// Open `amount` of time at `at` on the ripple tracks of an edit on
    /// `edited`, splitting clips that span `at`. Clips in `exclude` neither
    /// split nor move, and nor does a clip that follows another, for where it
    /// is itself: it goes as far as the one it follows.
    pub(super) fn open_time(
        &mut self,
        s: usize,
        edited: &[usize],
        at: Time,
        amount: Time,
        exclude: &HashSet<Id>,
    ) -> Outcome {
        let tracks = self.ripple_tracks(s, edited);
        let mut spanning = Vec::new();
        for &t in &tracks {
            let clips = &self.project.sequences[s].tracks[t].clips;
            if self.sorted_non_overlapping {
                let idx = clips.partition_point(|c| c.start < at);
                if let Some(clip) = idx.checked_sub(1).and_then(|i| clips.get(i))
                    && !exclude.contains(&clip.id)
                    && clip.follows.is_none()
                    && clip.start < at
                    && clip.end() > at
                {
                    spanning.push((t, clip.id.clone()));
                }
            } else {
                for clip in clips {
                    if !exclude.contains(&clip.id)
                        && clip.follows.is_none()
                        && clip.start < at
                        && clip.end() > at
                    {
                        spanning.push((t, clip.id.clone()));
                    }
                }
            }
        }
        if !spanning.is_empty() {
            self.split_all(s, &spanning, at, None);
        }
        let mut moved = HashSet::new();
        let mut dirty_tracks = Vec::new();
        let track_transitions = !self.transitions_by_clip.is_empty();
        for t in tracks {
            let clips = &mut self.project.sequences[s].tracks[t].clips;
            let start_idx = if self.sorted_non_overlapping {
                clips.partition_point(|c| c.start < at)
            } else {
                0
            };
            let mut saw_moved = false;
            let mut saw_skipped = false;
            for clip in &mut clips[start_idx..] {
                if !exclude.contains(&clip.id) && clip.follows.is_none() && clip.start >= at {
                    clip.start += amount;
                    if track_transitions && let Some(trs) = self.transitions_by_clip.get(&clip.id) {
                        self.step_dirty_transitions.extend(trs.iter().cloned());
                    }
                    moved.insert(clip.id.clone());
                    saw_moved = true;
                } else {
                    saw_skipped = true;
                }
            }
            if saw_moved && saw_skipped {
                dirty_tracks.push(t);
            }
        }
        if !moved.is_empty() {
            self.carry_with_dirty(s, moved, amount, &dirty_tracks)?;
        } else if !self.sorted_non_overlapping {
            self.in_start_order(s);
        }
        Ok(())
    }

    /// Close `[from, to)` on the ripple tracks of an edit on `edited`.
    /// Fails when a clip outside `exclude` occupies the range, because
    /// closing it would cut that clip. A clip that follows another is not
    /// in the way, and goes as far as the one it follows.
    pub(super) fn close_time(
        &mut self,
        s: usize,
        edited: &[usize],
        from: Time,
        to: Time,
        exclude: &HashSet<Id>,
    ) -> Outcome {
        let tracks = self.ripple_tracks(s, edited);
        for &t in &tracks {
            let track = &self.project.sequences[s].tracks[t];
            let blocker = if self.sorted_non_overlapping {
                let start = track.clips.partition_point(|c| c.end() <= from);
                track.clips[start..]
                    .iter()
                    .take_while(|c| c.start < to)
                    .find(|c| !exclude.contains(&c.id) && c.follows.is_none())
            } else {
                track.clips.iter().find(|c| {
                    !exclude.contains(&c.id)
                        && c.follows.is_none()
                        && c.start < to
                        && c.end() > from
                })
            };
            if let Some(blocker) = blocker {
                return Err(fail(
                    "ripple.blocked",
                    format!(
                        "closing {}–{} would cut clip `{}` on track {}; lift it first or use extract to cut every track",
                        self.tc(s, from),
                        self.tc(s, to),
                        blocker.id,
                        track.id
                    ),
                ));
            }
        }
        let mut moved = HashSet::new();
        let mut dirty_tracks = Vec::new();
        let track_transitions = !self.transitions_by_clip.is_empty();
        for t in tracks {
            let clips = &mut self.project.sequences[s].tracks[t].clips;
            let start_idx = if self.sorted_non_overlapping {
                clips.partition_point(|c| c.start < to)
            } else {
                0
            };
            let mut saw_moved = false;
            let mut saw_skipped = false;
            for clip in &mut clips[start_idx..] {
                if !exclude.contains(&clip.id) && clip.follows.is_none() && clip.start >= to {
                    clip.start -= to - from;
                    if track_transitions && let Some(trs) = self.transitions_by_clip.get(&clip.id) {
                        self.step_dirty_transitions.extend(trs.iter().cloned());
                    }
                    moved.insert(clip.id.clone());
                    saw_moved = true;
                } else {
                    saw_skipped = true;
                }
            }
            if saw_moved
                && (saw_skipped
                    || (start_idx > 0
                        && start_idx < clips.len()
                        && clips[start_idx - 1].end() > clips[start_idx].start))
            {
                dirty_tracks.push(t);
            }
        }
        if !moved.is_empty() {
            self.carry_with_dirty(s, moved, from - to, &dirty_tracks)?;
        } else if !self.sorted_non_overlapping {
            self.in_start_order(s);
        }
        Ok(())
    }

    /// Remove `[from, to)` from `tracks`, trimming or splitting clips at
    /// the edges. A clip the range falls inside is cut in two, and the far
    /// parts of clips that were linked together are linked together, as a
    /// blade's are: so they are cut on every track at once, and not a
    /// track at a time, which would leave each far part with nothing to be
    /// linked to.
    fn clear_tracks(&mut self, s: usize, tracks: &[usize], from: Time, to: Time) {
        let mut inside = Vec::new();
        for &t in tracks {
            let clips = &self.project.sequences[s].tracks[t].clips;
            if self.sorted_non_overlapping {
                let idx = clips.partition_point(|c| c.end() <= from);
                if let Some(clip) = clips.get(idx)
                    && clip.start < from
                    && clip.end() > to
                {
                    inside.push((t, clip.id.clone()));
                }
            } else {
                for clip in clips {
                    if clip.start < from && clip.end() > to {
                        inside.push((t, clip.id.clone()));
                    }
                }
            }
        }
        if !inside.is_empty() {
            self.split_all(s, &inside, to, None);
        }
        for &t in tracks {
            let clips = &self.project.sequences[s].tracks[t].clips;
            let overlapping: Vec<Id> = if self.sorted_non_overlapping {
                let start = clips.partition_point(|c| c.end() <= from);
                clips[start..]
                    .iter()
                    .take_while(|c| c.start < to)
                    .map(|c| c.id.clone())
                    .collect()
            } else {
                clips
                    .iter()
                    .filter(|c| c.start < to && c.end() > from)
                    .map(|c| c.id.clone())
                    .collect()
            };
            for id in overlapping {
                let c = if self.unique_ids {
                    self.find(&id).clip
                } else {
                    self.project.sequences[s].tracks[t]
                        .clip_index(id.as_str())
                        .expect("each was read from this track, and only its own turn removes it")
                };
                let (clip_start, clip_end) = {
                    let clip = &self.project.sequences[s].tracks[t].clips[c];
                    (clip.start, clip.end())
                };
                if clip_start >= from && clip_end <= to {
                    self.remove_clip_at(s, t, c, true);
                } else if clip_start < from {
                    let clip = &mut self.project.sequences[s].tracks[t].clips[c];
                    clip.move_tail(from - clip_end);
                    self.mark_clip_layout_changed(&id);
                } else {
                    let clip = &mut self.project.sequences[s].tracks[t].clips[c];
                    clip.move_head(to - clip_start);
                    self.mark_clip_layout_changed(&id);
                }
            }
        }
    }

    // ---- operations -------------------------------------------------------

    pub(super) fn place(
        &mut self,
        sequence: &Id,
        at: Time,
        duration: Time,
        targets: &[(Id, NewClip)],
        ripple: bool,
    ) -> Outcome {
        let s = self.sequence(sequence)?;
        self.aligned(s, at, "position")?;
        self.aligned(s, duration, "duration")?;
        if at.is_negative() || !duration.is_positive() {
            return Err(fail(
                "clip.time",
                "clips need a non-negative position and a positive duration",
            ));
        }
        if targets.is_empty() {
            return Err(fail("place.target", "name at least one target track"));
        }
        let mut placed = Vec::new();
        for (track, clip) in targets {
            let t = self.track(s, track)?;
            self.unlocked(s, t)?;
            if placed.iter().any(|(other, _)| *other == t) {
                return Err(fail(
                    "place.target",
                    format!("track {track} is named twice"),
                ));
            }
            self.check_placeable(s, t, &clip.content)?;
            let id = match &clip.id {
                Some(id) => {
                    self.claim(id)?;
                    id.clone()
                }
                None => self.ids.next("c"),
            };
            placed.push((t, id));
        }
        let edited: Vec<usize> = placed.iter().map(|(t, _)| *t).collect();
        if ripple {
            self.open_time(s, &edited, at, duration, &HashSet::new())?;
        } else {
            self.clear_tracks(s, &edited, at, at + duration);
        }
        let link = (placed.len() > 1).then(|| self.ids.next("L"));
        for ((t, id), (_, spec)) in placed.into_iter().zip(targets) {
            let mut clip = Clip::new(id, spec.content.clone(), at, duration);
            clip.name.clone_from(&spec.name);
            clip.props.clone_from(&spec.props);
            clip.link.clone_from(&link);
            let idx = self.insert_clip(s, t, clip);
            self.check_source(ClipAt {
                sequence: s,
                track: t,
                clip: idx,
            })?;
        }
        Ok(())
    }

    pub(super) fn delete(&mut self, clips: &[Id]) -> Outcome {
        for at in self.selection(clips)? {
            self.unlocked(at.sequence, at.track)?;
        }
        for id in self.selection_ids(clips)? {
            let at = self.find(&id);
            self.remove_clip_at(at.sequence, at.track, at.clip, true);
        }
        Ok(())
    }

    pub(super) fn ripple_delete(&mut self, clips: &[Id]) -> Outcome {
        let selection = self.selection(clips)?;
        let Some(first) = selection.first() else {
            return Ok(());
        };
        let s = first.sequence;
        if selection.iter().any(|at| at.sequence != s) {
            return Err(fail(
                "ripple.sequences",
                "ripple-delete clips from one sequence at a time",
            ));
        }
        for at in &selection {
            self.unlocked(s, at.track)?;
        }
        // What follows another is taken out and closes nothing: a ripple edit passes under it.
        let rippling = || {
            selection
                .iter()
                .filter(|at| self.clip(**at).follows.is_none())
        };
        let mut ranges: Vec<(Time, Time)> = rippling()
            .map(|at| (self.clip(*at).start, self.clip(*at).end()))
            .collect();
        ranges.sort();
        let mut merged: Vec<(Time, Time)> = Vec::new();
        for (from, to) in ranges {
            match merged.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => merged.push((from, to)),
            }
        }
        // The clips not yet removed. The ranges go latest first, so closing one leaves the
        // earlier ones where they were.
        let mut ids: HashSet<Id> = selection
            .iter()
            .map(|at| self.clip(*at).id.clone())
            .collect();
        // What follows one of them and is wholly over it goes with it: a title over a shot
        // that is cut out has nothing left to be over. What runs on past it stays, as music
        // under the next shots does.
        let riders: Vec<(Id, Id)> = if self.unique_ids {
            let mut found: Vec<(ClipAt, Id, Id)> = Vec::new();
            for followed_at in rippling() {
                let followed = self.clip(*followed_at);
                let (followed_id, f_start, f_end) =
                    (followed.id.clone(), followed.start, followed.end());
                let Some(followers) = self.followers_of.get(&followed_id) else {
                    continue;
                };
                for follower_id in followers {
                    if ids.contains(follower_id) {
                        continue;
                    }
                    let Some(at) = self.locate_clip(follower_id.as_str()) else {
                        continue;
                    };
                    if at.sequence != s || self.project.sequences[s].tracks[at.track].locked {
                        continue;
                    }
                    let rider = self.clip(at);
                    if rider.start >= f_start && rider.end() <= f_end {
                        found.push((at, follower_id.clone(), followed_id.clone()));
                    }
                }
            }
            found.sort_by_key(|(at, _, _)| (at.track, at.clip));
            found
                .into_iter()
                .map(|(_, rider, followed)| (rider, followed))
                .collect()
        } else {
            self.project.sequences[s]
                .tracks
                .iter()
                .filter(|track| !track.locked)
                .flat_map(|track| &track.clips)
                .filter(|clip| !ids.contains(&clip.id))
                .filter_map(|clip| {
                    let followed = rippling()
                        .map(|at| self.clip(*at))
                        .find(|followed| clip.follows.as_ref() == Some(&followed.id))?;
                    (clip.start >= followed.start && clip.end() <= followed.end())
                        .then(|| (clip.id.clone(), followed.id.clone()))
                })
                .collect()
        };
        let edited: Vec<usize> = rippling().map(|at| at.track).collect();
        for (rider, followed) in riders {
            self.notes.push(format!(
                "took `{rider}` out with `{followed}`, which it followed and was wholly over"
            ));
            ids.insert(rider);
        }
        // Snapshot pre-op `(track_id, start)` for any deleted clip that another clip follows
        // before `close_time` / `carry` can shift followers that are also being removed.
        if self.unique_ids && !self.followers_of.is_empty() {
            for id in &ids {
                if self.followers_of.contains_key(id) {
                    let at = self.find(id);
                    let track_id = self.project.sequences[s].tracks[at.track].id.clone();
                    let start = self.clip(at).start;
                    self.followed.entry(id.clone()).or_insert((track_id, start));
                }
            }
        }
        for &(from, to) in merged.iter().rev() {
            let here: HashSet<Id> = ids
                .iter()
                .filter(|id| {
                    let clip = self.clip(self.find(id));
                    clip.start >= from && clip.end() <= to
                })
                .cloned()
                .collect();
            self.close_time(s, &edited, from, to, &here)?;
            for id in &here {
                let at = self.find(id);
                self.remove_clip_at(s, at.track, at.clip, true);
            }
            ids.retain(|id| !here.contains(id));
        }
        for id in ids {
            let at = self.find(&id);
            self.remove_clip_at(s, at.track, at.clip, true);
        }
        Ok(())
    }

    pub(super) fn clear(
        &mut self,
        sequence: &Id,
        from: Time,
        to: Time,
        tracks: Option<&[Id]>,
        close: bool,
    ) -> Outcome {
        let s = self.sequence(sequence)?;
        self.aligned(s, from, "range start")?;
        self.aligned(s, to, "range end")?;
        if from.is_negative() || to <= from {
            return Err(fail(
                "range.empty",
                "the range must start at or after 0 and end after it starts",
            ));
        }
        let tracks = self.track_set(s, tracks)?;
        if !close {
            self.clear_tracks(s, &tracks, from, to);
            return Ok(());
        }
        // The clips the end of the range is inside. Of those, the ones whose head is in the
        // range too: what each shows from the range's end on comes earlier when it closes,
        // and what it showed before that is gone.
        let mut cut_through = HashSet::new();
        let mut headless = HashSet::new();
        let mut was_at_to = HashSet::new();
        if self.sorted_non_overlapping {
            for &t in &tracks {
                let clips = &self.project.sequences[s].tracks[t].clips;
                let idx = clips.partition_point(|c| c.start < to);
                if let Some(clip) = idx.checked_sub(1).and_then(|i| clips.get(i))
                    && clip.start < to
                    && clip.end() > to
                {
                    cut_through.insert(clip.id.clone());
                    if clip.start >= from {
                        headless.insert(clip.id.clone());
                    }
                }
                if let Some(clip) = clips.get(idx)
                    && clip.start == to
                {
                    was_at_to.insert(clip.id.clone());
                }
            }
        } else {
            for &t in &tracks {
                for clip in &self.project.sequences[s].tracks[t].clips {
                    if clip.start < to && clip.end() > to {
                        cut_through.insert(clip.id.clone());
                        if clip.start >= from {
                            headless.insert(clip.id.clone());
                        }
                    }
                    was_at_to.insert(clip.id.clone());
                }
            }
        }
        self.clear_tracks(s, &tracks, from, to);
        // The range is cut out of every clip in it, followers too, and the part of each
        // after it closes up to the part before. What follows another and was whole
        // after the range goes as far as the one it follows.
        let (mut whole, mut cut) = (HashSet::new(), HashSet::new());
        let mut dirty_tracks = Vec::new();
        let track_transitions = !self.transitions_by_clip.is_empty();
        for t in tracks {
            let clips = &mut self.project.sequences[s].tracks[t].clips;
            let start_idx = if self.sorted_non_overlapping {
                clips.partition_point(|c| c.start < to)
            } else {
                0
            };
            let mut saw_moved = false;
            let mut saw_skipped = false;
            for clip in &mut clips[start_idx..] {
                let part_after = clip.start == to
                    && (cut_through.contains(&clip.id) || !was_at_to.contains(&clip.id));
                if clip.start >= to && (clip.follows.is_none() || part_after) {
                    clip.start -= to - from;
                    if track_transitions && let Some(trs) = self.transitions_by_clip.get(&clip.id) {
                        self.step_dirty_transitions.extend(trs.iter().cloned());
                    }
                    if headless.contains(&clip.id) {
                        cut.insert(clip.id.clone());
                    } else {
                        whole.insert(clip.id.clone());
                    }
                    saw_moved = true;
                } else {
                    saw_skipped = true;
                }
            }
            if saw_moved
                && (saw_skipped
                    || (start_idx > 0
                        && start_idx < clips.len()
                        && clips[start_idx - 1].end() > clips[start_idx].start))
            {
                dirty_tracks.push(t);
            }
        }
        let moved: HashSet<Id> = whole.union(&cut).cloned().collect();
        self.carry_past_with_dirty(s, whole, moved.clone(), from - to, None, &dirty_tracks)?;
        // A follower that stood over a head that went stays where it is.
        self.carry_past_with_dirty(s, cut, moved, from - to, Some(to), &[])?;
        Ok(())
    }

    pub(super) fn split(&mut self, clip: &Id, at: Time, tail: Option<&Id>) -> Outcome {
        let found = self.locate(clip)?;
        let s = found.sequence;
        self.aligned(s, at, "split point")?;
        let target = self.clip(found);
        if at <= target.start || at >= target.end() {
            return Err(fail(
                "split.outside",
                format!(
                    "{} is not inside clip `{clip}` ({}–{})",
                    self.tc(s, at),
                    self.tc(s, target.start),
                    self.tc(s, target.end())
                ),
            ));
        }
        if let Some(tail) = tail {
            self.claim(tail)?;
        }
        let mut members: Vec<(usize, Id)> = Vec::new();
        for member in self.linked(found) {
            let candidate = self.clip(member);
            if candidate.start < at && candidate.end() > at {
                self.unlocked(s, member.track)?;
                members.push((member.track, candidate.id.clone()));
            }
        }
        let named = tail.map(|tail| (clip.clone(), tail.clone()));
        self.split_all(s, &members, at, named);
        Ok(())
    }

    pub(super) fn blade(&mut self, sequence: &Id, at: Time, tracks: Option<&[Id]>) -> Outcome {
        let s = self.sequence(sequence)?;
        self.aligned(s, at, "blade point")?;
        let mut members = Vec::new();
        for t in self.track_set(s, tracks)? {
            let clips = &self.project.sequences[s].tracks[t].clips;
            if self.sorted_non_overlapping {
                let idx = clips.partition_point(|c| c.start < at);
                if let Some(clip) = idx.checked_sub(1).and_then(|i| clips.get(i))
                    && clip.start < at
                    && clip.end() > at
                {
                    members.push((t, clip.id.clone()));
                }
            } else {
                for clip in clips {
                    if clip.start < at && clip.end() > at {
                        members.push((t, clip.id.clone()));
                    }
                }
            }
        }
        self.split_all(s, &members, at, None);
        Ok(())
    }

    pub(super) fn move_clip(&mut self, clip: &Id, track: Option<&Id>, delta: Time) -> Outcome {
        let at = self.locate(clip)?;
        let s = at.sequence;
        self.aligned(s, delta, "move amount")?;
        let destination = match track {
            Some(track) => {
                let t = self.track(s, track)?;
                self.unlocked(s, t)?;
                self.check_placeable(s, t, &self.clip(at).content)?;
                t
            }
            None => at.track,
        };
        let members = self.linked(at);
        let mut moving = Vec::new();
        for member in &members {
            self.unlocked(s, member.track)?;
            let target = if *member == at {
                destination
            } else {
                member.track
            };
            moving.push((target, self.clip(*member).id.clone()));
        }
        let ids: Vec<&Id> = moving.iter().map(|(_, id)| id).collect();
        let mut planned_ranges: Vec<(usize, &Id, Time, Time)> = Vec::with_capacity(moving.len());
        let mut lifted = Vec::new();
        for (target, id) in &moving {
            let found = self.clip(self.find(id));
            let (start, end) = (found.start + delta, found.end() + delta);
            if start.is_negative() {
                return Err(fail(
                    "move.too_far",
                    format!("`{id}` would start before the sequence"),
                ));
            }
            if let Some((_, other_id, _, _)) = planned_ranges
                .iter()
                .find(|(t, _, s0, e0)| *t == *target && *s0 < end && *e0 > start)
            {
                let track = &self.project.sequences[s].tracks[*target];
                return Err(fail(
                    "move.collision",
                    format!(
                        "moving `{id}` to {} on track {} would overlap `{other_id}`; overwrite or make room first",
                        self.tc(s, start),
                        track.id
                    ),
                ));
            }
            if !self.is_track_free(s, *target, start, end, &ids) {
                let track = &self.project.sequences[s].tracks[*target];
                let blocker = track
                    .clips
                    .iter()
                    .find(|c| !ids.contains(&&c.id) && c.start < end && c.end() > start)
                    .map_or_else(String::new, |c| c.id.to_string());
                return Err(fail(
                    "move.collision",
                    format!(
                        "moving `{id}` to {} on track {} would overlap `{blocker}`; overwrite or make room first",
                        self.tc(s, start),
                        track.id
                    ),
                ));
            }
            planned_ranges.push((*target, id, start, end));
        }
        let mut moved = HashSet::with_capacity(moving.len());
        let can_update_in_place = self.sorted_non_overlapping
            && self.unique_ids
            && moving.iter().all(|(target, id)| {
                let at = self.find(id);
                if *target != at.track {
                    return false;
                }
                let clips = &self.project.sequences[s].tracks[at.track].clips;
                let cur = &clips[at.clip];
                let (new_start, new_end) = (cur.start + delta, cur.end() + delta);
                let ok_prev = at.clip.checked_sub(1).is_none_or(|prev_idx| {
                    let prev = &clips[prev_idx];
                    ids.contains(&&prev.id) || prev.end() <= new_start
                });
                let ok_next = clips
                    .get(at.clip + 1)
                    .is_none_or(|next| ids.contains(&&next.id) || new_end <= next.start);
                ok_prev && ok_next
            });
        if can_update_in_place {
            for (_, id) in moving {
                let found = self.find(&id);
                self.project.clip_at_mut(found).start += delta;
                self.mark_clip_layout_changed(&id);
                moved.insert(id);
            }
            return self.carry(s, moved, delta);
        }
        for (target, id) in moving {
            let found = self.find(&id);
            let mut clip = self.remove_clip_at(s, found.track, found.clip, false);
            clip.start += delta;
            lifted.push((target, clip));
        }
        for (target, clip) in lifted {
            moved.insert(clip.id.clone());
            self.insert_clip(s, target, clip);
        }
        self.carry(s, moved, delta)
    }

    pub(super) fn link(&mut self, clips: &[Id], group: Option<&Id>) -> Outcome {
        if clips.len() < 2 {
            return Err(fail("link.size", "link at least two clips"));
        }
        let mut sequence = None;
        for id in clips {
            let at = self.locate(id)?;
            if sequence.is_some_and(|s| s != at.sequence) {
                return Err(fail("link.sequences", "linked clips must share a sequence"));
            }
            sequence = Some(at.sequence);
        }
        let group = match group {
            Some(group) => {
                let in_use_as_group = if self.unique_ids {
                    self.link_members.contains_key(group)
                } else {
                    self.project
                        .sequences
                        .iter()
                        .flat_map(|s| &s.tracks)
                        .flat_map(|t| &t.clips)
                        .any(|c| c.link.as_ref() == Some(group))
                };
                if !in_use_as_group {
                    self.claim(group)?;
                }
                group.clone()
            }
            None => self.ids.next("L"),
        };
        for id in clips {
            let at = self.find(id);
            self.set_clip_link(at, Some(group.clone()));
        }
        self.step_touched_links.push(group);
        self.step_links_changed = true;
        Ok(())
    }

    pub(super) fn unlink(&mut self, clips: &[Id]) -> Outcome {
        for id in clips {
            let at = self.locate(id)?;
            self.set_clip_link(at, None);
        }
        Ok(())
    }
}
