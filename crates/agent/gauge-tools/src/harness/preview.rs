//! What an edit's preview shows: the span of the sequence it changed, and contact sheets of
//! the frames that show what it changed there, before and after.

use super::{inline_image, inline_image_bytes};
use crate::{GaugeMcpRouter, McpError};
use gauge_lang::Clock;
use gauge_model::{Catalog, Project, Sequence, Time};
use serde_json::{json, Value};

/// A preview shows the frames that show best what an edit changed in Layer-P/E,
/// two cuts to a row.
const PREVIEW_FRAMES: usize = 8;
const PREVIEW_COLUMNS: usize = 4;
const PREVIEW_WIDTH: u32 = 480;

impl GaugeMcpRouter {
    /// Contact sheets of what the edit changed in `from`–`to`, before and
    /// after: the frames [`preview_times`] picks on each side. `before` and
    /// `after` have their media paths resolved.
    pub(super) fn preview(
        &self,
        sequence: &Sequence,
        from: Time,
        to: Time,
        before: &Project,
        after: &Project,
    ) -> Result<Value, McpError> {
        let clock = Clock::of_sequence(sequence);
        let mut result = json!({
            "sequence": sequence.id.to_string(),
            "from": clock.print_position(from),
            "to": clock.print_position(to),
        });
        let catalog = self.catalog();
        for (side, project, other) in [("before", before, after), ("after", after, before)] {
            let times = preview_times(project, other, &catalog, sequence.id.as_str());
            if times.is_empty() {
                result[side] = json!({"empty": true});
                continue;
            }
            // Frames this small are as the proxies show them, where they show as much.
            let shown = self.with_proxies(project, sequence.id.as_str(), &times, PREVIEW_WIDTH);
            let capture = self.capture_frames(
                shown.as_ref(),
                sequence.id.as_str(),
                &times,
                PREVIEW_WIDTH,
                Some(PREVIEW_COLUMNS),
            )?;
            let mut sheet = json!({
                "frames": times.iter().map(|time| clock.print_position(*time)).collect::<Vec<_>>(),
                "path": capture.sheet,
            });
            match capture.sheet_bytes.as_deref() {
                Some(bytes) => inline_image_bytes(&mut sheet, bytes, "image/jpeg")?,
                None => inline_image(&mut sheet)?,
            }
            result[side] = sheet;
        }
        Ok(result)
    }
}

/// The first sequence that differs between two projects, and the span of it that differs.
pub(super) fn changed_range(before: &Project, after: &Project) -> Option<(Sequence, Time, Time)> {
    after.sequences.iter().find_map(|sequence| {
        let (from, to) = changed_span(sequence, before.sequence(sequence.id.as_str()))?;
        Some((sequence.clone(), from, to))
    })
}

/// The span of `sequence` that differs from `old`, what it was.
fn changed_span(sequence: &Sequence, old: Option<&Sequence>) -> Option<(Time, Time)> {
    let mut span: Option<(Time, Time)> = None;
    let mut extend = |from: Time, to: Time| {
        span = Some(match span {
            None => (from, to),
            Some((start, end)) => (start.min(from), end.max(to)),
        });
    };
    let whole = sequence
        .duration()
        .max(old.map_or(Time::ZERO, Sequence::duration));
    let old_world = old.and_then(|o| o.world.as_ref());
    match (sequence.world.as_ref(), old_world) {
        (Some(cur), Some(prev)) if cur != prev => {
            if cur.physics != prev.physics
                || cur.fps != prev.fps
                || cur.seconds != prev.seconds
                || cur.frame != prev.frame
            {
                extend(Time::ZERO, whole);
            }
            let cur_out = cur.output.as_deref();
            let prev_out = prev.output.as_deref();
            if cur_out != prev_out {
                let ops_changed = cur_out.map(|o| (&o.optical_ops, &o.audio_ops, &o.annotations))
                    != prev_out.map(|o| (&o.optical_ops, &o.audio_ops, &o.annotations));
                if ops_changed {
                    extend(Time::ZERO, whole);
                }
                let empty_cuts: &[gauge_model::world::ObserverCut] = &[];
                let cur_cuts = cur_out.map_or(empty_cuts, |o| o.cuts.as_slice());
                let prev_cuts = prev_out.map_or(empty_cuts, |o| o.cuts.as_slice());
                for c in cur_cuts {
                    match prev_cuts.iter().find(|p| p.id == c.id) {
                        Some(was) if was == c => {}
                        Some(was) => {
                            extend(
                                Time::from_flicks(was.out_start_flicks),
                                Time::from_flicks(was.out_end_flicks()),
                            );
                            extend(
                                Time::from_flicks(c.out_start_flicks),
                                Time::from_flicks(c.out_end_flicks()),
                            );
                        }
                        None => extend(
                            Time::from_flicks(c.out_start_flicks),
                            Time::from_flicks(c.out_end_flicks()),
                        ),
                    }
                }
                for was in prev_cuts {
                    if !cur_cuts.iter().any(|c| c.id == was.id) {
                        extend(
                            Time::from_flicks(was.out_start_flicks),
                            Time::from_flicks(was.out_end_flicks()),
                        );
                    }
                }
                let empty_ov: &[gauge_model::world::OutputOverlay] = &[];
                let cur_ov = cur_out.map_or(empty_ov, |o| o.overlays.as_slice());
                let prev_ov = prev_out.map_or(empty_ov, |o| o.overlays.as_slice());
                for ov in cur_ov {
                    match prev_ov.iter().find(|p| p.id == ov.id) {
                        Some(was) if was == ov => {}
                        Some(was) => {
                            extend(
                                Time::from_flicks(was.start_flicks),
                                Time::from_flicks(was.end_flicks()),
                            );
                            extend(
                                Time::from_flicks(ov.start_flicks),
                                Time::from_flicks(ov.end_flicks()),
                            );
                        }
                        None => extend(
                            Time::from_flicks(ov.start_flicks),
                            Time::from_flicks(ov.end_flicks()),
                        ),
                    }
                }
                for was in prev_ov {
                    if !cur_ov.iter().any(|o| o.id == was.id) {
                        extend(
                            Time::from_flicks(was.start_flicks),
                            Time::from_flicks(was.end_flicks()),
                        );
                    }
                }
            }
        }
        (Some(_), None) | (None, Some(_)) => extend(Time::ZERO, whole),
        _ => {}
    }
    let (from, to) = span?;
    (to > from).then_some((from, to))
}

/// The positions in `sequence` that show what an edit changed on `side`, the
/// project before or after it, compared with `other`: cuts added/moved/removed,
/// overlays changed, and start/mid/end when Layer-P physics or global output ops change.
fn preview_times(side: &Project, other: &Project, _catalog: &Catalog, sequence: &str) -> Vec<Time> {
    let Some(sequence) = side.sequence(sequence) else {
        return Vec::new();
    };
    let old = other.sequence(sequence.id.as_str());
    let rate = sequence.rate;
    let mut times = Vec::new();
    let mut cut = |at: Time| times.extend([at - rate.frame_duration(), at]);
    let mut middles = Vec::new();
    let mut most = Vec::new();
    let old_world = old.and_then(|o| o.world.as_ref());
    if sequence.world.as_ref() != old_world {
        let mut world_whole_changed = match (sequence.world.as_ref(), old_world) {
            (Some(cur), Some(prev)) => {
                cur.physics != prev.physics
                    || cur.fps != prev.fps
                    || cur.seconds != prev.seconds
                    || cur.frame != prev.frame
            }
            (Some(_), None) | (None, Some(_)) => true,
            (None, None) => false,
        };
        let cur_out = sequence.world.as_ref().and_then(|w| w.output.as_deref());
        let prev_out = old_world.and_then(|w| w.output.as_deref());
        if cur_out.map(|o| (&o.optical_ops, &o.audio_ops, &o.annotations))
            != prev_out.map(|o| (&o.optical_ops, &o.audio_ops, &o.annotations))
        {
            world_whole_changed = true;
        }
        let empty_cuts: &[gauge_model::world::ObserverCut] = &[];
        let cur_cuts = cur_out.map_or(empty_cuts, |o| o.cuts.as_slice());
        let prev_cuts = prev_out.map_or(empty_cuts, |o| o.cuts.as_slice());
        for c in cur_cuts {
            let start = Time::from_flicks(c.out_start_flicks);
            let end = Time::from_flicks(c.out_end_flicks());
            match prev_cuts.iter().find(|p| p.id == c.id) {
                Some(was) if was == c => {}
                Some(was) => {
                    if (was.out_start_flicks, was.duration_flicks)
                        != (c.out_start_flicks, c.duration_flicks)
                    {
                        cut(start);
                        cut(end);
                    }
                    let (first, last) = (rate.frames_floor(start), rate.frames_floor(end));
                    middles.push(rate.time_of(first + (last - first) / 2));
                    if (was.transition.as_deref(), was.transition_flicks)
                        != (c.transition.as_deref(), c.transition_flicks)
                        && c.transition_flicks > 0
                    {
                        let frames = rate
                            .frames_floor(Time::from_flicks(c.transition_flicks))
                            .max(1);
                        middles.extend([1, 2, 3].map(|q| rate.time_of(first + frames * q / 4)));
                    }
                }
                None => {
                    cut(start);
                    cut(end);
                    let (first, last) = (rate.frames_floor(start), rate.frames_floor(end));
                    middles.push(rate.time_of(first + (last - first) / 2));
                }
            }
        }
        for was in prev_cuts {
            if !cur_cuts.iter().any(|c| c.id == was.id) {
                cut(Time::from_flicks(was.out_start_flicks));
            }
        }
        let empty_ov: &[gauge_model::world::OutputOverlay] = &[];
        let cur_ov = cur_out.map_or(empty_ov, |o| o.overlays.as_slice());
        let prev_ov = prev_out.map_or(empty_ov, |o| o.overlays.as_slice());
        for ov in cur_ov {
            if prev_ov.iter().find(|p| p.id == ov.id) != Some(ov) {
                let start = Time::from_flicks(ov.start_flicks);
                let end = Time::from_flicks(ov.end_flicks());
                let (first, last) = (rate.frames_floor(start), rate.frames_floor(end));
                most.push(rate.time_of(first + (last - first) / 2));
            }
        }
        for was in prev_ov {
            if !cur_ov.iter().any(|o| o.id == was.id) {
                cut(Time::from_flicks(was.start_flicks));
            }
        }
        if world_whole_changed {
            let total = rate.frames_floor(sequence.duration());
            if total > 0 {
                middles.extend([
                    rate.time_of(0),
                    rate.time_of(total / 2),
                    rate.time_of((total - 1).max(0)),
                ]);
            }
        }
    }
    times.extend(middles);
    let duration = sequence.duration();
    let shown = |mut times: Vec<Time>| {
        times.retain(|time| !time.is_negative() && *time < duration);
        times.sort();
        times.dedup();
        times
    };
    let mut most = shown(most);
    most.truncate(PREVIEW_FRAMES);
    let room = PREVIEW_FRAMES - most.len();
    let rest: Vec<Time> = shown(times)
        .into_iter()
        .filter(|time| !most.contains(time))
        .take(room)
        .collect();
    most.extend(rest);
    most.sort();
    most
}
