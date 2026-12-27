//! Positions on a sequence as a script reads them: timecode, frames,
//! seconds, `end`, or a Layer-P/E cut, overlay, or media source edge
//! (`<id>.start` / `<id>.end`) with an optional signed offset.

use crate::text::{Clock, Unread};
use gauge_model::{Project, Sequence, Time};

struct Positions<'a> {
    clock: Clock,
    sequence: &'a Sequence,
}

impl<'a> Positions<'a> {
    fn position(&self, text: &str) -> Result<Time, Unread> {
        let (base, rest) = if let Some((id, end, rest)) = [(".start", false), (".end", true)]
            .into_iter()
            .filter_map(|(suffix, end)| {
                let (at, _) = text.rmatch_indices(suffix).find(|&(at, _)| {
                    let after = &text[at + suffix.len()..];
                    after.is_empty() || after.starts_with(['+', '-'])
                })?;
                Some((at, &text[..at], end, &text[at + suffix.len()..]))
            })
            .max_by_key(|(at, ..)| *at)
            .map(|(_, id, end, rest)| (id, end, rest))
        {
            (self.edge(id, end)?, rest)
        } else if let Some(rest) = text
            .strip_prefix("end")
            .filter(|rest| rest.is_empty() || rest.starts_with(['+', '-']))
        {
            (self.sequence.duration(), rest)
        } else {
            return Ok(self.clock.position(text)?);
        };
        match rest {
            "" => Ok(base),
            amount if amount.starts_with(['+', '-']) => Ok(base + self.clock.delta(amount)?),
            _ => Err(
                format!("`{text}`: after an anchor comes an amount such as +12f or -0.5s").into(),
            ),
        }
    }

    /// The start or end of a Layer-E cut/overlay or Layer-P media source of this sequence.
    fn edge(&self, id: &str, end: bool) -> Result<Time, Unread> {
        if let Some(world) = self.sequence.world.as_ref() {
            if let Some(output) = world.output.as_deref() {
                if let Some(cut) = output.cuts.iter().find(|c| c.id == id) {
                    let flicks = if end {
                        cut.out_start_flicks.saturating_add(cut.duration_flicks)
                    } else {
                        cut.out_start_flicks
                    };
                    return Ok(Time::from_flicks(flicks));
                }
                if let Some(ov) = output.overlays.iter().find(|o| o.id == id) {
                    let flicks = if end {
                        ov.end_flicks()
                    } else {
                        ov.start_flicks
                    };
                    return Ok(Time::from_flicks(flicks));
                }
            }
            if let Some(phys) = world.physics.as_deref()
                && let Some(ms) = phys.media_sources.iter().find(|m| m.id == id)
            {
                let flicks = if end {
                    ms.duration_flicks
                        .map(|d| ms.start_flicks.saturating_add(d))
                        .unwrap_or_else(|| self.sequence.duration().flicks())
                } else {
                    ms.start_flicks
                };
                return Ok(Time::from_flicks(flicks));
            }
        }
        Err(format!(
            "no cut, overlay, or media_source `{id}` in sequence `{}`",
            self.sequence.id
        )
        .into())
    }
}

/// Where `text` is on `sequence` of `project`: timecode, frames, seconds,
/// `end`, or `<id>.start` / `<id>.end` with an optional delta.
pub fn sequence_position(
    _project: &Project,
    sequence: &Sequence,
    text: &str,
) -> Result<Time, String> {
    Positions {
        clock: Clock::of_sequence(sequence),
        sequence,
    }
    .position(text)
    .map_err(|unread| unread.message)
}
