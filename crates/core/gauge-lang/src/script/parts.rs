//! The commands that add, set, and remove the parts of a project: media and
//! the steps that make them, sequences, and sequence time warps.

use super::{Parsed, Script};
use crate::doc::{
    media_fields, parse_metres, parse_sample_rate, parse_sequence_color, parse_size,
    sequence_fields,
};
use crate::lex::{Arg, Atom, Line};
use crate::text::{Clock, Fields};
use gauge_model::time::parse_timecode;
use gauge_model::{Id, Op, Rate, SequenceChange};

impl Script<'_> {
    pub(super) fn media(&mut self, mut fields: Fields<'_>) -> Parsed {
        let line = fields.line();
        let action = fields.word(1, "add, relink, replace, sync, or remove")?;
        let id = fields.id(2, "a media id")?;
        let op = match action {
            "add" => Op::AddMedia(media_fields(&mut fields, id)?),
            "relink" => Op::RelinkMedia {
                media: id,
                path: fields
                    .require("path")
                    .and_then(|arg| fields.text(arg))?
                    .to_owned(),
            },
            "replace" => Op::ReplaceMedia(media_fields(&mut fields, id)?),
            "remove" => Op::RemoveMedia { media: id },
            // `with=""` lets go.
            "sync" => {
                let arg = fields.require("with")?;
                let with = fields.text(arg)?;
                let sync = if with.is_empty() {
                    None
                } else {
                    Some(crate::doc::parse_synced(with).map_err(|why| fields.error(arg, why))?)
                };
                Op::SyncMedia { media: id, sync }
            }
            other => {
                return Err(line.error(
                    1,
                    format!("media {other}? use add, relink, replace, sync, or remove"),
                ))
            }
        };
        fields.finish(3)?;
        Ok(vec![op])
    }

    /// `step <media> add [<n>] <step>`, `step <media> set <n> <step, or name=value …>`,
    /// `step <media> remove <n>`: the steps that say how a media's file is made
    /// ([`crate::making`]), counted from 1.
    pub(super) fn step(&mut self, line: &Line) -> Parsed {
        const SHAPE: &str = "`step <media> add [<n>] <step>`, `step <media> set <n> <step, or name=value …>`, or `step <media> remove <n>`, a step being `render`, `generate`, or `join` and what follows it";
        let word = |index: usize| match line.args.get(index) {
            Some(Arg {
                key: None,
                value: Atom::Word(word),
                ..
            }) => Some(word.as_str()),
            _ => None,
        };
        let column = |index: usize| line.args.get(index).map_or(1, |arg| arg.column);
        let id = word(1)
            .and_then(|word| Id::new(word).ok())
            .ok_or_else(|| line.error(column(1), format!("expected a media id: {SHAPE}")))?;
        let media = self
            .project()
            .media(id.as_str())
            .ok_or_else(|| line.missing(column(1), format!("no media `{id}`")))?;
        let steps = &media.steps;
        // The files the steps before the one at `index` make, which that one may read.
        let made = |index: usize| -> Vec<String> {
            steps
                .iter()
                .take(index)
                .map(|step| step.makes().to_owned())
                .collect()
        };
        let number = |index: usize| {
            word(index)
                .and_then(|word| word.parse::<usize>().ok())
                .filter(|number| *number >= 1)
        };
        // A step that is there, by its number.
        let there = |index: usize| {
            let number = number(index).ok_or_else(|| {
                line.error(
                    column(index),
                    format!("expected a step's number, from 1: {SHAPE}"),
                )
            })?;
            if number > steps.len() {
                return Err(line.error(
                    column(index),
                    format!(
                        "media `{id}` has {} and no step {number}",
                        match steps.len() {
                            0 => "no steps".to_owned(),
                            1 => "1 step".to_owned(),
                            more => format!("{more} steps"),
                        }
                    ),
                ));
            }
            Ok(number - 1)
        };
        let op = match word(2) {
            Some("add") => {
                let (index, from) = match number(3) {
                    Some(number) => (Some(number - 1), 4),
                    None => (None, 3),
                };
                let at = index.unwrap_or(steps.len()).min(steps.len());
                Op::AddStep {
                    step: crate::making::read(line, from, &made(at))?,
                    media: id,
                    index,
                }
            }
            Some("set") => {
                let index = there(3)?;
                let made = made(index);
                let step = match crate::making::names(line, 4)? {
                    None => crate::making::read(line, 4, &made)?,
                    Some(names) if names.is_empty() => {
                        return Err(line.error(
                            column(3),
                            format!("say what step {} is to be: names to set, as `seed=8`, or the step whole", index + 1),
                        ))
                    }
                    Some(names) => crate::making::with_names(&steps[index], &names, &made)
                        .map_err(|why| line.error(column(4), why))?,
                };
                Op::SetStep {
                    media: id,
                    index,
                    step,
                }
            }
            Some("remove") => {
                let index = there(3)?;
                if let Some(extra) = line.args.get(4) {
                    return Err(line.error(extra.column, "unexpected argument"));
                }
                Op::RemoveStep { media: id, index }
            }
            _ => {
                return Err(line.error(column(2), format!("expected add, set, or remove: {SHAPE}")))
            }
        };
        Ok(vec![op])
    }

    pub(super) fn sequence_command(&mut self, mut fields: Fields<'_>) -> Parsed {
        let line = fields.line();
        let action = fields.word(1, "add, set, or remove")?;
        let id = fields.id(2, "a sequence id")?;
        let op = match action {
            "add" => {
                let sequence = sequence_fields(&mut fields, id.clone())?;
                if self.sequence.is_none() {
                    self.sequence = Some(id);
                }
                Op::AddSequence(sequence)
            }
            "set" => {
                let existing = self
                    .project()
                    .sequence(id.as_str())
                    .ok_or_else(|| line.missing(1, format!("no sequence `{id}`")))?;
                let rate =
                    fields.take_with("rate", |t| Rate::parse(t).map_err(|e| e.to_string()))?;
                let start_rate = rate.unwrap_or(existing.rate);
                Op::SetSequence {
                    sequence: id,
                    change: SequenceChange {
                        name: fields.take_text("name")?.map(str::to_owned),
                        rate,
                        size: fields.take_with("size", parse_size)?,
                        sample_rate: fields.take_with("audio", parse_sample_rate)?,
                        color: fields.take_with("color", parse_sequence_color)?,
                        start: fields.take_with("start", |t| {
                            parse_timecode(t, start_rate).map_err(|e| e.to_string())
                        })?,
                        metres: fields.take_with("metres", |t| {
                            if t == "none" {
                                Ok(None)
                            } else {
                                parse_metres(t).map(Some)
                            }
                        })?,
                        warp: None,
                    },
                }
            }
            "remove" => Op::RemoveSequence { sequence: id },
            other => {
                return Err(line.error(1, format!("sequence {other}? use add, set, or remove")))
            }
        };
        fields.finish(3)?;
        Ok(vec![op])
    }

    /// `warp bullet_time …`, `warp rewind …`, `warp knots={…} [before=…] [after=…]`,
    /// `warp compose …`, or `warp remove`.
    pub(super) fn warp(&mut self, fields: Fields<'_>) -> Parsed {
        let line = fields.line();
        let s = self.current(line)?;
        let seq = &self.project().sequences[s];
        let sequence = seq.id.clone();
        let clock = Clock::of_sequence(seq);
        let first_word = match fields.positional().get(1) {
            Some(Arg {
                value: Atom::Word(w),
                ..
            }) => Some(w.as_str()),
            _ => None,
        };
        let warp = match first_word {
            Some("remove") => {
                fields.finish(2)?;
                None
            }
            Some("compose") => {
                let next = crate::doc::parse_warp_fields(fields, line, &clock, 2)?;
                Some(match &seq.warp {
                    Some(existing) => existing.clone().then(next),
                    None => next,
                })
            }
            _ => Some(crate::doc::parse_warp_fields(fields, line, &clock, 1)?),
        };
        Ok(vec![Op::SetSequence {
            sequence,
            change: SequenceChange {
                warp: Some(warp),
                ..SequenceChange::default()
            },
        }])
    }
}
