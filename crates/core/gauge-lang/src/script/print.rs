//! Operations printed back as script: the line each operation is, read
//! against the project as it stands before it, and the `use` lines a script
//! of them needs.

use crate::doc::{media_line, sequence_line};
use crate::making::print_step;
use crate::text::{number, quote, Clock};
use gauge_model::{apply, Catalog, Id, Media, Op, Project, Rate, SequenceChange, Steps, Time};
use std::fmt::Write as _;

/// Print `op` as script, reading clocks from `project` as it stands before
/// the operation. Applying the printed script repeats the operation. A
/// `use` line comes first when the project has several sequences.
pub fn print_op(project: &Project, _catalog: &Catalog, op: &Op) -> String {
    print_in(project, op, &mut None)
}

/// Print a list of operations as a script, each against the project as the
/// earlier ones leave it, switching sequences with `use` only when needed.
pub fn print_ops(project: &Project, catalog: &Catalog, ops: &[Op]) -> String {
    let mut steps = Steps::new(project, catalog);
    let mut current = None;
    let mut out = String::new();
    for (i, op) in ops.iter().enumerate() {
        out.push_str(&print_in(steps.project(), op, &mut current));
        out.push('\n');
        if steps.step(op).is_err() {
            let mut state = project.clone();
            for prev in &ops[..i] {
                if let Ok((next, _)) = apply(&state, catalog, std::slice::from_ref(prev)) {
                    state = next;
                }
            }
            for rest in &ops[i + 1..] {
                out.push_str(&print_in(&state, rest, &mut current));
                out.push('\n');
                if let Ok((next, _)) = apply(&state, catalog, std::slice::from_ref(rest)) {
                    state = next;
                }
            }
            break;
        }
    }
    out
}

/// The sequence an operation acts in through the script's `use` context.
fn context_of(op: &Op) -> Option<&Id> {
    match op {
        Op::SetSequence { sequence, change } if change.warp.is_some() => Some(sequence),
        Op::SetWorld { sequence, .. } | Op::Output { sequence, .. } => Some(sequence),
        _ => None,
    }
}

fn print_in(project: &Project, op: &Op, current: &mut Option<Id>) -> String {
    let line = op_line(project, op);
    if let Op::AddSequence(sequence) = op {
        current.get_or_insert_with(|| sequence.id.clone());
    }
    match context_of(op) {
        Some(sequence) if current.as_ref() != Some(sequence) => {
            let needed = project.sequences.len() > 1 || current.is_some();
            *current = Some(sequence.clone());
            if needed {
                format!("use {sequence}\n{line}")
            } else {
                line
            }
        }
        _ => line,
    }
}

fn op_line(project: &Project, op: &Op) -> String {
    match op {
        Op::AddMedia(media) => add_media_line(media),
        Op::RelinkMedia { media, path } => format!("media relink {media} path={}", quote(path)),
        Op::ReplaceMedia(media) => media_line(media).replacen("media ", "media replace ", 1),
        Op::RemoveMedia { media } => format!("media remove {media}"),
        Op::SyncMedia { media, sync } => format!(
            "media sync {media} with={}",
            sync.as_ref()
                .map_or_else(|| "\"\"".to_owned(), crate::doc::print_synced)
        ),
        Op::AddStep { media, index, step } => match index {
            Some(index) => format!("step {media} add {} {}", index + 1, print_step(step)),
            None => format!("step {media} add {}", print_step(step)),
        },
        Op::SetStep { media, index, step } => {
            format!("step {media} set {} {}", index + 1, print_step(step))
        }
        Op::RemoveStep { media, index } => format!("step {media} remove {}", index + 1),
        Op::AddSequence(sequence) => {
            sequence_line(sequence).replacen("sequence ", "sequence add ", 1)
        }
        Op::SetSequence { sequence, change } => set_sequence_line(project, sequence, change),
        Op::RemoveSequence { sequence } => format!("sequence remove {sequence}"),
        Op::SetWorld { world, .. } => crate::world::print_world_command(world.as_ref()),
        Op::Output { edit, .. } => crate::world::print_output_command(edit),
    }
}

/// `media add …`.
fn add_media_line(media: &Media) -> String {
    let mut text = media_line(media).replacen("media ", "media add ", 1);
    for step in &media.steps {
        write!(text, "\nstep {} add {}", media.id, print_step(step))
            .expect("writing to a String cannot fail");
    }
    text
}

/// `sequence set …`, plus `warp …` lines when set.
fn set_sequence_line(project: &Project, sequence: &Id, change: &SequenceChange) -> String {
    let mut lines: Vec<String> = Vec::new();
    let has_head = change.name.is_some()
        || change.rate.is_some()
        || change.size.is_some()
        || change.sample_rate.is_some()
        || change.color.is_some()
        || change.start.is_some()
        || change.metres.is_some();
    if has_head || change.warp.is_none() {
        let mut text = format!("sequence set {sequence}");
        if let Some(name) = &change.name {
            write!(text, " name={}", quote(name)).expect("writing to a String cannot fail");
        }
        if let Some(rate) = change.rate {
            write!(text, " rate={rate}").expect("writing to a String cannot fail");
        }
        if let Some((width, height)) = change.size {
            write!(text, " size={width}x{height}").expect("writing to a String cannot fail");
        }
        if let Some(sample_rate) = change.sample_rate {
            write!(text, " audio={sample_rate}").expect("writing to a String cannot fail");
        }
        if let Some(color) = change.color {
            write!(text, " color={}", color.id()).expect("writing to a String cannot fail");
        }
        if let Some(metres) = change.metres {
            let said = metres.map_or_else(|| "none".to_owned(), number);
            write!(text, " metres={said}").expect("writing to a String cannot fail");
        }
        if let Some((start, drop_frame)) = change.start {
            let rate = change
                .rate
                .or_else(|| project.sequence(sequence.as_str()).map(|s| s.rate))
                .unwrap_or(Rate::FPS_24);
            let clock = Clock {
                rate,
                origin: Time::ZERO,
                drop_frame,
            };
            write!(text, " start={}", clock.print_position(start))
                .expect("writing to a String cannot fail");
        }
        lines.push(text);
    }
    if let Some(warp) = &change.warp {
        match warp {
            Some(spec) => {
                let clock = sequence_clock(project, sequence).unwrap_or(FALLBACK);
                let cmds = crate::doc::print_warp_commands(&clock, spec);
                if cmds.is_empty() {
                    lines.push("warp remove".to_owned());
                } else {
                    for (idx, cmd) in cmds.into_iter().enumerate() {
                        if idx == 0 {
                            lines.push(cmd);
                        } else {
                            lines.push(cmd.replacen("warp ", "warp compose ", 1));
                        }
                    }
                }
            }
            None => lines.push("warp remove".to_owned()),
        }
    }
    lines.join("\n")
}

/// The clock of the sequence `id` of `project`.
fn sequence_clock(project: &Project, id: &Id) -> Option<Clock> {
    project.sequence(id.as_str()).map(Clock::of_sequence)
}

/// The clock a line is printed with where the project has none for it.
const FALLBACK: Clock = Clock {
    rate: Rate::FPS_24,
    origin: Time::ZERO,
    drop_frame: false,
};
