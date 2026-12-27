//! A script brought forward: written on one project, and run on that
//! project as it has been edited since.
//!
//! The two projects are stepped through together, one operation at a time,
//! ensuring every media and sequence changed by an operation changes from
//! the same prior state to the same target state, without silently overwriting
//! concurrent edits.

use crate::facts::NoFacts;
use crate::script::lines_with;
use gauge_model::{
    Catalog, Diagnostic, Id, Media, Op, Project, Rate, Report, Steps, Time, TimeWarp,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// What [`bring_forward`] made of a script.
#[derive(Clone, Debug, PartialEq)]
pub struct Forwarded {
    /// The edited project after the script.
    pub project: Project,
    /// The operations as they ran on it.
    pub ops: Vec<Op>,
    pub report: Report,
}

/// Run `script`, the operations of an edit written on `base`, on `current`,
/// which is `base` as it was edited since. Refused, changing nothing, where
/// a line would not be the edit it was.
pub fn bring_forward(
    base: &Project,
    current: &Project,
    catalog: &Catalog,
    script: &str,
) -> Result<Forwarded, Vec<Diagnostic>> {
    let lines = lines_with(base, catalog, &NoFacts, script)?.lines;
    let mut was = Steps::new(base, catalog);
    let mut now = Steps::new(current, catalog);
    let mut names = Names::default();
    let mut before = (
        parts(was.project(), &names),
        parts(now.project(), &Names::default()),
    );
    let mut ops = Vec::new();
    for (line, line_ops) in &lines {
        let at = |diagnostic: Diagnostic| vec![diagnostic.at(*line, 1)];
        let rejected = |rejected: gauge_model::Rejected| -> Vec<Diagnostic> {
            rejected
                .diagnostics
                .into_iter()
                .map(|diagnostic| diagnostic.at(*line, 1))
                .collect()
        };
        for op in line_ops {
            let carried = carry_op(op, &names);
            let ids = (all_ids(was.project()), all_ids(now.project()));
            was.step(op).map_err(rejected)?;
            now.step(&carried).map_err(rejected)?;
            names.learn(op, (&ids.0, was.project()), (&ids.1, now.project()));
            let after = (
                parts(was.project(), &names),
                parts(now.project(), &Names::default()),
            );
            same_change((&before.0, &after.0), (&before.1, &after.1)).map_err(at)?;
            before = after;
            ops.push(carried);
        }
    }
    let (project, report) = now.finish().map_err(|rejected| rejected.diagnostics)?;
    Ok(Forwarded {
        project,
        ops,
        report,
    })
}

fn all_ids(project: &Project) -> HashSet<Id> {
    project.ids().cloned().collect()
}

#[derive(Default)]
struct Names(HashMap<Id, Id>);

impl Names {
    fn now(&self, id: &Id) -> Id {
        self.0.get(id).cloned().unwrap_or_else(|| id.clone())
    }

    fn learn(&mut self, op: &Op, was: (&HashSet<Id>, &Project), now: (&HashSet<Id>, &Project)) {
        let named = named_new(op);
        let made = |(before, after): (&HashSet<Id>, &Project)| {
            let mut made: BTreeMap<String, BTreeSet<(u64, Id)>> = BTreeMap::new();
            for id in after.ids() {
                if before.contains(id) || named.contains(&id) {
                    continue;
                }
                let text = id.as_str();
                let split = text.trim_end_matches(|c: char| c.is_ascii_digit()).len();
                let number = text[split..].parse().unwrap_or_default();
                made.entry(text[..split].to_owned())
                    .or_default()
                    .insert((number, id.clone()));
            }
            made
        };
        let (was, mut now) = (made(was), made(now));
        for (kind, was) in was {
            let now = now.remove(&kind).unwrap_or_default();
            for ((_, was), (_, now)) in was.into_iter().zip(now) {
                self.0.insert(was, now);
            }
        }
    }
}

fn named_new(op: &Op) -> Vec<&Id> {
    match op {
        Op::AddMedia(media) | Op::ReplaceMedia(media) => vec![&media.id],
        Op::AddSequence(sequence) => vec![&sequence.id],
        _ => Vec::new(),
    }
}

fn carry_op(op: &Op, names: &Names) -> Op {
    match op {
        Op::AddMedia(media) => Op::AddMedia(media.clone()),
        Op::RelinkMedia { media, path } => Op::RelinkMedia {
            media: names.now(media),
            path: path.clone(),
        },
        Op::ReplaceMedia(media) => Op::ReplaceMedia(media.clone()),
        Op::RemoveMedia { media } => Op::RemoveMedia {
            media: names.now(media),
        },
        Op::SyncMedia { media, sync } => Op::SyncMedia {
            media: names.now(media),
            sync: sync.as_ref().map(|s| gauge_model::Synced {
                with: names.now(&s.with),
                at: s.at,
            }),
        },
        Op::AddStep { media, index, step } => Op::AddStep {
            media: names.now(media),
            index: *index,
            step: step.clone(),
        },
        Op::SetStep { media, index, step } => Op::SetStep {
            media: names.now(media),
            index: *index,
            step: step.clone(),
        },
        Op::RemoveStep { media, index } => Op::RemoveStep {
            media: names.now(media),
            index: *index,
        },
        Op::AddSequence(seq) => Op::AddSequence(seq.clone()),
        Op::SetSequence { sequence, change } => Op::SetSequence {
            sequence: names.now(sequence),
            change: change.clone(),
        },
        Op::RemoveSequence { sequence } => Op::RemoveSequence {
            sequence: names.now(sequence),
        },
        Op::SetWorld { sequence, world } => Op::SetWorld {
            sequence: names.now(sequence),
            world: world.clone().map(|mut w| {
                w.ids_mut().for_each(|id| *id = names.now(id));
                w
            }),
        },
        Op::Output { sequence, edit } => Op::Output {
            sequence: names.now(sequence),
            edit: edit.clone(),
        },
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Key {
    Media(Id),
    Sequence(Id),
}

impl Key {
    fn what(&self) -> String {
        match self {
            Self::Media(id) => format!("media `{id}`"),
            Self::Sequence(id) => format!("sequence `{id}`"),
        }
    }

    fn id(&self) -> &Id {
        match self {
            Self::Media(id) | Self::Sequence(id) => id,
        }
    }

    fn changed(&self) -> String {
        format!("{} has changed since this was proposed", self.what())
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Part {
    Media(Media),
    Sequence {
        name: String,
        rate: Rate,
        drop_frame: bool,
        size: (u32, u32),
        sample_rate: u32,
        color: gauge_model::ColorSpace,
        start: Time,
        metres: Option<f64>,
        world: Option<gauge_model::World>,
        warp: Option<TimeWarp>,
    },
}

type Parts = BTreeMap<Key, Part>;

fn parts(project: &Project, names: &Names) -> Parts {
    let mut parts = Parts::new();
    for media in &project.media {
        parts.insert(Key::Media(names.now(&media.id)), Part::Media(media.clone()));
    }
    for sequence in &project.sequences {
        parts.insert(
            Key::Sequence(names.now(&sequence.id)),
            Part::Sequence {
                name: sequence.name.clone(),
                rate: sequence.rate,
                drop_frame: sequence.drop_frame,
                size: (sequence.width, sequence.height),
                sample_rate: sequence.sample_rate,
                color: sequence.color,
                start: sequence.start,
                metres: sequence.metres,
                world: sequence.world.clone().map(|mut world| {
                    world.ids_mut().for_each(|id| *id = names.now(id));
                    world
                }),
                warp: sequence.warp.clone(),
            },
        );
    }
    parts
}

fn same_change(was: (&Parts, &Parts), now: (&Parts, &Parts)) -> Result<(), Diagnostic> {
    let keys: BTreeSet<&Key> = [was.0, was.1, now.0, now.1]
        .into_iter()
        .flat_map(BTreeMap::keys)
        .collect();
    let mut refused: Option<(u8, Diagnostic)> = None;
    for key in keys {
        let (was_before, was_after) = (was.0.get(key), was.1.get(key));
        let (now_before, now_after) = (now.0.get(key), now.1.get(key));
        let what = key.what();
        let (rank, code, message) = match (was_before != was_after, now_before != now_after) {
            (false, false) => continue,
            (true, _) if now_before.is_some() && was_before != now_before => {
                (0, "forward.changed", key.changed())
            }
            (true, false) if was_before.is_some() && now_before.is_none() => (
                1,
                "forward.gone",
                format!("{what} is gone since this was proposed"),
            ),
            (false, true) if now_before.is_some() => (
                2,
                "forward.differs",
                match was_before {
                    None => format!(
                        "this line would now change {what}, which was not there when it was proposed"
                    ),
                    Some(_) => format!(
                        "this line would now change {what}, which it left as it was when it was proposed"
                    ),
                },
            ),
            (false, true) => (
                3,
                "forward.differs",
                format!("this line would now make {what}, which it did not when it was proposed"),
            ),
            (true, true) if was_before != now_before || was_after != now_after => (
                4,
                "forward.differs",
                format!("this line would leave {what} other than it did when it was proposed"),
            ),
            (true, true) => continue,
            (true, false) => (
                5,
                "forward.differs",
                format!("this line changed {what} when it was proposed and would not now"),
            ),
        };
        if refused.as_ref().is_none_or(|(other, _)| rank < *other) {
            refused = Some((rank, Diagnostic::error(code, message).entity(key.id())));
        }
    }
    refused.map_or(Ok(()), |(_, diagnostic)| Err(diagnostic))
}

#[cfg(test)]
mod tests;
