//! Edit scripts: one operation per line, in the document's vocabulary.
//!
//! ```text
//! media add m1 path="shot.mp4" rate=24 dur=120f video=1920x1080
//! sequence add s1 rate=24 size=1920x1080
//! world set frame=metric_y_up seconds=5
//!   physics
//!     media_source bg kind=backdrop_plate media=m1 start=0 dur=3528000000
//! output overlay title1 kind=title text="Opening" start=0 dur=1411200000
//! ```
//!
//! Lines run in order against the project as it stands after the previous
//! line. The whole script applies atomically, and errors point at the line
//! that failed.

pub mod macros;
mod parts;
mod positions;
mod print;

pub use macros::expand_script_for;
pub use positions::sequence_position;
pub use print::{print_op, print_ops};

use crate::facts::{Facts, NoFacts};
use crate::lex::{lex, Arg, Atom, Line};
use crate::text::Fields;
use gauge_model::{apply, Catalog, Diagnostic, Id, Op, Project, Report, Steps};
use std::collections::{HashMap, HashSet};

/// The result of a script: the new project, the operations it ran (ready to
/// journal or replay), and what they did.
#[derive(Clone, Debug, PartialEq)]
pub struct Applied {
    pub project: Project,
    pub ops: Vec<Op>,
    /// The line of the script, with its macros expanded, that each of `ops` came of.
    pub lines: Vec<usize>,
    pub report: Report,
    /// Reserved for snap/speech diagnostics (empty for Layer-P/E scripts).
    pub snapped: Vec<String>,
}

/// Run `script` with no analysis.
pub fn apply_script(
    project: &Project,
    catalog: &Catalog,
    script: &str,
) -> Result<Applied, Vec<Diagnostic>> {
    apply_script_with(project, catalog, &NoFacts, script)
}

/// Run an already macro-expanded script with no analysis, skipping a second macro expansion pass.
pub fn apply_script_expanded(
    project: &Project,
    catalog: &Catalog,
    expanded: &str,
) -> Result<Applied, Vec<Diagnostic>> {
    apply_script_expanded_with(project, catalog, &NoFacts, expanded)
}

/// Run an already macro-expanded script.
pub fn apply_script_expanded_with(
    project: &Project,
    catalog: &Catalog,
    _facts: &dyn Facts,
    expanded: &str,
) -> Result<Applied, Vec<Diagnostic>> {
    let Executed {
        project,
        report,
        lines,
    } = execute_expanded(project, catalog, expanded)?;
    let of_line: Vec<usize> = lines
        .iter()
        .flat_map(|(line, ops)| std::iter::repeat_n(*line, ops.len()))
        .collect();
    let ops: Vec<Op> = lines.into_iter().flat_map(|(_, ops)| ops).collect();
    Ok(Applied {
        project,
        ops,
        lines: of_line,
        report,
        snapped: Vec::new(),
    })
}

/// Run `script`.
pub fn apply_script_with(
    project: &Project,
    catalog: &Catalog,
    facts: &dyn Facts,
    script: &str,
) -> Result<Applied, Vec<Diagnostic>> {
    let expanded = macros::expand_script_for(Some(project), script)?;
    apply_script_expanded_with(project, catalog, facts, &expanded)
}

/// A script as its lines ran.
pub(crate) struct Lines {
    /// Each line that ran operations: its number, and them.
    pub lines: Vec<(usize, Vec<Op>)>,
}

struct Executed {
    project: Project,
    report: Report,
    lines: Vec<(usize, Vec<Op>)>,
}

/// The operations each line of `script` runs as on `project`. Each line is
/// stepped through a single [`Steps`] batch and validated once at the end.
pub(crate) fn lines_with(
    project: &Project,
    catalog: &Catalog,
    _facts: &dyn Facts,
    script: &str,
) -> Result<Lines, Vec<Diagnostic>> {
    let expanded = macros::expand_script_for(Some(project), script)?;
    let Executed { lines, .. } = execute_expanded(project, catalog, &expanded)?;
    Ok(Lines { lines })
}

fn attach_line(diagnostics: Vec<Diagnostic>, line: usize) -> Vec<Diagnostic> {
    diagnostics
        .into_iter()
        .map(|d| if d.span.is_some() { d } else { d.at(line, 1) })
        .collect()
}

/// Attribute final whole-project validation errors to the earliest script line
/// that introduced each error, using binary search only on the failure path.
fn attribute_validation_errors(
    project: &Project,
    catalog: &Catalog,
    lines: &[(usize, Vec<Op>)],
    diagnostics: Vec<Diagnostic>,
) -> Vec<Diagnostic> {
    if lines.is_empty() {
        return diagnostics;
    }
    if lines.len() == 1 {
        return attach_line(diagnostics, lines[0].0);
    }
    let mut cache: HashMap<usize, HashSet<(&'static str, Option<Id>)>> = HashMap::new();
    let mut prefix_has = |count: usize, code: &'static str, entity: &Option<Id>| -> bool {
        let entry = cache.entry(count).or_insert_with(|| {
            let prefix_ops: Vec<Op> = lines[..count]
                .iter()
                .flat_map(|(_, ops)| ops.iter().cloned())
                .collect();
            match apply(project, catalog, &prefix_ops) {
                Ok(_) => HashSet::new(),
                Err(rejected) => rejected
                    .diagnostics
                    .into_iter()
                    .map(|d| (d.code, d.entity))
                    .collect(),
            }
        });
        entry.contains(&(code, entity.clone()))
    };
    diagnostics
        .into_iter()
        .map(|d| {
            if d.span.is_some() {
                return d;
            }
            let (mut lo, mut hi) = (1usize, lines.len());
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if prefix_has(mid, d.code, &d.entity) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            d.at(lines[lo - 1].0, 1)
        })
        .collect()
}

fn execute_expanded(
    project: &Project,
    catalog: &Catalog,
    expanded: &str,
) -> Result<Executed, Vec<Diagnostic>> {
    let lexed = lex(expanded)?;
    let mut state = Script {
        steps: Steps::new(project, catalog),
        sequence: None,
    };
    let mut ops = Vec::with_capacity(lexed.len());
    let mut index = 0;
    while index < lexed.len() {
        let line = &lexed[index];
        // `world set` takes the lines under it, which say the world as a document does.
        let body = if is_world(line) {
            let under = lexed[index + 1..]
                .iter()
                .take_while(|under| under.depth > line.depth)
                .count();
            &lexed[index + 1..index + 1 + under]
        } else {
            &[]
        };
        index += 1 + body.len();
        let line_ops = if is_world(line) {
            state.world(line, body)
        } else {
            state.parse(line)
        }
        .map_err(|error| vec![error])?;
        if line_ops.is_empty() {
            continue;
        }
        for op in &line_ops {
            if let Err(rejected) = state.steps.step(op) {
                return Err(attach_line(rejected.diagnostics, line.number));
            }
        }
        ops.push((line.number, line_ops));
    }
    let Script { steps, .. } = state;
    let (project, report) = match steps.finish() {
        Ok(done) => done,
        Err(rejected) => {
            return Err(attribute_validation_errors(
                project,
                catalog,
                &ops,
                rejected.diagnostics,
            ));
        }
    };
    Ok(Executed {
        project,
        report,
        lines: ops,
    })
}

/// Whether `line` is a `world` command.
fn is_world(line: &Line) -> bool {
    matches!(line.args.first(), Some(Arg { key: None, value: Atom::Word(word), .. }) if word == "world")
}

const COMMANDS: &str = "use, media, step, sequence, world, output, warp";

struct Script<'a> {
    steps: Steps<'a>,
    sequence: Option<Id>,
}

type Parsed<T = Vec<Op>> = Result<T, Diagnostic>;

impl Script<'_> {
    pub(super) fn project(&self) -> &Project {
        self.steps.project()
    }

    fn parse(&mut self, line: &Line) -> Parsed {
        // A step's words are a making's own, a name given as often as it needs: they are
        // not read as a command's fields are.
        if matches!(line.args.first(), Some(Arg { key: None, value: Atom::Word(word), .. }) if word == "step")
        {
            return self.step(line);
        }
        let fields = Fields::new(line)?;
        let command = fields.word(0, "a command")?;
        match command {
            "use" => {
                let id = fields.id(1, "a sequence id")?;
                if self.project().sequence(id.as_str()).is_none() {
                    return Err(
                        line.missing(fields.positional()[1].column, format!("no sequence `{id}`"))
                    );
                }
                fields.finish(2)?;
                self.sequence = Some(id);
                Ok(Vec::new())
            }
            "media" => self.media(fields),
            "sequence" => self.sequence_command(fields),
            "output" => {
                let edit = crate::world::read_output_command(fields)?;
                let sequence = self.project().sequences[self.current(line)?].id.clone();
                Ok(vec![Op::Output { sequence, edit }])
            }
            "warp" => self.warp(fields),
            other => Err(line.error(
                1,
                format!("unknown command `{other}`; commands are {COMMANDS}"),
            )),
        }
    }

    /// `world set`, and the lines of the world under it, or `world remove`: what the current
    /// sequence's world is from now on.
    fn world(&self, line: &Line, body: &[Line]) -> Parsed {
        let fields = Fields::new(line)?;
        let world = match fields.word(1, "set or remove")? {
            "set" => Some(crate::world::read_world(line, 2, body)?),
            "remove" => {
                fields.finish(2)?;
                if let Some(under) = body.first() {
                    return Err(under.error(1, "`world remove` has nothing under it"));
                }
                None
            }
            other => {
                return Err(line.error(
                    1,
                    format!("`world {other}`: say `world set` or `world remove`"),
                ))
            }
        };
        let sequence = self.project().sequences[self.current(line)?].id.clone();
        Ok(vec![Op::SetWorld { sequence, world }])
    }

    /// The sequence that `use` selected, or the only one.
    fn current(&self, line: &Line) -> Parsed<usize> {
        let project = self.project();
        match &self.sequence {
            Some(id) => project
                .sequence_index(id.as_str())
                .ok_or_else(|| line.error(1, format!("sequence `{id}` no longer exists"))),
            None => match project.sequences.len() {
                1 => Ok(0),
                0 => Err(line.error(1, "there is no sequence yet; add one with `sequence add`")),
                _ => Err(line.error(
                    1,
                    "the project has several sequences; choose one with `use <id>`",
                )),
            },
        }
    }
}

#[cfg(test)]
mod tests;
