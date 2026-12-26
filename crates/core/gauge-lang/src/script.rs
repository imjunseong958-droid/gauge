//! Edit scripts: one operation per line, in the document's vocabulary.
//!
//! ```text
//! insert media=m1 src=14:22:35:00 dur=00:00:04:00 at=01:00:06:12 on=V1,A1 as=c9,a9
//! trim c9 out -6f
//! roll c1 +12f
//! set c9 opacity={0f:0 12f:1}
//! fx c9 add color.basic exposure=0.3
//! transition add from=c1 to=c9 fx=dissolve dur=12f
//! ```
//!
//! Lines run in order against the project as it stands after the previous
//! line, so later lines may name clips that earlier lines created. The whole
//! script applies atomically, and errors point at the line that failed.
//! Lines that read analysis, such as `captions`, read it from the facts the
//! script runs with.

mod edits;
pub mod macros;
mod parts;
mod positions;
mod print;
mod snap;
mod speech;

pub use macros::expand_script_for;
pub use positions::sequence_position;
pub use print::{print_op, print_ops};

use crate::facts::{Breaks, Facts, NoFacts, Speech};
use crate::lex::{lex, Arg, Atom, Line};
use crate::text::{Fields, Unread};
use gauge_model::{
    apply, Catalog, Clip, ClipAt, Content, Diagnostic, Id, Media, MissingKind, Op, Project, Report,
    Steps,
};
use positions::Positions;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// The result of a script: the new project, the operations it ran (ready to
/// journal or replay), and what they did.
#[derive(Clone, Debug, PartialEq)]
pub struct Applied {
    pub project: Project,
    pub ops: Vec<Op>,
    /// The line of the script, with its macros expanded, that each of `ops` came of.
    pub lines: Vec<usize>,
    pub report: Report,
    /// Each edge `snap=` moved, in the order the script moved them: how
    /// far it went, into what, and between which words where a transcript
    /// has them. An edge that was already in place is not said. And what
    /// each `said=` or `pause=` took out: from where to where, and the
    /// pause it leaves.
    pub snapped: Vec<String>,
}

/// Run `script` with no analysis: lines that read facts are refused.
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

/// Run an already macro-expanded script, reading what analysis knows from `facts`.
pub fn apply_script_expanded_with(
    project: &Project,
    catalog: &Catalog,
    facts: &dyn Facts,
    expanded: &str,
) -> Result<Applied, Vec<Diagnostic>> {
    let Executed {
        project,
        report,
        lines,
        snapped,
    } = execute_expanded(project, catalog, facts, expanded)?;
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
        snapped,
    })
}

/// Run `script`, reading what analysis knows from `facts`.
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
    snapped: Vec<String>,
}

/// The operations each line of `script` runs as on `project`. Each line is
/// stepped through a single [`Steps`] batch and validated once at the end.
pub(crate) fn lines_with(
    project: &Project,
    catalog: &Catalog,
    facts: &dyn Facts,
    script: &str,
) -> Result<Lines, Vec<Diagnostic>> {
    let expanded = macros::expand_script_for(Some(project), script)?;
    let Executed { lines, .. } = execute_expanded(project, catalog, facts, &expanded)?;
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
    facts: &dyn Facts,
    expanded: &str,
) -> Result<Executed, Vec<Diagnostic>> {
    let lexed = lex(expanded)?;
    let mut state = Script {
        steps: Steps::new(project, catalog),
        catalog,
        facts,
        sequence: None,
        breaks: RefCell::default(),
        speech: RefCell::default(),
        snapped: RefCell::default(),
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
    let Script { steps, snapped, .. } = state;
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
        snapped: snapped.into_inner(),
    })
}

/// Whether `line` is a `world` command.
fn is_world(line: &Line) -> bool {
    matches!(line.args.first(), Some(Arg { key: None, value: Atom::Word(word), .. }) if word == "world")
}

const COMMANDS: &str = "use, media, step, sequence, world, output, warp, track, insert, overwrite, delete, ripple-delete, lift, extract, trim, roll, slip, slide, split, blade, move, set, speed, mask, fx, transition, marker, captions, link, unlink, attach, detach";

struct Script<'a, 'c> {
    steps: Steps<'a>,
    catalog: &'c Catalog,
    facts: &'c dyn Facts,
    sequence: Option<Id>,
    /// What the facts said of each media a line has snapped to, so that a
    /// script of many snapped lines reads each once.
    breaks: RefCell<HashMap<Id, Option<Rc<Breaks>>>>,
    speech: RefCell<HashMap<Id, Rc<Speech>>>,
    /// See [`Applied::snapped`].
    snapped: RefCell<Vec<String>>,
}

type Parsed<T = Vec<Op>> = Result<T, Diagnostic>;

impl Script<'_, '_> {
    pub(super) fn project(&self) -> &Project {
        self.steps.project()
    }

    pub(super) fn locate(&self, id: &str) -> Option<ClipAt> {
        self.steps.locate(id)
    }

    pub(super) fn positions(&self, sequence: usize) -> Positions<'_> {
        Positions::of_steps(&self.steps, sequence)
    }

    fn parse(&mut self, line: &Line) -> Parsed {
        // A step's words are a making's own, a name given as often as it needs: they are
        // not read as a command's fields are.
        if matches!(line.args.first(), Some(Arg { key: None, value: Atom::Word(word), .. }) if word == "step")
        {
            return self.step(line);
        }
        let spoken = self.spoken(line)?;
        let line = spoken.as_ref().unwrap_or(line);
        let mut fields = Fields::new(line)?;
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
            "track" => self.track(fields),
            "insert" => self.place(fields, true),
            "overwrite" => self.place(fields, false),
            "delete" | "ripple-delete" | "unlink" => {
                let clips = clip_list(&fields, 1)?;
                let count = fields.positional().len();
                fields.finish(count)?;
                Ok(vec![match command {
                    "delete" => Op::Delete { clips },
                    "ripple-delete" => Op::RippleDelete { clips },
                    _ => Op::Unlink { clips },
                }])
            }
            "link" => {
                let clips = clip_list(&fields, 1)?;
                let group = fields.take_id("as")?;
                let count = fields.positional().len();
                fields.finish(count)?;
                Ok(vec![Op::Link { clips, group }])
            }
            "attach" => {
                let clips = clip_list(&fields, 1)?;
                let to = fields.take_id("to")?.ok_or_else(|| {
                    line.error(
                        1,
                        "`attach` says which clip to follow, as `attach c5 to=c2`",
                    )
                })?;
                let count = fields.positional().len();
                fields.finish(count)?;
                Ok(vec![Op::Attach { clips, to }])
            }
            "detach" => {
                let clips = clip_list(&fields, 1)?;
                let count = fields.positional().len();
                fields.finish(count)?;
                Ok(vec![Op::Detach { clips }])
            }
            "lift" | "extract" => self.take_out(fields, command == "extract"),
            "trim" => self.trim(fields),
            "roll" | "slip" | "slide" => self.roll_slip_slide(fields, command),
            "split" => self.split(fields),
            "blade" => self.blade(fields),
            "move" => self.move_clip(fields),
            "set" => self.set(fields),
            "speed" => self.speed(fields),
            "mask" => self.mask(fields),
            "fx" => self.fx(fields),
            "transition" => self.transition(fields),
            "marker" => self.marker(fields),
            "captions" => self.captions(fields),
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

    fn clip_at(&self, id: &Id, line: &Line) -> Parsed<(ClipAt, &Clip, Positions<'_>)> {
        let project = self.project();
        let at = self.locate(id.as_str()).ok_or_else(|| {
            line.missing(1, project.no_clip(id.as_str()))
                .missing(MissingKind::Clip, id.as_str())
        })?;
        Ok((at, project.clip_at(at), self.positions(at.sequence)))
    }

    fn clip(&self, id: &Id, line: &Line) -> Parsed<(&Clip, Positions<'_>)> {
        let (_, clip, positions) = self.clip_at(id, line)?;
        Ok((clip, positions))
    }

    fn media_of(&self, clip: &Clip) -> Option<&Media> {
        match &clip.content {
            Content::Media { media, .. } => self.project().media(media.as_str()),
            _ => None,
        }
    }
}

fn required<T, E: Into<Unread>>(
    fields: &mut Fields<'_>,
    key: &'static str,
    parse: impl FnOnce(&str) -> Result<T, E>,
) -> Parsed<T> {
    let line = fields.line();
    fields
        .take_with(key, parse)?
        .ok_or_else(|| line.error(1, format!("missing `{key}=`")))
}

fn clip_list(fields: &Fields<'_>, from: usize) -> Parsed<Vec<Id>> {
    let count = fields.positional().len();
    if count <= from {
        return Err(fields.line().error(1, "name at least one clip"));
    }
    (from..count).map(|i| fields.id(i, "a clip id")).collect()
}

#[cfg(test)]
mod tests;
