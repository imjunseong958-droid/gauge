//! The architecture lock: the [`Facts`] of the tree, kept in a file beside the code
//! ([`LOCK`]), and the tree held to them.
//!
//! The tree and the file say the same or the check fails. Where the tree has less than the
//! file (a module gone, a long file shorter, a crate no longer named), the file is brought down
//! to it with no one deciding anything ([`tighten`]). Where it has more, each thing more is a
//! change to how Kerf is built, and is taken into the file by its own line and by nothing that
//! takes them all ([`accept`]): a new module, a new way from one crate into another, a file
//! past the cap grown longer are what a pull request then shows first.

use crate::tree;
use crate::wiring::{self, Facts, Module, CAP};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// Where the lock is kept, from the repository's root.
pub const LOCK: &str = "tools/kerf-layers/architecture.lock";

const HEADER: &str = "\
# Kerf's architecture as the tree has it, checked by `cargo test -p kerf-layers`.
#
#   wire     a crate names another in its manifest (`dev`: for its tests alone)
#   door     a crate's code names a module of a compute, engine or agent crate, read
#            through whatever shows it again (kerf_engine::world::env is kerf_world::env)
#   edge     in an engine crate, a module names one beside it
#   module   a source file; `pub` where other crates may name it; `lines=` where it is
#            past 800 lines, tests not counted, which is then as long as it may be
#   excused  how many lints a crate's code excuses (`expect`, `allow`)
#
# Less in the tree than here:  cargo run -p kerf-layers -- tighten
# More in the tree than here:  a change to the architecture. Undo it, or, where the task
# is to make that change, take it by its line and say so in the pull request:
#                              cargo run -p kerf-layers -- accept '<line>'
";

/// The facts as the lock's text.
pub fn render(facts: &Facts) -> String {
    let mut text = HEADER.to_owned();
    text.push('\n');
    for ((from, to), dev) in &facts.wires {
        let _ = writeln!(
            text,
            "wire {from} -> {to}{}",
            if *dev { " dev" } else { "" }
        );
    }
    text.push('\n');
    for (from, to) in &facts.doors {
        let _ = writeln!(text, "door {from} -> {to}");
    }
    text.push('\n');
    for (krate, from, to) in &facts.edges {
        let _ = writeln!(text, "edge {krate} {from} -> {to}");
    }
    text.push('\n');
    for (path, module) in &facts.modules {
        let _ = write!(text, "module {path}");
        if module.public {
            text.push_str(" pub");
        }
        if let Some(lines) = module.over {
            let _ = write!(text, " lines={lines}");
        }
        text.push('\n');
    }
    text.push('\n');
    for (krate, count) in &facts.excused {
        let _ = writeln!(text, "excused {krate} {count}");
    }
    text
}

/// The facts a lock's text holds.
pub fn parse(text: &str) -> Result<Facts, String> {
    let mut facts = Facts::default();
    for (at, line) in text.lines().enumerate() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let read = match words[..] {
            [] => true,
            [first, ..] if first.starts_with('#') => true,
            ["wire", from, "->", to] => facts
                .wires
                .insert((from.to_owned(), to.to_owned()), false)
                .is_none(),
            ["wire", from, "->", to, "dev"] => facts
                .wires
                .insert((from.to_owned(), to.to_owned()), true)
                .is_none(),
            ["door", from, "->", to] => facts.doors.insert((from.to_owned(), to.to_owned())),
            ["edge", krate, from, "->", to] => {
                facts
                    .edges
                    .insert((krate.to_owned(), from.to_owned(), to.to_owned()))
            }
            ["module", path, ref said @ ..] => {
                let mut module = Module::default();
                let mut read = true;
                for word in said {
                    match word.strip_prefix("lines=").map(str::parse) {
                        Some(Ok(lines)) if module.over.is_none() => module.over = Some(lines),
                        None if *word == "pub" && !module.public => module.public = true,
                        _ => read = false,
                    }
                }
                read && facts.modules.insert(path.to_owned(), module).is_none()
            }
            ["excused", krate, count] => match count.parse() {
                Ok(count) => facts.excused.insert(krate.to_owned(), count).is_none(),
                Err(_) => false,
            },
            _ => false,
        };
        if !read {
            return Err(format!(
                "line {} does not read, or says what a line before it said: {line}",
                at + 1
            ));
        }
    }
    Ok(facts)
}

/// Something the tree has that the lock does not.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Grown {
    Wire(String, String),
    Door(String, String),
    Edge(String, String, String),
    Module(String),
    Open(String),
    Lines(String),
    Excused(String),
}

impl Grown {
    /// The line it is taken by.
    fn line(&self) -> String {
        match self {
            Self::Wire(from, to) => format!("wire {from} -> {to}"),
            Self::Door(from, to) => format!("door {from} -> {to}"),
            Self::Edge(krate, from, to) => format!("edge {krate} {from} -> {to}"),
            Self::Module(path) => format!("module {path}"),
            Self::Open(path) => format!("pub {path}"),
            Self::Lines(path) => format!("lines {path}"),
            Self::Excused(krate) => format!("excused {krate}"),
        }
    }
}

/// How the tree differs from its lock.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Delta {
    /// What it has more of: each with the line it is taken by, and why it matters.
    pub grew: Vec<(String, String)>,
    /// What it has less of, in words.
    pub shrank: Vec<String>,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        self.grew.is_empty() && self.shrank.is_empty()
    }
}

/// The folder a crate's files are under in `facts`, by the crate's id, with its tier.
fn tiers(facts: &Facts) -> BTreeMap<String, String> {
    let mut found = BTreeMap::new();
    for path in facts.modules.keys() {
        match path.split('/').collect::<Vec<_>>()[..] {
            ["crates", tier, id, ..] => found.insert(id.to_owned(), tier.to_owned()),
            ["apps", app, ..] => found.insert(format!("apps/{app}"), "apps".to_owned()),
            _ => None,
        };
    }
    found
}

/// A file's name as a module's, for finding another of the same name: `world_sheet.rs` and
/// `worldsheet/mod.rs` are both `worldsheet`.
fn stem(path: &str) -> String {
    let mut parts = path.trim_end_matches(".rs").rsplit('/');
    let last = parts.next().unwrap_or_default();
    let name = if last == "mod" {
        parts.next().unwrap_or_default()
    } else {
        last
    };
    name.replace('_', "")
}

fn grown(locked: &Facts, tree: &Facts) -> Vec<(Grown, String)> {
    let mut found = Vec::new();
    let tiers = tiers(tree);
    let tier = |id: &str| tiers.get(id).map_or("", String::as_str);
    for ((from, to), dev) in &tree.wires {
        let why = match locked.wires.get(&(from.clone(), to.clone())) {
            Some(was_dev) if !*was_dev || *dev => continue,
            Some(_) => format!("{from} named {to} for its tests alone, and now builds against it."),
            None => {
                let above = matches!(tier(from), "agent" | "apps");
                let way = if above && tier(to) == "compute" {
                    " Agent crates and apps reach compute through the engine: where the engine \
                     does not offer what is needed, the engine grows a way to it."
                } else if to == "kerf-playback" {
                    " kerf-playback opens the audio device, and kerf-engine leaves it out so \
                     that nothing headless builds against one: the bridge alone names it."
                } else if above && tier(to) == "engine" && to != "kerf-engine" {
                    " kerf-engine shows the engine's crates again (kerf_engine::compose, \
                     ::world, ::render, ::recipe, ::analysis): name that."
                } else {
                    ""
                };
                format!(
                    "{from}'s manifest did not name {to} before: a new wire between crates.{way}"
                )
            }
        };
        found.push((Grown::Wire(from.clone(), to.clone()), why));
    }
    for (from, to) in tree.doors.difference(&locked.doors) {
        found.push((
            Grown::Door(from.clone(), to.clone()),
            format!(
                "Code in {from} now names {to}, which it never did. Reaching into a part of \
                 another crate it had no need of is how a way around the engine's own path \
                 starts: see whether what {from} already goes through offers this, or should."
            ),
        ));
    }
    for (krate, from, to) in tree.edges.difference(&locked.edges) {
        found.push((
            Grown::Edge(krate.clone(), from.clone(), to.clone()),
            format!(
                "In {krate}, {from} now names {to}, which it never did: two parts of one \
                 engine crate newly tied together. Hand {from} what it needs from where both \
                 are put together, or leave the work with {to}."
            ),
        ));
    }
    for (path, module) in &tree.modules {
        let was = locked.modules.get(path);
        if was.is_none() {
            let under = path.split("/src/").nth(1).unwrap_or_default();
            let name = stem(path);
            let twin = tree
                .modules
                .keys()
                .find(|other| {
                    *other != path
                        && stem(other) == name
                        && !matches!(name.as_str(), "lib" | "main" | "tests")
                })
                .map(|other| format!(" There is already a module of this name: {other}."))
                .unwrap_or_default();
            let why = if under.matches('/').count() == 0
                || under.ends_with("/mod.rs") && under.matches('/').count() == 1
            {
                "A new part of its crate. What it is for most likely belongs to a part that is \
                 already there: find that one and extend it. A second way to do what the tree \
                 already does is what this lock is here to stop."
            } else {
                "A new module under one that is already there: right for splitting up what \
                 that one does, and wrong for a second way of doing what another does."
            };
            found.push((Grown::Module(path.clone()), format!("{why}{twin}")));
        }
        if module.public && !was.is_some_and(|was| was.public) {
            found.push((
                Grown::Open(path.clone()),
                "Declared `pub mod`: every crate that names this one can now reach all of it. \
                 Keep it closed and show what others need from the crate's root (`pub use`)."
                    .to_owned(),
            ));
        }
        if let Some(lines) = module.over {
            let why = match was.and_then(|was| was.over) {
                Some(held) if lines <= held => continue,
                Some(held) => format!(
                    "It was {held} lines and is {lines}: a file past {CAP} lines does not grow. \
                     Move a part of it into a module under it (what moves stays its own: \
                     `pub(super)`), or take out as much as is added."
                ),
                None => format!(
                    "{lines} lines, past the {CAP} a file may have (tests not counted): more \
                     than is read in one go, which is when a second way of doing something \
                     gets written beside the first. Split it into modules with one job each."
                ),
            };
            found.push((Grown::Lines(path.clone()), why));
        }
    }
    for (krate, count) in &tree.excused {
        let held = locked.excused.get(krate).copied().unwrap_or(0);
        if *count > held {
            found.push((
                Grown::Excused(krate.clone()),
                format!(
                    "{krate} excused {held} lints and now excuses {count}. An `expect` is \
                     copied by whoever reads it as how things are done here: fix what the \
                     lint found."
                ),
            ));
        }
    }
    found
}

/// How `tree` differs from `locked`.
pub fn compare(locked: &Facts, tree: &Facts) -> Delta {
    let mut shrank = Vec::new();
    for ((from, to), was_dev) in &locked.wires {
        match tree.wires.get(&(from.clone(), to.clone())) {
            None => shrank.push(format!("{from} no longer names {to}")),
            Some(true) if !was_dev => shrank.push(format!("{from} names {to} for its tests alone")),
            Some(_) => {}
        }
    }
    for (from, to) in locked.doors.difference(&tree.doors) {
        shrank.push(format!("{from} no longer names {to}"));
    }
    for (krate, from, to) in locked.edges.difference(&tree.edges) {
        shrank.push(format!("in {krate}, {from} no longer names {to}"));
    }
    for (path, was) in &locked.modules {
        let Some(module) = tree.modules.get(path) else {
            shrank.push(format!("{path} is gone"));
            continue;
        };
        if was.public && !module.public {
            shrank.push(format!("{path} is no longer `pub`"));
        }
        match (was.over, module.over) {
            (Some(held), Some(lines)) if lines < held => {
                shrank.push(format!("{path} is down from {held} lines to {lines}"));
            }
            (Some(held), None) => {
                shrank.push(format!(
                    "{path} is down from {held} lines to {CAP} or fewer"
                ));
            }
            _ => {}
        }
    }
    for (krate, held) in &locked.excused {
        let count = tree.excused.get(krate).copied().unwrap_or(0);
        if count < *held {
            shrank.push(format!("{krate} excuses {count} lints, down from {held}"));
        }
    }
    Delta {
        grew: grown(locked, tree)
            .into_iter()
            .map(|(grown, why)| (grown.line(), why))
            .collect(),
        shrank,
    }
}

/// `locked` brought down to `tree` wherever the tree has less, and left as it is wherever the
/// tree has more.
pub fn tighten(locked: &Facts, tree: &Facts) -> Facts {
    let mut facts = Facts::default();
    for (wire, was_dev) in &locked.wires {
        if let Some(dev) = tree.wires.get(wire) {
            facts.wires.insert(wire.clone(), *was_dev || *dev);
        }
    }
    facts.doors = locked.doors.intersection(&tree.doors).cloned().collect();
    facts.edges = locked.edges.intersection(&tree.edges).cloned().collect();
    for (path, was) in &locked.modules {
        if let Some(module) = tree.modules.get(path) {
            let over = match (was.over, module.over) {
                (Some(held), Some(lines)) => Some(held.min(lines)),
                _ => None,
            };
            facts.modules.insert(
                path.clone(),
                Module {
                    public: was.public && module.public,
                    over,
                },
            );
        }
    }
    for (krate, held) in &locked.excused {
        if let Some(count) = tree.excused.get(krate) {
            facts.excused.insert(krate.clone(), (*held).min(*count));
        }
    }
    facts
}

/// `locked` with the one thing `line` names taken from `tree`: a line [`compare`] gives for
/// what grew.
pub fn accept(locked: &Facts, tree: &Facts, line: &str) -> Result<Facts, String> {
    let line = line.split_whitespace().collect::<Vec<_>>().join(" ");
    let Some((grown, _)) = grown(locked, tree)
        .into_iter()
        .find(|(grown, _)| grown.line() == line)
    else {
        return Err(format!(
            "`{line}` is nothing the tree has more of than its lock. The lines to take are the \
             ones `cargo run -p kerf-layers` gives under what grew, each whole."
        ));
    };
    let mut facts = locked.clone();
    let module = |facts: &mut Facts, path: &str, change: &dyn Fn(&mut Module, Module)| match (
        facts.modules.get_mut(path),
        tree.modules.get(path),
    ) {
        (Some(held), Some(module)) => {
            change(held, *module);
            Ok(())
        }
        _ => Err(format!(
            "take `module {path}` first: the lock does not have the file yet"
        )),
    };
    match grown {
        Grown::Wire(from, to) => {
            let wire = (from, to);
            let dev = tree.wires.get(&wire).copied().unwrap_or(false);
            facts.wires.insert(wire, dev);
        }
        Grown::Door(from, to) => {
            facts.doors.insert((from, to));
        }
        Grown::Edge(krate, from, to) => {
            facts.edges.insert((krate, from, to));
        }
        Grown::Module(path) => {
            facts.modules.insert(path, Module::default());
        }
        Grown::Open(path) => module(&mut facts, &path, &|held, _| held.public = true)?,
        Grown::Lines(path) => module(&mut facts, &path, &|held, module| held.over = module.over)?,
        Grown::Excused(krate) => {
            let count = tree.excused.get(&krate).copied().unwrap_or(0);
            facts.excused.insert(krate, count);
        }
    }
    Ok(facts)
}

/// What to tell whoever changed the tree.
pub fn report(delta: &Delta) -> String {
    let mut text = format!("The tree and {LOCK} no longer say the same.\n");
    if !delta.grew.is_empty() {
        text.push_str(
            "\nThe tree GREW. Each of these changes how Kerf is built, whatever else the change \
             was for:\n",
        );
        for (line, why) in &delta.grew {
            let _ = write!(text, "\n  {line}\n");
            for wrapped in wrap(why, 92) {
                let _ = writeln!(text, "      {wrapped}");
            }
        }
        text.push_str(
            "\nUndo what the task did not set out to add. What it did set out to add is taken \
             one line at a time,\nnever all at once, and named in your reply or pull request:\n\n",
        );
        let _ = writeln!(
            text,
            "    cargo run -p kerf-layers -- accept '{}'",
            delta.grew[0].0
        );
        text.push_str("\nTaking a line to get a pass is weakening a check.\n");
    }
    if !delta.shrank.is_empty() {
        text.push_str("\nThe tree SHRANK, which needs no deciding:\n\n");
        for line in &delta.shrank {
            let _ = writeln!(text, "  {line}");
        }
        text.push_str("\n    cargo run -p kerf-layers -- tighten\n");
    }
    text
}

fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut lines = vec![String::new()];
    for word in text.split_whitespace() {
        let last = lines.len() - 1;
        if !lines[last].is_empty() && lines[last].len() + 1 + word.len() > width {
            lines.push(word.to_owned());
        } else {
            if !lines[last].is_empty() {
                lines[last].push(' ');
            }
            lines[last].push_str(word);
        }
    }
    lines
}

/// The facts of the tree at `root`, or what keeps them from being read.
pub fn tree_facts(root: &Path) -> Result<Facts, String> {
    let packages = tree::load(root).map_err(|error| format!("the tree does not read: {error}"))?;
    let (facts, problems) = wiring::facts(&packages);
    if problems.is_empty() {
        Ok(facts)
    } else {
        Err(problems.join("\n"))
    }
}

/// The facts the lock at `root` holds.
pub fn locked_facts(root: &Path) -> Result<Facts, String> {
    let text = std::fs::read_to_string(root.join(LOCK))
        .map_err(|error| format!("{LOCK} does not read: {error}"))?;
    parse(&text).map_err(|error| format!("{LOCK}: {error}"))
}

/// Whether the tree at `root` and its lock say the same; where they do not, [`report`].
pub fn check(root: &Path) -> Result<(), String> {
    let delta = compare(&locked_facts(root)?, &tree_facts(root)?);
    if delta.is_empty() {
        Ok(())
    } else {
        Err(report(&delta))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(lines: &[&str]) -> Facts {
        parse(&lines.join("\n")).expect("the lines read")
    }

    fn lines(facts: &Facts) -> Vec<String> {
        render(facts)
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .map(str::to_owned)
            .collect()
    }

    const TREE: &[&str] = &[
        "wire kerf-tools -> kerf-engine",
        "wire kerf-tools -> kerf-sim",
        "wire apps/kerf -> kerf-world",
        "wire kerf-world -> kerf-lang",
        "door kerf-tools -> kerf_sim::fluid",
        "door kerf-tools -> kerf_world::env",
        "edge kerf-world env -> sim_graph",
        "edge kerf-world volume -> env",
        "module crates/agent/kerf-tools/src/lib.rs",
        "module crates/compute/kerf-sim/src/lib.rs",
        "module crates/engine/kerf-world/src/env.rs pub lines=3600",
        "module crates/engine/kerf-world/src/lib.rs",
        "module crates/engine/kerf-world/src/loudness.rs",
        "module crates/engine/kerf-world/src/sim_graph.rs pub lines=900",
        "module crates/engine/kerf-world/src/sim_graph/bake.rs",
        "module crates/engine/kerf-world/src/volume.rs pub",
        "module crates/engine/kerf-solve/src/loud_ness.rs",
        "module apps/kerf/src/main.rs",
        "excused kerf-tools 4",
        "excused kerf-world 2",
    ];

    const LOCKED: &[&str] = &[
        "wire kerf-tools -> kerf-engine",
        "wire kerf-tools -> kerf-compose",
        "wire kerf-world -> kerf-lang dev",
        "door kerf-tools -> kerf_world::env",
        "door kerf-tools -> kerf_world::picture",
        "edge kerf-world env -> sim_graph",
        "edge kerf-world env -> picture",
        "module crates/agent/kerf-tools/src/lib.rs",
        "module crates/compute/kerf-sim/src/lib.rs",
        "module crates/engine/kerf-world/src/env.rs pub lines=3525",
        "module crates/engine/kerf-world/src/lib.rs lines=1200",
        "module crates/engine/kerf-world/src/picture.rs pub",
        "module crates/engine/kerf-world/src/sim_graph.rs pub lines=3004",
        "module crates/engine/kerf-world/src/volume.rs",
        "module crates/engine/kerf-solve/src/loud_ness.rs",
        "module apps/kerf/src/main.rs",
        "excused kerf-tools 3",
        "excused kerf-world 5",
        "excused kerf-solve 1",
    ];

    #[test]
    fn a_lock_reads_back_as_it_was_written() {
        for facts in [text(TREE), text(LOCKED), Facts::default()] {
            assert_eq!(parse(&render(&facts)), Ok(facts));
        }
        for bad in [
            "wire kerf-tools kerf-engine",
            "module a.rs lines=many",
            "module a.rs pub pub",
            "excused kerf-tools",
            "module a.rs\nmodule a.rs pub",
            "door a -> b\ndoor a -> b",
            "gate a -> b",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn what_grew_and_what_shrank_are_told_apart() {
        let delta = compare(&text(LOCKED), &text(TREE));
        let grew: Vec<&str> = delta.grew.iter().map(|(line, _)| line.as_str()).collect();
        assert_eq!(
            grew,
            [
                "wire apps/kerf -> kerf-world",
                "wire kerf-tools -> kerf-sim",
                "wire kerf-world -> kerf-lang",
                "door kerf-tools -> kerf_sim::fluid",
                "edge kerf-world volume -> env",
                "lines crates/engine/kerf-world/src/env.rs",
                "module crates/engine/kerf-world/src/loudness.rs",
                "module crates/engine/kerf-world/src/sim_graph/bake.rs",
                "pub crates/engine/kerf-world/src/volume.rs",
                "excused kerf-tools",
            ]
        );
        assert_eq!(
            delta.shrank,
            [
                "kerf-tools no longer names kerf-compose",
                "kerf-tools no longer names kerf_world::picture",
                "in kerf-world, env no longer names picture",
                "crates/engine/kerf-world/src/lib.rs is down from 1200 lines to 800 or fewer",
                "crates/engine/kerf-world/src/picture.rs is gone",
                "crates/engine/kerf-world/src/sim_graph.rs is down from 3004 lines to 900",
                "kerf-solve excuses 0 lints, down from 1",
                "kerf-world excuses 2 lints, down from 5",
            ]
        );
        let why = |line: &str| {
            &delta
                .grew
                .iter()
                .find(|(l, _)| l == line)
                .expect("it grew")
                .1
        };
        assert!(why("wire kerf-tools -> kerf-sim").contains("reach compute through the engine"));
        assert!(
            why("wire apps/kerf -> kerf-world").contains("kerf-engine shows the engine's crates")
        );
        assert!(why("wire kerf-world -> kerf-lang").contains("for its tests alone"));
        assert!(why("module crates/engine/kerf-world/src/loudness.rs")
            .contains("already a module of this name: crates/engine/kerf-solve/src/loud_ness.rs"));
        assert!(why("module crates/engine/kerf-world/src/loudness.rs")
            .contains("A new part of its crate"));
        assert!(why("module crates/engine/kerf-world/src/sim_graph/bake.rs")
            .contains("under one that is already there"));
        assert!(
            why("lines crates/engine/kerf-world/src/env.rs").contains("was 3525 lines and is 3600")
        );
        assert!(compare(&text(TREE), &text(TREE)).is_empty());
    }

    #[test]
    fn tightening_takes_what_shrank_and_nothing_that_grew() {
        let (locked, tree) = (text(LOCKED), text(TREE));
        let tight = tighten(&locked, &tree);
        assert_eq!(
            lines(&tight),
            [
                "wire kerf-tools -> kerf-engine",
                "wire kerf-world -> kerf-lang dev",
                "door kerf-tools -> kerf_world::env",
                "edge kerf-world env -> sim_graph",
                "module apps/kerf/src/main.rs",
                "module crates/agent/kerf-tools/src/lib.rs",
                "module crates/compute/kerf-sim/src/lib.rs",
                "module crates/engine/kerf-solve/src/loud_ness.rs",
                "module crates/engine/kerf-world/src/env.rs pub lines=3525",
                "module crates/engine/kerf-world/src/lib.rs",
                "module crates/engine/kerf-world/src/sim_graph.rs pub lines=900",
                "module crates/engine/kerf-world/src/volume.rs",
                "excused kerf-tools 3",
                "excused kerf-world 2",
            ]
        );
        let after = compare(&tight, &tree);
        assert_eq!(after.shrank, Vec::<String>::new());
        assert_eq!(after.grew, compare(&locked, &tree).grew);
    }

    /// Facts drawn from a small world by `seed`, so that two draws often share a fact, differ
    /// in one, or hold one the other lacks.
    fn drawn(seed: u64) -> Facts {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let mut facts = Facts::default();
        let crates = ["kerf-a", "kerf-b", "kerf-c"];
        for from in crates {
            for to in crates {
                if from != to && next(3) == 0 {
                    facts
                        .wires
                        .insert((from.to_owned(), to.to_owned()), next(2) == 0);
                }
                if from != to && next(3) == 0 {
                    facts
                        .doors
                        .insert((from.to_owned(), format!("{}::m", to.replace('-', "_"))));
                }
            }
            for (a, b) in [("x", "y"), ("y", "x"), ("x", "z")] {
                if next(3) == 0 {
                    facts
                        .edges
                        .insert((from.to_owned(), a.to_owned(), b.to_owned()));
                }
            }
            for file in ["lib", "x", "y", "z"] {
                if next(4) != 0 {
                    let over = [None, Some(CAP + 1), Some(CAP + 50), Some(4000)][next(4) as usize];
                    facts.modules.insert(
                        format!("crates/engine/{from}/src/{file}.rs"),
                        Module {
                            public: next(2) == 0,
                            over,
                        },
                    );
                }
            }
            if next(2) == 0 {
                facts.excused.insert(from.to_owned(), 1 + next(4) as usize);
            }
        }
        facts
    }

    #[test]
    fn a_lock_reaches_its_tree_by_tightening_and_by_taking_each_thing_that_grew() {
        for seed in 0..400 {
            let (locked, tree) = (drawn(seed), drawn(seed / 2 + 1000));
            assert_eq!(parse(&render(&tree)), Ok(tree.clone()), "seed {seed}");

            // Tightening leaves nothing shrunk, takes nothing grown, and adds nothing.
            let tight = tighten(&locked, &tree);
            let after = compare(&tight, &tree);
            assert_eq!(after.shrank, Vec::<String>::new(), "seed {seed}");
            assert_eq!(after.grew, compare(&locked, &tree).grew, "seed {seed}");
            assert_eq!(compare(&locked, &tight).grew, Vec::new(), "seed {seed}");
            assert_eq!(tighten(&tight, &tree), tight, "seed {seed}");

            // Each thing that grew is taken alone: one line less each time, nothing else moved.
            let mut held = tight;
            loop {
                let delta = compare(&held, &tree);
                let Some((line, _)) = delta.grew.iter().find(|(line, _)| {
                    // A file is taken before what is said of it.
                    !line.starts_with("pub ") && !line.starts_with("lines ")
                        || held
                            .modules
                            .contains_key(line.split(' ').nth(1).unwrap_or_default())
                }) else {
                    assert_eq!(delta.grew, Vec::new(), "seed {seed}");
                    break;
                };
                let taken = accept(&held, &tree, line).expect("a line that grew is taken");
                let left = compare(&taken, &tree);
                assert_eq!(left.shrank, Vec::<String>::new(), "seed {seed}: {line}");
                assert!(
                    !left.grew.iter().any(|(other, _)| other == line),
                    "seed {seed}: {line}"
                );
                assert_eq!(left.grew.len() + 1, delta.grew.len(), "seed {seed}: {line}");
                held = taken;
            }
            assert_eq!(held, tree, "seed {seed}");
        }
    }

    #[test]
    fn only_a_line_that_grew_is_taken() {
        let (locked, tree) = (text(LOCKED), text(TREE));
        for line in [
            "module crates/engine/kerf-world/src/env.rs",
            "door kerf-tools -> kerf_world::env",
            "wire kerf-tools -> kerf-compose",
            "pub crates/engine/kerf-world/src/loudness.rs",
            "everything",
            "",
        ] {
            assert!(accept(&locked, &tree, line).is_err(), "{line}");
        }
        let taken = accept(
            &locked,
            &tree,
            "  lines   crates/engine/kerf-world/src/env.rs ",
        )
        .expect("spaces around a line do not matter");
        assert_eq!(
            taken.modules["crates/engine/kerf-world/src/env.rs"].over,
            Some(3600)
        );
        // A file the lock does not have is taken before it is said to be long.
        let mut long = tree.clone();
        long.modules.insert(
            "crates/engine/kerf-world/src/new.rs".to_owned(),
            Module {
                public: false,
                over: Some(CAP + 1),
            },
        );
        let refused = accept(&locked, &long, "lines crates/engine/kerf-world/src/new.rs");
        assert!(refused.is_err_and(|why| why.contains("take `module")));
    }

    #[test]
    fn a_report_names_each_line_and_both_commands() {
        let said = report(&compare(&text(LOCKED), &text(TREE)));
        assert!(said.contains(
            "\n  door kerf-tools -> kerf_sim::fluid\n      Code in kerf-tools now names"
        ));
        assert!(said.contains("cargo run -p kerf-layers -- accept 'wire apps/kerf -> kerf-world'"));
        assert!(said.contains("cargo run -p kerf-layers -- tighten"));
    }
}
