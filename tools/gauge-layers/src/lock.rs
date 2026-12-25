//! The architecture lock: the [`Facts`] of the tree, kept in a file beside the code
//! ([`LOCK`]), and the tree held to them.
//!
//! The tree may have no more than the file holds. Where it has more, each thing more is a
//! change to how Gauge is built, and is taken into the file by its own line and by nothing that
//! takes them all ([`accept`]): a new module, a new way from one crate into another, a long
//! file grown longer are what a pull request then shows first. Where it has less (a module
//! gone, a long file shorter, a crate no longer named), nothing fails, and the file is brought
//! down to it with no one deciding anything ([`tighten`]).
//!
//! What only moves is not more: a file under a new name, and a long file split into modules
//! under it that together are no longer than it was.

mod moved;

use crate::tree;
use crate::wiring::{self, Facts, Module, CAP};
use moved::{is_file, moved, plain, stem, Moved, COMMON};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

/// Where the lock is kept, from the repository's root.
pub const LOCK: &str = "tools/gauge-layers/architecture.lock";

/// How many lines of code past the length it is held to a long file may be: room for a fix,
/// not for a feature. The length it is held to only ever comes down.
pub const ROOM: usize = 64;

const HEADER: &str = "\
# Gauge's architecture as the tree has it, checked by `cargo test -p gauge-layers`.
#
#   crate    a member of the workspace
#   wire     a crate names another in its manifest (`dev`: for its tests alone)
#   door     a crate's code names a module of another crate, read through whatever
#            brings it in (gauge_engine::world::env is gauge_world::env)
#   edge     in an engine crate, a module names one beside it
#   module   a source file under `src`, a build script, or a module written out in a file
#            (`file.rs::name`); `pub` where other crates may name it; `lines=` where it
#            has more than 1600 lines of code, which is then as long as it may be
#   excused  how many lints a crate's code excuses (`expect`, `allow`)
#   guard    a lint the workspace turns on, with its level; a thing clippy.toml refuses;
#            a setting of clippy's
#
# Tests are not held: `#[cfg(test)]`, `tests/`, `benches/`, `examples/`.
#
# More in the tree than here is a change to the architecture, and fails. Undo it, or,
# where the task is to make that change, take it by its line and say so in the pull
# request:            cargo run -p gauge-layers -- accept '<line>'
# Less in the tree than here fails nothing:
#                     cargo run -p gauge-layers -- tighten
# Never edited by hand. A conflict in it is settled by taking the base branch's and
# running `tighten`, then `accept` for each line the change itself adds.
";

/// The facts as the lock's text.
pub fn render(facts: &Facts) -> String {
    let mut text = HEADER.to_owned();
    text.push('\n');
    for dir in &facts.crates {
        let _ = writeln!(text, "crate {dir}");
    }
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
        if let Some(lines) = module.over() {
            let _ = write!(text, " lines={lines}");
        }
        text.push('\n');
    }
    text.push('\n');
    for (krate, count) in &facts.excused {
        let _ = writeln!(text, "excused {krate} {count}");
    }
    text.push('\n');
    for (name, value) in &facts.guards {
        let _ = writeln!(text, "guard {name} {value}");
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
            ["crate", dir] => facts.crates.insert(dir.to_owned()),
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
                for (index, word) in said.iter().enumerate() {
                    match word.strip_prefix("lines=").map(str::parse) {
                        Some(Ok(lines)) if lines > CAP && index + 1 == said.len() => {
                            module.lines = lines;
                        }
                        None if *word == "pub" && index == 0 => module.public = true,
                        _ => read = false,
                    }
                }
                read && facts.modules.insert(path.to_owned(), module).is_none()
            }
            ["excused", krate, count] => match count.parse() {
                Ok(count) => facts.excused.insert(krate.to_owned(), count).is_none(),
                Err(_) => false,
            },
            ["guard", name, value] => facts
                .guards
                .insert(name.to_owned(), value.to_owned())
                .is_none(),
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
    Crate(String),
    Wire(String, String),
    Door(String, String),
    Edge(String, String, String),
    Module(String),
    Open(String),
    Lines(String),
    Excused(String),
    Guard(String),
}

impl Grown {
    /// The line it is taken by.
    fn line(&self) -> String {
        match self {
            Self::Crate(dir) => format!("crate {dir}"),
            Self::Wire(from, to) => format!("wire {from} -> {to}"),
            Self::Door(from, to) => format!("door {from} -> {to}"),
            Self::Edge(krate, from, to) => format!("edge {krate} {from} -> {to}"),
            Self::Module(path) => format!("module {path}"),
            Self::Open(path) => format!("pub {path}"),
            Self::Lines(path) => format!("lines {path}"),
            Self::Excused(krate) => format!("excused {krate}"),
            Self::Guard(name) => format!("guard {name}"),
        }
    }
}

/// How the tree differs from its lock.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Delta {
    /// What it has more of: each with the line it is taken by, and why it matters.
    pub grew: Vec<(String, String)>,
    /// What it has less of, and what only moved, in words: nothing here fails.
    pub shrank: Vec<String>,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        self.grew.is_empty() && self.shrank.is_empty()
    }
}

/// Each crate's tier in `facts`, by the crate's id, read from where its files are.
fn tiers(facts: &Facts) -> BTreeMap<String, String> {
    let mut found = BTreeMap::new();
    for path in facts.modules.keys() {
        match path.split('/').collect::<Vec<_>>()[..] {
            ["crates", tier @ ("core" | "compute" | "engine" | "agent"), id, "src" | "build.rs", ..] => {
                found.insert(id.to_owned(), tier.to_owned())
            }
            [tier @ ("apps" | "tools"), name, ..] => {
                found.insert(format!("{tier}/{name}"), tier.to_owned())
            }
            _ => None,
        };
    }
    found
}

/// How strict a lint's level is.
fn level(value: &str) -> Option<u8> {
    ["allow", "warn", "deny", "forbid"]
        .iter()
        .position(|level| *level == value)
        .map(|at| at as u8)
}

/// Whether a guard as the tree has it is as strict as the lock's or stricter, where that can
/// be told: a lint at the same level or a higher one, a lint newly turned on, one more thing
/// refused, an `allow` gone. A setting that changed, and anything else gone, is not.
fn stricter(name: &str, held: Option<&String>, now: Option<&String>) -> bool {
    let on = |value: &String| value == "on" || level(value).is_some_and(|level| level > 0);
    match (held, now) {
        (Some(held), Some(now)) => match (level(held), level(now)) {
            (Some(held), Some(now)) => now >= held,
            _ => held == now,
        },
        (None, Some(now)) => !name.starts_with("clippy.toml::") && on(now),
        (Some(held), None) => level(held) == Some(0),
        (None, None) => true,
    }
}

fn grown(moved: &Moved, tree: &Facts) -> Vec<(Grown, String)> {
    let locked = &moved.held;
    let mut found = Vec::new();
    let tiers = tiers(tree);
    let tier = |id: &str| tiers.get(id).map_or("", String::as_str);
    for dir in tree.crates.difference(&locked.crates) {
        found.push((
            Grown::Crate(dir.clone()),
            "A new crate in the workspace. What it is for most likely belongs in a crate that \
             is already there: a crate of its own is for what no layer of Gauge does yet."
                .to_owned(),
        ));
    }
    for ((from, to), dev) in &tree.wires {
        let why = match locked.wires.get(&(from.clone(), to.clone())) {
            Some(was_dev) if !*was_dev || *dev => continue,
            Some(_) => format!("{from} named {to} for its tests alone, and now builds against it."),
            None => {
                let above = matches!(tier(from), "agent" | "apps");
                let way = if above && tier(to) == "compute" {
                    " Agent crates and apps reach compute through the engine: where the engine \
                     does not offer what is needed, the engine grows a way to it."
                } else if to == "gauge-playback" {
                    " gauge-playback opens the audio device, and gauge-engine leaves it out so \
                     that nothing headless builds against one: the bridge alone names it."
                } else if above && tier(to) == "engine" && to != "gauge-engine" {
                    " gauge-engine shows the engine's crates again (gauge_engine::compose, \
                     ::world, ::render, ::recipe, ::analysis): name that."
                } else {
                    ""
                };
                format!(
                    "{from}'s manifest names {to}, which the lock does not hold: a new wire \
                     between crates.{way}"
                )
            }
        };
        found.push((Grown::Wire(from.clone(), to.clone()), why));
    }
    for (from, to) in tree.doors.difference(&locked.doors) {
        found.push((
            Grown::Door(from.clone(), to.clone()),
            format!(
                "Code in {from} names {to}, which the lock does not hold. Reaching into a part \
                 of another crate it had no need of is how a way around the engine's own path \
                 starts: see whether what {from} already goes through offers this, or should."
            ),
        ));
    }
    let held_edges: BTreeSet<_> = moved.held_edges(tree).collect();
    for edge in tree.edges.iter().filter(|edge| !held_edges.contains(edge)) {
        let (krate, from, to) = edge;
        found.push((
            Grown::Edge(krate.clone(), from.clone(), to.clone()),
            format!(
                "In {krate}, {from} names {to}, which the lock does not hold: two parts of one \
                 engine crate newly tied together. Hand {from} what it needs from where both \
                 are put together, or leave the work with {to}."
            ),
        ));
    }
    for (path, module) in &tree.modules {
        let was = locked.modules.get(path);
        let split = moved.split.contains(path);
        if was.is_none() && !split {
            let why = if !is_file(path) {
                "A module written out inside a file: a part of the crate as much as one with a \
                 file of its own. What it is for most likely belongs to a part that is already \
                 there."
                    .to_owned()
            } else {
                let name = stem(path).replace('_', "");
                let tier = path.split('/').nth(1).unwrap_or_default();
                let twin = tree
                    .modules
                    .keys()
                    .find(|other| {
                        *other != path
                            && is_file(other)
                            && stem(other).replace('_', "") == name
                            && other.split('/').nth(1) == Some(tier)
                            && !COMMON.contains(&name.as_str())
                    })
                    .map(|other| format!(" There is already a module of this name: {other}."))
                    .unwrap_or_default();
                let inner = path.split("/src/").nth(1).unwrap_or_default();
                let top = !plain(inner).contains('/');
                let why = if top {
                    "A new part of its crate. What it is for most likely belongs to a part \
                     that is already there: find that one and extend it. A second way to do \
                     what the tree already does is what this lock is here to stop."
                } else {
                    "A new module under one that is already there: right for splitting up \
                     what that one does, and wrong for a second way of doing what another \
                     does."
                };
                format!("{why}{twin}")
            };
            found.push((Grown::Module(path.clone()), why));
        }
        if module.public && !was.is_some_and(|was| was.public) {
            found.push((
                Grown::Open(path.clone()),
                "Open to other crates (`pub mod`, or shown again whole by a `pub use`): every \
                 crate that names this one can now reach all of it. Keep it closed and show \
                 what others need from the crate's root (`pub use` of the items)."
                    .to_owned(),
            ));
        }
        if let (Some(lines), false) = (module.over(), split) {
            let why = match was.and_then(Module::over) {
                Some(held) if lines <= held + ROOM => continue,
                Some(held) => format!(
                    "It is held to {held} lines of code and has {lines}: a file past {CAP} \
                     does not grow by more than a fix ({ROOM} lines). Move a part of it into \
                     a module under it (what moves stays its own: `pub(super)`), or take out \
                     as much as is added."
                ),
                None => format!(
                    "{lines} lines of code, past the {CAP} a file may have (comments and \
                     tests not counted): more than is read in one go, which is when a second \
                     way of doing something gets written beside the first. Split it into \
                     modules with one job each."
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
    let names: BTreeSet<&String> = locked.guards.keys().chain(tree.guards.keys()).collect();
    for name in names {
        let (held, now) = (locked.guards.get(name), tree.guards.get(name));
        if stricter(name, held, now) {
            continue;
        }
        let why = match (held, now) {
            (Some(held), None) => format!("It was `{held}` and is gone."),
            (Some(held), Some(now)) => format!("It was `{held}` and is `{now}`."),
            (None, Some(now)) => format!("It is new, as `{now}`."),
            (None, None) => continue,
        };
        found.push((
            Grown::Guard(name.clone()),
            format!(
                "{why} A check turned down or changed for every crate at once is not a part \
                 of any other task: make the code pass it."
            ),
        ));
    }
    found
}

fn differ(locked: &Facts, tree: &Facts, lengths: bool) -> Delta {
    let moved = moved(locked, tree, lengths);
    let held = &moved.held;
    let mut shrank = moved.notes.clone();
    for dir in held.crates.difference(&tree.crates) {
        shrank.push(format!("the crate {dir} is gone"));
    }
    for ((from, to), was_dev) in &held.wires {
        match tree.wires.get(&(from.clone(), to.clone())) {
            None => shrank.push(format!("{from} no longer names {to}")),
            Some(true) if !was_dev => shrank.push(format!("{from} names {to} for its tests alone")),
            Some(_) => {}
        }
    }
    for (from, to) in held.doors.difference(&tree.doors) {
        shrank.push(format!("{from} no longer names {to}"));
    }
    for (krate, from, to) in held.edges.difference(&tree.edges) {
        shrank.push(format!("in {krate}, {from} no longer names {to}"));
    }
    for (krate, from, to) in moved.held_edges(tree) {
        if !held
            .edges
            .contains(&(krate.clone(), from.clone(), to.clone()))
        {
            shrank.push(format!(
                "in {krate}, {from} names {to} as the module it was split from did"
            ));
        }
    }
    for (path, was) in &held.modules {
        let Some(module) = tree.modules.get(path) else {
            shrank.push(format!("{path} is gone"));
            continue;
        };
        if was.public && !module.public {
            shrank.push(format!("{path} is no longer `pub`"));
        }
        match (was.over(), module.over()) {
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
    for (krate, held) in &held.excused {
        let count = tree.excused.get(krate).copied().unwrap_or(0);
        if count < *held {
            shrank.push(format!("{krate} excuses {count} lints, down from {held}"));
        }
    }
    let guards: BTreeSet<&String> = held.guards.keys().chain(tree.guards.keys()).collect();
    for name in guards {
        let (was, now) = (held.guards.get(name), tree.guards.get(name));
        if was != now && stricter(name, was, now) {
            shrank.push(match now {
                Some(now) => format!("the guard {name} is now `{now}`"),
                None => format!("{name} is no longer allowed"),
            });
        }
    }
    Delta {
        grew: grown(&moved, tree)
            .into_iter()
            .map(|(grown, why)| (grown.line(), why))
            .collect(),
        shrank,
    }
}

/// How `tree` differs from `locked`.
pub fn compare(locked: &Facts, tree: &Facts) -> Delta {
    differ(locked, tree, true)
}

/// How the lock `newer` differs from the lock `older`: what a pull request changes in the
/// architecture, for whoever reviews it.
pub fn since(older: &Facts, newer: &Facts) -> Delta {
    differ(older, newer, false)
}

/// `locked` brought to `tree` wherever the tree has less or has only moved, and left as it is
/// wherever the tree has more.
pub fn tighten(locked: &Facts, tree: &Facts) -> Facts {
    let moved = moved(locked, tree, true);
    let held = &moved.held;
    let mut facts = Facts {
        crates: held.crates.intersection(&tree.crates).cloned().collect(),
        doors: held.doors.intersection(&tree.doors).cloned().collect(),
        ..Facts::default()
    };
    for (wire, was_dev) in &held.wires {
        if let Some(dev) = tree.wires.get(wire) {
            facts.wires.insert(wire.clone(), *was_dev || *dev);
        }
    }
    facts.edges = moved.held_edges(tree).cloned().collect();
    for (path, was) in &held.modules {
        if let Some(module) = tree.modules.get(path) {
            let lines = match (was.over(), module.over()) {
                (Some(held), Some(lines)) => held.min(lines),
                _ => 0,
            };
            facts.modules.insert(
                path.clone(),
                Module {
                    public: was.public && module.public,
                    lines,
                },
            );
        }
    }
    for path in &moved.split {
        let lines = tree.modules[path].over().unwrap_or(0);
        facts.modules.insert(
            path.clone(),
            Module {
                public: false,
                lines,
            },
        );
    }
    for (krate, held) in &held.excused {
        if let Some(count) = tree.excused.get(krate) {
            facts.excused.insert(krate.clone(), (*held).min(*count));
        }
    }
    let guards: BTreeSet<&String> = held.guards.keys().chain(tree.guards.keys()).collect();
    for name in guards {
        let (was, now) = (held.guards.get(name), tree.guards.get(name));
        if let Some(kept) = if stricter(name, was, now) { now } else { was } {
            facts.guards.insert(name.clone(), kept.clone());
        }
    }
    facts
}

/// `locked` with the one thing `line` names taken from `tree`: a line [`compare`] gives for
/// what grew.
pub fn accept(locked: &Facts, tree: &Facts, line: &str) -> Result<Facts, String> {
    let line = line.split_whitespace().collect::<Vec<_>>().join(" ");
    let moved = moved(locked, tree, true);
    let Some((grown, _)) = grown(&moved, tree)
        .into_iter()
        .find(|(grown, _)| grown.line() == line)
    else {
        return Err(format!(
            "`{line}` is nothing the tree has more of than its lock. The lines to take are the \
             ones `cargo run -p gauge-layers` gives under what grew, each whole."
        ));
    };
    let mut facts = moved.held;
    let module = |facts: &mut Facts, path: &str, change: &dyn Fn(&mut Module, Module)| match (
        facts.modules.get_mut(path),
        tree.modules.get(path),
    ) {
        (Some(held), Some(module)) => {
            change(held, *module);
            Ok(())
        }
        _ => Err(format!(
            "the lock does not have {path} yet: take `module {path}` first, or run `tighten` \
             where it is a part split from a longer file"
        )),
    };
    match grown {
        Grown::Crate(dir) => {
            facts.crates.insert(dir);
        }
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
        Grown::Lines(path) => module(&mut facts, &path, &|held, module| {
            held.lines = module.over().unwrap_or(0);
        })?,
        Grown::Excused(krate) => {
            let count = tree.excused.get(&krate).copied().unwrap_or(0);
            facts.excused.insert(krate, count);
        }
        Grown::Guard(name) => match tree.guards.get(&name) {
            Some(now) => {
                facts.guards.insert(name, now.clone());
            }
            None => {
                facts.guards.remove(&name);
            }
        },
    }
    Ok(facts)
}

/// What to tell whoever changed the tree, where it has more than its lock.
pub fn report(delta: &Delta) -> String {
    let mut text = String::new();
    if !delta.grew.is_empty() {
        let _ = writeln!(
            text,
            "The tree has MORE than {LOCK} holds. Each of these changes how Gauge is built, \
             whatever else the change was for:"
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
            "    cargo run -p gauge-layers -- accept '{}'",
            delta.grew[0].0
        );
        text.push_str("\nTaking a line to get a pass is weakening a check.\n");
    }
    if !delta.shrank.is_empty() {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(
            "The tree has less than its lock holds, or has only moved, which fails nothing and \
             needs no deciding:\n\n",
        );
        for line in &delta.shrank {
            let _ = writeln!(text, "  {line}");
        }
        text.push_str("\n    cargo run -p gauge-layers -- tighten\n");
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
    let tree = tree::load(root).map_err(|error| format!("the tree does not read: {error}"))?;
    let (facts, problems) = wiring::of(&tree);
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

/// Whether the tree at `root` has no more than its lock holds: what to say where that is so,
/// and [`report`] where it is not.
pub fn check(root: &Path) -> Result<String, String> {
    let delta = compare(&locked_facts(root)?, &tree_facts(root)?);
    if !delta.grew.is_empty() {
        Err(report(&delta))
    } else if delta.shrank.is_empty() {
        Ok("The tree and its lock say the same.".to_owned())
    } else {
        Ok(report(&delta))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(lines: &[&str]) -> Facts {
        parse(&lines.join("\n")).expect("the lines read")
    }

    /// `facts` with each of `files` as long as said: a tree's files have their lengths, where
    /// a lock's have only those past the cap.
    fn sized(mut facts: Facts, files: &[(&str, usize)]) -> Facts {
        for (path, lines) in files {
            facts.modules.entry((*path).to_owned()).or_default().lines = *lines;
        }
        facts
    }

    fn lines(facts: &Facts) -> Vec<String> {
        render(facts)
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .map(str::to_owned)
            .collect()
    }

    fn grew(delta: &Delta) -> Vec<&str> {
        delta.grew.iter().map(|(line, _)| line.as_str()).collect()
    }

    const TREE: &[&str] = &[
        "crate apps/gauge",
        "crate tools/gauge-new",
        "wire gauge-tools -> gauge-engine",
        "wire gauge-tools -> gauge-sim",
        "wire apps/gauge -> gauge-world",
        "wire gauge-world -> gauge-lang",
        "door gauge-tools -> gauge_sim::fluid",
        "door gauge-tools -> gauge_world::env",
        "edge gauge-world env -> sim_graph",
        "edge gauge-world volume -> env",
        "module crates/agent/gauge-tools/src/lib.rs",
        "module crates/compute/gauge-sim/src/lib.rs",
        "module crates/engine/gauge-world/src/env.rs pub lines=3600",
        "module crates/engine/gauge-world/src/lib.rs",
        "module crates/engine/gauge-world/src/loudness.rs",
        "module crates/engine/gauge-world/src/sim_graph.rs pub lines=2900",
        "module crates/engine/gauge-world/src/sim_graph/bake.rs",
        "module crates/engine/gauge-world/src/volume.rs pub",
        "module crates/engine/gauge-solve/src/loud_ness.rs",
        "module apps/gauge/src/main.rs",
        "excused gauge-tools 4",
        "excused gauge-world 2",
        "guard clippy.toml::too-many-arguments-threshold 12",
        "guard clippy::dbg_macro deny",
        "guard clippy::todo deny",
        "guard clippy::unwrap_used warn",
        "guard rust::unsafe_code forbid",
    ];

    /// [`TREE`], with the lengths of the files a lock would say nothing of.
    fn tree() -> Facts {
        sized(
            text(TREE),
            &[
                ("crates/engine/gauge-world/src/lib.rs", 1500),
                ("crates/engine/gauge-world/src/loudness.rs", 600),
                ("crates/engine/gauge-world/src/sim_graph/bake.rs", 400),
            ],
        )
    }

    const LOCKED: &[&str] = &[
        "crate apps/gauge",
        "crate tools/gauge-old",
        "wire gauge-tools -> gauge-engine",
        "wire gauge-tools -> gauge-compose",
        "wire gauge-world -> gauge-lang dev",
        "door gauge-tools -> gauge_world::env",
        "door gauge-tools -> gauge_world::picture",
        "edge gauge-world env -> sim_graph",
        "edge gauge-world env -> picture",
        "module crates/agent/gauge-tools/src/lib.rs",
        "module crates/compute/gauge-sim/src/lib.rs",
        "module crates/engine/gauge-world/src/env.rs pub lines=3525",
        "module crates/engine/gauge-world/src/lib.rs lines=2000",
        "module crates/engine/gauge-world/src/picture.rs pub",
        "module crates/engine/gauge-world/src/sim_graph.rs pub lines=3004",
        "module crates/engine/gauge-world/src/volume.rs",
        "module crates/engine/gauge-solve/src/loud_ness.rs",
        "module apps/gauge/src/main.rs",
        "excused gauge-tools 3",
        "excused gauge-world 5",
        "excused gauge-solve 1",
        "guard clippy.toml::too-many-arguments-threshold 8",
        "guard clippy::todo warn",
        "guard clippy::unwrap_used deny",
        "guard disallowed-methods::gauge_world::backend::register_sim_gpu_backend on",
        "guard rust::unsafe_code forbid",
    ];

    #[test]
    fn a_lock_reads_back_as_it_was_written() {
        for facts in [text(TREE), text(LOCKED), Facts::default()] {
            assert_eq!(parse(&render(&facts)), Ok(facts));
        }
        for bad in [
            "wire gauge-tools gauge-engine",
            "module a.rs lines=many",
            "module a.rs lines=1600",
            "module a.rs pub pub",
            "module a.rs lines=1700 pub",
            "excused gauge-tools",
            "module a.rs\nmodule a.rs pub",
            "door a -> b\ndoor a -> b",
            "crate a\ncrate a",
            "guard a deny\nguard a warn",
            "guard a",
            "gate a -> b",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn what_grew_and_what_shrank_are_told_apart() {
        let delta = compare(&text(LOCKED), &tree());
        assert_eq!(
            grew(&delta),
            [
                "crate tools/gauge-new",
                "wire apps/gauge -> gauge-world",
                "wire gauge-tools -> gauge-sim",
                "wire gauge-world -> gauge-lang",
                "door gauge-tools -> gauge_sim::fluid",
                "edge gauge-world volume -> env",
                "lines crates/engine/gauge-world/src/env.rs",
                "module crates/engine/gauge-world/src/loudness.rs",
                "module crates/engine/gauge-world/src/sim_graph/bake.rs",
                "pub crates/engine/gauge-world/src/volume.rs",
                "excused gauge-tools",
                // A setting changed, a lint turned down, a thing no longer refused.
                "guard clippy.toml::too-many-arguments-threshold",
                "guard clippy::unwrap_used",
                "guard disallowed-methods::gauge_world::backend::register_sim_gpu_backend",
            ]
        );
        assert_eq!(
            delta.shrank,
            [
                "the crate tools/gauge-old is gone",
                "gauge-tools no longer names gauge-compose",
                "gauge-tools no longer names gauge_world::picture",
                "in gauge-world, env no longer names picture",
                "crates/engine/gauge-world/src/lib.rs is down from 2000 lines to 1600 or fewer",
                "crates/engine/gauge-world/src/picture.rs is gone",
                "crates/engine/gauge-world/src/sim_graph.rs is down from 3004 lines to 2900",
                "gauge-solve excuses 0 lints, down from 1",
                "gauge-world excuses 2 lints, down from 5",
                // A lint newly on, and one turned up.
                "the guard clippy::dbg_macro is now `deny`",
                "the guard clippy::todo is now `deny`",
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
        assert!(why("wire gauge-tools -> gauge-sim").contains("reach compute through the engine"));
        assert!(why("wire apps/gauge -> gauge-world")
            .contains("gauge-engine shows the engine's crates"));
        assert!(why("wire gauge-world -> gauge-lang").contains("for its tests alone"));
        assert!(why("module crates/engine/gauge-world/src/loudness.rs")
            .contains("already a module of this name: crates/engine/gauge-solve/src/loud_ness.rs"));
        assert!(why("module crates/engine/gauge-world/src/loudness.rs")
            .contains("A new part of its crate"));
        assert!(
            why("module crates/engine/gauge-world/src/sim_graph/bake.rs")
                .contains("under one that is already there")
        );
        assert!(why("lines crates/engine/gauge-world/src/env.rs")
            .contains("held to 3525 lines of code and has 3600"));
        assert!(why("guard clippy::unwrap_used").contains("It was `deny` and is `warn`."));
        assert!(compare(&tree(), &tree()).is_empty());
    }

    #[test]
    fn a_long_file_has_room_for_a_fix_and_none_for_a_feature() {
        let path = "crates/engine/gauge-world/src/env.rs";
        let locked = sized(Facts::default(), &[(path, 3000)]);
        let at = |lines: usize| compare(&locked, &sized(Facts::default(), &[(path, lines)]));
        assert!(at(3000 + ROOM).is_empty());
        assert_eq!(
            grew(&at(3000 + ROOM + 1)),
            ["lines crates/engine/gauge-world/src/env.rs"]
        );
        // The length it is held to comes down with the file, and the room with it.
        let tight = tighten(&locked, &sized(Facts::default(), &[(path, 2000)]));
        assert_eq!(tight.modules[path].lines, 2000);
        // Room is not taken: tightening a file within its room leaves what it is held to.
        let roomy = sized(Facts::default(), &[(path, 3000 + ROOM)]);
        assert_eq!(tighten(&locked, &roomy), locked);
        // A file that was short is held at the cap, with no room past it.
        let short = sized(Facts::default(), &[(path, 0)]);
        let long = sized(Facts::default(), &[(path, CAP + 1)]);
        assert_eq!(
            grew(&compare(&short, &long)),
            ["lines crates/engine/gauge-world/src/env.rs"]
        );
    }

    #[test]
    fn a_long_file_split_into_modules_under_it_has_not_grown() {
        let locked = text(&[
            "edge gauge-compose draw -> frames",
            "edge gauge-compose disk -> draw",
            "module crates/engine/gauge-compose/src/disk.rs",
            "module crates/engine/gauge-compose/src/draw.rs lines=5000",
            "module crates/engine/gauge-compose/src/frames.rs",
            "module crates/engine/gauge-compose/src/lib.rs",
        ]);
        let split = |draw: usize, gpu: usize, text_: usize| {
            let mut tree = sized(
                locked.clone(),
                &[
                    ("crates/engine/gauge-compose/src/draw.rs", draw),
                    ("crates/engine/gauge-compose/src/draw/gpu.rs", gpu),
                    ("crates/engine/gauge-compose/src/draw/text.rs", text_),
                ],
            );
            // The part names what the whole named, and is named by what named the whole.
            for (from, to) in [("draw::gpu", "frames"), ("disk", "draw::gpu")] {
                tree.edges
                    .insert(("gauge-compose".to_owned(), from.to_owned(), to.to_owned()));
            }
            tree
        };

        // 2500 lines out, into two modules that hold them and a few lines of their own.
        let tree = split(2500, 1700, 810);
        let delta = compare(&locked, &tree);
        assert_eq!(delta.grew, Vec::new());
        assert_eq!(
            delta.shrank,
            [
                "crates/engine/gauge-compose/src/draw.rs is split: 2510 lines are now in \
                 crates/engine/gauge-compose/src/draw/text.rs, \
                 crates/engine/gauge-compose/src/draw/gpu.rs",
                "in gauge-compose, disk names draw::gpu as the module it was split from did",
                "in gauge-compose, draw::gpu names frames as the module it was split from did",
                "crates/engine/gauge-compose/src/draw.rs is down from 5000 lines to 2500",
            ]
        );
        let tight = tighten(&locked, &tree);
        assert_eq!(
            lines(&tight),
            [
                "edge gauge-compose disk -> draw",
                "edge gauge-compose disk -> draw::gpu",
                "edge gauge-compose draw -> frames",
                "edge gauge-compose draw::gpu -> frames",
                "module crates/engine/gauge-compose/src/disk.rs",
                "module crates/engine/gauge-compose/src/draw.rs lines=2500",
                "module crates/engine/gauge-compose/src/draw/gpu.rs lines=1700",
                "module crates/engine/gauge-compose/src/draw/text.rs",
                "module crates/engine/gauge-compose/src/frames.rs",
                "module crates/engine/gauge-compose/src/lib.rs",
            ]
        );
        assert!(compare(&tight, &tree).is_empty());

        // More in the parts than came out: the smaller is the split, and the other is new.
        assert_eq!(
            grew(&compare(&locked, &split(2500, 2200, 810))),
            [
                "edge gauge-compose disk -> draw::gpu",
                "edge gauge-compose draw::gpu -> frames",
                "module crates/engine/gauge-compose/src/draw/gpu.rs",
                "lines crates/engine/gauge-compose/src/draw/gpu.rs",
            ]
        );
        // A file that gave up nothing was not split, however small what is under it.
        assert_eq!(
            grew(&compare(&locked, &split(5000, 0, 3))),
            [
                "edge gauge-compose disk -> draw::gpu",
                "edge gauge-compose draw::gpu -> frames",
                "module crates/engine/gauge-compose/src/draw/gpu.rs",
                "module crates/engine/gauge-compose/src/draw/text.rs",
            ]
        );
        // A part names nothing its whole did not.
        let mut wider = split(2500, 1700, 810);
        wider.edges.insert((
            "gauge-compose".to_owned(),
            "draw::gpu".to_owned(),
            "disk".to_owned(),
        ));
        assert_eq!(
            grew(&compare(&locked, &wider)),
            ["edge gauge-compose draw::gpu -> disk"]
        );
    }

    #[test]
    fn a_file_moved_is_the_module_it_was() {
        let locked = text(&[
            "door gauge-tools -> gauge_world::env",
            "edge gauge-world env -> sheet",
            "edge gauge-world sheet -> env",
            "module crates/engine/gauge-world/src/env.rs pub lines=3000",
            "module crates/engine/gauge-world/src/env.rs::cache",
            "module crates/engine/gauge-world/src/lib.rs",
            "module crates/engine/gauge-world/src/sheet.rs",
        ]);
        // Into a folder of its own, and under another module.
        let moved = sized(
            text(&[
                "door gauge-tools -> gauge_world::env",
                "edge gauge-world env -> world::sheet",
                "edge gauge-world world::sheet -> env",
                "module crates/engine/gauge-world/src/env/mod.rs pub",
                "module crates/engine/gauge-world/src/env/mod.rs::cache",
                "module crates/engine/gauge-world/src/lib.rs",
                "module crates/engine/gauge-world/src/world.rs",
                "module crates/engine/gauge-world/src/world/sheet.rs",
            ]),
            &[("crates/engine/gauge-world/src/env/mod.rs", 3000)],
        );
        let delta = compare(&locked, &moved);
        // `world` is new; `env` and `sheet` are where they were moved to, and name each other
        // as they did.
        assert_eq!(
            grew(&delta),
            ["module crates/engine/gauge-world/src/world.rs"]
        );
        assert_eq!(
            delta.shrank[..2],
            [
                "crates/engine/gauge-world/src/env.rs is now \
                 crates/engine/gauge-world/src/env/mod.rs",
                "crates/engine/gauge-world/src/sheet.rs is now \
                 crates/engine/gauge-world/src/world/sheet.rs",
            ]
        );
        let tight = tighten(&locked, &moved);
        assert_eq!(
            lines(&tight),
            [
                "door gauge-tools -> gauge_world::env",
                "edge gauge-world env -> world::sheet",
                "edge gauge-world world::sheet -> env",
                "module crates/engine/gauge-world/src/env/mod.rs pub lines=3000",
                "module crates/engine/gauge-world/src/env/mod.rs::cache",
                "module crates/engine/gauge-world/src/lib.rs",
                "module crates/engine/gauge-world/src/world/sheet.rs",
            ]
        );

        // Under a new name it is a new module, and so is a second file of a name.
        let renamed = text(&[
            "module crates/engine/gauge-world/src/env.rs pub lines=3000",
            "module crates/engine/gauge-world/src/env.rs::cache",
            "module crates/engine/gauge-world/src/lib.rs",
            "module crates/engine/gauge-world/src/sheets.rs",
        ]);
        assert_eq!(
            grew(&compare(&locked, &renamed)),
            ["module crates/engine/gauge-world/src/sheets.rs"]
        );
        let twice = text(&[
            "module crates/engine/gauge-world/src/env.rs pub lines=3000",
            "module crates/engine/gauge-world/src/env.rs::cache",
            "module crates/engine/gauge-world/src/lib.rs",
            "module crates/engine/gauge-world/src/a/sheet.rs",
            "module crates/engine/gauge-world/src/b/sheet.rs",
        ]);
        assert_eq!(
            grew(&compare(&locked, &twice)),
            [
                "module crates/engine/gauge-world/src/a/sheet.rs",
                "module crates/engine/gauge-world/src/b/sheet.rs",
            ]
        );
    }

    #[test]
    fn tightening_takes_what_shrank_and_nothing_that_grew() {
        let (locked, tree) = (text(LOCKED), tree());
        let tight = tighten(&locked, &tree);
        assert_eq!(
            lines(&tight),
            [
                "crate apps/gauge",
                "wire gauge-tools -> gauge-engine",
                "wire gauge-world -> gauge-lang dev",
                "door gauge-tools -> gauge_world::env",
                "edge gauge-world env -> sim_graph",
                "module apps/gauge/src/main.rs",
                "module crates/agent/gauge-tools/src/lib.rs",
                "module crates/compute/gauge-sim/src/lib.rs",
                "module crates/engine/gauge-solve/src/loud_ness.rs",
                "module crates/engine/gauge-world/src/env.rs pub lines=3525",
                "module crates/engine/gauge-world/src/lib.rs",
                "module crates/engine/gauge-world/src/sim_graph.rs pub lines=2900",
                "module crates/engine/gauge-world/src/volume.rs",
                "excused gauge-tools 3",
                "excused gauge-world 2",
                "guard clippy.toml::too-many-arguments-threshold 8",
                "guard clippy::dbg_macro deny",
                "guard clippy::todo deny",
                "guard clippy::unwrap_used deny",
                "guard disallowed-methods::gauge_world::backend::register_sim_gpu_backend on",
                "guard rust::unsafe_code forbid",
            ]
        );
        let after = compare(&tight, &tree);
        assert_eq!(after.shrank, Vec::<String>::new());
        assert_eq!(after.grew, compare(&locked, &tree).grew);
    }

    /// Facts drawn from a small world by `seed`, so that two draws often share a fact, differ
    /// in one, or hold one the other lacks. A tree's files have their lengths; a lock's only
    /// those past the cap.
    fn drawn(seed: u64, tree: bool) -> Facts {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let mut facts = Facts::default();
        let crates = ["gauge-a", "gauge-b", "gauge-c"];
        for from in crates {
            if next(5) != 0 {
                facts.crates.insert(format!("crates/engine/{from}"));
            }
            for to in crates {
                if from != to && next(3) == 0 {
                    facts
                        .wires
                        .insert((from.to_owned(), to.to_owned()), next(2) == 0);
                }
                if from != to && next(3) == 0 {
                    facts
                        .doors
                        .insert((from.to_owned(), format!("{}::x", to.replace('-', "_"))));
                }
            }
            for (a, b) in [
                ("x", "y"),
                ("y", "x"),
                ("x", "z"),
                ("x::part", "y"),
                ("z", "x::part"),
            ] {
                if next(3) == 0 {
                    facts
                        .edges
                        .insert((from.to_owned(), a.to_owned(), b.to_owned()));
                }
            }
            // A module in one place or another, a folder of its own, parts under it.
            let files = [
                "lib.rs",
                "x.rs",
                "x/mod.rs",
                "x/part.rs",
                "x/more.rs",
                "y.rs",
                "deep/y.rs",
                "z.rs",
                "z.rs::inner",
            ];
            for file in files {
                if next(3) == 0
                    || (file == "x.rs"
                        && facts
                            .modules
                            .keys()
                            .any(|path| path.ends_with(&format!("{from}/src/x/mod.rs"))))
                {
                    continue;
                }
                let short = [0, 0, 7, 40, 300][next(5) as usize];
                let long = [CAP + 1, CAP + 50, 2400, 4000][next(4) as usize];
                let lines = match next(3) {
                    0 => long,
                    _ if tree && !file.contains("::") => short,
                    _ => 0,
                };
                facts.modules.insert(
                    format!("crates/engine/{from}/src/{file}"),
                    Module {
                        public: next(2) == 0,
                        lines: if file.contains("::") { 0 } else { lines },
                    },
                );
            }
            if next(2) == 0 {
                facts.excused.insert(from.to_owned(), 1 + next(4) as usize);
            }
        }
        for (name, values) in [
            ("clippy::unwrap_used", ["allow", "warn", "deny"]),
            ("rust::unsafe_code", ["warn", "deny", "forbid"]),
            ("disallowed-methods::a::b", ["on", "on", "on"]),
            ("clippy.toml::threshold", ["8", "12", "20"]),
        ] {
            if next(3) != 0 {
                facts
                    .guards
                    .insert(name.to_owned(), values[next(3) as usize].to_owned());
            }
        }
        facts
    }

    /// Whether `line` can be taken into `held` now: a file is taken before what is said of it.
    fn takable(held: &Facts, line: &str) -> bool {
        !line.starts_with("pub ") && !line.starts_with("lines ")
            || held
                .modules
                .contains_key(line.split(' ').nth(1).unwrap_or_default())
    }

    #[test]
    fn a_lock_reaches_its_tree_by_tightening_and_by_taking_each_thing_that_grew() {
        for seed in 0..400 {
            let (locked, tree) = (drawn(seed, false), drawn(seed / 2 + 1000, true));
            assert_eq!(parse(&render(&locked)), Ok(locked.clone()), "seed {seed}");
            let before = compare(&locked, &tree);

            // One line taken is that line taken and no other, whatever else is still to do;
            // but that an edge taken is also its parts', where a module was split.
            let parts = moved(&locked, &tree, true);
            let edge = |line: &str| match line.split(' ').collect::<Vec<_>>()[..] {
                ["edge", krate, from, "->", to] => {
                    Some((krate.to_owned(), from.to_owned(), to.to_owned()))
                }
                _ => None,
            };
            for (line, _) in &before.grew {
                let Ok(taken) = accept(&locked, &tree, line) else {
                    let named = line.split(' ').nth(1).unwrap_or_default();
                    assert!(!locked.modules.contains_key(named), "seed {seed}: {line}");
                    continue;
                };
                let mut left = before.grew.clone();
                left.retain(|(other, _)| {
                    other != line
                        && !matches!(
                            (edge(line), edge(other)),
                            (Some(whole), Some(part)) if parts.covers(&whole, &part)
                        )
                });
                assert_eq!(compare(&taken, &tree).grew, left, "seed {seed}: {line}");
            }

            // Tightening leaves nothing shrunk, takes nothing grown, and adds nothing.
            let tight = tighten(&locked, &tree);
            assert_eq!(parse(&render(&tight)), Ok(tight.clone()), "seed {seed}");
            let after = compare(&tight, &tree);
            assert_eq!(after.shrank, Vec::<String>::new(), "seed {seed}");
            assert_eq!(after.grew, before.grew, "seed {seed}");
            assert_eq!(compare(&locked, &tight).grew, Vec::new(), "seed {seed}");
            assert_eq!(tighten(&tight, &tree), tight, "seed {seed}");

            // Each thing that grew is then taken alone: one line less each time, nothing else
            // moved, until the tree has no more than its lock and no less.
            let mut held = tight;
            loop {
                let delta = compare(&held, &tree);
                let Some((line, _)) = delta.grew.iter().find(|(line, _)| takable(&held, line))
                else {
                    assert_eq!(delta.grew, Vec::new(), "seed {seed}");
                    break;
                };
                let taken = accept(&held, &tree, line).expect("a line that grew is taken");
                let left = compare(&taken, &tree);
                assert_eq!(left.shrank, Vec::<String>::new(), "seed {seed}: {line}");
                let mut rest = delta.grew.clone();
                rest.retain(|(other, _)| other != line);
                assert_eq!(left.grew, rest, "seed {seed}: {line}");
                assert_eq!(
                    parse(&render(&taken)),
                    Ok(taken.clone()),
                    "seed {seed}: {line}"
                );
                held = taken;
            }
            assert!(compare(&held, &tree).is_empty(), "seed {seed}");
            assert_eq!(tighten(&held, &tree), held, "seed {seed}");
        }
    }

    #[test]
    fn only_a_line_that_grew_is_taken() {
        let (locked, tree) = (text(LOCKED), tree());
        for line in [
            "module crates/engine/gauge-world/src/env.rs",
            "door gauge-tools -> gauge_world::env",
            "wire gauge-tools -> gauge-compose",
            "pub crates/engine/gauge-world/src/loudness.rs",
            "guard clippy::todo",
            "everything",
            "",
        ] {
            assert!(accept(&locked, &tree, line).is_err(), "{line}");
        }
        let taken = accept(
            &locked,
            &tree,
            "  lines   crates/engine/gauge-world/src/env.rs ",
        )
        .expect("spaces around a line do not matter");
        assert_eq!(
            taken.modules["crates/engine/gauge-world/src/env.rs"].lines,
            3600
        );
        // A guard gone is taken by its going.
        let gone = "guard disallowed-methods::gauge_world::backend::register_sim_gpu_backend";
        let taken = accept(&locked, &tree, gone).expect("it grew");
        assert!(!taken
            .guards
            .keys()
            .any(|name| gone.ends_with(name.as_str())));
        // A file the lock does not have is taken before it is said to be long.
        let long = sized(
            tree.clone(),
            &[("crates/engine/gauge-world/src/new.rs", CAP + 1)],
        );
        let refused = accept(&locked, &long, "lines crates/engine/gauge-world/src/new.rs");
        assert!(refused.is_err_and(|why| why.contains("take `module")));
    }

    #[test]
    fn a_report_names_each_line_and_both_commands() {
        let delta = compare(&text(LOCKED), &tree());
        let said = report(&delta);
        assert!(said.contains(
            "\n  door gauge-tools -> gauge_sim::fluid\n      Code in gauge-tools names gauge_sim::fluid"
        ));
        assert!(said.contains("cargo run -p gauge-layers -- accept 'crate tools/gauge-new'"));
        assert!(said.contains("cargo run -p gauge-layers -- tighten"));
        // Less alone is said as less, with the one command that needs no deciding.
        let less = report(&Delta {
            grew: Vec::new(),
            ..delta
        });
        assert!(less.starts_with("The tree has less than its lock holds"));
        assert!(!less.contains("accept"));
    }
}
