//! What only moved between a lock and its tree, which is not more: a file under a new path,
//! and a long file split into the modules under it.

use super::ROOM;
use crate::wiring::{Facts, Module, CAP};
use std::collections::BTreeSet;

/// How many lines of its own each module split from a long file may add to what it took: the
/// `use`s it now needs.
const SPLIT: usize = 8;

/// Whether a module's path is a file's, not that of one written out inside a file.
pub(super) fn is_file(path: &str) -> bool {
    !path.contains("::")
}

/// The folder a file is in.
fn folder(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(folder, _)| folder)
}

/// The folder of the crate a file is in.
fn crate_of(path: &str) -> &str {
    path.split_once("/src/")
        .map_or_else(|| folder(path), |(dir, _)| dir)
}

/// A file's path with `x/mod.rs` written `x.rs`: the two are one module.
pub(super) fn plain(path: &str) -> String {
    match path.strip_suffix("/mod.rs") {
        Some(dir) => format!("{dir}.rs"),
        None => path.to_owned(),
    }
}

/// A file's own name as a module's: `sheet.rs` and `sheet/mod.rs` are both `sheet`.
pub(super) fn stem(path: &str) -> &str {
    let plain = path.strip_suffix("/mod.rs").unwrap_or(path);
    let name = plain.rsplit('/').next().unwrap_or_default();
    name.strip_suffix(".rs").unwrap_or(name)
}

/// The folder the modules under a file are in: `draw/` for `draw.rs` and `draw/mod.rs`, and
/// the folder itself for a crate's root.
fn under(path: &str) -> String {
    if matches!(stem(path), "lib" | "main") && !path.ends_with("/mod.rs") {
        return format!("{}/", folder(path));
    }
    format!("{}/", plain(path).trim_end_matches(".rs"))
}

/// A file's module among its crate's, as an edge names it (its first two names), with the
/// crate's id: none for a crate's root, a binary of its own, a build script.
fn named(path: &str) -> Option<(String, String)> {
    let (dir, file) = path.split_once("/src/")?;
    let id = match dir.split('/').collect::<Vec<_>>()[..] {
        ["crates", "core" | "compute" | "engine" | "agent", name] => name.to_owned(),
        _ => dir.to_owned(),
    };
    let file = plain(file);
    let mut parts: Vec<&str> = file.trim_end_matches(".rs").split('/').collect();
    if parts.first() == Some(&"bin") || matches!(parts[..], ["lib" | "main"]) {
        return None;
    }
    parts.truncate(2);
    Some((id, parts.join("::")))
}

/// The names too common to say anything: a second file called one of them is no second way
/// of doing what the first does.
pub(super) const COMMON: &[&str] = &[
    "lib", "main", "mod", "build", "tests", "test", "util", "utils", "types", "error", "errors",
    "common", "config", "prelude", "tools",
];

/// The lock as it stands once what only moved is followed.
pub(super) struct Moved {
    /// The lock, with each file that moved under its new name.
    pub(super) held: Facts,
    /// What moved, in words.
    pub(super) notes: Vec<String>,
    /// The files of the tree that are parts of a long file split up, which the lock holds
    /// through the length it holds that file to.
    pub(super) split: BTreeSet<String>,
    /// Those parts as edges name them: the crate, and the module.
    pub(super) parts: BTreeSet<(String, String)>,
}

impl Moved {
    /// Whether an edge the lock holds is why one of the tree's is no news: the same, or the
    /// same but for a part split from the module it names (a part names what the whole named,
    /// and is named by what named the whole).
    pub(super) fn covers(
        &self,
        held: &(String, String, String),
        tree: &(String, String, String),
    ) -> bool {
        let part = |whole: &String, named: &String| {
            whole == named
                || (named.starts_with(&format!("{whole}::"))
                    && self.parts.contains(&(tree.0.clone(), named.clone())))
        };
        held.0 == tree.0 && part(&held.1, &tree.1) && part(&held.2, &tree.2)
    }

    /// The edges of `tree` the lock holds: its own, and those of the parts split from the
    /// modules its own name.
    pub(super) fn held_edges<'a>(
        &'a self,
        tree: &'a Facts,
    ) -> impl Iterator<Item = &'a (String, String, String)> {
        tree.edges.iter().filter(|edge| {
            self.held.edges.contains(*edge)
                || (!self.parts.is_empty()
                    && self.held.edges.iter().any(|held| self.covers(held, edge)))
        })
    }
}

/// Follow what only moved between `locked` and `tree`. `lengths` says the tree's modules
/// carry their lengths (a lock's carry only those past [`CAP`]), without which a split is not
/// told from new code.
pub(super) fn moved(locked: &Facts, tree: &Facts, lengths: bool) -> Moved {
    let mut held = locked.clone();
    let mut notes = Vec::new();

    // A file gone and a file new, in one crate, are one file moved where nothing else could be
    // meant: they are one module (`x.rs`, `x/mod.rs`), or each is the only file of its name in
    // the crate and the new one is no longer than the old was held to. A file under a new
    // name is a new module to all that names it, and is taken as one.
    let gone: Vec<&String> = locked
        .modules
        .keys()
        .filter(|path| is_file(path) && !tree.modules.contains_key(*path))
        .collect();
    let new: Vec<&String> = tree
        .modules
        .keys()
        .filter(|path| is_file(path) && !locked.modules.contains_key(*path))
        .collect();
    let alone = |facts: &Facts, like: &str| {
        let same = |path: &&String| {
            is_file(path) && crate_of(path) == crate_of(like) && stem(path) == stem(like)
        };
        !COMMON.contains(&stem(like)) && facts.modules.keys().filter(same).count() == 1
    };
    let fits = |old: &str, now: &str| {
        let (old, now) = (locked.modules[old], tree.modules[now]);
        match old.over() {
            Some(held) => now.lines <= held + ROOM,
            None => now.lines <= CAP,
        }
    };
    let mut pairs: Vec<(String, String)> = Vec::new();
    for old in gone {
        let one = |now: &&&String| crate_of(now) == crate_of(old) && plain(now) == plain(old);
        let moved = |now: &&&String| {
            crate_of(now) == crate_of(old)
                && stem(now) == stem(old)
                && alone(locked, old)
                && alone(tree, now)
                && fits(old, now)
        };
        if let Some(now) = new.iter().find(one).or_else(|| new.iter().find(moved)) {
            pairs.push((old.clone(), (*now).clone()));
        }
    }
    for (old, now) in &pairs {
        notes.push(format!("{old} is now {now}"));
        // The file, and the modules written out in it.
        let inside = format!("{old}::");
        let keys: Vec<String> = held
            .modules
            .keys()
            .filter(|path| *path == old || path.starts_with(&inside))
            .cloned()
            .collect();
        for key in keys {
            if let Some(module) = held.modules.remove(&key) {
                held.modules
                    .insert(format!("{now}{}", &key[old.len()..]), module);
            }
        }
        // What names it by its module's name: the edges of its crate, and the doors into it.
        let (Some((id, was)), Some((_, is))) = (named(old), named(now)) else {
            continue;
        };
        if was == is {
            continue;
        }
        let again: Vec<_> = held
            .edges
            .iter()
            .filter(|(krate, from, to)| *krate == id && (*from == was || *to == was))
            .map(|(krate, from, to)| {
                let renamed = |name: &String| {
                    if *name == was {
                        is.clone()
                    } else {
                        name.clone()
                    }
                };
                (krate.clone(), renamed(from), renamed(to))
            })
            .collect();
        held.edges.extend(again);
        if !was.contains("::") && !is.contains("::") {
            let lib = id.rsplit('/').next().unwrap_or_default().replace('-', "_");
            let again: Vec<_> = held
                .doors
                .iter()
                .filter(|(_, to)| *to == format!("{lib}::{was}"))
                .map(|(from, _)| (from.clone(), format!("{lib}::{is}")))
                .collect();
            held.doors.extend(again);
        }
    }

    // A long file shorter by what the new modules under it hold: split, not grown. The parts
    // may hold what it gave up and a few lines each of their own, and never more than twice
    // what it gave up: a file that gave up nothing was not split.
    let mut split = BTreeSet::new();
    let mut long: Vec<(&String, &Module)> = held
        .modules
        .iter()
        .filter(|(path, module)| is_file(path) && module.over().is_some())
        .collect();
    // The deepest first, so that a part goes to the nearest file it could have come from.
    long.sort_by_key(|(path, _)| std::cmp::Reverse(under(path).len()));
    for (path, module) in long.into_iter().filter(|_| lengths) {
        let Some(now) = tree.modules.get(path) else {
            continue;
        };
        let below = under(path);
        // The modules right under it: `draw/gpu.rs` and `draw/gpu/mod.rs` for `draw.rs`.
        let child = |part: &str| {
            part.strip_prefix(&below).is_some_and(|name| {
                let name = name.strip_suffix("/mod.rs").unwrap_or(name);
                !name.contains('/') && !matches!(name, "lib.rs" | "main.rs" | "build.rs")
            })
        };
        let mut parts: Vec<(usize, &String)> = tree
            .modules
            .iter()
            .filter(|(part, _)| {
                is_file(part)
                    && child(part)
                    && *part != path
                    && !held.modules.contains_key(*part)
                    && !split.contains(*part)
            })
            .map(|(part, module)| (module.lines, part))
            .collect();
        // The smallest first: as many of them as what the file gave up accounts for.
        parts.sort();
        let gave = module.lines.saturating_sub(now.lines);
        let mut took = 0;
        let mut fitting = Vec::new();
        for (lines, part) in parts {
            let room = (SPLIT * (fitting.len() + 1)).min(gave);
            if gave == 0 || took + lines > gave + room {
                break;
            }
            took += lines;
            fitting.push(part.clone());
        }
        if !fitting.is_empty() {
            notes.push(format!(
                "{path} is split: {took} lines are now in {}",
                fitting.join(", ")
            ));
            split.extend(fitting);
        }
    }
    let parts = split.iter().filter_map(|path| named(path)).collect();
    Moved {
        held,
        notes,
        split,
        parts,
    }
}
