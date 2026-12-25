//! What the tree is made of and how it is wired, as [`Facts`]: the things the architecture lock
//! holds the tree to.
//!
//! - a **crate** is a member of the workspace;
//! - a **wire** is a crate naming another in its manifest;
//! - a **module** is a source file under a crate's `src`, its build script, or a module written
//!   out inside a file, with whether it is `pub` and how many lines of code it has;
//! - a **door** is a crate's code naming a module of another crate, read through whatever
//!   brings that module in (`gauge_engine::world::env` is a door into `gauge_world::env`);
//! - an **edge** is a module of an engine crate naming one beside it;
//! - **excused** is how many lints a crate's code excuses;
//! - a **guard** is a lint the workspace turns on, or a setting of clippy's.
//!
//! Tests are not held: code under `#[cfg(test)]`, and the files under a crate's `tests`,
//! `benches` and `examples`.

use crate::source::{scan, Named, Scanned};
use crate::tree::{Package, Tree};
use std::collections::{BTreeMap, BTreeSet};
use toml::{Table, Value};

/// The lines of code past which a file is held to the length it has: no new file is longer,
/// and a longer one does not grow. Comments, empty lines and test modules are not counted.
pub const CAP: usize = 1600;

/// A source file, as the lock holds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Module {
    /// Other crates may name it: declared `pub mod`, or shown again with a `pub use`.
    pub public: bool,
    /// Of the tree: its lines of code. Of the lock: the length it is held to where that is past
    /// [`CAP`], and 0 where it is not.
    pub lines: usize,
}

impl Module {
    /// Its length where that is past [`CAP`].
    pub fn over(&self) -> Option<usize> {
        (self.lines > CAP).then_some(self.lines)
    }
}

/// Everything the lock holds.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Facts {
    /// Every member of the workspace, by its folder.
    pub crates: BTreeSet<String>,
    /// `(from, to)`, with whether `from` names `to` for its tests alone.
    pub wires: BTreeMap<(String, String), bool>,
    /// By path from the repository's root; one written out inside a file, by the file's path,
    /// `::` and its name.
    pub modules: BTreeMap<String, Module>,
    /// `(crate, module of another crate)`.
    pub doors: BTreeSet<(String, String)>,
    /// `(crate, from, to)`.
    pub edges: BTreeSet<(String, String, String)>,
    /// By crate, where it is more than none.
    pub excused: BTreeMap<String, usize>,
    /// By name: a lint's level, `on` for a thing clippy refuses, a setting's value.
    pub guards: BTreeMap<String, String>,
}

/// Whether doors into a crate of `tier` are held: those into `core` are not, its crates being
/// what every other is written in.
fn has_doors(tier: &str) -> bool {
    tier != "core"
}

/// Where a file's modules are found: beside `lib.rs` and `main.rs`, with a binary of its own
/// under `src/bin`, or with the build script.
type Root = String;

/// The root a build script is.
const BUILD: &str = "build";

/// A file's place among its crate's modules: `draw/three_d/mesh.rs` is `draw::three_d::mesh`.
fn place(file: &str) -> (Root, Vec<String>) {
    let mut parts: Vec<&str> = file.split('/').collect();
    let mut root = String::new();
    if parts.first() == Some(&"bin") && parts.len() > 1 {
        // `bin/x.rs` and `bin/x/main.rs` are each the root of a binary.
        let name = parts[1].trim_end_matches(".rs").to_owned();
        root = format!("bin/{name}");
        parts.drain(..2);
        if parts.is_empty() {
            return (root, Vec::new());
        }
    }
    let last = parts.pop().unwrap_or_default().trim_end_matches(".rs");
    let mut module: Vec<String> = parts.into_iter().map(str::to_owned).collect();
    let is_root = module.is_empty() && matches!(last, "lib" | "main");
    if !is_root && last != "mod" {
        module.push(last.to_owned());
    }
    (root, module)
}

struct File {
    path: String,
    root: Root,
    module: Vec<String>,
    scanned: Scanned,
    public: bool,
    test: bool,
    declared: bool,
}

struct Crate<'a> {
    package: &'a Package,
    lib: String,
    /// The crates it names, by the name its code uses each by, as indexes into the crates.
    names: BTreeMap<String, usize>,
    files: Vec<File>,
    /// Each file by its place.
    places: BTreeMap<(Root, Vec<String>), usize>,
}

impl Crate<'_> {
    fn file(&self, root: &str, module: &[String]) -> Option<&File> {
        self.places
            .get(&(root.to_owned(), module.to_vec()))
            .map(|at| &self.files[*at])
    }

    /// The longest start of `names` that is a module with a file of its own, from `module`.
    fn deepest(&self, root: &str, module: &[String], names: &[String]) -> (Vec<String>, usize) {
        let mut at = module.to_vec();
        let mut taken = 0;
        for name in names {
            at.push(name.clone());
            if self.file(root, &at).is_none() {
                at.pop();
                break;
            }
            taken += 1;
        }
        (at, taken)
    }
}

/// Where a path starts from, once its first names are read.
enum Start {
    /// Among the modules the path is written among: the module, and the names left.
    Here(Vec<String>, usize),
    /// At the root of this crate's own library, named as other crates name it: the names
    /// left. For a binary that is not where its own modules are.
    Library(usize),
    /// In another crate: its index, and the names left.
    There(usize, usize),
    /// Nowhere this follows.
    Unknown,
}

fn start(krate: &Crate<'_>, module: &[String], names: &[String], relative: bool) -> Start {
    match names.first().map(String::as_str) {
        Some("crate") => Start::Here(Vec::new(), 1),
        Some("self") => Start::Here(module.to_vec(), 1),
        Some("super") => {
            let ups = names.iter().take_while(|name| *name == "super").count();
            match module.len().checked_sub(ups) {
                Some(left) => Start::Here(module[..left].to_vec(), ups),
                None => Start::Unknown,
            }
        }
        Some(name) if name == krate.lib => Start::Library(1),
        Some(name) => match krate.names.get(name) {
            Some(other) => Start::There(*other, 1),
            // A `use` may start from a module or a name of the module it is in.
            None if relative => Start::Here(module.to_vec(), 0),
            None => Start::Unknown,
        },
        None => Start::Unknown,
    }
}

/// Where a `use` written in `module` starts from when that is among the modules under `root`:
/// the module, and the names left.
fn local(
    krate: &Crate<'_>,
    root: &str,
    module: &[String],
    names: &[String],
) -> Option<(Vec<String>, usize)> {
    match start(krate, module, names, true) {
        Start::Here(from, skip) => Some((from, skip)),
        Start::Library(skip) if root.is_empty() => Some((Vec::new(), skip)),
        _ => None,
    }
}

/// Whether the path of a `use … ::*` written in `module` starts somewhere this follows: at
/// `crate`, `self` or `super`, at a crate, or at a module right under `module`. One that
/// starts at any other name (`rayon::prelude::*`, `Kind::*`) brings in nothing of the
/// workspace's modules, and is not looked into for every name its module does not know.
fn anchored(krate: &Crate<'_>, root: &str, module: &[String], names: &[String]) -> bool {
    let Some(first) = names.first() else {
        return false;
    };
    if matches!(first.as_str(), "crate" | "self" | "super")
        || *first == krate.lib
        || krate.names.contains_key(first)
    {
        return true;
    }
    let mut child = module.to_vec();
    child.push(first.clone());
    krate.file(root, &child).is_some()
}

/// A place among the crates' modules: a crate, where in it modules are found from, and a
/// module.
#[derive(Clone)]
struct At<'a> {
    krate: usize,
    root: &'a str,
    module: Vec<String>,
}

/// How many times a path is followed through what brings it in before it is left where it is.
const FUEL: u8 = 8;

/// The module `names` leads to from `from`, read through what the modules on the way bring in
/// from other crates (`gauge_engine::world::env` is `gauge_world::env`). With it, whether every
/// name was a module on the way.
///
/// `viewer` is the crate whose code the path is in: in its own modules it goes through any
/// `use`, and in another crate's through those shown to all (`pub use`).
fn resolve(
    crates: &[Crate<'_>],
    from: At<'_>,
    names: &[String],
    viewer: usize,
    fuel: u8,
) -> (usize, Vec<String>, bool) {
    let At {
        krate,
        root,
        module,
    } = from;
    let this = &crates[krate];
    let (at, taken) = this.deepest(root, &module, names);
    let rest = &names[taken..];
    let (Some(name), Some(file), true) = (rest.first(), this.file(root, &at), fuel > 0) else {
        return (krate, at, rest.is_empty());
    };
    let here = At {
        krate,
        root,
        module: at.clone(),
    };
    let shown = file
        .scanned
        .uses
        .iter()
        .filter(|shown| (shown.public || krate == viewer) && shown.path.within.is_empty());
    for shown in shown
        .clone()
        .filter(|shown| shown.name.as_ref() == Some(name))
    {
        // A name the module brings in: followed where it leads into another crate.
        if let Some((other, module, whole)) = leads_out(crates, &here, &shown.path, viewer, fuel) {
            if whole {
                let from = At {
                    krate: other,
                    root: "",
                    module,
                };
                return resolve(crates, from, &rest[1..], viewer, fuel - 1);
            }
            return (other, module, false);
        }
        // A module of this crate under another name, with more of the path to come
        // (`pub use resample as resampling;` and then `resampling::fit`).
        if rest.len() > 1
            && let Some((from, skip)) = local(this, root, &at, &shown.path.names)
        {
            let aliased = &shown.path.names[skip..];
            let (module, taken) = this.deepest(root, &from, aliased);
            if taken == aliased.len() && module != at {
                let from = At {
                    krate,
                    root,
                    module,
                };
                return resolve(crates, from, &rest[1..], viewer, fuel - 1);
            }
        }
    }
    // All another crate's module holds, brought in (`pub use other::*`): the name is followed
    // there, and taken for one of that module's where it leads on from it.
    for shown in shown.filter(|shown| shown.all && anchored(this, root, &at, &shown.path.names)) {
        if let Some((other, module, true)) = leads_out(crates, &here, &shown.path, viewer, fuel) {
            let from = At {
                krate: other,
                root: "",
                module: module.clone(),
            };
            let found = resolve(crates, from, rest, viewer, fuel - 1);
            if found.0 != other || found.1 != module {
                return found;
            }
        }
    }
    (krate, at, false)
}

/// Where a path a module brings in leads, if into another crate.
fn leads_out(
    crates: &[Crate<'_>],
    here: &At<'_>,
    path: &Named,
    viewer: usize,
    fuel: u8,
) -> Option<(usize, Vec<String>, bool)> {
    let (from, skip) = match start(&crates[here.krate], &here.module, &path.names, true) {
        Start::Here(module, skip) => (
            At {
                module,
                ..here.clone()
            },
            skip,
        ),
        Start::Library(skip) => (
            At {
                krate: here.krate,
                root: "",
                module: Vec::new(),
            },
            skip,
        ),
        Start::There(krate, skip) => (
            At {
                krate,
                root: "",
                module: Vec::new(),
            },
            skip,
        ),
        Start::Unknown => return None,
    };
    let found = resolve(crates, from, &path.names[skip..], viewer, fuel - 1);
    (found.0 != here.krate).then_some(found)
}

/// The module of this crate that `names`, written in the module `home`, leads to from
/// `module`. A path that stops at a module `home` is inside of (its crate's root above all)
/// is read through what that module brings in from the others under it: `crate::Take`, where
/// the root has `pub use takes::Take`, is `takes`. One that stops at any other module is that
/// module's, whatever it is made of inside.
fn settle(
    krate: &Crate<'_>,
    root: &str,
    home: &[String],
    module: Vec<String>,
    names: &[String],
    fuel: u8,
) -> Vec<String> {
    let (at, taken) = krate.deepest(root, &module, names);
    let rest = &names[taken..];
    let (Some(name), Some(file), true) = (rest.first(), krate.file(root, &at), fuel > 0) else {
        return at;
    };
    if !home.starts_with(&at) || file.scanned.defined.contains(name) {
        return at;
    }
    let uses = file
        .scanned
        .uses
        .iter()
        .filter(|used| used.path.within.is_empty());
    if let Some(used) = uses.clone().find(|used| used.name.as_ref() == Some(name)) {
        // Brought in by name: from another module of the crate, or from outside it.
        return match local(krate, root, &at, &used.path.names) {
            Some((from, skip)) => {
                let mut next = used.path.names[skip..].to_vec();
                next.extend(rest[1..].iter().cloned());
                settle(krate, root, home, from, &next, fuel - 1)
            }
            None => at,
        };
    }
    // Among all a module of the crate holds, brought in whole (`use super::*`).
    for used in uses.filter(|used| used.all && anchored(krate, root, &at, &used.path.names)) {
        let Some((from, skip)) = local(krate, root, &at, &used.path.names) else {
            continue;
        };
        let holder = settle(krate, root, home, from, &used.path.names[skip..], fuel - 1);
        if holder == at {
            continue;
        }
        let mut child = holder.clone();
        child.push(name.clone());
        let holds = krate.file(root, &child).is_some()
            || krate
                .file(root, &holder)
                .is_some_and(|file| file.scanned.defined.contains(name));
        let found = settle(krate, root, home, holder.clone(), rest, fuel - 1);
        if holds || found != holder {
            return found;
        }
    }
    at
}

/// The modules whose names code in `file` may write with nothing before them: its own, and
/// those it takes everything from (`use super::*`), which take from theirs in turn.
fn in_scope(krate: &Crate<'_>, file: &File) -> Vec<Vec<String>> {
    let mut found = vec![file.module.clone()];
    let mut at = 0;
    while at < found.len() && found.len() < 16 {
        let from = found[at].clone();
        at += 1;
        let Some(holder) = krate.file(&file.root, &from) else {
            continue;
        };
        for used in holder.scanned.uses.iter().filter(|used| used.all) {
            if !used.path.within.is_empty() {
                continue;
            }
            if let Some((start, skip)) = local(krate, &file.root, &from, &used.path.names) {
                let names = &used.path.names[skip..];
                let (module, taken) = krate.deepest(&file.root, &start, names);
                if taken == names.len() && !found.contains(&module) {
                    found.push(module);
                }
            }
        }
    }
    found
}

/// Where in its own crate a path of `file` starts when its first name is none of `crate`,
/// `self`, `super` or a crate: at a module in scope by that name, or at one a `use` in scope
/// brings in under it.
fn beside(krate: &Crate<'_>, file: &File, scope: &[Vec<String>], names: &[String]) -> Start {
    let Some(first) = names.first() else {
        return Start::Unknown;
    };
    for from in scope {
        let mut child = from.clone();
        child.push(first.clone());
        if krate.file(&file.root, &child).is_some() {
            return Start::Here(from.clone(), 0);
        }
        let Some(holder) = krate.file(&file.root, from) else {
            continue;
        };
        for used in &holder.scanned.uses {
            if used.name.as_ref() != Some(first) || !used.path.within.is_empty() {
                continue;
            }
            if let Some((start, skip)) = local(krate, &file.root, from, &used.path.names) {
                let path = &used.path.names[skip..];
                let (module, taken) = krate.deepest(&file.root, &start, path);
                if taken == path.len() && !path.is_empty() {
                    return Start::Here(module, 1);
                }
            }
        }
    }
    Start::Unknown
}

/// A module's name in an edge: its first two names.
fn short(module: &[String]) -> String {
    module[..module.len().min(2)].join("::")
}

/// A setting's value on one line with no space in it.
fn compact(value: &Value) -> String {
    let said = match value {
        Value::String(text) => format!("{text:?}"),
        Value::Integer(number) => number.to_string(),
        Value::Float(number) => number.to_string(),
        Value::Boolean(flag) => flag.to_string(),
        Value::Datetime(when) => when.to_string(),
        Value::Array(values) => {
            let values: Vec<String> = values.iter().map(compact).collect();
            format!("[{}]", values.join(","))
        }
        Value::Table(table) => {
            let entries: Vec<String> = table
                .iter()
                .map(|(key, value)| format!("{key}={}", compact(value)))
                .collect();
            format!("{{{}}}", entries.join(","))
        }
    };
    said.split_whitespace().collect::<Vec<_>>().join("_")
}

/// The guards the workspace keeps: the lints its manifest turns on for every crate, by their
/// level; what `clippy.toml` refuses (`disallowed-methods` and its like), each `on`; and
/// clippy's other settings, by their value.
pub fn guards(manifest: &str, clippy: &str) -> Result<BTreeMap<String, String>, String> {
    let mut found = BTreeMap::new();
    let manifest: Table = manifest
        .parse()
        .map_err(|error| format!("the workspace's manifest does not read: {error}"))?;
    let lints = manifest
        .get("workspace")
        .and_then(|workspace| workspace.get("lints"))
        .and_then(Value::as_table);
    for (tool, levels) in lints.into_iter().flatten() {
        for (lint, level) in levels.as_table().into_iter().flatten() {
            let level = level
                .as_str()
                .or_else(|| level.get("level").and_then(Value::as_str))
                .unwrap_or("unread");
            found.insert(format!("{tool}::{lint}"), level.to_owned());
        }
    }
    let clippy: Table = clippy
        .parse()
        .map_err(|error| format!("clippy.toml does not read: {error}"))?;
    for (key, value) in &clippy {
        match value.as_array() {
            Some(refused) if key.starts_with("disallowed-") => {
                for entry in refused {
                    let path = entry
                        .as_str()
                        .or_else(|| entry.get("path").and_then(Value::as_str));
                    if let Some(path) = path {
                        found.insert(format!("{key}::{path}"), "on".to_owned());
                    }
                }
            }
            _ => {
                found.insert(format!("clippy.toml::{key}"), compact(value));
            }
        }
    }
    Ok(found)
}

/// The facts of the workspace, and what kept a fact from being read.
pub fn of(tree: &Tree) -> (Facts, Vec<String>) {
    let (mut found, mut problems) = facts(&tree.packages);
    found.crates = tree.members.clone();
    match guards(&tree.manifest, &tree.clippy) {
        Ok(guards) => found.guards = guards,
        Err(problem) => problems.push(problem),
    }
    (found, problems)
}

/// The facts of `packages`' manifests and code, and what kept a fact from being read: a file
/// that is not Rust, a manifest that does not read, a file no module declares, code taken from
/// where the lock does not read.
pub fn facts(packages: &[Package]) -> (Facts, Vec<String>) {
    let mut found = Facts::default();
    let mut problems = Vec::new();
    let by_dir: BTreeMap<&str, usize> = packages
        .iter()
        .enumerate()
        .map(|(at, package)| (package.dir.as_str(), at))
        .collect();
    let libs: Vec<String> = packages.iter().map(Package::lib).collect();
    // A module may be named with nothing before it, its own crate's or one a `use` brought in
    // (`use gauge_engine::world;` and then `world::env`): by any name that could be a module's.
    let watched = |first: &str| {
        first.starts_with(|c: char| c.is_ascii_lowercase() || c == '_')
            && !matches!(first, "std" | "core" | "alloc")
    };

    let mut crates: Vec<Crate<'_>> = Vec::new();
    for (at, package) in packages.iter().enumerate() {
        problems.extend(package.unheld());
        let mut names = BTreeMap::new();
        match package.dependencies() {
            Ok(dependencies) => {
                for dependency in dependencies {
                    let other = by_dir.get(dependency.dir.as_str()).copied();
                    let to =
                        other.map_or(dependency.dir.clone(), |other| packages[other].id.clone());
                    found.wires.insert((package.id.clone(), to), dependency.dev);
                    if let Some(other) = other {
                        names.insert(
                            dependency.renamed.unwrap_or_else(|| libs[other].clone()),
                            other,
                        );
                    }
                }
            }
            Err(error) => {
                problems.push(format!("{}'s manifest does not read: {error}", package.id))
            }
        }
        let mut files: Vec<File> = Vec::new();
        let mut places: BTreeMap<(Root, Vec<String>), usize> = BTreeMap::new();
        let sources = package
            .files
            .iter()
            .map(|(file, text)| (format!("src/{file}"), place(file), text));
        let script = package
            .build
            .iter()
            .map(|(path, text)| (path.clone(), (BUILD.to_owned(), Vec::new()), text));
        for (file, (root, module), text) in sources.chain(script) {
            let path = format!("{}/{file}", package.dir);
            let scanned = match scan(text, &watched) {
                Ok(scanned) => scanned,
                Err(error) => {
                    problems.push(format!("{path} does not read as Rust: {error}"));
                    Scanned::default()
                }
            };
            // A build script may take in what it made or shares with a test; the crate's own
            // code may not.
            for taken in scanned.elsewhere.iter().filter(|_| root != BUILD) {
                problems.push(format!(
                    "{path} takes code from another file with {taken}: the lock reads a module \
                     from the file its name leads to, and nothing a file takes in from elsewhere"
                ));
            }
            for group in &scanned.sweeping {
                problems.push(format!(
                    "{path} excuses `{group}`, which is every lint of a kind, those not yet \
                     written among them: name the one lint that is meant"
                ));
            }
            // `lib.rs` and `main.rs` are both the root: the library's, read first, is the one
            // another crate's path goes through.
            match places.get(&(root.clone(), module.clone())) {
                None => {
                    places.insert((root.clone(), module.clone()), files.len());
                }
                Some(_) if module.is_empty() => {}
                Some(first) => problems.push(format!(
                    "{path} and {} are one module in two files",
                    files[*first].path
                )),
            }
            files.push(File {
                path,
                declared: module.is_empty(),
                root,
                module,
                test: scanned.test,
                scanned,
                public: false,
            });
        }
        // Each file as the module that declares it says: open or not, for tests or not.
        let mut said = Vec::new();
        for file in &files {
            for declared in &file.scanned.declared {
                let mut module = file.module.clone();
                module.extend(declared.path.iter().cloned());
                if let Some(child) = places.get(&(file.root.clone(), module)) {
                    said.push((*child, declared.public, declared.test));
                }
            }
        }
        for (child, public, test) in said {
            files[child].declared = true;
            files[child].public |= public;
            files[child].test |= test;
        }
        // A module inside one built for tests is built for tests.
        for child in 0..files.len() {
            let (root, module) = (files[child].root.clone(), files[child].module.clone());
            let inside_tests = (0..module.len())
                .filter_map(|len| places.get(&(root.clone(), module[..len].to_vec())))
                .any(|parent| files[*parent].test);
            files[child].test |= inside_tests;
        }
        crates.push(Crate {
            package,
            lib: libs[at].clone(),
            names,
            files,
            places,
        });
    }

    // A module shown again whole (`pub use resample as resampling;`) is as open as one
    // declared `pub`.
    let mut shown = Vec::new();
    for (at, krate) in crates.iter().enumerate() {
        for file in krate.files.iter().filter(|file| !file.test) {
            let uses = file.scanned.uses.iter();
            for used in uses.filter(|used| used.public && !used.all && used.path.within.is_empty())
            {
                let Some((from, skip)) = local(krate, &file.root, &file.module, &used.path.names)
                else {
                    continue;
                };
                let names = &used.path.names[skip..];
                let (module, taken) = krate.deepest(&file.root, &from, names);
                if taken == names.len()
                    && !names.is_empty()
                    && let Some(open) = krate.places.get(&(file.root.clone(), module))
                {
                    shown.push((at, *open));
                }
            }
        }
    }
    for (at, open) in shown {
        crates[at].files[open].public = true;
    }

    for (at, krate) in crates.iter().enumerate() {
        let id = &krate.package.id;
        let mut excused = 0;
        for file in &krate.files {
            if !file.declared {
                problems.push(format!(
                    "{} is declared by no module (`mod x;`), so it is no part of {id}",
                    file.path
                ));
            }
            excused += file.scanned.excused;
            found.modules.insert(
                file.path.clone(),
                Module {
                    public: file.public,
                    lines: if file.test { 0 } else { file.scanned.lines },
                },
            );
            if file.test {
                continue;
            }
            for inline in &file.scanned.inline {
                found.modules.insert(
                    format!("{}::{}", file.path, inline.path.join("::")),
                    Module {
                        public: inline.public,
                        lines: 0,
                    },
                );
            }
            let engine = krate.package.tier == "engine";
            let scope = in_scope(krate, file);
            let library = || At {
                krate: at,
                root: "",
                module: Vec::new(),
            };
            let here = |module: &[String]| At {
                krate: at,
                root: &file.root,
                module: module.to_vec(),
            };
            for path in &file.scanned.named {
                let mut module = file.module.clone();
                module.extend(path.within.iter().cloned());
                let top = path.within.is_empty();
                let begun = match start(krate, &module, &path.names, false) {
                    Start::Library(skip) if file.root.is_empty() => Start::Here(Vec::new(), skip),
                    Start::Unknown if engine && top => beside(krate, file, &scope, &path.names),
                    begun => begun,
                };
                // Where it leads in the end, through whatever brings a module in on the way.
                let led = match &begun {
                    Start::There(other, skip) => {
                        let from = At {
                            krate: *other,
                            root: "",
                            module: Vec::new(),
                        };
                        Some(resolve(&crates, from, &path.names[*skip..], at, FUEL))
                    }
                    Start::Library(skip) => {
                        Some(resolve(&crates, library(), &path.names[*skip..], at, FUEL))
                    }
                    Start::Here(from, skip) => {
                        Some(resolve(&crates, here(from), &path.names[*skip..], at, FUEL))
                    }
                    // A first name that is none of those: one a `use` in scope brought in.
                    Start::Unknown if top => scope
                        .iter()
                        .map(|from| resolve(&crates, here(from), &path.names, at, FUEL))
                        .find(|led| led.0 != at),
                    // In a module written out in the file, one of that module's own.
                    Start::Unknown => file
                        .scanned
                        .uses
                        .iter()
                        .filter(|used| {
                            used.path.within == path.within
                                && used.name.as_ref() == path.names.first()
                        })
                        .filter_map(|used| {
                            let mut names = used.path.names.clone();
                            names.extend(path.names[1..].iter().cloned());
                            let (from, skip) = match start(krate, &module, &names, true) {
                                Start::There(other, skip) => (
                                    At {
                                        krate: other,
                                        root: "",
                                        module: Vec::new(),
                                    },
                                    skip,
                                ),
                                Start::Library(skip) => (library(), skip),
                                Start::Here(from, skip) => (here(&from), skip),
                                Start::Unknown => return None,
                            };
                            Some(resolve(&crates, from, &names[skip..], at, FUEL))
                        })
                        .find(|led| led.0 != at),
                };
                if let Some((other, module, _)) = led
                    && other != at
                    && has_doors(&crates[other].package.tier)
                {
                    let mut door = crates[other].lib.clone();
                    if let Some(first) = module.first() {
                        door.push_str("::");
                        door.push_str(first);
                    }
                    found.doors.insert((id.clone(), door));
                }
                if let (Start::Here(from, skip), true) = (begun, engine) {
                    // Read among the modules the file itself is among, through what brings a
                    // name in from another of them.
                    let to = settle(
                        krate,
                        &file.root,
                        &file.module,
                        from,
                        &path.names[skip..],
                        FUEL,
                    );
                    let (from, to) = (short(&file.module), short(&to));
                    let apart = !from.is_empty()
                        && !to.is_empty()
                        && !format!("{from}::").starts_with(&format!("{to}::"))
                        && !format!("{to}::").starts_with(&format!("{from}::"));
                    if apart {
                        found.edges.insert((id.clone(), from, to));
                    }
                }
            }
        }
        if excused > 0 {
            found.excused.insert(id.clone(), excused);
        }
    }
    (found, problems)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn package(dir: &str, depends: &[&str], files: &[(&str, &str)]) -> Package {
        let (tier, id) = match dir.split('/').collect::<Vec<_>>()[..] {
            ["crates", tier, name] => (tier, name.to_owned()),
            _ => ("apps", dir.to_owned()),
        };
        let name = dir.rsplit('/').next().unwrap_or_default();
        let depends: String = depends.iter().map(|line| format!("{line}\n")).collect();
        Package {
            id,
            tier: tier.to_owned(),
            dir: dir.to_owned(),
            manifest: format!("[package]\nname = \"{name}\"\n[lints]\nworkspace = true\n{depends}"),
            files: files
                .iter()
                .filter(|(path, _)| *path != "build.rs")
                .map(|(path, text)| ((*path).to_owned(), (*text).to_owned()))
                .collect(),
            build: files
                .iter()
                .find(|(path, _)| *path == "build.rs")
                .map(|(path, text)| ((*path).to_owned(), (*text).to_owned())),
        }
    }

    fn engine() -> Vec<Package> {
        vec![
            package(
                "crates/core/gauge-model",
                &[],
                &[("lib.rs", "pub mod time;"), ("time.rs", "")],
            ),
            package(
                "crates/compute/gauge-sim",
                &[
                    "[dependencies]",
                    "gauge-model = { path = \"../../core/gauge-model\" }",
                ],
                &[
                    ("lib.rs", "pub mod fluid;\nmod cache;"),
                    ("fluid.rs", ""),
                    ("cache.rs", ""),
                ],
            ),
            package(
                "crates/engine/gauge-world",
                &[
                    "[dependencies]",
                    "gauge-sim = { path = \"../../compute/gauge-sim\" }",
                ],
                &[
                    ("lib.rs", "pub mod env;\npub mod sim_graph;\nmod resample;"),
                    (
                        "env.rs",
                        "use crate::sim_graph::Spec;\nfn f() { gauge_sim::fluid::step(); }",
                    ),
                    ("sim_graph.rs", "pub mod bake;\nuse super::resample::fit;"),
                    (
                        "sim_graph/bake.rs",
                        "use super::super::env::Env;\nuse super::Spec;",
                    ),
                    (
                        "resample.rs",
                        "#[cfg(test)]\nmod tests { use crate::env::Env; }",
                    ),
                ],
            ),
            package(
                "crates/engine/gauge-solve",
                &[
                    "[dependencies]",
                    "gauge-world = { path = \"../gauge-world\" }",
                ],
                &[
                    ("lib.rs", "pub mod loudness;\npub mod qc;"),
                    ("loudness.rs", ""),
                    ("qc.rs", ""),
                ],
            ),
            package(
                "crates/engine/gauge-engine",
                &[
                    "[dependencies]",
                    "gauge-world = { path = \"../gauge-world\" }",
                    "gauge-solve = { path = \"../gauge-solve\" }",
                ],
                &[
                    (
                        "lib.rs",
                        "pub use gauge_world as world;\npub mod analysis;\n\
                         pub use analysis::loudness::measure;\npub fn init() {}",
                    ),
                    ("analysis.rs", "pub use gauge_solve::{loudness, qc};"),
                ],
            ),
        ]
    }

    #[test]
    fn a_door_is_the_module_reached_whatever_shows_it_again() {
        let mut packages = engine();
        packages.push(package(
            "crates/agent/gauge-tools",
            &[
                "[dependencies]",
                "gauge-engine = { path = \"../../engine/gauge-engine\" }",
                "gauge-model = { path = \"../../core/gauge-model\" }",
                "[dev-dependencies]",
                "gauge-sim = { path = \"../../compute/gauge-sim\" }",
            ],
            &[(
                "lib.rs",
                "use gauge_engine::world::env::SimEnv;\nuse gauge_engine::analysis::qc::check;\n\
                 use gauge_model::time::Time;\n\
                 fn f() { gauge_engine::measure(); gauge_engine::init(); gauge_engine::world::root(); }\n\
                 #[cfg(test)]\nmod tests { fn g() { gauge_sim::fluid::step(); } }",
            )],
        ));
        let (found, problems) = facts(&packages);
        assert_eq!(problems, Vec::<String>::new());
        let doors: Vec<String> = found
            .doors
            .iter()
            .map(|(from, to)| format!("{from} -> {to}"))
            .collect();
        assert_eq!(
            doors,
            [
                // The facade itself, in showing them again.
                "gauge-engine -> gauge_solve::loudness",
                "gauge-engine -> gauge_solve::qc",
                "gauge-engine -> gauge_world",
                // The facade's own item, and a whole crate it shows again.
                "gauge-tools -> gauge_engine",
                // Through `analysis`, which shows gauge-solve's modules; `measure` is found
                // there too, though the facade's root shows it.
                "gauge-tools -> gauge_solve::loudness",
                "gauge-tools -> gauge_solve::qc",
                "gauge-tools -> gauge_world",
                "gauge-tools -> gauge_world::env",
                // Its own doors; none into `core`, and none from a test.
                "gauge-world -> gauge_sim::fluid",
            ]
        );
        assert_eq!(
            found
                .wires
                .get(&("gauge-tools".to_owned(), "gauge-sim".to_owned())),
            Some(&true),
            "named for tests alone"
        );
        assert_eq!(
            found
                .wires
                .get(&("gauge-tools".to_owned(), "gauge-engine".to_owned())),
            Some(&false)
        );
    }

    #[test]
    fn a_door_is_found_through_a_name_a_use_brought_in() {
        let mut packages = engine();
        packages.push(package(
            "crates/agent/gauge-qc",
            &[
                "[dependencies]",
                "gauge-engine = { path = \"../../engine/gauge-engine\" }",
                "gauge-sim = { path = \"../../compute/gauge-sim\" }",
            ],
            &[
                (
                    "lib.rs",
                    "mod probe;\nuse gauge_sim as sim;\npub(crate) use gauge_engine::world as w;",
                ),
                (
                    "probe.rs",
                    "use super::*;\nuse gauge_engine::world;\nuse std::fmt;\n\
                     fn f() { world::sim_graph::bake(); sim::fluid::step(); crate::w::env::make(); \
                     fmt::format(); }",
                ),
            ],
        ));
        // What gauge-qc brought in for itself is no way in for another crate.
        packages.push(package(
            "crates/agent/gauge-shots",
            &["[dependencies]", "gauge-qc = { path = \"../gauge-qc\" }"],
            &[(
                "lib.rs",
                "fn f() { gauge_qc::sim::fluid::step(); gauge_qc::w::env::make(); }",
            )],
        ));
        let (found, problems) = facts(&packages);
        assert_eq!(problems, Vec::<String>::new());
        let doors: Vec<String> = found
            .doors
            .iter()
            .filter(|(from, _)| matches!(from.as_str(), "gauge-qc" | "gauge-shots"))
            .map(|(from, to)| format!("{from} -> {to}"))
            .collect();
        assert_eq!(
            doors,
            [
                "gauge-qc -> gauge_sim",
                "gauge-qc -> gauge_sim::fluid",
                "gauge-qc -> gauge_world",
                "gauge-qc -> gauge_world::env",
                "gauge-qc -> gauge_world::sim_graph",
                "gauge-shots -> gauge_qc",
            ]
        );
    }

    #[test]
    fn code_a_file_takes_from_elsewhere_keeps_the_facts_from_being_read() {
        let (_, problems) = facts(&[package(
            "crates/agent/gauge-qc",
            &[],
            &[(
                "lib.rs",
                "#[path = \"../../../compute/gauge-sim/src/fluid.rs\"]\nmod fluid;",
            )],
        )]);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].starts_with(
            "crates/agent/gauge-qc/src/lib.rs takes code from another file with #[path = "
        ));
    }

    #[test]
    fn an_edge_is_between_modules_beside_each_other_in_an_engine_crate() {
        let (found, _) = facts(&engine());
        let edges: Vec<String> = found
            .edges
            .iter()
            .map(|(krate, from, to)| format!("{krate} {from} -> {to}"))
            .collect();
        assert_eq!(
            edges,
            [
                // Not `sim_graph::bake -> sim_graph`, one being inside the other; not what
                // `resample`'s tests name; and none in gauge-sim, which is no engine crate.
                "gauge-world env -> sim_graph",
                "gauge-world sim_graph -> resample",
                "gauge-world sim_graph::bake -> env",
            ]
        );
    }

    #[test]
    fn an_edge_is_found_where_a_module_is_named_with_nothing_before_it() {
        let (found, problems) = facts(&[package(
            "crates/engine/gauge-compose",
            &[],
            &[
                ("lib.rs", "mod draw;\nmod frames;\nmod disk;"),
                ("draw.rs", "mod gpu;\nmod kernel;\nmod three_d;\nuse crate::frames as kept;\nuse std::fmt;"),
                // Everything of `draw`, its modules and what it uses among them.
                ("draw/gpu.rs", "use super::*;\nfn f() { kernel::run(); kept::get(); fmt::format(); }"),
                ("draw/kernel.rs", "fn run() { let gpu = 1; gpu::nothing(); }"),
                ("draw/three_d.rs", "mod mesh;\nuse super::*;"),
                // And of `three_d`, which has everything of `draw`.
                ("draw/three_d/mesh.rs", "use super::*;\nfn f() { gpu::bind(); crate::disk::open(); }"),
                ("frames.rs", ""),
                ("disk.rs", ""),
            ],
        )]);
        assert_eq!(problems, Vec::<String>::new());
        let edges: Vec<String> = found
            .edges
            .iter()
            .map(|(_, from, to)| format!("{from} -> {to}"))
            .collect();
        assert_eq!(
            edges,
            [
                "draw -> frames",
                "draw::gpu -> draw::kernel",
                "draw::gpu -> frames",
                // `kernel` takes nothing from `draw`, so its `gpu::` is no module's.
                "draw::three_d -> disk",
                "draw::three_d -> draw::gpu",
            ]
        );
    }

    fn doors_of(found: &Facts, from: &str) -> Vec<String> {
        found
            .doors
            .iter()
            .filter(|(krate, _)| krate == from)
            .map(|(_, to)| to.clone())
            .collect()
    }

    #[test]
    fn a_door_is_found_through_all_a_crate_shows_and_inside_a_module_written_out() {
        let mut packages = engine();
        packages.push(package(
            "crates/agent/gauge-qc",
            &[
                "[dependencies]",
                "gauge-engine = { path = \"../../engine/gauge-engine\" }",
            ],
            &[
                // Everything of the facade, and then a module it shows by its bare name.
                (
                    "lib.rs",
                    "mod probe;\nuse gauge_engine::*;\nfn f() { world::env::make(); }",
                ),
                // A name a module written out in the file brings in for itself.
                (
                    "probe.rs",
                    "mod inner { use gauge_engine::analysis as a; fn f() { a::qc::check(); } }",
                ),
            ],
        ));
        let (found, problems) = facts(&packages);
        assert_eq!(problems, Vec::<String>::new());
        assert_eq!(
            doors_of(&found, "gauge-qc"),
            // The facade and its own `analysis`, named in bringing them in; and the two
            // modules of other crates that the names lead to.
            [
                "gauge_engine",
                "gauge_engine::analysis",
                "gauge_solve::qc",
                "gauge_world::env"
            ]
        );
        assert!(found
            .modules
            .contains_key("crates/agent/gauge-qc/src/probe.rs::inner"));
    }

    #[test]
    fn a_binary_names_its_own_library_as_another_crate_does() {
        let mut packages = engine();
        packages.push(package(
            "apps/gauge",
            &[
                "[dependencies]",
                "gauge-engine = { path = \"../../crates/engine/gauge-engine\" }",
            ],
            &[
                ("lib.rs", "pub use gauge_engine::world;\npub mod args;"),
                ("args.rs", ""),
                // `gauge::world` is the library's, though `main.rs` has modules of its own.
                (
                    "main.rs",
                    "mod run;\nfn main() { gauge::world::env::make(); gauge::args::parse(); }",
                ),
                ("run.rs", "fn f() { gauge::world::sim_graph::bake(); }"),
            ],
        ));
        let (found, problems) = facts(&packages);
        assert_eq!(problems, Vec::<String>::new());
        assert_eq!(
            doors_of(&found, "apps/gauge"),
            ["gauge_world", "gauge_world::env", "gauge_world::sim_graph"]
        );
    }

    #[test]
    fn a_module_shown_again_under_another_name_is_open_and_is_the_door() {
        let mut packages = engine();
        packages[2].files.insert(
            "lib.rs".to_owned(),
            "pub mod env;\npub mod sim_graph;\nmod resample;\npub use resample as resampling;"
                .to_owned(),
        );
        packages.push(package(
            "crates/agent/gauge-qc",
            &[
                "[dependencies]",
                "gauge-world = { path = \"../../engine/gauge-world\" }",
            ],
            &[(
                "lib.rs",
                "fn f() { gauge_world::resampling::fit(); gauge_world::r#env::make(); }",
            )],
        ));
        let (found, problems) = facts(&packages);
        assert_eq!(problems, Vec::<String>::new());
        assert_eq!(
            doors_of(&found, "gauge-qc"),
            ["gauge_world::env", "gauge_world::resample"]
        );
        assert!(found.modules["crates/engine/gauge-world/src/resample.rs"].public);
    }

    #[test]
    fn an_edge_is_read_through_what_a_module_above_shows_and_no_further() {
        let (found, problems) = facts(&[package(
            "crates/engine/gauge-compose",
            &[],
            &[
                (
                    "lib.rs",
                    "mod takes;\nmod draw;\nmod projection;\npub use takes::Take;\n\
                     pub use projection::*;\npub fn own() {}",
                ),
                ("takes.rs", "pub struct Take;"),
                (
                    "projection.rs",
                    "mod spec;\npub use spec::Spec;\npub fn run() {}",
                ),
                ("projection/spec.rs", "pub struct Spec;"),
                (
                    "draw.rs",
                    "mod gpu;\nmod kernel;\nuse kernel::Kernel;\n\
                     fn f() { crate::Take::new(); crate::own(); crate::run(); \
                     crate::projection::Spec::new(); }",
                ),
                ("draw/gpu.rs", "fn f() { super::Kernel::new(); }"),
                ("draw/kernel.rs", "pub struct Kernel;"),
            ],
        )]);
        assert_eq!(problems, Vec::<String>::new());
        let edges: Vec<String> = found
            .edges
            .iter()
            .map(|(_, from, to)| format!("{from} -> {to}"))
            .collect();
        assert_eq!(
            edges,
            [
                // `crate::run`, among all the root takes from `projection`; and
                // `crate::projection::Spec`, which is `projection`'s whatever is inside it.
                "draw -> projection",
                // `crate::Take`, which the root shows from `takes`. `crate::own` is the root's.
                "draw -> takes",
                // `super::Kernel`, which `draw` brings in from `kernel`.
                "draw::gpu -> draw::kernel",
            ]
        );
    }

    #[test]
    fn a_build_script_is_a_module_with_doors_of_its_own() {
        let mut packages = engine();
        packages.push(package(
            "crates/engine/gauge-compose",
            &[
                "[build-dependencies]",
                "gauge-sim = { path = \"../../compute/gauge-sim\" }",
            ],
            &[
                ("lib.rs", ""),
                (
                    "build.rs",
                    "fn main() { gauge_sim::fluid::step(); }\ninclude!(\"shared.rs\");",
                ),
            ],
        ));
        let (found, problems) = facts(&packages);
        assert_eq!(problems, Vec::<String>::new());
        assert_eq!(doors_of(&found, "gauge-compose"), ["gauge_sim::fluid"]);
        assert!(found
            .modules
            .contains_key("crates/engine/gauge-compose/build.rs"));
        assert_eq!(
            found
                .wires
                .get(&("gauge-compose".to_owned(), "gauge-sim".to_owned())),
            Some(&false)
        );
    }

    #[test]
    fn what_the_lock_cannot_hold_keeps_the_facts_from_being_read() {
        let mut odd = package(
            "crates/agent/gauge-qc",
            &["[lib]", "path = \"../gauge-shots/src/lib.rs\""],
            &[(
                "lib.rs",
                "#![allow(clippy::all)]\n#[expect(dead_code, unused, reason = \"kept\")]\nfn f() {}",
            )],
        );
        odd.manifest = odd.manifest.replace(
            "workspace = true",
            "workspace = true\nclippy.todo = \"allow\"",
        );
        let (found, problems) = facts(&[odd]);
        assert_eq!(problems.len(), 4, "{problems:?}");
        assert!(problems[0].contains("builds `../gauge-shots/src/lib.rs`"));
        assert!(problems[1].contains("does not take the workspace's lints whole"));
        assert!(problems[2].contains("excuses `clippy::all`"));
        assert!(problems[3].contains("excuses `unused`"));
        // Each lint an attribute names is one excused.
        assert_eq!(found.excused["gauge-qc"], 3);
    }

    #[test]
    fn the_guards_are_the_workspaces_lints_and_what_clippy_refuses() {
        let found = guards(
            "[workspace.lints.rust]\nunsafe_code = \"deny\"\n\
             [workspace.lints.clippy]\ntodo = { level = \"warn\", priority = 1 }\n",
            "allow-unwrap-in-tests = true\nlimit = [1, 2]\n\
             disallowed-methods = [\n  \"std::fs::canonicalize\",\n  \
             { path = \"gauge_world::backend::register_sim_gpu_backend\", reason = \"one place\" },\n]\n",
        )
        .expect("both read");
        let found: Vec<String> = found
            .iter()
            .map(|(name, value)| format!("{name} {value}"))
            .collect();
        assert_eq!(
            found,
            [
                "clippy.toml::allow-unwrap-in-tests true",
                "clippy.toml::limit [1,2]",
                "clippy::todo warn",
                "disallowed-methods::gauge_world::backend::register_sim_gpu_backend on",
                "disallowed-methods::std::fs::canonicalize on",
                "rust::unsafe_code deny",
            ]
        );
        assert!(guards("[workspace", "").is_err());
    }

    #[test]
    fn a_module_says_whether_it_is_open_and_how_far_past_the_cap_it_is() {
        let long = "fn f() {}\n".repeat(CAP + 5);
        let tests = format!("{long}#[cfg(test)]\nmod tests {{\n{long}}}\n");
        let (found, problems) = facts(&[package(
            "crates/engine/gauge-world",
            &[],
            &[
                (
                    "lib.rs",
                    "pub mod long;\nmod tested;\n#[cfg(test)]\nmod checks;\nmod short;",
                ),
                ("long.rs", &long),
                ("tested.rs", &tests),
                ("checks.rs", &format!("mod more;\n{long}")),
                ("checks/more.rs", &long),
                ("short.rs", ""),
                ("orphan.rs", ""),
            ],
        )]);
        let at = |file: &str| found.modules[&format!("crates/engine/gauge-world/src/{file}")];
        assert_eq!(
            at("long.rs"),
            Module {
                public: true,
                lines: CAP + 5
            }
        );
        assert_eq!(
            at("tested.rs"),
            Module {
                public: false,
                lines: CAP + 5
            }
        );
        // A file of tests is as long as its tests need, and so is one inside it.
        assert_eq!(at("checks.rs"), Module::default());
        assert_eq!(at("checks/more.rs"), Module::default());
        assert_eq!(at("short.rs"), Module::default());
        assert_eq!(
            problems,
            ["crates/engine/gauge-world/src/orphan.rs is declared by no module (`mod x;`), so it is no part of gauge-world"]
        );
    }

    #[test]
    fn a_file_has_its_place_among_its_crates_modules() {
        let at = |file: &str| {
            let (root, module) = place(file);
            format!("{root}|{}", module.join("::"))
        };
        assert_eq!(at("lib.rs"), "|");
        assert_eq!(at("main.rs"), "|");
        assert_eq!(at("draw.rs"), "|draw");
        assert_eq!(at("draw/mod.rs"), "|draw");
        assert_eq!(at("draw/three_d/mesh.rs"), "|draw::three_d::mesh");
        assert_eq!(at("bin/gauge-engine.rs"), "bin/gauge-engine|");
        assert_eq!(at("bin/tool/main.rs"), "bin/tool|");
        assert_eq!(at("bin/tool/args.rs"), "bin/tool|args");
    }
}
