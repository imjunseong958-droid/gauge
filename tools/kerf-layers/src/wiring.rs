//! What the tree is made of and how it is wired, as [`Facts`]: the things the architecture lock
//! holds the tree to.
//!
//! - a **wire** is a crate naming another in its manifest;
//! - a **module** is a source file, with whether it is declared `pub` and, past [`CAP`], how
//!   long it is;
//! - a **door** is a crate's code naming a module of another crate, read through whatever
//!   shows that module again (`kerf_engine::world::env` is a door into `kerf_world::env`);
//! - an **edge** is a module of an engine crate naming one beside it;
//! - **excused** is how many lints a crate's code excuses.

use crate::source::{scan, Named, Scanned};
use crate::tree::Package;
use std::collections::{BTreeMap, BTreeSet};

/// The length past which a file is held to the length it has: no new file is longer, and a
/// longer one does not grow. Lines of test modules are not counted.
pub const CAP: usize = 800;

/// A source file, as the lock holds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Module {
    /// Declared `pub mod`: other crates may name it.
    pub public: bool,
    /// Its length where that is past [`CAP`].
    pub over: Option<usize>,
}

/// Everything the lock holds.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Facts {
    /// `(from, to)`, with whether `from` names `to` for its tests alone.
    pub wires: BTreeMap<(String, String), bool>,
    /// By path from the repository's root.
    pub modules: BTreeMap<String, Module>,
    /// `(crate, module of another crate)`.
    pub doors: BTreeSet<(String, String)>,
    /// `(crate, from, to)`.
    pub edges: BTreeSet<(String, String, String)>,
    /// By crate, where it is more than none.
    pub excused: BTreeMap<String, usize>,
}

/// Whether doors into a crate of `tier` are held: those into `core` are not, its crates being
/// what every other is written in.
fn has_doors(tier: &str) -> bool {
    matches!(tier, "compute" | "engine" | "agent")
}

/// Where a file's modules are found: beside `lib.rs` and `main.rs`, or with a binary of its
/// own under `src/bin`.
type Root = String;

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
    /// In this crate: the module, and the names left.
    Here(Vec<String>, usize),
    /// In another: its index, and the names left.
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
        Some(name) if name == krate.lib => Start::Here(Vec::new(), 1),
        Some(name) => match krate.names.get(name) {
            Some(other) => Start::There(*other, 1),
            // A `use` may start from a module or a name of the module it is in.
            None if relative => Start::Here(module.to_vec(), 0),
            None => Start::Unknown,
        },
        None => Start::Unknown,
    }
}

/// A place among the crates' modules: a crate, where in it modules are found from, and a
/// module.
#[derive(Clone)]
struct At<'a> {
    krate: usize,
    root: &'a str,
    module: Vec<String>,
}

/// The module `names` leads to from `from`, read through what the modules on the way bring in
/// from other crates (`kerf_engine::world::env` is `kerf_world::env`). With it, whether every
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
    // A name the module brings in: followed where it leads into another crate.
    for shown in shown
        .clone()
        .filter(|shown| shown.name.as_ref() == Some(name))
    {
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
    }
    // All another crate's module holds, brought in (`pub use other::*`).
    for shown in shown.filter(|shown| shown.all) {
        if let Some((other, mut module, true)) = leads_out(crates, &here, &shown.path, viewer, fuel)
        {
            module.push(name.clone());
            if crates[other].file("", &module).is_some() {
                module.pop();
                let from = At {
                    krate: other,
                    root: "",
                    module,
                };
                return resolve(crates, from, rest, viewer, fuel - 1);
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
            if let Start::Here(start, skip) = start(krate, &from, &used.path.names, true) {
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
            if let Start::Here(start, skip) = start(krate, from, &used.path.names, true) {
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

/// How many times a path is followed through what brings it in before it is left where it is.
const FUEL: u8 = 8;

/// A module's name in an edge: its first two names.
fn short(module: &[String]) -> String {
    module[..module.len().min(2)].join("::")
}

/// The facts of `packages`, and what kept a fact from being read: a file that is not Rust, a
/// manifest that does not read, a file no module declares.
pub fn facts(packages: &[Package]) -> (Facts, Vec<String>) {
    let mut found = Facts::default();
    let mut problems = Vec::new();
    let by_dir: BTreeMap<&str, usize> = packages
        .iter()
        .enumerate()
        .map(|(at, package)| (package.dir.as_str(), at))
        .collect();
    let libs: Vec<String> = packages.iter().map(Package::lib).collect();

    let mut crates: Vec<Crate<'_>> = Vec::new();
    for (at, package) in packages.iter().enumerate() {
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
        // A module may be named with nothing before it, its own crate's or one a `use`
        // brought in (`use kerf_engine::world;` and then `world::env`): by any name that could
        // be a module's.
        let watched = |first: &str| {
            first.starts_with(|c: char| c.is_ascii_lowercase() || c == '_')
                && !matches!(first, "std" | "core" | "alloc")
        };
        let mut files = Vec::new();
        let mut places = BTreeMap::new();
        for (file, text) in &package.files {
            let path = format!("{}/src/{file}", package.dir);
            let scanned = match scan(text, &watched) {
                Ok(scanned) => scanned,
                Err(error) => {
                    problems.push(format!("{path} does not read as Rust: {error}"));
                    Scanned::default()
                }
            };
            for taken in &scanned.elsewhere {
                problems.push(format!(
                    "{path} takes code from another file with {taken}: the lock reads a module \
                     from the file its name leads to, and nothing a file takes in from elsewhere"
                ));
            }
            let (root, module) = place(file);
            // `lib.rs` and `main.rs` are both the root: the library's, read first, is the one
            // another crate's path goes through.
            places
                .entry((root.clone(), module.clone()))
                .or_insert(files.len());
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
            let lines = if file.test { 0 } else { file.scanned.lines };
            found.modules.insert(
                file.path.clone(),
                Module {
                    public: file.public,
                    over: (lines > CAP).then_some(lines),
                },
            );
            if file.test {
                continue;
            }
            let engine = krate.package.tier == "engine";
            let scope = in_scope(krate, file);
            for path in &file.scanned.named {
                let mut module = file.module.clone();
                module.extend(path.within.iter().cloned());
                let top = path.within.is_empty();
                let begun = match start(krate, &module, &path.names, false) {
                    Start::Unknown if engine && top => beside(krate, file, &scope, &path.names),
                    begun => begun,
                };
                let here = |module: &[String]| At {
                    krate: at,
                    root: &file.root,
                    module: module.to_vec(),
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
                    Start::Here(from, skip) => {
                        Some(resolve(&crates, here(from), &path.names[*skip..], at, FUEL))
                    }
                    // A first name that is neither: one a `use` in scope brought in.
                    Start::Unknown if top => scope
                        .iter()
                        .map(|from| resolve(&crates, here(from), &path.names, at, FUEL))
                        .find(|led| led.0 != at),
                    Start::Unknown => None,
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
                    // Read among the modules the file itself is among.
                    let (to, _) = krate.deepest(&file.root, &from, &path.names[skip..]);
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
            manifest: format!("[package]\nname = \"{name}\"\n{depends}"),
            files: files
                .iter()
                .map(|(path, text)| ((*path).to_owned(), (*text).to_owned()))
                .collect(),
        }
    }

    fn engine() -> Vec<Package> {
        vec![
            package(
                "crates/core/kerf-model",
                &[],
                &[("lib.rs", "pub mod time;"), ("time.rs", "")],
            ),
            package(
                "crates/compute/kerf-sim",
                &[
                    "[dependencies]",
                    "kerf-model = { path = \"../../core/kerf-model\" }",
                ],
                &[
                    ("lib.rs", "pub mod fluid;\nmod cache;"),
                    ("fluid.rs", ""),
                    ("cache.rs", ""),
                ],
            ),
            package(
                "crates/engine/kerf-world",
                &[
                    "[dependencies]",
                    "kerf-sim = { path = \"../../compute/kerf-sim\" }",
                ],
                &[
                    ("lib.rs", "pub mod env;\npub mod sim_graph;\nmod resample;"),
                    (
                        "env.rs",
                        "use crate::sim_graph::Spec;\nfn f() { kerf_sim::fluid::step(); }",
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
                "crates/engine/kerf-solve",
                &[
                    "[dependencies]",
                    "kerf-world = { path = \"../kerf-world\" }",
                ],
                &[
                    ("lib.rs", "pub mod loudness;\npub mod qc;"),
                    ("loudness.rs", ""),
                    ("qc.rs", ""),
                ],
            ),
            package(
                "crates/engine/kerf-engine",
                &[
                    "[dependencies]",
                    "kerf-world = { path = \"../kerf-world\" }",
                    "kerf-solve = { path = \"../kerf-solve\" }",
                ],
                &[
                    (
                        "lib.rs",
                        "pub use kerf_world as world;\npub mod analysis;\n\
                         pub use analysis::loudness::measure;\npub fn init() {}",
                    ),
                    ("analysis.rs", "pub use kerf_solve::{loudness, qc};"),
                ],
            ),
        ]
    }

    #[test]
    fn a_door_is_the_module_reached_whatever_shows_it_again() {
        let mut packages = engine();
        packages.push(package(
            "crates/agent/kerf-tools",
            &[
                "[dependencies]",
                "kerf-engine = { path = \"../../engine/kerf-engine\" }",
                "kerf-model = { path = \"../../core/kerf-model\" }",
                "[dev-dependencies]",
                "kerf-sim = { path = \"../../compute/kerf-sim\" }",
            ],
            &[(
                "lib.rs",
                "use kerf_engine::world::env::SimEnv;\nuse kerf_engine::analysis::qc::check;\n\
                 use kerf_model::time::Time;\n\
                 fn f() { kerf_engine::measure(); kerf_engine::init(); kerf_engine::world::root(); }\n\
                 #[cfg(test)]\nmod tests { fn g() { kerf_sim::fluid::step(); } }",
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
                "kerf-engine -> kerf_solve::loudness",
                "kerf-engine -> kerf_solve::qc",
                "kerf-engine -> kerf_world",
                // The facade's own item, and a whole crate it shows again.
                "kerf-tools -> kerf_engine",
                // Through `analysis`, which shows kerf-solve's modules; `measure` is found
                // there too, though the facade's root shows it.
                "kerf-tools -> kerf_solve::loudness",
                "kerf-tools -> kerf_solve::qc",
                "kerf-tools -> kerf_world",
                "kerf-tools -> kerf_world::env",
                // Its own doors; none into `core`, and none from a test.
                "kerf-world -> kerf_sim::fluid",
            ]
        );
        assert_eq!(
            found
                .wires
                .get(&("kerf-tools".to_owned(), "kerf-sim".to_owned())),
            Some(&true),
            "named for tests alone"
        );
        assert_eq!(
            found
                .wires
                .get(&("kerf-tools".to_owned(), "kerf-engine".to_owned())),
            Some(&false)
        );
    }

    #[test]
    fn a_door_is_found_through_a_name_a_use_brought_in() {
        let mut packages = engine();
        packages.push(package(
            "crates/agent/kerf-qc",
            &[
                "[dependencies]",
                "kerf-engine = { path = \"../../engine/kerf-engine\" }",
                "kerf-sim = { path = \"../../compute/kerf-sim\" }",
            ],
            &[
                (
                    "lib.rs",
                    "mod probe;\nuse kerf_sim as sim;\npub(crate) use kerf_engine::world as w;",
                ),
                (
                    "probe.rs",
                    "use super::*;\nuse kerf_engine::world;\nuse std::fmt;\n\
                     fn f() { world::sim_graph::bake(); sim::fluid::step(); crate::w::env::make(); \
                     fmt::format(); }",
                ),
            ],
        ));
        // What kerf-qc brought in for itself is no way in for another crate.
        packages.push(package(
            "crates/agent/kerf-shots",
            &["[dependencies]", "kerf-qc = { path = \"../kerf-qc\" }"],
            &[(
                "lib.rs",
                "fn f() { kerf_qc::sim::fluid::step(); kerf_qc::w::env::make(); }",
            )],
        ));
        let (found, problems) = facts(&packages);
        assert_eq!(problems, Vec::<String>::new());
        let doors: Vec<String> = found
            .doors
            .iter()
            .filter(|(from, _)| matches!(from.as_str(), "kerf-qc" | "kerf-shots"))
            .map(|(from, to)| format!("{from} -> {to}"))
            .collect();
        assert_eq!(
            doors,
            [
                "kerf-qc -> kerf_sim",
                "kerf-qc -> kerf_sim::fluid",
                "kerf-qc -> kerf_world",
                "kerf-qc -> kerf_world::env",
                "kerf-qc -> kerf_world::sim_graph",
                "kerf-shots -> kerf_qc",
            ]
        );
    }

    #[test]
    fn code_a_file_takes_from_elsewhere_keeps_the_facts_from_being_read() {
        let (_, problems) = facts(&[package(
            "crates/agent/kerf-qc",
            &[],
            &[(
                "lib.rs",
                "#[path = \"../../../compute/kerf-sim/src/fluid.rs\"]\nmod fluid;",
            )],
        )]);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].starts_with(
            "crates/agent/kerf-qc/src/lib.rs takes code from another file with #[path = "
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
                // `resample`'s tests name; and none in kerf-sim, which is no engine crate.
                "kerf-world env -> sim_graph",
                "kerf-world sim_graph -> resample",
                "kerf-world sim_graph::bake -> env",
            ]
        );
    }

    #[test]
    fn an_edge_is_found_where_a_module_is_named_with_nothing_before_it() {
        let (found, problems) = facts(&[package(
            "crates/engine/kerf-compose",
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

    #[test]
    fn a_module_says_whether_it_is_open_and_how_far_past_the_cap_it_is() {
        let long = "fn f() {}\n".repeat(CAP + 5);
        let tests = format!("{long}#[cfg(test)]\nmod tests {{\n{long}}}\n");
        let (found, problems) = facts(&[package(
            "crates/engine/kerf-world",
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
        let at = |file: &str| found.modules[&format!("crates/engine/kerf-world/src/{file}")];
        assert_eq!(
            at("long.rs"),
            Module {
                public: true,
                over: Some(CAP + 5)
            }
        );
        assert_eq!(
            at("tested.rs"),
            Module {
                public: false,
                over: Some(CAP + 5)
            }
        );
        // A file of tests is as long as its tests need, and so is one inside it.
        assert_eq!(at("checks.rs"), Module::default());
        assert_eq!(at("checks/more.rs"), Module::default());
        assert_eq!(at("short.rs"), Module::default());
        assert_eq!(
            problems,
            ["crates/engine/kerf-world/src/orphan.rs is declared by no module (`mod x;`), so it is no part of kerf-world"]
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
        assert_eq!(at("bin/kerf-engine.rs"), "bin/kerf-engine|");
        assert_eq!(at("bin/tool/main.rs"), "bin/tool|");
        assert_eq!(at("bin/tool/args.rs"), "bin/tool|args");
    }
}
