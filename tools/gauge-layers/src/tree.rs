//! The workspace as it is on disk: every crate that is a member of it, and of each one the
//! lock reads into (all but the editor's, which reach the engine through one door that
//! [`crate::editor_violations`] keeps), its manifest and its source.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::Path;
use toml::{Table, Value};

/// A crate, with what of it the lock reads.
#[derive(Debug, Clone)]
pub struct Package {
    /// What the lock calls it: its folder's name where it is `crates/<tier>/<name>`, and its
    /// folder from the repository's root anywhere else (`apps/gauge`, `tools/gauge-layers`).
    pub id: String,
    /// `core`, `compute`, `engine` or `agent` under `crates/`; `apps`; `tools`; `other`.
    pub tier: String,
    /// Its folder from the repository's root, with `/` between its parts.
    pub dir: String,
    pub manifest: String,
    /// Each `.rs` file under its `src`, by its path from there (with `/`), with its text.
    pub files: BTreeMap<String, String>,
    /// Its build script, by its path from the crate's folder, with its text.
    pub build: Option<(String, String)>,
}

/// The workspace.
#[derive(Debug, Clone, Default)]
pub struct Tree {
    /// Every crate that is a member, by its folder: those its manifest lists, and those a
    /// member names by a path inside the repository, which Cargo makes members too.
    pub members: BTreeSet<String>,
    /// The members the lock reads into, in the order of their ids.
    pub packages: Vec<Package>,
    /// The workspace's own manifest.
    pub manifest: String,
    /// `clippy.toml`, or nothing where there is none.
    pub clippy: String,
}

/// A crate another names by path in its manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dependency {
    /// The name code uses it by (`gauge_world`), when the manifest alone says it: the key it is
    /// under where that names another package (`package = "…"`).
    pub renamed: Option<String>,
    /// Its folder from the repository's root, or the path as written where it leads out of it.
    pub dir: String,
    /// Named for tests alone (`[dev-dependencies]`).
    pub dev: bool,
}

/// Whether the crate in `dir` is the editor's.
fn is_editor(dir: &str) -> bool {
    dir == "apps/gauge-editor" || dir.starts_with("apps/gauge-editor/")
}

/// What the lock calls the crate in `dir`, and its tier.
fn called(dir: &str) -> (String, String) {
    match dir.split('/').collect::<Vec<_>>()[..] {
        ["crates", tier @ ("core" | "compute" | "engine" | "agent"), name] => {
            (name.to_owned(), tier.to_owned())
        }
        ["apps", ..] => (dir.to_owned(), "apps".to_owned()),
        ["tools", ..] => (dir.to_owned(), "tools".to_owned()),
        _ => (dir.to_owned(), "other".to_owned()),
    }
}

/// Whether `name` is what `pattern` asks for, where `*` stands for any run of characters.
fn fits(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == name,
        Some((before, after)) => {
            name.len() >= before.len()
                && name.starts_with(before)
                && (0..=name.len() - before.len())
                    .any(|skip| fits(after, &name[before.len() + skip..]))
        }
    }
}

/// The folders under `root` that `pattern` asks for (`apps/gauge-editor/crates/*`), each with
/// `/` between its parts.
fn folders(root: &Path, pattern: &str) -> io::Result<Vec<String>> {
    let mut found = vec![String::new()];
    for part in pattern
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
    {
        let mut next = Vec::new();
        for at in found {
            let join = |name: &str| {
                if at.is_empty() {
                    name.to_owned()
                } else {
                    format!("{at}/{name}")
                }
            };
            if !part.contains('*') {
                next.push(join(part));
                continue;
            }
            let Ok(entries) = fs::read_dir(root.join(&at)) else {
                continue;
            };
            for entry in entries {
                let entry = entry?;
                let name = entry.file_name().to_string_lossy().into_owned();
                if entry.file_type()?.is_dir() && fits(part, &name) {
                    next.push(join(&name));
                }
            }
        }
        found = next;
    }
    found.retain(|dir| root.join(dir).join("Cargo.toml").is_file());
    Ok(found)
}

/// The workspace at `root`.
pub fn load(root: &Path) -> io::Result<Tree> {
    let manifest = fs::read_to_string(root.join("Cargo.toml"))?;
    let listed: Vec<String> = manifest
        .parse::<Table>()
        .ok()
        .as_ref()
        .and_then(|manifest| manifest.get("workspace"))
        .and_then(|workspace| workspace.get("members"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    let mut members = BTreeSet::new();
    let mut waiting = Vec::new();
    for pattern in &listed {
        for dir in folders(root, pattern)? {
            if members.insert(dir.clone()) {
                waiting.push(dir);
            }
        }
    }
    // A crate a member names by a path inside the repository is a member too.
    while let Some(dir) = waiting.pop() {
        let text = fs::read_to_string(root.join(&dir).join("Cargo.toml"))?;
        for named in dependencies(&dir, &text).unwrap_or_default() {
            let inside = !named.dir.starts_with("..") && !Path::new(&named.dir).has_root();
            if inside
                && root.join(&named.dir).join("Cargo.toml").is_file()
                && members.insert(named.dir.clone())
            {
                waiting.push(named.dir);
            }
        }
    }
    let mut packages = Vec::new();
    for dir in members.iter().filter(|dir| !is_editor(dir)) {
        packages.push(read(root, dir)?);
    }
    packages.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(Tree {
        members,
        packages,
        manifest,
        clippy: fs::read_to_string(root.join("clippy.toml")).unwrap_or_default(),
    })
}

fn read(root: &Path, dir: &str) -> io::Result<Package> {
    let at = root.join(dir);
    let manifest = fs::read_to_string(at.join("Cargo.toml"))?;
    let mut files = BTreeMap::new();
    let src = at.join("src");
    if src.is_dir() {
        sources(&src, "", &mut files)?;
    }
    // The build script the manifest names, or `build.rs` where it names none.
    let named = manifest
        .parse::<Table>()
        .ok()
        .as_ref()
        .and_then(|manifest| manifest.get("package"))
        .and_then(|package| package.get("build"))
        .cloned();
    let script = match named {
        Some(Value::String(path)) => Some(path),
        Some(_) => None,
        None => Some("build.rs".to_owned()),
    };
    let build = match script {
        Some(path) if at.join(&path).is_file() => {
            let text = fs::read_to_string(at.join(&path))?;
            Some((path.replace('\\', "/"), text))
        }
        _ => None,
    };
    let (id, tier) = called(dir);
    Ok(Package {
        id,
        tier,
        dir: dir.to_owned(),
        manifest,
        files,
        build,
    })
}

fn sources(at: &Path, under: &str, found: &mut BTreeMap<String, String>) -> io::Result<()> {
    for entry in fs::read_dir(at)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = if under.is_empty() {
            name.clone()
        } else {
            format!("{under}/{name}")
        };
        if entry.file_type()?.is_dir() {
            sources(&entry.path(), &path, found)?;
        } else if name.ends_with(".rs") {
            found.insert(path, fs::read_to_string(entry.path())?);
        }
    }
    Ok(())
}

/// The crates the manifest of the crate in `dir` names by path, each once: for the build where
/// any table but `[dev-dependencies]` names it.
pub fn dependencies(dir: &str, manifest: &str) -> Result<Vec<Dependency>, toml::de::Error> {
    let manifest: Table = manifest.parse()?;
    let for_one_target = manifest
        .get("target")
        .and_then(Value::as_table)
        .into_iter()
        .flat_map(|targets| targets.values().filter_map(Value::as_table));
    let mut found: Vec<Dependency> = Vec::new();
    for table in std::iter::once(&manifest).chain(for_one_target) {
        for (kind, dev) in [
            ("dependencies", false),
            ("build-dependencies", false),
            ("build_dependencies", false),
            ("dev-dependencies", true),
            ("dev_dependencies", true),
        ] {
            let named = table.get(kind).and_then(Value::as_table);
            for (key, dependency) in named.into_iter().flatten() {
                let Some(path) = dependency.get("path").and_then(Value::as_str) else {
                    continue;
                };
                let to = follow(dir, path).unwrap_or_else(|| path.to_owned());
                let renamed = dependency
                    .get("package")
                    .is_some()
                    .then(|| key.replace('-', "_"));
                match found.iter_mut().find(|other| other.dir == to) {
                    Some(other) => {
                        other.dev &= dev;
                        if other.renamed.is_none() {
                            other.renamed = renamed;
                        }
                    }
                    None => found.push(Dependency {
                        renamed,
                        dir: to,
                        dev,
                    }),
                }
            }
        }
    }
    found.sort_by(|a, b| a.dir.cmp(&b.dir));
    Ok(found)
}

impl Package {
    /// The name code uses this crate's library by: its `[lib]`'s name, or its package's with
    /// `_` for `-`.
    pub fn lib(&self) -> String {
        let manifest: Table = self.manifest.parse().unwrap_or_default();
        let named = |table: &str| {
            manifest
                .get(table)
                .and_then(|table| table.get("name"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        };
        named("lib")
            .or_else(|| named("package"))
            .unwrap_or_else(|| self.id.rsplit('/').next().unwrap_or_default().to_owned())
            .replace('-', "_")
    }

    /// The crates its manifest names by path ([`dependencies`]).
    pub fn dependencies(&self) -> Result<Vec<Dependency>, toml::de::Error> {
        dependencies(&self.dir, &self.manifest)
    }

    /// What in its manifest keeps the lock from holding it: a library or a binary built from
    /// a file outside `src`, lints set for this crate alone.
    pub fn unheld(&self) -> Vec<String> {
        let manifest: Table = self.manifest.parse().unwrap_or_default();
        let mut found = Vec::new();
        let lib = manifest.get("lib").into_iter();
        let bins = manifest.get("bin").and_then(Value::as_array);
        for target in lib.chain(bins.into_iter().flatten()) {
            if let Some(path) = target.get("path").and_then(Value::as_str)
                && !follow(&self.dir, path).is_some_and(|to| {
                    to.starts_with(&format!("{}/src/", self.dir)) && to.ends_with(".rs")
                })
            {
                found.push(format!(
                    "{}'s manifest builds `{path}`: a library and a binary are built from \
                     the crate's `src`, which is where the lock reads its code",
                    self.id
                ));
            }
        }
        let shared = Value::Table(Table::from_iter([(
            "workspace".to_owned(),
            Value::Boolean(true),
        )]));
        if manifest.get("lints") != Some(&shared) {
            found.push(format!(
                "{}'s manifest does not take the workspace's lints whole (`[lints] workspace \
                 = true` and nothing more): a lint is turned down for every crate or for none",
                self.id
            ));
        }
        found
    }
}

/// Where `path` leads from the folder `from`, by its parts alone, or `None` where it has a
/// root or leaves the repository.
pub fn follow(from: &str, path: &str) -> Option<String> {
    if Path::new(path).has_root() {
        return None;
    }
    let mut at: Vec<&str> = from.split('/').collect();
    for part in path.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => {
                at.pop()?;
            }
            part => at.push(part),
        }
    }
    Some(at.join("/"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn package(dir: &str, manifest: &str) -> Package {
        Package {
            id: dir.rsplit('/').next().unwrap_or_default().to_owned(),
            tier: "engine".to_owned(),
            dir: dir.to_owned(),
            manifest: manifest.to_owned(),
            files: BTreeMap::new(),
            build: None,
        }
    }

    #[test]
    fn every_crate_of_the_workspace_is_a_member_wherever_it_is() {
        let root = std::env::temp_dir().join(format!("gauge-layers-tree-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let write = |path: &str, text: &str| {
            let at = root.join(path);
            fs::create_dir_all(at.parent().expect("a file is in a folder")).expect("it is made");
            fs::write(at, text).expect("it is written");
        };
        write(
            "Cargo.toml",
            "[workspace]\nmembers = [\"crates/core/gauge-model\", \"apps/gauge-editor/crates/*\", \"tools/gauge-layers\"]\n",
        );
        write("clippy.toml", "disallowed-methods = []\n");
        write(
            "crates/core/gauge-model/Cargo.toml",
            "[package]\nname = \"gauge-model\"\n[dependencies]\ngauge-cache = { path = \"cache\" }\n",
        );
        write("crates/core/gauge-model/src/lib.rs", "mod time;");
        write("crates/core/gauge-model/src/time.rs", "");
        write("crates/core/gauge-model/build.rs", "fn main() {}");
        // Named by a member's path, so a member, though the workspace does not list it.
        write(
            "crates/core/gauge-model/cache/Cargo.toml",
            "[package]\nname = \"gauge-cache\"\n",
        );
        write("crates/core/gauge-model/cache/src/lib.rs", "");
        write(
            "apps/gauge-editor/crates/editor_ui/Cargo.toml",
            "[package]\nname = \"editor_ui\"\n",
        );
        write("apps/gauge-editor/crates/notes/readme.md", "no crate");
        write(
            "tools/gauge-layers/Cargo.toml",
            "[package]\nname = \"gauge-layers\"\nbuild = false\n",
        );
        write("tools/gauge-layers/build.rs", "fn main() {}");
        let tree = load(&root).expect("the tree reads");
        fs::remove_dir_all(&root).expect("it is cleared away");

        assert_eq!(
            tree.members.iter().map(String::as_str).collect::<Vec<_>>(),
            [
                "apps/gauge-editor/crates/editor_ui",
                "crates/core/gauge-model",
                "crates/core/gauge-model/cache",
                "tools/gauge-layers",
            ]
        );
        assert_eq!(tree.clippy, "disallowed-methods = []\n");
        let read: Vec<(&str, &str, Vec<&str>, Option<&str>)> = tree
            .packages
            .iter()
            .map(|package| {
                (
                    package.id.as_str(),
                    package.tier.as_str(),
                    package.files.keys().map(String::as_str).collect(),
                    package.build.as_ref().map(|(path, _)| path.as_str()),
                )
            })
            .collect();
        // All but the editor's: each with its source, and its build script where it has one.
        assert_eq!(
            read,
            [
                (
                    "crates/core/gauge-model/cache",
                    "other",
                    vec!["lib.rs"],
                    None
                ),
                (
                    "gauge-model",
                    "core",
                    vec!["lib.rs", "time.rs"],
                    Some("build.rs")
                ),
                ("tools/gauge-layers", "tools", vec![], None),
            ]
        );
    }

    #[test]
    fn a_manifest_that_builds_from_elsewhere_or_sets_its_own_lints_is_not_held() {
        let held = package(
            "crates/engine/gauge-engine",
            "[lib]\nname = \"gauge_engine\"\npath = \"src/lib.rs\"\n\
             [[bin]]\nname = \"gauge-engine\"\npath = \"src/bin/gauge-engine.rs\"\n\
             [lints]\nworkspace = true\n",
        );
        assert_eq!(held.unheld(), Vec::<String>::new());
        let loose = package(
            "crates/agent/gauge-tools",
            "[[bin]]\nname = \"x\"\npath = \"tools/x.rs\"\n[lib]\npath = \"../gauge-qc/src/lib.rs\"\n\
             [lints.clippy]\nunwrap_used = \"allow\"\n",
        );
        let said = loose.unheld();
        assert_eq!(said.len(), 3, "{said:?}");
        assert!(said[0].contains("builds `../gauge-qc/src/lib.rs`"));
        assert!(said[1].contains("builds `tools/x.rs`"));
        assert!(said[2].contains("does not take the workspace's lints whole"));
    }

    #[test]
    fn a_library_is_used_by_the_name_its_manifest_gives_it() {
        let plain = package(
            "crates/engine/gauge-world",
            "[package]\nname = \"gauge-world\"\n",
        );
        assert_eq!(plain.lib(), "gauge_world");
        let named = package(
            "crates/agent/gauge-mcp-server",
            "[package]\nname = \"gauge-mcp-server\"\n[lib]\nname = \"gauge_mcp\"\n",
        );
        assert_eq!(named.lib(), "gauge_mcp");
        let app = package("apps/gauge", "[package]\nname = \"gauge-cli\"\n");
        assert_eq!(app.lib(), "gauge_cli");
    }

    #[test]
    fn dependencies_are_found_once_each_with_what_they_are_for() {
        let package = package(
            "crates/engine/gauge-solve",
            r#"
            [dependencies]
            serde = "1"
            gauge-compose = { path = "../gauge-compose" }
            gauge-mcp = { package = "gauge-mcp-server", path = "../../agent/gauge-mcp-server" }
            [dev-dependencies]
            gauge-compose = { path = "../gauge-compose" }
            gauge-lang = { path = "../../core/gauge-lang" }
            [target.'cfg(unix)'.build-dependencies]
            gauge-lang = { path = "./../../core/gauge-lang/" }
            [target.'cfg(windows)'.dev-dependencies]
            gauge-text = { path = "../../core/gauge-text" }
            away = { path = "../../../../away" }
            "#,
        );
        let found: Vec<(String, Option<String>, bool)> = package
            .dependencies()
            .expect("the manifest reads")
            .into_iter()
            .map(|dependency| (dependency.dir, dependency.renamed, dependency.dev))
            .collect();
        assert_eq!(
            found,
            [
                ("../../../../away".to_owned(), None, true),
                (
                    "crates/agent/gauge-mcp-server".to_owned(),
                    Some("gauge_mcp".to_owned()),
                    false
                ),
                ("crates/core/gauge-lang".to_owned(), None, false),
                ("crates/core/gauge-text".to_owned(), None, true),
                ("crates/engine/gauge-compose".to_owned(), None, false),
            ]
        );
    }
}
