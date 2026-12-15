//! The crates the architecture lock is about, as they are on disk: every crate under `crates/`
//! and the thin apps ([`crate::THIN_APPS`]). The editor is not among them: it reaches the
//! engine through one door, which [`crate::editor_violations`] keeps.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;
use toml::{Table, Value};

/// A crate, with what of it the lock reads.
#[derive(Debug, Clone)]
pub struct Package {
    /// What the lock calls it: its folder's name under `crates/`, or `apps/<folder>`.
    pub id: String,
    /// `core`, `compute`, `engine`, `agent` or `apps`.
    pub tier: String,
    /// Its folder from the repository's root, with `/` between its parts.
    pub dir: String,
    pub manifest: String,
    /// Each `.rs` file under its `src`, by its path from there (with `/`), with its text.
    pub files: BTreeMap<String, String>,
}

/// A crate another names by path in its manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dependency {
    /// The name code uses it by (`kerf_world`), when the manifest alone says it: the key it is
    /// under where that names another package (`package = "…"`).
    pub renamed: Option<String>,
    /// Its folder from the repository's root, or the path as written where it leads out of it.
    pub dir: String,
    /// Named for tests alone (`[dev-dependencies]`).
    pub dev: bool,
}

/// Every crate the lock is about, in the order of their ids.
pub fn load(root: &Path) -> io::Result<Vec<Package>> {
    let mut found = Vec::new();
    for tier in fs::read_dir(root.join("crates"))? {
        let tier = tier?;
        if !tier.file_type()?.is_dir() {
            continue;
        }
        let tier_name = tier.file_name().to_string_lossy().into_owned();
        for package in fs::read_dir(tier.path())? {
            let package = package?;
            let name = package.file_name().to_string_lossy().into_owned();
            if let Some(read) = read(
                &package.path(),
                name.clone(),
                tier_name.clone(),
                format!("crates/{tier_name}/{name}"),
            )? {
                found.push(read);
            }
        }
    }
    for app in crate::THIN_APPS {
        let dir = format!("apps/{app}");
        if let Some(read) = read(&root.join(&dir), dir.clone(), "apps".to_owned(), dir)? {
            found.push(read);
        }
    }
    found.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(found)
}

fn read(at: &Path, id: String, tier: String, dir: String) -> io::Result<Option<Package>> {
    let manifest = at.join("Cargo.toml");
    if !manifest.is_file() {
        return Ok(None);
    }
    let mut files = BTreeMap::new();
    let src = at.join("src");
    if src.is_dir() {
        sources(&src, "", &mut files)?;
    }
    Ok(Some(Package {
        id,
        tier,
        dir,
        manifest: fs::read_to_string(manifest)?,
        files,
    }))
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

    /// The crates its manifest names by path, each once: for the build where any table but
    /// `[dev-dependencies]` names it.
    pub fn dependencies(&self) -> Result<Vec<Dependency>, toml::de::Error> {
        let manifest: Table = self.manifest.parse()?;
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
                    let dir = follow(&self.dir, path).unwrap_or_else(|| path.to_owned());
                    let renamed = dependency
                        .get("package")
                        .is_some()
                        .then(|| key.replace('-', "_"));
                    match found.iter_mut().find(|other| other.dir == dir) {
                        Some(other) => {
                            other.dev &= dev;
                            if other.renamed.is_none() {
                                other.renamed = renamed;
                            }
                        }
                        None => found.push(Dependency { renamed, dir, dev }),
                    }
                }
            }
        }
        found.sort_by(|a, b| a.dir.cmp(&b.dir));
        Ok(found)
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
        }
    }

    #[test]
    fn a_library_is_used_by_the_name_its_manifest_gives_it() {
        let plain = package(
            "crates/engine/kerf-world",
            "[package]\nname = \"kerf-world\"\n",
        );
        assert_eq!(plain.lib(), "kerf_world");
        let named = package(
            "crates/agent/kerf-mcp-server",
            "[package]\nname = \"kerf-mcp-server\"\n[lib]\nname = \"kerf_mcp\"\n",
        );
        assert_eq!(named.lib(), "kerf_mcp");
        let app = package("apps/kerf", "[package]\nname = \"kerf-cli\"\n");
        assert_eq!(app.lib(), "kerf_cli");
    }

    #[test]
    fn dependencies_are_found_once_each_with_what_they_are_for() {
        let package = package(
            "crates/engine/kerf-solve",
            r#"
            [dependencies]
            serde = "1"
            kerf-compose = { path = "../kerf-compose" }
            kerf-mcp = { package = "kerf-mcp-server", path = "../../agent/kerf-mcp-server" }
            [dev-dependencies]
            kerf-compose = { path = "../kerf-compose" }
            kerf-lang = { path = "../../core/kerf-lang" }
            [target.'cfg(unix)'.build-dependencies]
            kerf-lang = { path = "./../../core/kerf-lang/" }
            [target.'cfg(windows)'.dev-dependencies]
            kerf-text = { path = "../../core/kerf-text" }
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
                    "crates/agent/kerf-mcp-server".to_owned(),
                    Some("kerf_mcp".to_owned()),
                    false
                ),
                ("crates/core/kerf-lang".to_owned(), None, false),
                ("crates/core/kerf-text".to_owned(), None, true),
                ("crates/engine/kerf-compose".to_owned(), None, false),
            ]
        );
    }
}
