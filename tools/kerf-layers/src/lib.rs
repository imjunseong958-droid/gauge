//! The rule that keeps Kerf's areas apart, read from where a crate lives:
//! `crates/<folder>/<crate>`.
//!
//! Four tiers live under `crates/`:
//! - `core` (layer 0): pure 4D spacetime primitives, model, DSL, geometry, color, interchange,
//!   collab, protocol, paths, secrets, sidecar, text, generation API, and schema-free `.kmdl`
//!   capsules (`kerf-kmdl`).
//! - `compute` (layer 1): low-level GPU/CPU/OpenCL kernels, rasterizer, draw, physics (`Base`),
//!   and isolated media domains (`motion`, `vfx`, `color`, `audio`) that may not depend on each
//!   other.
//! - `engine` (layer 2): leaf I/O/decode, pure 4D world, compositor, playback, render,
//!   recipe, 4D solvers, and engine facade, ordered in rows ([`ENGINE_ROWS`]).
//! - `agent` (layer 3): runtime, services, providers, QC, tools, MCP server library, and bridge,
//!   ordered in rows ([`AGENT_ROWS`]).
//!
//! Thin binary shells live under `apps/` (`kerf`, `kerfd`, `kerf-mcp`, `kerf-editor`).
//! The editor (`apps/kerf-editor` and its crates under `apps/kerf-editor/crates`), a member
//! of the unified workspace outside `crates/`, is held to one door ([`EDITOR_MAY_NAME`]):
//! the bridge. What it shows and what it asks for pass through `kerf-bridge`'s commands and
//! events, so the window could be written again, in this language or another, against those alone.

pub mod lock;
pub mod source;
pub mod tree;
pub mod wiring;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use toml::{Table, Value};

/// A folder's layer, or `None` for a folder this table does not know yet.
pub fn layer(folder: &str) -> Option<u8> {
    match folder {
        "core" => Some(0),
        "compute" => Some(1),
        "engine" => Some(2),
        "agent" => Some(3),
        _ => None,
    }
}

/// Whether a crate in `from` may depend on a crate in `to`.
pub fn allowed(from: &str, to: &str) -> bool {
    from == to || matches!((layer(from), layer(to)), (Some(f), Some(t)) if t < f)
}

/// The tier/domain slot of a crate inside `crates/compute/`.
///
/// Base crates provide shared primitives (`Base(0)` → `Base(1)` → `Base(2)`); domain crates may
/// depend on base crates and on lower-ranked crates within their own domain, never across peer
/// domains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeSlot {
    Base(u8),
    Domain { domain: &'static str, rank: u8 },
}

/// Every crate under `crates/compute/` mapped to its [`ComputeSlot`].
pub const COMPUTE_SLOTS: &[(&str, ComputeSlot)] = &[
    // Base tier 0: shared pixel buffer & raster primitives (pure CPU, no heavy deps).
    ("kerf-raster", ComputeSlot::Base(0)),
    // Base tier 1: independent compute foundations built on Base(0) (cannot depend on each other,
    // so `kerf-draw` stays isolated from `kerf-gpu-cl` and `kerf-kernel`).
    ("kerf-draw", ComputeSlot::Base(1)),
    ("kerf-kernel", ComputeSlot::Base(1)),
    ("kerf-gpu-cl", ComputeSlot::Base(1)),
    // Base tier 2: GPU runtime built on Base(0..=1).
    ("kerf-gpu", ComputeSlot::Base(2)),
    // Unified Exterior-GENERIC physics substrate (pure CPU, core-only deps): shared by
    // motion (`kerf-motion`, `kerf-geode`) and audio (`kerf-audio`) while keeping peer domains
    // mutually isolated and Base(1) siblings (`kerf-draw`, `kerf-kernel`, `kerf-gpu-cl`) isolated.
    ("kerf-sim", ComputeSlot::Base(1)),
    (
        "kerf-motion",
        ComputeSlot::Domain {
            domain: "motion",
            rank: 1,
        },
    ),
    (
        "kerf-geode",
        ComputeSlot::Domain {
            domain: "motion",
            rank: 1,
        },
    ),
    (
        "kerf-track",
        ComputeSlot::Domain {
            domain: "vfx",
            rank: 0,
        },
    ),
    (
        "kerf-scopes",
        ComputeSlot::Domain {
            domain: "color",
            rank: 0,
        },
    ),
    // Sound: the one mixer the compositor (audio-reactive pictures), playback, and a render all
    // hear a program through. It reads the model alone and needs nothing of pictures or GPUs.
    (
        "kerf-audio",
        ComputeSlot::Domain {
            domain: "audio",
            rank: 0,
        },
    ),
    // Tier-2 embedded optical residual oracle (GLINT 0003+ .kmdl + Zero-Copy WGPU): depends on
    // Base(2) `kerf-gpu` and core primitives while staying isolated from physics/vfx/audio domains.
    (
        "kerf-glint",
        ComputeSlot::Domain {
            domain: "optics",
            rank: 0,
        },
    ),
];

/// Look up a `crates/compute/` crate's [`ComputeSlot`].
pub fn compute_slot(name: &str) -> Option<ComputeSlot> {
    COMPUTE_SLOTS
        .iter()
        .find_map(|(k, slot)| (*k == name).then_some(*slot))
}

/// Whether `from` may depend on `to` inside `crates/compute/`.
pub fn compute_allowed(from: ComputeSlot, to: ComputeSlot) -> bool {
    match (from, to) {
        (ComputeSlot::Base(a), ComputeSlot::Base(b)) => b < a,
        (ComputeSlot::Domain { .. }, ComputeSlot::Base(_)) => true,
        (
            ComputeSlot::Domain {
                domain: d_from,
                rank: r_from,
            },
            ComputeSlot::Domain {
                domain: d_to,
                rank: r_to,
            },
        ) => d_from == d_to && r_to < r_from,
        (ComputeSlot::Base(_), ComputeSlot::Domain { .. }) => false,
    }
}

/// The crates of `engine`, in rows: one may depend on those in the rows before its own, and
/// on none in its row or after.
///
/// - Row 0: leaf I/O & codec crates (`kerf-media`, `kerf-decode`)
/// - Row 1: unified 4D world, procedural SOP/DOP physics, sensors, and arena (`kerf-world`)
/// - Row 2: unified spacetime compiler, GPU bridge, and 2D/3D/volume/audio compositor (`kerf-compose`)
/// - Row 3: render pipeline (`kerf-render`) and live playback (`kerf-playback`)
/// - Row 4: multi-step recipes (`kerf-recipe`) and 4D inverse solvers (`kerf-solve`)
/// - Row 5: thin engine facade (`kerf-engine`)
pub const ENGINE_ROWS: [&[&str]; 6] = [
    &["kerf-media", "kerf-decode"],
    &["kerf-world"],
    &["kerf-compose"],
    &["kerf-render", "kerf-playback"],
    &["kerf-recipe", "kerf-solve"],
    &["kerf-engine"],
];

/// The row of [`ENGINE_ROWS`] a crate is in.
pub fn engine_row(name: &str) -> Option<usize> {
    ENGINE_ROWS.iter().position(|row| row.contains(&name))
}

/// The crates of `agent`, in rows: one may depend on those in the rows before its own, and
/// on none in its row or after.
///
/// The daemon runtime and services come first and know none of the others, so that none of them
/// comes to need what is built on it. Next come the provider/QC/shot crates (`kerf-providers`,
/// `kerf-shots`, `kerf-qc`), then `kerf-tools` (which gathers tool implementations), then the
/// thin `kerf-mcp-server` library, and last the editor's bridge (`kerf-bridge`), which gathers
/// them all. Thin executable shells (`kerf`, `kerfd`, `kerf-mcp`) live under `apps/`.
pub const AGENT_ROWS: [&[&str]; 5] = [
    &["kerf-cloud", "kerf-generate", "kerf-runtime", "kerf-skills"],
    &["kerf-providers", "kerf-shots", "kerf-qc"],
    &["kerf-tools"],
    &["kerf-mcp-server"],
    &["kerf-bridge"],
];

/// The row of [`AGENT_ROWS`] a crate is in.
pub fn agent_row(name: &str) -> Option<usize> {
    AGENT_ROWS.iter().position(|row| row.contains(&name))
}

/// The paths a manifest names its dependencies by, as written: under `[dependencies]`,
/// `[dev-dependencies]` and `[build-dependencies]`, for every target or for one, each on a
/// line or as a table of its own.
pub fn path_dependencies(manifest: &str) -> Result<Vec<String>, toml::de::Error> {
    let manifest: Table = manifest.parse()?;
    let for_one_target = manifest
        .get("target")
        .and_then(Value::as_table)
        .into_iter()
        .flat_map(|targets| targets.values().filter_map(Value::as_table));
    let mut found = Vec::new();
    for table in std::iter::once(&manifest).chain(for_one_target) {
        for kind in [
            "dependencies",
            "dev-dependencies",
            "dev_dependencies",
            "build-dependencies",
            "build_dependencies",
        ] {
            let named = table.get(kind).and_then(Value::as_table);
            for dependency in named.into_iter().flat_map(Table::values) {
                if let Some(path) = dependency.get("path").and_then(Value::as_str) {
                    found.push(path.to_owned());
                }
            }
        }
    }
    Ok(found)
}

/// The dependencies the workspace's own manifest gives by path, which a crate would take
/// with `x.workspace = true` and so name no path of its own for [`path_dependencies`] to
/// find. That table is for what comes from outside; a crate of Kerf is named where it is
/// needed.
pub fn inherited_paths(root: &str) -> Result<Vec<String>, toml::de::Error> {
    let root: Table = root.parse()?;
    let given = root
        .get("workspace")
        .and_then(|workspace| workspace.get("dependencies"))
        .and_then(Value::as_table);
    Ok(given
        .into_iter()
        .flatten()
        .filter(|(_, dependency)| dependency.get("path").is_some())
        .map(|(name, _)| name.clone())
        .collect())
}

/// Where a path written in the manifest of `crates/<folder>/<name>` leads.
#[derive(Debug, PartialEq, Eq)]
enum Leads {
    /// Into the crate's own folder.
    Within,
    /// To `crates/<folder>/<name>`.
    Crate { folder: String, name: String },
    /// Anywhere else: out of `crates`, or to no crate's own folder.
    Elsewhere,
}

/// Follow `path` from `crates/<folder>/<name>` by its parts alone, as Cargo does, however it
/// is spelled (`./../x`, `src/../../x`, `../x/`).
fn leads(folder: &str, name: &str, path: &str) -> Leads {
    if Path::new(path).has_root() {
        return Leads::Elsewhere;
    }
    let mut at = vec!["crates", folder, name];
    for part in path.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => {
                if at.pop().is_none() {
                    return Leads::Elsewhere;
                }
            }
            part => at.push(part),
        }
    }
    match at.as_slice() {
        ["crates", in_folder, in_name, ..] if *in_folder == folder && *in_name == name => {
            Leads::Within
        }
        ["crates", folder, name] => Leads::Crate {
            folder: (*folder).to_owned(),
            name: (*name).to_owned(),
        },
        _ => Leads::Elsewhere,
    }
}

/// Every crate under `crates`, by name, with its folder and manifest.
pub fn workspace(crates: &Path) -> std::io::Result<BTreeMap<String, (String, String)>> {
    let mut found = BTreeMap::new();
    for folder in fs::read_dir(crates)? {
        let folder = folder?;
        if !folder.file_type()?.is_dir() {
            continue;
        }
        let area = folder.file_name().to_string_lossy().into_owned();
        for package in fs::read_dir(folder.path())? {
            let package = package?;
            let manifest = package.path().join("Cargo.toml");
            if manifest.is_file() {
                found.insert(
                    package.file_name().to_string_lossy().into_owned(),
                    (area.clone(), fs::read_to_string(manifest)?),
                );
            }
        }
    }
    Ok(found)
}

/// The crates outside `core` that the editor may name: the bridge, which is its one way to the
/// engine, and `kerf-generate`, for the person's own file of models and keys that Settings edits.
/// Pure data/primitive crates of `core` it may name as well, except the document-mutation and
/// interchange crates in [`EDITOR_FORBIDDEN_CORE`].
pub const EDITOR_MAY_NAME: [&str; 2] = ["kerf-bridge", "kerf-generate"];

/// Crates inside `crates/core/` that mutate documents, collaborate, or perform interchange;
/// the editor reaches those through `kerf-bridge` alone.
pub const EDITOR_FORBIDDEN_CORE: [&str; 2] = ["kerf-collab", "kerf-interchange"];

/// Every crate under `crates` an editor manifest names that it may not ([`EDITOR_MAY_NAME`]),
/// in words. `from` is the manifest's directory relative to the repository root (e.g.
/// `&["apps", "kerf-editor"]` or `&["apps", "kerf-editor", "crates", "editor_ui"]`).
pub fn editor_violations_at(manifest: &str, from: &[&str]) -> Result<Vec<String>, toml::de::Error> {
    let manifest: Table = manifest.parse()?;
    let kinds = [
        "dependencies",
        "dev-dependencies",
        "build-dependencies",
        "dev_dependencies",
        "build_dependencies",
    ];
    let own = |table: &Table| -> Vec<Table> {
        kinds
            .iter()
            .filter_map(|kind| table.get(*kind).and_then(Value::as_table).cloned())
            .collect()
    };
    let mut named = own(&manifest);
    if let Some(workspace) = manifest.get("workspace").and_then(Value::as_table) {
        named.extend(own(workspace));
    }
    if let Some(targets) = manifest.get("target").and_then(Value::as_table) {
        for target in targets.values().filter_map(Value::as_table) {
            named.extend(own(target));
        }
    }
    let mut found = Vec::new();
    for dependency in named.iter().flat_map(Table::values) {
        let Some(path) = dependency.get("path").and_then(Value::as_str) else {
            continue;
        };
        if Path::new(path).has_root() {
            found.push(format!(
                "the editor may not use an absolute path dependency ({path})"
            ));
            continue;
        }
        let mut at: Vec<&str> = from.to_vec();
        let mut escaped = false;
        for part in path.split(['/', '\\']) {
            match part {
                "" | "." => {}
                ".." => {
                    if at.pop().is_none() {
                        escaped = true;
                        break;
                    }
                }
                part => at.push(part),
            }
        }
        if escaped {
            found.push(format!(
                "the editor path dependency ({path}) leaves the repository"
            ));
            continue;
        }
        if let ["apps", other, ..] = at.as_slice() {
            if *other != "kerf-editor" {
                found.push(format!("the editor may not depend on app {other}"));
            }
            continue;
        }
        let ["crates", folder, name] = at.as_slice() else {
            continue;
        };
        let allowed_core = *folder == "core" && !EDITOR_FORBIDDEN_CORE.contains(name);
        if !allowed_core && !EDITOR_MAY_NAME.contains(name) {
            found.push(format!(
                "the editor may not depend on {name} ({folder}): it reaches the engine through kerf-bridge"
            ));
        }
    }
    Ok(found)
}

/// [`editor_violations_at`] for `apps/kerf-editor/Cargo.toml`.
pub fn editor_violations(manifest: &str) -> Result<Vec<String>, toml::de::Error> {
    editor_violations_at(manifest, &["apps", "kerf-editor"])
}

/// Every break of the rule, in words.
pub fn violations(crates: &BTreeMap<String, (String, String)>) -> Vec<String> {
    let mut found = Vec::new();
    for (name, (folder, manifest)) in crates {
        if layer(folder).is_none() {
            found.push(format!(
                "crates/{folder}/{name}: `{folder}` is not a known folder; give it a layer in kerf-layers"
            ));
        }
        if folder == "compute" && compute_slot(name).is_none() {
            found.push(format!(
                "{name} (compute) has no slot in COMPUTE_SLOTS; give it one in kerf-layers"
            ));
        }
        if folder == "engine" && engine_row(name).is_none() {
            found.push(format!(
                "{name} (engine) is in no row of ENGINE_ROWS; give it one in kerf-layers"
            ));
        }
        if folder == "agent" && agent_row(name).is_none() {
            found.push(format!(
                "{name} (agent) is in no row of AGENT_ROWS; give it one in kerf-layers"
            ));
        }
        let paths = match path_dependencies(manifest) {
            Ok(paths) => paths,
            Err(error) => {
                found.push(format!("{name}'s manifest does not read: {error}"));
                continue;
            }
        };
        for path in paths {
            let (to, dependency) = match leads(folder, name, &path) {
                Leads::Within => continue,
                Leads::Crate { folder, name }
                    if crates.get(&name).is_some_and(|c| c.0 == folder) =>
                {
                    (folder, name)
                }
                _ => {
                    found.push(format!("{name} names {path}, which is not a crate"));
                    continue;
                }
            };
            if !allowed(folder, &to) {
                found.push(format!(
                    "{name} ({folder}) may not depend on {dependency} ({to})"
                ));
            } else if to == "core"
                && EDITOR_FORBIDDEN_CORE.contains(&dependency.as_str())
                && matches!(folder.as_str(), "core" | "compute")
            {
                found.push(format!(
                    "{name} ({folder}) may not depend on {dependency} (core): edit/document-mutation crates sit above pure primitives and compute"
                ));
            } else if folder == "compute"
                && to == "compute"
                && let (Some(from_slot), Some(to_slot)) =
                    (compute_slot(name), compute_slot(&dependency))
                && !compute_allowed(from_slot, to_slot)
            {
                found.push(format!(
                    "{name} (compute) may not depend on {dependency} (compute): violates COMPUTE_SLOTS domain isolation"
                ));
            } else if folder == "engine"
                && to == "engine"
                && let (Some(from), Some(to)) = (engine_row(name), engine_row(&dependency))
                && to >= from
            {
                found.push(format!(
                    "{name} may not depend on {dependency}, which is not before it in ENGINE_ROWS"
                ));
            } else if folder == "agent"
                && to == "agent"
                && let (Some(from), Some(to)) = (agent_row(name), agent_row(&dependency))
                && to >= from
            {
                found.push(format!(
                    "{name} may not depend on {dependency}, which is not before it in AGENT_ROWS"
                ));
            }
        }
    }
    found
}

/// Heavy dependencies that lightweight crates (`core/*`, `kerf-world`, `kerf-media`, `kerf-compose`,
/// `kerf-providers`, `kerf-generate`, `kerf-mcp-server`, `kerf-gpu`) must never pull through
/// `[dependencies]` or `[build-dependencies]`.
const CORE_FORBIDDEN: &[&str] = &[
    "ffmpeg-next",
    "wgpu",
    "opencl3",
    "naga",
    "gpui",
    "cpal",
    "clap",
    "mimalloc",
    "ureq",
];

const PROVIDERS_FORBIDDEN: &[&str] = &[
    "kerf-engine",
    "kerf-decode",
    "kerf-render",
    "kerf-playback",
    "kerf-recipe",
    "kerf-solve",
    "kerf-qc",
    "kerf-tools",
    "kerf-mcp-server",
    "kerf-compose",
    "kerf-runtime",
    "kerf-shots",
    "kerf-gpu",
    "kerf-draw",
    "ffmpeg-next",
    "wgpu",
    "opencl3",
    "naga",
    "cpal",
    "clap",
    "mimalloc",
];

const GENERATE_FORBIDDEN: &[&str] = &[
    "kerf-engine",
    "kerf-decode",
    "kerf-render",
    "kerf-playback",
    "kerf-recipe",
    "kerf-solve",
    "kerf-compose",
    "kerf-runtime",
    "kerf-shots",
    "kerf-gpu",
    "kerf-draw",
    "ffmpeg-next",
    "wgpu",
    "opencl3",
    "naga",
    "cpal",
    "clap",
    "mimalloc",
];

const MCP_SERVER_FORBIDDEN: &[&str] = &["clap", "mimalloc", "gpui"];

/// Direct `[dependencies]` and `[build-dependencies]` (including under `[target.*]`) of a
/// manifest, returning `(declared_key, real_package_name, raw_toml_value)`.
fn direct_dependencies(manifest: &Table) -> Vec<(String, String, Value)> {
    let for_one_target = manifest
        .get("target")
        .and_then(Value::as_table)
        .into_iter()
        .flat_map(|targets| targets.values().filter_map(Value::as_table));
    let mut found = Vec::new();
    for table in std::iter::once(manifest).chain(for_one_target) {
        for kind in ["dependencies", "build-dependencies", "build_dependencies"] {
            if let Some(deps) = table.get(kind).and_then(Value::as_table) {
                for (key, value) in deps {
                    let package = value
                        .get("package")
                        .and_then(Value::as_str)
                        .unwrap_or(key.as_str())
                        .to_owned();
                    found.push((key.clone(), package, value.clone()));
                }
            }
        }
    }
    found
}

fn declared_features(value: &Value) -> Vec<&str> {
    value
        .get("features")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect()
}

fn forwards_feature(manifest: &Table, dep_key: &str, feature: &str) -> bool {
    let direct = format!("{dep_key}/{feature}");
    let weak = format!("{dep_key}?/{feature}");
    manifest
        .get("features")
        .and_then(Value::as_table)
        .into_iter()
        .flat_map(Table::values)
        .filter_map(Value::as_array)
        .flatten()
        .filter_map(Value::as_str)
        .any(|entry| entry == direct || entry == weak)
}

const WORLD_FORBIDDEN: &[&str] = &[
    "ffmpeg-next",
    "wgpu",
    "opencl3",
    "naga",
    "gpui",
    "cpal",
    "clap",
    "mimalloc",
    "ureq",
    "kerf-compose",
    "kerf-decode",
    "kerf-gpu",
    "kerf-gpu-cl",
    "kerf-draw",
];

const MEDIA_FORBIDDEN: &[&str] = &[
    "ffmpeg-next",
    "wgpu",
    "opencl3",
    "naga",
    "gpui",
    "cpal",
    "clap",
    "mimalloc",
    "ureq",
    "kerf-compose",
    "kerf-gpu",
    "kerf-gpu-cl",
    "kerf-draw",
];

const COMPOSE_FORBIDDEN: &[&str] = &["ffmpeg-next", "gpui", "clap", "mimalloc"];

const DECODE_FORBIDDEN: &[&str] = &[
    "gpui",
    "cpal",
    "clap",
    "mimalloc",
    "wgpu",
    "opencl3",
    "naga",
    "kerf-gpu",
    "kerf-gpu-cl",
    "kerf-kernel",
];

const ENGINE_HEAVY_FORBIDDEN: &[&str] = &["ffmpeg-next", "gpui", "cpal", "clap", "mimalloc"];

/// Every break of the heavy-dependency isolation rule, in words.
pub fn heavy_dep_violations(crates: &BTreeMap<String, (String, String)>) -> Vec<String> {
    let mut found = Vec::new();
    for (name, (folder, manifest_text)) in crates {
        let Ok(manifest) = manifest_text.parse::<Table>() else {
            continue;
        };
        let deps = direct_dependencies(&manifest);
        let forbidden: &[&str] = if folder == "core" {
            CORE_FORBIDDEN
        } else if name == "kerf-world" {
            WORLD_FORBIDDEN
        } else if name == "kerf-media" {
            MEDIA_FORBIDDEN
        } else if name == "kerf-compose" {
            COMPOSE_FORBIDDEN
        } else if name == "kerf-decode" {
            DECODE_FORBIDDEN
        } else if matches!(name.as_str(), "kerf-render" | "kerf-recipe" | "kerf-solve") {
            ENGINE_HEAVY_FORBIDDEN
        } else if name == "kerf-providers" {
            PROVIDERS_FORBIDDEN
        } else if name == "kerf-generate" {
            GENERATE_FORBIDDEN
        } else if name == "kerf-mcp-server" {
            MCP_SERVER_FORBIDDEN
        } else {
            &[]
        };
        for (key, dep, value) in &deps {
            if forbidden.contains(&dep.as_str()) {
                found.push(format!(
                    "{name} ({folder}) may not depend on heavy crate `{dep}`"
                ));
            }
            if name == "kerf-gpu" {
                if dep == "kerf-text" {
                    found.push("kerf-gpu may not depend on `kerf-text`".to_owned());
                }
                if dep == "kerf-draw" {
                    if value.get("default-features").and_then(Value::as_bool) != Some(false) {
                        found.push(
                            "kerf-gpu must take `kerf-draw` with `default-features = false` so it does not pull `kerf-text`"
                                .to_owned(),
                        );
                    }
                    if declared_features(value).contains(&"text")
                        || forwards_feature(&manifest, key, "text")
                    {
                        found.push(
                            "kerf-gpu may not enable `kerf-draw`'s `text` feature".to_owned(),
                        );
                    }
                }
            }
            if dep == "kerf-engine" {
                if value.get("default-features").and_then(Value::as_bool) != Some(false) {
                    found.push(format!(
                        "{name} must take `kerf-engine` with `default-features = false` so it does not pull `clap`/`mimalloc`"
                    ));
                }
                if declared_features(value).contains(&"cli")
                    || forwards_feature(&manifest, key, "cli")
                {
                    found.push(format!(
                        "{name} may not enable `kerf-engine`'s `cli` feature"
                    ));
                }
            }
        }
    }
    found
}

/// Every dependency declared in `[dependencies]`, `[dev-dependencies]`, or `[build-dependencies]`
/// (including under `[target.*]`), returning `(declared_key, real_package_name, is_dev, value)`.
fn all_dependencies(manifest: &Table) -> Vec<(String, String, bool, Value)> {
    let for_one_target = manifest
        .get("target")
        .and_then(Value::as_table)
        .into_iter()
        .flat_map(|targets| targets.values().filter_map(Value::as_table));
    let mut found = Vec::new();
    for table in std::iter::once(manifest).chain(for_one_target) {
        for (kind, is_dev) in [
            ("dependencies", false),
            ("build-dependencies", false),
            ("dev-dependencies", true),
            ("build_dependencies", false),
            ("dev_dependencies", true),
        ] {
            if let Some(deps) = table.get(kind).and_then(Value::as_table) {
                for (key, value) in deps {
                    let package = value
                        .get("package")
                        .and_then(Value::as_str)
                        .unwrap_or(key.as_str())
                        .to_owned();
                    found.push((key.clone(), package, is_dev, value.clone()));
                }
            }
        }
    }
    found
}

/// Non-editor thin executable shells under `apps/`.
pub const THIN_APPS: [&str; 3] = ["kerf", "kerfd", "kerf-mcp"];

const KERFD_FORBIDDEN: &[&str] = &[
    "kerf-providers",
    "kerf-shots",
    "kerf-qc",
    "kerf-tools",
    "kerf-mcp-server",
    "kerf-cli",
    "mimalloc",
    "clap",
];

/// Every boundary violation of a non-editor thin app under `apps/<app>`.
pub fn thin_app_violations(app: &str, manifest_text: &str) -> Vec<String> {
    let mut found = Vec::new();
    if !THIN_APPS.contains(&app) {
        found.push(format!(
            "apps/{app} is not listed in THIN_APPS; classify it in kerf-layers"
        ));
        return found;
    }
    let manifest: Table = match manifest_text.parse() {
        Ok(table) => table,
        Err(error) => {
            found.push(format!("apps/{app}'s manifest does not read: {error}"));
            return found;
        }
    };
    for (key, dep, is_dev, value) in all_dependencies(&manifest) {
        if dep == "gpui" || dep == "kerf-editor" || dep.starts_with("editor_") {
            found.push(format!("apps/{app} may not depend on GUI crate `{dep}`"));
        }
        if dep == "kerf-bridge" {
            found.push(format!(
                "apps/{app} may not depend on `kerf-bridge` (reserved for the desktop editor)"
            ));
        }
        if dep == "kerf-engine" {
            if value.get("default-features").and_then(Value::as_bool) != Some(false) {
                found.push(format!(
                    "apps/{app} must take `kerf-engine` with `default-features = false` so it does not pull `clap`/`mimalloc`"
                ));
            }
            if declared_features(&value).contains(&"cli")
                || forwards_feature(&manifest, &key, "cli")
            {
                found.push(format!(
                    "apps/{app} may not enable `kerf-engine`'s `cli` feature"
                ));
            }
        }
        if app == "kerfd"
            && KERFD_FORBIDDEN.contains(&dep.as_str())
            && (!is_dev
                || matches!(
                    dep.as_str(),
                    "kerf-providers"
                        | "kerf-shots"
                        | "kerf-qc"
                        | "kerf-tools"
                        | "kerf-mcp-server"
                        | "kerf-cli"
                ))
        {
            found.push(format!("apps/kerfd may not depend on `{dep}`"));
        }
        if app == "kerf-mcp" && dep == "kerf-cli" {
            found.push("apps/kerf-mcp may not depend on `kerf-cli`".to_owned());
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_workspace_keeps_its_layers() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let crates = workspace(&root.join("crates")).expect("the crates folder reads");
        assert!(crates.len() > 20, "found {} crates", crates.len());
        let mut found = violations(&crates);
        found.extend(heavy_dep_violations(&crates));
        for (name, _) in COMPUTE_SLOTS {
            if !matches!(crates.get(*name), Some((folder, _)) if folder == "compute") {
                found.push(format!(
                    "COMPUTE_SLOTS names {name}, which is not a crate of compute"
                ));
            }
            if COMPUTE_SLOTS
                .iter()
                .filter(|(other, _)| other == name)
                .count()
                > 1
            {
                found.push(format!("COMPUTE_SLOTS names {name} in two places"));
            }
        }
        let engine_rows = ENGINE_ROWS.iter().copied().flatten();
        for name in engine_rows.clone() {
            if !matches!(crates.get(*name), Some((folder, _)) if folder == "engine") {
                found.push(format!(
                    "ENGINE_ROWS names {name}, which is not a crate of engine"
                ));
            }
            if engine_rows.clone().filter(|other| *other == name).count() > 1 {
                found.push(format!("ENGINE_ROWS names {name} in two places"));
            }
        }
        let rows = AGENT_ROWS.iter().copied().flatten();
        for name in rows.clone() {
            if !matches!(crates.get(*name), Some((folder, _)) if folder == "agent") {
                found.push(format!(
                    "AGENT_ROWS names {name}, which is not a crate of agent"
                ));
            }
            if rows.clone().filter(|other| *other == name).count() > 1 {
                found.push(format!("AGENT_ROWS names {name} in two places"));
            }
        }
        let manifest = fs::read_to_string(root.join("Cargo.toml")).expect("the workspace reads");
        for name in inherited_paths(&manifest).expect("the workspace's manifest reads") {
            found.push(format!(
                "the workspace gives {name} by path; a crate that needs it names the path itself"
            ));
        }
        assert!(found.is_empty(), "{}", found.join("\n"));
    }

    #[test]
    fn the_tree_has_no_more_than_its_architecture_lock_holds() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if let Err(said) = lock::check(&root) {
            panic!("\n{said}");
        }
    }

    #[test]
    fn thin_apps_keep_their_boundaries() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut seen = Vec::new();
        let mut found = Vec::new();
        for entry in fs::read_dir(root.join("apps")).expect("the apps folder reads") {
            let entry = entry.expect("apps entry reads");
            if !entry.file_type().expect("apps entry type").is_dir() {
                continue;
            }
            let app = entry.file_name().to_string_lossy().into_owned();
            if app == "kerf-editor" {
                continue;
            }
            let manifest = entry.path().join("Cargo.toml");
            if !manifest.is_file() {
                continue;
            }
            seen.push(app.clone());
            let text = fs::read_to_string(manifest).expect("app manifest reads");
            found.extend(thin_app_violations(&app, &text));
        }
        seen.sort();
        assert_eq!(seen, ["kerf", "kerf-mcp", "kerfd"]);
        assert!(found.is_empty(), "{}", found.join("\n"));

        let bad_kerfd = r#"
            [dependencies]
            kerf-bridge = { path = "../../crates/agent/kerf-bridge" }
            kerf-tools = { path = "../../crates/agent/kerf-tools" }
            mimalloc = "0.1"
            [dev-dependencies]
            editor_ui = { path = "../kerf-editor/crates/editor_ui" }
            kerf-engine = { path = "../../crates/engine/kerf-engine" }
        "#;
        let mut bad = thin_app_violations("kerfd", bad_kerfd);
        bad.sort();
        assert_eq!(
            bad,
            [
                "apps/kerfd may not depend on GUI crate `editor_ui`",
                "apps/kerfd may not depend on `kerf-bridge` (reserved for the desktop editor)",
                "apps/kerfd may not depend on `kerf-tools`",
                "apps/kerfd may not depend on `mimalloc`",
                "apps/kerfd must take `kerf-engine` with `default-features = false` so it does not pull `clap`/`mimalloc`",
            ]
        );
    }

    #[test]
    fn the_editor_reaches_the_engine_through_the_bridge_alone() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let manifest = fs::read_to_string(root.join("apps/kerf-editor/Cargo.toml"))
            .expect("the editor's manifest reads");
        let named = path_dependencies(&manifest).expect("the editor's manifest reads");
        assert!(
            named.iter().any(|path| path.ends_with("kerf-bridge"))
                || manifest.contains("crates/agent/kerf-bridge"),
            "the editor's manifest no longer names the bridge where this test looks"
        );
        let mut found = editor_violations(&manifest).expect("the editor's manifest reads");
        let members = workspace(&root.join("apps/kerf-editor")).expect("the editor's crates read");
        assert!(members.len() > 5, "found {} editor crates", members.len());
        for (name, (folder, member)) in &members {
            found.extend(
                editor_violations_at(member, &["apps", "kerf-editor", folder, name])
                    .expect("an editor crate's manifest reads"),
            );
        }
        assert!(found.is_empty(), "{}", found.join("\n"));

        let reaching_past = r#"
            [workspace.dependencies]
            gpui = "0.2"
            editor_ui = { path = "crates/editor_ui" }
            kerf-bridge = { path = "../../crates/agent/kerf-bridge" }
            kerf-model = { path = "../../crates/core/kerf-model" }
            kerf-collab = { path = "../../crates/core/kerf-collab" }
            kerf-compose = { path = "../../crates/engine/kerf-compose" }

            [dependencies]
            kerf-mcp-server = { path = "../../crates/agent/kerf-mcp-server" }

            [dev-dependencies]
            kerf-track = { path = "../../crates/../crates/compute/kerf-track" }

            [target.'cfg(unix)'.build-dependencies]
            kerf-engine = { path = "../../crates/engine/kerf-engine" }
        "#;
        let mut found = editor_violations(reaching_past).expect("the manifest reads");
        found.sort();
        assert_eq!(
            found,
            [
                "the editor may not depend on kerf-collab (core): it reaches the engine through kerf-bridge",
                "the editor may not depend on kerf-compose (engine): it reaches the engine through kerf-bridge",
                "the editor may not depend on kerf-engine (engine): it reaches the engine through kerf-bridge",
                "the editor may not depend on kerf-mcp-server (agent): it reaches the engine through kerf-bridge",
                "the editor may not depend on kerf-track (compute): it reaches the engine through kerf-bridge",
            ]
        );

        let subcrate_reaching_past = r#"
            [dependencies]
            kerf-bridge = { path = "../../../../crates/agent/kerf-bridge" }
            kerf-engine = { path = "../../../../crates/engine/kerf-engine" }
            abs = { path = "/opt/kerf-engine" }
            out = { path = "../../../../../outside" }
            [dev_dependencies]
            kerf-mcp-server = { path = "../../../../crates/agent/kerf-mcp-server" }
        "#;
        let mut sub_found = editor_violations_at(
            subcrate_reaching_past,
            &["apps", "kerf-editor", "crates", "editor_ui"],
        )
        .expect("subcrate manifest reads");
        sub_found.sort();
        assert_eq!(
            sub_found,
            [
                "the editor may not depend on kerf-engine (engine): it reaches the engine through kerf-bridge",
                "the editor may not depend on kerf-mcp-server (agent): it reaches the engine through kerf-bridge",
                "the editor may not use an absolute path dependency (/opt/kerf-engine)",
                "the editor path dependency (../../../../../outside) leaves the repository",
            ]
        );
    }

    #[test]
    fn a_path_is_found_however_its_manifest_writes_it() {
        let manifest = r#"
            [package]
            name = "kerf-x"

            [dependencies]
            serde = "1"
            kerf-model = { path = "../../core/kerf-model" }
            # kerf-lang = { path = "../../core/kerf-lang" }
            inside = { path = "vendor/inside" }

            [dependencies.kerf-engine]
            path = "../../engine/kerf-engine"

            [build-dependencies.drawing]
            package = "kerf-draw"
            path = "../../compute/kerf-draw"

            [target.'cfg(windows)'.dev-dependencies]
            kerf-gpu = { path = "../../compute/kerf-gpu" }

            [target.'cfg(unix)'.dependencies.kerf-kernel]
            path = "../../compute/kerf-kernel"
        "#;
        let mut found = path_dependencies(manifest).expect("the manifest reads");
        found.sort();
        assert_eq!(
            found,
            [
                "../../compute/kerf-draw",
                "../../compute/kerf-gpu",
                "../../compute/kerf-kernel",
                "../../core/kerf-model",
                "../../engine/kerf-engine",
                "vendor/inside",
            ]
        );
    }

    #[test]
    fn a_path_the_workspace_gives_is_found() {
        let root = r#"
            [workspace]
            members = ["crates/core/kerf-model"]

            [workspace.dependencies]
            serde = { version = "1", features = ["derive"] }
            kerf-engine = { path = "crates/engine/kerf-engine" }

            [workspace.dependencies.kerf-gpu]
            path = "crates/compute/kerf-gpu"
        "#;
        assert_eq!(
            inherited_paths(root).expect("the manifest reads"),
            ["kerf-engine", "kerf-gpu"]
        );
    }

    fn krate(name: &str, folder: &str, paths: &[&str]) -> (String, (String, String)) {
        let needs: String = paths
            .iter()
            .enumerate()
            .map(|(at, path)| format!("d{at} = {{ path = \"{path}\" }}\n"))
            .collect();
        (
            name.to_owned(),
            (folder.to_owned(), format!("[dependencies]\n{needs}")),
        )
    }

    #[test]
    fn compute_domains_stay_isolated() {
        let crates = BTreeMap::from([
            krate("kerf-draw", "compute", &[]),
            // Base(2) may not depend on a Domain crate (e.g. vfx).
            krate("kerf-gpu", "compute", &["../kerf-draw", "../kerf-track"]),
            // Illegal cross-domain edge: motion depending on vfx (while motion -> sim Base(1) is legal).
            krate("kerf-track", "compute", &["../kerf-draw"]),
            krate("kerf-motion", "compute", &["../kerf-sim", "../kerf-track"]),
            // Audio may depend on Base(1) kerf-sim, but not on peer domain kerf-motion.
            krate("kerf-audio", "compute", &["../kerf-sim", "../kerf-motion"]),
            // Base(1) kerf-sim may not depend on a Domain crate.
            krate("kerf-sim", "compute", &["../kerf-motion"]),
            // Unknown compute crate.
            krate("kerf-new", "compute", &["../kerf-draw"]),
        ]);
        assert_eq!(
            violations(&crates),
            [
                "kerf-audio (compute) may not depend on kerf-motion (compute): violates COMPUTE_SLOTS domain isolation",
                "kerf-gpu (compute) may not depend on kerf-track (compute): violates COMPUTE_SLOTS domain isolation",
                "kerf-motion (compute) may not depend on kerf-track (compute): violates COMPUTE_SLOTS domain isolation",
                "kerf-new (compute) has no slot in COMPUTE_SLOTS; give it one in kerf-layers",
                "kerf-sim (compute) may not depend on kerf-motion (compute): violates COMPUTE_SLOTS domain isolation",
            ]
        );
    }

    #[test]
    fn core_edit_crates_stay_above_primitives_and_compute() {
        let crates = BTreeMap::from([
            krate("kerf-interchange", "core", &[]),
            krate("kerf-collab", "core", &[]),
            krate("kerf-model", "core", &["../kerf-interchange"]),
            krate("kerf-draw", "compute", &["../../core/kerf-collab"]),
        ]);
        assert_eq!(
            violations(&crates),
            [
                "kerf-draw (compute) may not depend on kerf-collab (core): edit/document-mutation crates sit above pure primitives and compute",
                "kerf-model (core) may not depend on kerf-interchange (core): edit/document-mutation crates sit above pure primitives and compute",
            ]
        );
    }

    #[test]
    fn engine_rows_stay_acyclic() {
        let crates = BTreeMap::from([
            krate("kerf-media", "engine", &[]),
            krate("kerf-world", "engine", &["../kerf-media"]),
            // Illegal upward edge: render depending on solve.
            krate("kerf-render", "engine", &["../kerf-solve"]),
            // Illegal peer-row edge: solve depending on recipe.
            krate("kerf-recipe", "engine", &[]),
            krate("kerf-solve", "engine", &["../kerf-recipe"]),
            // Unknown engine crate.
            krate("kerf-mystery", "engine", &[]),
        ]);
        assert_eq!(
            violations(&crates),
            [
                "kerf-mystery (engine) is in no row of ENGINE_ROWS; give it one in kerf-layers",
                "kerf-render may not depend on kerf-solve, which is not before it in ENGINE_ROWS",
                "kerf-solve may not depend on kerf-recipe, which is not before it in ENGINE_ROWS",
            ]
        );
    }

    #[test]
    fn an_agent_crate_may_depend_only_on_those_before_it() {
        let crates = BTreeMap::from([
            krate("kerf-skills", "agent", &[]),
            krate("kerf-providers", "agent", &["../kerf-skills"]),
            // kerf-runtime comes to need what is built on it.
            krate("kerf-runtime", "agent", &["../kerf-providers"]),
            krate(
                "kerf-bridge",
                "agent",
                &["../kerf-runtime", "../kerf-providers"],
            ),
            // Same row cannot depend on itself/peer.
            krate("kerf-qc", "agent", &["../kerf-providers"]),
            krate("kerf-new", "agent", &["../kerf-skills"]),
        ]);
        assert_eq!(
            violations(&crates),
            [
                "kerf-new (agent) is in no row of AGENT_ROWS; give it one in kerf-layers",
                "kerf-qc may not depend on kerf-providers, which is not before it in AGENT_ROWS",
                "kerf-runtime may not depend on kerf-providers, which is not before it in AGENT_ROWS",
            ]
        );
    }

    #[test]
    fn a_path_is_followed_however_it_is_spelled() {
        let crates = BTreeMap::from([
            krate("kerf-engine", "engine", &[]),
            krate(
                "kerf-model",
                "core",
                &[
                    // Its own folder, which the rule is not about.
                    "vendor/inside",
                    "../kerf-model/vendor/inside",
                    // The engine, four ways.
                    "../../engine/kerf-engine",
                    "./../../engine/kerf-engine/",
                    "src/../../../engine/kerf-engine",
                    "../../engine/kerf-engine/src/..",
                    // No crate: a folder of the same name elsewhere, a crate's inside, and
                    // paths that leave the workspace.
                    "../../../vendor/kerf-engine",
                    "../../engine/kerf-engine/src",
                    "../../../../elsewhere",
                    "/opt/kerf-engine",
                ],
            ),
        ]);
        assert_eq!(
            violations(&crates),
            [
                "kerf-model (core) may not depend on kerf-engine (engine)",
                "kerf-model (core) may not depend on kerf-engine (engine)",
                "kerf-model (core) may not depend on kerf-engine (engine)",
                "kerf-model (core) may not depend on kerf-engine (engine)",
                "kerf-model names ../../../vendor/kerf-engine, which is not a crate",
                "kerf-model names ../../engine/kerf-engine/src, which is not a crate",
                "kerf-model names ../../../../elsewhere, which is not a crate",
                "kerf-model names /opt/kerf-engine, which is not a crate",
            ]
        );
    }

    #[test]
    fn a_manifest_that_does_not_read_is_said() {
        let crates = BTreeMap::from([(
            "kerf-model".to_owned(),
            ("core".to_owned(), "[dependencies".to_owned()),
        )]);
        let found = violations(&crates);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0].starts_with("kerf-model's manifest does not read"),
            "{found:?}"
        );
    }

    #[test]
    fn heavy_dep_isolation_rejects_forbidden_crates() {
        let crates = BTreeMap::from([
            (
                "kerf-protocol".to_owned(),
                (
                    "core".to_owned(),
                    "[dependencies]\nff = { package = \"ffmpeg-next\", version = \"9\" }\n"
                        .to_owned(),
                ),
            ),
            (
                "kerf-providers".to_owned(),
                (
                    "agent".to_owned(),
                    "[dependencies]\nkerf-engine = { path = \"../../engine/kerf-engine\", default-features = false }\n"
                        .to_owned(),
                ),
            ),
            (
                "kerf-generate".to_owned(),
                (
                    "agent".to_owned(),
                    "[build-dependencies]\nkerf-compose = { path = \"../../engine/kerf-compose\" }\n"
                        .to_owned(),
                ),
            ),
            (
                "kerf-gpu".to_owned(),
                (
                    "compute".to_owned(),
                    "[dependencies]\ndraw = { package = \"kerf-draw\", path = \"../kerf-draw\", default-features = false }\nkerf-text = { path = \"../../core/kerf-text\" }\n[features]\nweird = [\"draw/text\"]\n"
                        .to_owned(),
                ),
            ),
            (
                "kerf-mcp-server".to_owned(),
                (
                    "agent".to_owned(),
                    "[dependencies]\nmimalloc = \"0.1\"\n".to_owned(),
                ),
            ),
            (
                "kerf-world".to_owned(),
                (
                    "engine".to_owned(),
                    "[dependencies]\nkerf-gpu = { path = \"../../compute/kerf-gpu\" }\n".to_owned(),
                ),
            ),
            (
                "kerf-media".to_owned(),
                (
                    "engine".to_owned(),
                    "[dependencies]\nffmpeg-next = \"9\"\n".to_owned(),
                ),
            ),
            (
                "kerf-compose".to_owned(),
                (
                    "engine".to_owned(),
                    "[dependencies]\nffmpeg-next = \"9\"\n".to_owned(),
                ),
            ),
            (
                "kerf-runtime".to_owned(),
                (
                    "agent".to_owned(),
                    "[dependencies]\nkerf-engine = { path = \"../../engine/kerf-engine\" }\n"
                        .to_owned(),
                ),
            ),
        ]);
        let found = heavy_dep_violations(&crates);
        assert_eq!(
            found,
            [
                "kerf-compose (engine) may not depend on heavy crate `ffmpeg-next`",
                "kerf-generate (agent) may not depend on heavy crate `kerf-compose`",
                "kerf-gpu may not enable `kerf-draw`'s `text` feature",
                "kerf-gpu may not depend on `kerf-text`",
                "kerf-mcp-server (agent) may not depend on heavy crate `mimalloc`",
                "kerf-media (engine) may not depend on heavy crate `ffmpeg-next`",
                "kerf-protocol (core) may not depend on heavy crate `ffmpeg-next`",
                "kerf-providers (agent) may not depend on heavy crate `kerf-engine`",
                "kerf-runtime must take `kerf-engine` with `default-features = false` so it does not pull `clap`/`mimalloc`",
                "kerf-world (engine) may not depend on heavy crate `kerf-gpu`",
            ]
        );
    }
}
