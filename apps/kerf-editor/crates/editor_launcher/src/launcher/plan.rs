//! What Create asks for, and why it cannot yet: the plan of a new project,
//! its folder name, and its default location.

use editor_state::prefs::{self, Prefs};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// What Create asks for, as the form says it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub name: String,
    pub location: PathBuf,
    /// `standard`, `vertical` or `square`.
    pub template: String,
    pub rate: String,
    /// The kerfd the editor was started with.
    pub kerfd: Option<PathBuf>,
}

impl Plan {
    /// The bridge's `create` task request.
    pub fn request(&self) -> Value {
        let mut request = json!({
            "type": "create",
            "name": self.name.trim(),
            "location": self.location.to_string_lossy(),
            "template": self.template,
            "rate": self.rate,
            "git": false,
        });
        if let Some(kerfd) = self
            .kerfd
            .as_ref()
            .filter(|kerfd| kerfd.components().count() > 1)
        {
            let kerfd = std::path::absolute(kerfd).unwrap_or_else(|_| kerfd.clone());
            request["kerfd"] = json!(kerfd.to_string_lossy());
        }
        request
    }
}

/// Why a new project named `name` cannot be made in `location`; None when it can.
pub fn details_problem(name: &str, location: &Path) -> Option<String> {
    let folder = folder_name(name);
    if folder.is_empty() {
        return Some("Name the project".into());
    }
    if location.as_os_str().is_empty() {
        return Some("Choose where to save the project".into());
    }
    if !location.is_absolute() {
        return Some(format!(
            "Choose a full location, such as {}",
            home_relative(&default_videos())
        ));
    }
    if occupied(&location.join(&folder)) {
        return Some(format!(
            "“{folder}” is already in that location; choose another name"
        ));
    }
    None
}

/// The folder a project named `name` gets without characters filesystems refuse.
pub(super) fn folder_name(name: &str) -> String {
    let cleaned: String = name
        .trim()
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':' | '\0') {
                '-'
            } else {
                c
            }
        })
        .collect();
    cleaned.trim_matches('.').trim().to_owned()
}

/// The last part of `path`, else all of it.
pub(super) fn folder_of(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

/// `path` as a person writes it: `~/Videos/Kerf` under the home folder.
pub(crate) fn home_relative(path: &Path) -> String {
    if let Some(rest) =
        prefs::home().and_then(|home| path.strip_prefix(home).ok().map(Path::to_path_buf))
    {
        if rest.as_os_str().is_empty() {
            return "~".into();
        }
        return format!("~{}{}", std::path::MAIN_SEPARATOR, rest.display());
    }
    path.display().to_string()
}

/// A path as typed, with `~` for the home folder.
pub(super) fn expanded(text: &str) -> PathBuf {
    let home = prefs::home();
    match (text.strip_prefix('~'), home) {
        (Some(""), Some(home)) => home,
        (Some(rest), Some(home)) if rest.starts_with(['/', '\\']) => home.join(&rest[1..]),
        _ => PathBuf::from(text),
    }
}

/// The Kerf folder among the person's videos.
fn default_videos() -> PathBuf {
    let home = prefs::home().unwrap_or_else(|| PathBuf::from("."));
    let videos = if cfg!(target_os = "macos") {
        "Movies"
    } else {
        "Videos"
    };
    home.join(videos).join("Kerf")
}

/// Where new projects go: beside the last one opened, else a Kerf folder
/// among the person's videos. A chat's folder goes there too, once it has
/// made something.
pub fn default_location(prefs: &Prefs) -> PathBuf {
    if let Some(folder) = prefs
        .recent
        .iter()
        .filter_map(|project| project.parent())
        .find(|folder| folder.is_dir())
    {
        return folder.to_path_buf();
    }
    default_videos()
}

/// The first of Untitled, Untitled 2, … free in `location`.
pub(super) fn untitled(location: &Path) -> String {
    let mut name = "Untitled".to_owned();
    for n in 2..1000 {
        if !occupied(&location.join(&name)) {
            break;
        }
        name = format!("Untitled {n}");
    }
    name
}

/// A folder a new project cannot go into: a file, or a non-empty folder.
fn occupied(path: &Path) -> bool {
    if !path.exists() {
        return false;
    }
    !path.is_dir()
        || std::fs::read_dir(path)
            .map(|mut entries| entries.next().is_some())
            .unwrap_or(true)
}
