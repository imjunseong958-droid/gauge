//! What the editor knows of a project's folder: whether two paths are one
//! folder, however written, whether a folder is a project yet, and where a
//! chat's work is kept.
//!
//! A chat has a folder of its own, as a project has in any editor, but not
//! before it has made something: talk alone leaves no folder among the
//! person's. Until then it works in a place beside the settings
//! (`chats/<entry>/Untitled`). Once it has made something, that place is
//! moved among their projects under the chat's name, and its entry keeps
//! where it went, so every chat is found from the one place wherever its
//! folder is.

use std::io;
use std::path::{Path, PathBuf};

/// Whether `a` and `b` are one folder, however written.
pub fn same_folder(a: &Path, b: &Path) -> bool {
    match (kerf_paths::canonicalize(a), kerf_paths::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// `folder` as every writing of it comes to (as written, where it is not
/// there): what many folders are told apart by at once.
pub fn one_way(folder: &Path) -> PathBuf {
    kerf_paths::canonicalize(folder).unwrap_or_else(|_| folder.to_path_buf())
}

/// Whether `folder` is no project yet: it has no project.kerf.
pub fn needs_start(folder: &Path) -> bool {
    !folder.join("project.kerf").exists()
}

/// What a chat's project is called until it has a folder of its own.
pub const UNTITLED: &str = "Untitled";

/// In a chat's entry, the file that says where its folder went.
const WENT: &str = "folder";

/// The longest name a chat's folder gets from its title, in characters.
const NAME_MOST: usize = 48;

/// One of the chats a home keeps track of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chat {
    /// Its entry in the home.
    pub entry: PathBuf,
    /// Where it works: the place it waits in, or the folder it went to.
    pub folder: PathBuf,
    /// It has made nothing yet, so it has no folder of its own.
    pub waits: bool,
}

/// Where the chats are kept track of: beside the editor's settings.
pub fn chats_home() -> Option<PathBuf> {
    crate::prefs::Prefs::path()?
        .parent()
        .map(|settings| settings.join("chats"))
}

/// Starts a chat in `home`: makes its entry there, `<home>/<stamp>` (a
/// number after `stamp` while that one is taken). The place it works in
/// until it has made something is the project called [`UNTITLED`] made in
/// the entry, as any new project is made.
pub fn start_chat(home: &Path, stamp: &str) -> io::Result<PathBuf> {
    std::fs::create_dir_all(home)?;
    for n in 1..1000 {
        let entry = if n == 1 {
            home.join(stamp)
        } else {
            home.join(format!("{stamp}-{n}"))
        };
        match std::fs::create_dir(&entry) {
            Ok(()) => return Ok(entry),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "no entry is free for a new chat",
    ))
}

/// The entry in `home` of the chat that waits in `folder`; None when
/// `folder` is not a place a chat waits in there.
pub fn waiting_entry(home: &Path, folder: &Path) -> Option<PathBuf> {
    let entry = folder.parent()?;
    let named = folder.file_name().is_some_and(|name| name == UNTITLED);
    (named && same_folder(entry.parent()?, home)).then(|| entry.to_path_buf())
}

/// Every chat `home` keeps track of whose folder is still there: those
/// that wait in it, and those that went to a folder of their own.
pub fn chats(home: &Path) -> Vec<Chat> {
    let Ok(entries) = std::fs::read_dir(home) else {
        return Vec::new();
    };
    let mut chats: Vec<Chat> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter_map(|entry| {
            let place = entry.join(UNTITLED);
            if place.is_dir() {
                return Some(Chat {
                    entry,
                    folder: place,
                    waits: true,
                });
            }
            let went = std::fs::read_to_string(entry.join(WENT)).ok()?;
            let folder = PathBuf::from(went.trim_end_matches(['\r', '\n']));
            folder.is_dir().then_some(Chat {
                entry,
                folder,
                waits: false,
            })
        })
        .collect();
    chats.sort_by(|a, b| a.entry.cmp(&b.entry));
    chats
}

/// The chat of `home` whose folder is `folder`, if it is one's.
pub fn chat_of(home: &Path, folder: &Path) -> Option<Chat> {
    chats(home)
        .into_iter()
        .find(|chat| same_folder(&chat.folder, folder))
}

/// Says that the chat of `entry` went to the folder `to`.
pub fn chat_went(entry: &Path, to: &Path) -> io::Result<()> {
    kerf_paths::write_replacing(&entry.join(WENT), to.to_string_lossy().as_bytes())
}

/// Forgets the chat of `entry`, with the place it waits in if it still
/// has one. The folder it went to is not touched.
pub fn forget_chat(entry: &Path) -> io::Result<()> {
    std::fs::remove_dir_all(entry)
}

/// The name a chat titled `title` gives its folder: its first words, as
/// many as fit, without what a filesystem refuses in a name; `Untitled`
/// for a title that leaves nothing.
pub fn chat_folder_name(title: &str) -> String {
    let cleaned: String = title
        .chars()
        .map(|c| {
            let refused = matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|');
            if refused || c.is_control() {
                ' '
            } else {
                c
            }
        })
        .collect();
    let mut name = String::new();
    for word in cleaned.split_whitespace() {
        if name.is_empty() {
            name = word.chars().take(NAME_MOST).collect();
        } else if name.chars().count() + 1 + word.chars().count() <= NAME_MOST {
            name.push(' ');
            name.push_str(word);
        } else {
            break;
        }
    }
    let name = name.trim_matches(|c: char| c == '.' || c.is_whitespace());
    if name.is_empty() {
        UNTITLED.to_owned()
    } else {
        name.to_owned()
    }
}

/// The folder a chat titled `title` gets in `location`: named by its
/// title, with a number after it while that name is taken there.
pub fn chat_folder(location: &Path, title: &str) -> PathBuf {
    let name = chat_folder_name(title);
    let mut folder = location.join(&name);
    for n in 2..1000 {
        if !folder.exists() {
            break;
        }
        folder = location.join(format!("{name} {n}"));
    }
    folder
}

/// Moves the folder `from` to `to`, which must not be there yet; its
/// parent is made if it is not. Renamed where one volume holds both, else
/// copied over and then removed.
pub fn move_folder(from: &Path, to: &Path) -> io::Result<()> {
    if to.exists() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("{} is there already", to.display()),
        ));
    }
    if let Some(parent) = to.parent() {
        std::fs::create_dir_all(parent)?;
    }
    match std::fs::rename(from, to) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::CrossesDevices => {
            if let Err(error) = copy_folder(from, to) {
                let _ = std::fs::remove_dir_all(to);
                return Err(error);
            }
            std::fs::remove_dir_all(from)
        }
        Err(error) => Err(error),
    }
}

/// Copies the files and folders of `from` into a new folder `to`. What is
/// neither (a socket kerfd left) is passed over.
fn copy_folder(from: &Path, to: &Path) -> io::Result<()> {
    std::fs::create_dir(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let target = to.join(entry.file_name());
        if kind.is_dir() {
            copy_folder(&entry.path(), &target)?;
        } else if kind.is_file() {
            std::fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}
