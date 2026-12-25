//! The project's content store and the files an edit writes beside the document.
//!
//! A blob is kept once, under its SHA-256, in `.gauge/cas/<sha256>`, and never changes. An
//! edit that writes project files besides `project.gauge` (the cast file, an asset an agent
//! attached) names each by the blob it holds after ([`FileChange`]); gauged journals that with
//! the edit and keeps the blob each file held before, so that undo and redo put the files
//! back as they put back the document. A blob is let go when nothing gauged keeps names it any
//! longer: its references are counted from the history and the proposals, never kept apart.
//!
//! An edit writes only into the places [`WRITABLE`] names and the cast file, never through a
//! link out of the project folder, never over a file the document's media is (by what the file
//! is, not how its name is spelled), and never a file bigger than [`MAX_FILE_BYTES`].
//!
//! The files of a change are written whole or not at all, with the journal: gauged notes what
//! they held ([`INTENT_FILE`]), writes each beside where it goes, puts each in place, and only
//! then journals the change. A file that cannot be put in place has those put in place before
//! it put back, and the change is refused; a stop on the way is put back at the next start,
//! unless the journal has the change ([`recover`]).

use crate::{io_error, ErrorCode, FileChange, Preimage, RuntimeError};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use unicode_normalization::UnicodeNormalization;

/// Where the blobs are, from the project folder.
pub const CAS_FOLDER: &str = ".gauge/cas";

/// The project's cast file, which an edit may write as well as the places of [`WRITABLE`].
pub const CAST_FILE: &str = gauge_engine::recipe::cast::FILE;

/// The folders of the project an edit may write a file in: those the engine keeps a project's
/// assets in (meshes, textures and projections in `assets/`, imported media in `media/`, the
/// guide and trust videos a solver writes in `guides/`, fields in `.gauge/fields/`).
pub const WRITABLE: &[&str] = &["assets/", "media/", "guides/", ".gauge/fields/"];

/// The most bytes a file an edit writes may hold, and a file it writes over: 256 MiB. gauged
/// keeps both in the content store, for undo to put back.
pub const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;

/// What the files of the change being written held before it, while it is written: what a
/// start puts back when a stop left the change written but not journaled.
pub const INTENT_FILE: &str = ".gauge-runtime.files";

/// What the name of a file a change is written to before it is put in place has in it.
const STAGED_MARK: &str = ".gauge-new";

/// Names a file of no folder may have on Windows, whatever follows them after a dot.
const DEVICE_NAMES: &[&str] = &[
    "con", "prn", "aux", "nul", "conin$", "conout$", "com0", "com1", "com2", "com3", "com4",
    "com5", "com6", "com7", "com8", "com9", "lpt0", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6",
    "lpt7", "lpt8", "lpt9",
];

/// The folder the blobs of the project in `directory` are kept in.
pub fn cas_dir(directory: &Path) -> PathBuf {
    directory.join(CAS_FOLDER)
}

/// The SHA-256 of `bytes`, as the store names a blob.
pub fn blob_name(bytes: &[u8]) -> String {
    crate::store::sha256_hex(bytes)
}

fn too_big(what: &str) -> RuntimeError {
    RuntimeError::new(
        ErrorCode::InvalidRequest,
        format!(
            "{what} holds more than {} MiB, the most an edit writes",
            MAX_FILE_BYTES / (1024 * 1024)
        ),
    )
}

/// A new file at `path`, made here and now: never one there already, nor through a link
/// someone put by that name.
fn create_new(path: &Path) -> Result<File, RuntimeError> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(io_error)
}

/// A name for a file on its way, beside `path`, that no one could have put there before.
fn on_its_way(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("file");
    path.with_file_name(format!(
        ".{name}{STAGED_MARK}-{}",
        crate::author::random_id()
    ))
}

/// The folder the blobs of the project in `directory` are kept in, made where it is not yet:
/// refused where it, or `.gauge` above it, is a link, is no folder, or is not inside the
/// project folder. A project comes from anywhere, and a store that leads out of it would have
/// what an agent attaches written wherever it points, before anyone reviews it.
fn store_folder(directory: &Path) -> Result<PathBuf, RuntimeError> {
    store_folder_made(directory, true)
}

/// The store folder, as [`store_folder`] checks it, to read or let go of a blob in: never
/// made, and refused where it is not there.
fn store_folder_there(directory: &Path) -> Result<PathBuf, RuntimeError> {
    store_folder_made(directory, false)
}

fn store_folder_made(directory: &Path, make: bool) -> Result<PathBuf, RuntimeError> {
    let refused = |why: &str| {
        RuntimeError::new(
            ErrorCode::InvalidRequest,
            format!("the content store `{CAS_FOLDER}` cannot be written: {why}"),
        )
    };
    let root = gauge_paths::canonicalize(directory).map_err(io_error)?;
    let mut folder = directory.to_path_buf();
    for part in CAS_FOLDER.split('/') {
        folder.push(part);
        match fs::symlink_metadata(&folder) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(refused(&format!("`{}` is a link", folder.display())))
            }
            Ok(meta) if !meta.is_dir() => {
                return Err(refused(&format!("`{}` is no folder", folder.display())))
            }
            Ok(_) => {}
            Err(error) if absent(&error) && !make => return Err(io_error(error)),
            Err(error) if absent(&error) => match fs::create_dir(&folder) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    if fs::symlink_metadata(&folder)
                        .is_ok_and(|meta| meta.file_type().is_symlink() || !meta.is_dir())
                    {
                        return Err(refused(&format!(
                            "`{}` was made a link or a file",
                            folder.display()
                        )));
                    }
                }
                Err(error) => return Err(io_error(error)),
            },
            Err(error) => return Err(io_error(error)),
        }
    }
    let real = gauge_paths::canonicalize(&folder).map_err(io_error)?;
    if !real.starts_with(&root) {
        return Err(refused("it is outside the project folder"));
    }
    Ok(folder)
}

/// Whether the store at `folder` holds the blob `name` whole: a file there, no link, that
/// holds what its name says. One cut short, changed, or a link someone put by that name is
/// not, and is written again.
fn holds_whole(folder: &Path, name: &str) -> bool {
    let path = folder.join(name);
    fs::symlink_metadata(&path).is_ok_and(|meta| meta.file_type().is_file())
        && hash_file(&path).is_ok_and(|held| held.is_some_and(|(held, _)| held == name))
}

/// Keep `bytes` in the store of the project in `directory`, and say its name. A blob that is
/// there already, whole (read back and checked against its name), is left as it is; any other
/// file by its name is replaced. It is written to a file of a name no one could have put
/// there before, never through a link, and moved into place.
pub fn put(directory: &Path, bytes: &[u8]) -> Result<String, RuntimeError> {
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(too_big("a file"));
    }
    let name = blob_name(bytes);
    let folder = store_folder(directory)?;
    if holds_whole(&folder, &name) {
        return Ok(name);
    }
    let staged = folder.join(format!(".put-{}", crate::author::random_id()));
    let written = (|| {
        let mut out = create_new(&staged)?;
        out.write_all(bytes).map_err(io_error)?;
        out.sync_all().map_err(io_error)
    })();
    if let Err(error) = written {
        let _ = fs::remove_file(&staged);
        return Err(error);
    }
    place(&folder, &staged, &name)?;
    Ok(name)
}

/// Move the blob staged at `staged` into place under `name`, and drop the staged file where
/// that cannot be done. Another put of the same bytes may be placing its own at the same
/// moment, or reading the one it has just placed, and Windows will not replace a file someone
/// holds open: the store holds the blob either way, so once it is there, whole, this put has
/// done what it was asked. It is tried a few times, for the other may be half-way.
fn place(folder: &Path, staged: &Path, name: &str) -> Result<(), RuntimeError> {
    const TRIES: u64 = 5;
    let mut tried = 0;
    loop {
        let Err(error) = crate::store::replace_file(staged, &folder.join(name)) else {
            // Its name in the folder is kept as the blob is, before anything names it.
            crate::store::sync_parent_dir(folder);
            return Ok(());
        };
        if holds_whole(folder, name) {
            let _ = fs::remove_file(staged);
            return Ok(());
        }
        tried += 1;
        if tried == TRIES {
            let _ = fs::remove_file(staged);
            return Err(error);
        }
        std::thread::sleep(std::time::Duration::from_millis(10 * tried));
    }
}

/// Keep what the file at `source` holds in the store of the project in `directory`, read a
/// piece at a time, and say its name and length. Refused for a file over [`MAX_FILE_BYTES`].
/// A blob of that name the store holds already, whole, is left as it is.
pub fn put_file(directory: &Path, source: &Path) -> Result<(String, u64), RuntimeError> {
    let mut file = File::open(source).map_err(io_error)?;
    if file.metadata().map_err(io_error)?.len() > MAX_FILE_BYTES {
        return Err(too_big(&format!("`{}`", source.display())));
    }
    let folder = store_folder(directory)?;
    let staged = folder.join(format!(".put-{}", crate::author::random_id()));
    let copied = (|| {
        let mut out = create_new(&staged)?;
        let (name, length) = copy_hashing(&mut file, &mut out)?;
        out.sync_all().map_err(io_error)?;
        Ok((name, length))
    })();
    let (name, length) = match copied {
        Ok(copied) => copied,
        Err(error) => {
            let _ = fs::remove_file(&staged);
            return Err(error);
        }
    };
    if holds_whole(&folder, &name) {
        let _ = fs::remove_file(&staged);
    } else {
        place(&folder, &staged, &name)?;
    }
    Ok((name, length))
}

/// Copy `from` into `to` a piece at a time, and say the SHA-256 and length of what it copied.
/// Refused past [`MAX_FILE_BYTES`].
fn copy_hashing(from: &mut impl Read, to: &mut impl Write) -> Result<(String, u64), RuntimeError> {
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 16];
    let mut length = 0u64;
    loop {
        let read = from.read(&mut buffer).map_err(io_error)?;
        if read == 0 {
            break;
        }
        length += read as u64;
        if length > MAX_FILE_BYTES {
            return Err(too_big("a file"));
        }
        hasher.update(&buffer[..read]);
        to.write_all(&buffer[..read]).map_err(io_error)?;
    }
    let name = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok((name, length))
}

/// The SHA-256 and length of the file at `path`, read a piece at a time; none where there is
/// no file. Refused past [`MAX_FILE_BYTES`].
pub fn hash_file(path: &Path) -> Result<Option<(String, u64)>, RuntimeError> {
    match File::open(path) {
        Ok(mut file) => copy_hashing(&mut file, &mut std::io::sink()).map(Some),
        Err(error) if absent(&error) => Ok(None),
        Err(error) => Err(io_error(error)),
    }
}

/// Whether `error` says there is no such file: none, or a file where a folder on its way would
/// be.
fn absent(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
    )
}

/// What the file `path` of the project in `directory` holds now, as a change records it.
pub fn preimage(directory: &Path, path: &str) -> Result<Preimage, RuntimeError> {
    check_on_disk(directory, path)?;
    Ok(Preimage {
        sha256: hash_file(&directory.join(path))?.map(|(name, _)| name),
    })
}

/// How many bytes the blob `name` holds, where the store has it.
pub fn blob_len(directory: &Path, name: &str) -> Option<u64> {
    check_name(name).ok()?;
    fs::symlink_metadata(store_folder_there(directory).ok()?.join(name))
        .ok()
        .filter(|meta| meta.file_type().is_file())
        .map(|meta| meta.len())
}

/// What the blob `name` holds, read back and checked against its name.
pub fn get(directory: &Path, name: &str) -> Result<Vec<u8>, RuntimeError> {
    check_name(name)?;
    let no_blob = |why: String| {
        RuntimeError::new(
            ErrorCode::InvalidRequest,
            format!("the content store has no blob {name}: {why}"),
        )
    };
    let path = store_folder_there(directory)
        .map_err(|error| no_blob(error.message))?
        .join(name);
    if fs::symlink_metadata(&path).is_ok_and(|meta| !meta.file_type().is_file()) {
        return Err(no_blob("what is there by its name is no file".into()));
    }
    let bytes = fs::read(&path).map_err(|error| no_blob(error.to_string()))?;
    if blob_name(&bytes) != name {
        return Err(RuntimeError::new(
            ErrorCode::InvalidJournal,
            format!("blob {name} in the content store does not hold what its name says"),
        ));
    }
    Ok(bytes)
}

/// Whether the store holds the blob `name`.
pub fn has(directory: &Path, name: &str) -> bool {
    check_name(name).is_ok()
        && store_folder_there(directory).is_ok_and(|folder| {
            fs::symlink_metadata(folder.join(name)).is_ok_and(|meta| meta.file_type().is_file())
        })
}

fn check_name(name: &str) -> Result<(), RuntimeError> {
    if name.len() == 64
        && name
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    {
        Ok(())
    } else {
        Err(RuntimeError::new(
            ErrorCode::InvalidRequest,
            format!("`{name}` is not a blob's name: 64 lowercase hex digits of its SHA-256"),
        ))
    }
}

/// `path` as a file system that does not tell letters' cases, or a character's composed and
/// decomposed spellings, apart reads it: what two spellings of one file have the same of.
pub fn folded(path: &str) -> String {
    path.nfc().collect::<String>().to_lowercase()
}

/// Whether `character` changes how text around it reads without being seen: a control
/// (Unicode `Cc`), a format character (`Cf`, the direction marks and isolates among them), or a
/// line or paragraph separator. A path with one can say other than it is in a diff.
fn unseen(character: char) -> bool {
    let code = u32::from(character);
    character.is_control()
        || matches!(
            code,
            0x00AD
                | 0x0600..=0x0605
                | 0x061C
                | 0x06DD
                | 0x070F
                | 0x0890..=0x0891
                | 0x08E2
                | 0x180E
                | 0x200B..=0x200F
                | 0x2028..=0x202E
                | 0x2060..=0x2064
                | 0x2066..=0x206F
                | 0xFEFF
                | 0xFFF9..=0xFFFB
                | 0x110BD
                | 0x110CD
                | 0x13430..=0x1343F
                | 0x1BCA0..=0x1BCA3
                | 0x1D173..=0x1D17A
                | 0xE0001
                | 0xE0020..=0xE007F
        )
}

/// Refuses a file an edit may not write, by its name: one outside the project folder, the
/// document, what gauged keeps of its own or the store (in any case of letters, as a file
/// system that does not tell them apart reads them), and anything outside the cast file and
/// the places [`WRITABLE`] names. A name is refused, on every system, where any system would
/// read it as another than it says: an empty part (`a//b`), a `:`, a part that ends in a dot
/// or a space, a device's name (`NUL`, `COM1.txt`), and a character that is not seen.
pub fn check_path(path: &str) -> Result<(), RuntimeError> {
    let refused = |why: String| {
        Err(RuntimeError::new(
            ErrorCode::InvalidRequest,
            format!("an edit cannot write `{}`: {why}", path.escape_debug()),
        ))
    };
    let relative = Path::new(path);
    if path.is_empty()
        || path.contains('\\')
        || path.ends_with('/')
        || !relative
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
    {
        return refused("a file is named from the project folder, inside it, with `/`".into());
    }
    if path.chars().any(unseen) {
        return refused("its name has a control, format or direction character in it".into());
    }
    for part in path.split('/') {
        if part.is_empty() {
            return refused("its name has an empty part".into());
        }
        if part.contains(':') {
            return refused("a `:` names a stream or a drive, not a file".into());
        }
        if part.ends_with('.') || part.ends_with(' ') {
            return refused("a part that ends in a dot or a space is read without it".into());
        }
        let stem = part
            .split('.')
            .next()
            .unwrap_or(part)
            .trim_end()
            .to_lowercase();
        if DEVICE_NAMES.contains(&stem.as_str()) {
            return refused(format!("`{part}` is a device's name"));
        }
    }
    let folded = folded(path);
    if folded == crate::store::PROJECT_FILE {
        return refused("the document changes by the edit's operations".into());
    }
    if folded.starts_with(".gauge-runtime") {
        return refused("gauged keeps that file itself".into());
    }
    if folded == CAS_FOLDER || folded.starts_with(&format!("{CAS_FOLDER}/")) {
        return refused("the content store is written by content".into());
    }
    if folded.contains(STAGED_MARK) {
        return refused("gauged writes a file by that name on its way".into());
    }
    if path == CAST_FILE {
        return Ok(());
    }
    if !WRITABLE
        .iter()
        .any(|place| path.starts_with(place) && path.len() > place.len())
    {
        return refused(format!(
            "an edit writes the cast file `{CAST_FILE}` and files under {}",
            WRITABLE
                .iter()
                .map(|place| format!("`{place}`"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    // A dot-folder or dot-file is a tool's own (`.git/`), but for `.gauge/fields/` itself.
    let below = WRITABLE
        .iter()
        .find(|place| path.starts_with(*place))
        .map_or(path, |place| &path[place.len()..]);
    if below.split('/').any(|part| part.starts_with('.')) {
        return refused("a hidden file or folder is a tool's own".into());
    }
    Ok(())
}

/// Where the file `path` of the project in `directory` really is, from the project folder,
/// with `/`: the deepest part of it that is there read through every link, and the rest of it
/// as it is spelled. Refused where that is outside the project folder, or the file itself is
/// a link.
pub fn real_path(directory: &Path, path: &str) -> Result<String, RuntimeError> {
    let refused = |why: &str| {
        RuntimeError::new(
            ErrorCode::InvalidRequest,
            format!("an edit cannot write `{}`: {why}", path.escape_debug()),
        )
    };
    let root = gauge_paths::canonicalize(directory).map_err(io_error)?;
    let target = directory.join(path);
    if fs::symlink_metadata(&target).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err(refused("it is a link"));
    }
    let mut there = target;
    let mut rest = Vec::new();
    let real = loop {
        match gauge_paths::canonicalize(&there) {
            Ok(real) => break real,
            Err(error) if absent(&error) => {
                let (Some(name), Some(parent)) = (
                    there.file_name().map(ToOwned::to_owned),
                    there.parent().map(Path::to_path_buf),
                ) else {
                    return Err(refused("it is not a file in the project folder"));
                };
                rest.push(name);
                there = parent;
            }
            Err(error) => return Err(io_error(error)),
        }
    };
    let Ok(inside) = real.strip_prefix(&root) else {
        return Err(refused(
            "a folder on its way is a link out of the project folder",
        ));
    };
    let mut parts: Vec<String> = inside
        .components()
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect();
    parts.extend(
        rest.into_iter()
            .rev()
            .map(|name| name.to_string_lossy().into_owned()),
    );
    Ok(parts.join("/"))
}

/// Refuses a file `path` of the project in `directory` would be written through a link: out of
/// the project folder, or to a place in it an edit may not write. Where a link inside the
/// project lies on its way (`assets` a link to `.git`), the file it really is must be one an
/// edit may write as well ([`check_path`] of [`real_path`]): an allowed name does not make the
/// file it leads to allowed. Nor is a file with another name ([`check_one_name`]).
pub fn check_on_disk(directory: &Path, path: &str) -> Result<(), RuntimeError> {
    check_one_name(directory, path)?;
    let real = real_path(directory, path)?;
    if real != path
        && let Err(error) = check_path(&real)
    {
        return Err(RuntimeError::new(
            ErrorCode::InvalidRequest,
            format!(
                "an edit cannot write `{}`: a link on its way makes it `{}`, which {}",
                path.escape_debug(),
                real.escape_debug(),
                error
                    .message
                    .split_once("`: ")
                    .map_or(error.message.as_str(), |(_, why)| why)
            ),
        ));
    }
    Ok(())
}

/// Refuses a file `path` of the project in `directory` that is there by another name as well
/// (a hard link): what is written to it is written to that other name too, which may be the
/// document, gauged's journal or its note, a file under `.git`, or one outside the project, and
/// no name says which. Gauge makes no such file; the store's blobs are written by content and
/// are never checked here. Told by the count of a file's names, on Unix; a system that does
/// not tell it (Windows, to the standard library) is not checked.
pub fn check_one_name(directory: &Path, path: &str) -> Result<(), RuntimeError> {
    #[cfg(unix)]
    if let Ok(meta) = fs::symlink_metadata(directory.join(path)) {
        use std::os::unix::fs::MetadataExt;
        if meta.file_type().is_file() && meta.nlink() > 1 {
            return Err(RuntimeError::new(
                ErrorCode::InvalidRequest,
                format!(
                    "an edit cannot write `{}`: the file has another name as well (a hard \
                     link), and what is written to it would be written there too",
                    path.escape_debug()
                ),
            ));
        }
    }
    #[cfg(not(unix))]
    let _ = (directory, path);
    Ok(())
}

/// Check every change of `files` before an edit that writes them is kept: each path one an
/// edit may write, once however it is spelled, not through a link, each blob in the store and
/// not too big, and lines to merge only for the cast file.
pub fn check_changes(directory: &Path, files: &[FileChange]) -> Result<(), RuntimeError> {
    let mut seen = BTreeSet::new();
    for change in files {
        check_path(&change.path)?;
        check_on_disk(directory, &change.path)?;
        if !seen.insert(folded(&change.path)) {
            return Err(RuntimeError::new(
                ErrorCode::InvalidRequest,
                format!(
                    "`{}` is written twice by one edit, as a file system that does not tell \
                     letters' cases apart reads it",
                    change.path
                ),
            ));
        }
        if !change.lines.is_empty() && change.path != CAST_FILE {
            return Err(RuntimeError::new(
                ErrorCode::InvalidRequest,
                format!(
                    "only the cast file `{CAST_FILE}` takes lines to merge, not `{}`",
                    change.path
                ),
            ));
        }
        if let Some(name) = &change.sha256 {
            if !has(directory, name) {
                check_name(name)?;
                return Err(RuntimeError::new(
                    ErrorCode::InvalidRequest,
                    format!(
                        "`{}` would hold blob {name}, which the content store does not have",
                        change.path
                    ),
                ));
            }
            if blob_len(directory, name).is_some_and(|length| length > MAX_FILE_BYTES) {
                return Err(too_big(&format!("`{}`", change.path)));
            }
        }
    }
    Ok(())
}

/// What tells the file `path` is (or would be, written) from every other: where it is, read
/// through every link and spelled as a file system that does not tell cases apart reads it
/// (each part without a trailing dot or space, as Windows reads it); and on Unix, for a file
/// that is there, its device and inode, which every name of it shares.
fn identities(path: &Path) -> BTreeSet<String> {
    let mut there = path.to_path_buf();
    let mut rest = Vec::new();
    let real = loop {
        match gauge_paths::canonicalize(&there) {
            Ok(real) => break real,
            Err(_) => match (there.file_name().map(ToOwned::to_owned), there.parent()) {
                (Some(name), Some(parent)) => {
                    rest.push(name);
                    there = parent.to_path_buf();
                }
                _ => break there,
            },
        }
    };
    let mut whole = real;
    for name in rest.into_iter().rev() {
        whole.push(name);
    }
    let parts: Vec<String> = whole
        .components()
        .map(|part| {
            folded(&part.as_os_str().to_string_lossy())
                .trim_end_matches(['.', ' '])
                .to_owned()
        })
        .collect();
    let name = format!("name:{}", parts.join("/"));
    #[cfg(unix)]
    let inode = fs::metadata(path).ok().map(|meta| {
        use std::os::unix::fs::MetadataExt;
        format!("inode:{}:{}", meta.dev(), meta.ino())
    });
    #[cfg(not(unix))]
    let inode: Option<String> = None;
    std::iter::once(name).chain(inode).collect()
}

/// Refuses a change of `files` that writes over a file a media of `project` is: the footage
/// an edit is made of is the person's. A file is told by what it is ([`identities`]), not by
/// how its name is spelled: another case of its letters, a link to its folder, another name of
/// it (a hard link) are each that file.
pub fn check_not_media(
    directory: &Path,
    project: &gauge_model::Project,
    files: &[FileChange],
) -> Result<(), RuntimeError> {
    if files.is_empty() {
        return Ok(());
    }
    let media: BTreeSet<String> = project
        .media
        .iter()
        .map(|media| directory.join(&media.path))
        .filter(|path| fs::symlink_metadata(path).is_ok())
        .flat_map(|path| identities(&path))
        .collect();
    for change in files {
        if !identities(&directory.join(&change.path)).is_disjoint(&media) {
            return Err(RuntimeError::new(
                ErrorCode::InvalidRequest,
                format!(
                    "an edit cannot write over `{}`: a media of the project is that file",
                    change.path
                ),
            ));
        }
    }
    Ok(())
}

/// What the files `paths` name hold now, each kept in the store: what an undo puts back.
pub fn snapshot(
    directory: &Path,
    paths: impl IntoIterator<Item = impl AsRef<str>>,
) -> Result<Vec<FileChange>, RuntimeError> {
    paths
        .into_iter()
        .map(|path| {
            let path = path.as_ref();
            check_on_disk(directory, path)?;
            let source = directory.join(path);
            let sha256 = if source.is_file() {
                Some(put_file(directory, &source)?.0)
            } else if source.exists() {
                return Err(RuntimeError::new(
                    ErrorCode::InvalidRequest,
                    format!("an edit cannot write `{path}`: it is a folder"),
                ));
            } else {
                None
            };
            Ok(FileChange {
                path: path.to_owned(),
                sha256,
                ..FileChange::default()
            })
        })
        .collect()
}

/// What [`INTENT_FILE`] keeps while a change's files are written: the journal record that
/// will keep the change, the files written on their way, and what the files held before.
#[derive(Debug, Serialize, Deserialize)]
struct Intent {
    sequence: u64,
    temporaries: Vec<String>,
    before: Vec<FileChange>,
    /// Whether the journal may keep the change after all: its append failed, and cutting the
    /// journal back did too. Only a start, which reads the journal, decides such a change.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    unsure: bool,
}

/// What a test has happen just before a file is put in place: given the file's path, it may
/// change the file, and says whether putting it in place fails.
#[cfg(test)]
pub(crate) type PlacingHook = Box<dyn FnMut(&str) -> bool>;

#[cfg(test)]
thread_local! {
    static BEFORE_PLACING: std::cell::RefCell<Option<PlacingHook>> =
        std::cell::RefCell::new(None);
}

/// Have `hook` run just before each file a change writes is put in place, on this thread: it
/// may change the file there, and putting it in place fails where it says so.
#[cfg(test)]
pub(crate) fn before_placing(hook: Option<PlacingHook>) {
    BEFORE_PLACING.with(|placing| *placing.borrow_mut() = hook);
}

/// The files of a change, each written beside where it goes and not yet in its place, with
/// what each held before: what [`Staged::publish`] puts in place, and puts back where it
/// cannot.
#[derive(Debug, Default)]
pub struct Staged {
    directory: PathBuf,
    /// Each file to write: where it was written on its way, and its path.
    renames: Vec<(PathBuf, String)>,
    removals: Vec<String>,
    before: Vec<FileChange>,
    placed: Vec<String>,
    intent: bool,
}

/// Write each file `files` says beside where it goes, checked as an edit's are, after noting
/// in [`INTENT_FILE`] what `before` says each held, for the journal record `sequence`; refused,
/// with nothing left behind, where one cannot be. A file that holds it already is not written.
///
/// What an earlier change noted there, and could not put back, is put back first: the
/// journal, which holds records to `sequence - 1`, does not keep it. Until it is, and while
/// the journal may keep one whose append failed ([`Staged::leave_for_next_start`]), no change
/// is written, with files or without: one written over the note would leave that change's
/// files never put back, and one journaled meanwhile would take its place in the journal.
pub fn stage(
    directory: &Path,
    project: &gauge_model::Project,
    files: &[FileChange],
    before: &[FileChange],
    sequence: u64,
) -> Result<Staged, RuntimeError> {
    settle_waiting(directory, project, sequence.saturating_sub(1))?;
    let mut staged = Staged {
        directory: directory.to_path_buf(),
        before: before.to_vec(),
        ..Staged::default()
    };
    if files.is_empty() {
        return Ok(staged);
    }
    let mut planned = Vec::new();
    for change in files {
        check_path(&change.path)?;
        check_on_disk(directory, &change.path)?;
        let path = directory.join(&change.path);
        match &change.sha256 {
            Some(name) => {
                check_name(name)?;
                if !hash_file(&path)?.is_some_and(|(now, _)| now == *name) {
                    planned.push((on_its_way(&path), change.path.clone(), name.clone()));
                }
            }
            None => staged.removals.push(change.path.clone()),
        }
    }
    let intent = Intent {
        unsure: false,
        sequence,
        temporaries: planned
            .iter()
            .map(|(temporary, ..)| {
                temporary
                    .strip_prefix(directory)
                    .unwrap_or(temporary)
                    .to_string_lossy()
                    .into_owned()
            })
            .collect(),
        before: before.to_vec(),
    };
    write_intent(directory, &intent)?;
    staged.intent = true;
    for (temporary, relative, name) in planned {
        if let Err(error) = write_on_its_way(directory, &relative, &temporary, &name) {
            staged.discard();
            return Err(error);
        }
        staged.renames.push((temporary, relative));
    }
    Ok(staged)
}

/// Put back what an earlier change noted in [`INTENT_FILE`] and could not, where the journal,
/// holding records to `journaled`, does not keep it ([`settle_intent`]); refused while only a
/// start can tell whether the journal keeps it.
fn settle_waiting(
    directory: &Path,
    project: &gauge_model::Project,
    journaled: u64,
) -> Result<(), RuntimeError> {
    settle_intent(directory, journaled, Some(project), false)
}
fn write_intent(directory: &Path, intent: &Intent) -> Result<(), RuntimeError> {
    let bytes = serde_json::to_vec(intent)
        .map_err(|error| RuntimeError::new(ErrorCode::SerializeError, error.to_string()))?;
    crate::store::write_bytes_atomic(&directory.join(INTENT_FILE), &bytes)
}

fn remove_intent(directory: &Path) {
    let _ = fs::remove_file(directory.join(INTENT_FILE));
    crate::store::sync_parent_dir(directory);
}

/// Write the blob `name` to `temporary`, beside the project's file `relative`, made new. The
/// folders on its way are checked just before; a folder swapped for a link after that check
/// is the window [`Staged::place`] says is narrowed and not closed.
fn write_on_its_way(
    directory: &Path,
    relative: &str,
    temporary: &Path,
    name: &str,
) -> Result<(), RuntimeError> {
    if let Some(parent) = temporary.parent() {
        fs::create_dir_all(parent).map_err(io_error)?;
    }
    // Made now, a folder on its way may not be a link out.
    check_on_disk(directory, relative)?;
    let copied = (|| {
        let no_blob = |why: String| {
            RuntimeError::new(
                ErrorCode::InvalidRequest,
                format!("the content store has no blob {name}: {why}"),
            )
        };
        let blob = store_folder_there(directory)
            .map_err(|error| no_blob(error.message))?
            .join(name);
        if fs::symlink_metadata(&blob).is_ok_and(|meta| !meta.file_type().is_file()) {
            return Err(no_blob("what is there by its name is no file".into()));
        }
        let mut from = File::open(&blob).map_err(|error| no_blob(error.to_string()))?;
        let mut to = create_new(temporary)?;
        let (written, _) = copy_hashing(&mut from, &mut to)?;
        to.sync_all().map_err(io_error)?;
        if written != *name {
            return Err(RuntimeError::new(
                ErrorCode::InvalidJournal,
                format!("blob {name} in the content store does not hold what its name says"),
            ));
        }
        Ok(())
    })();
    if copied.is_err() {
        let _ = fs::remove_file(temporary);
    }
    copied
}

impl Staged {
    /// Take back what [`stage`] wrote.
    pub fn discard(mut self) {
        for (temporary, _) in std::mem::take(&mut self.renames) {
            let _ = fs::remove_file(temporary);
        }
        if self.intent {
            remove_intent(&self.directory);
        }
    }

    /// What the file `path` held before the change, as [`stage`] was told.
    fn was(&self, path: &str) -> Option<&FileChange> {
        self.before.iter().find(|before| before.path == path)
    }

    /// Put each file in its place, and remove each the change removes. Each is read once more
    /// just before, and must still hold what it held before the change: one changed since by
    /// someone else is not written over. Where one cannot be put in place, those put in place
    /// before it are put back as they were, and the change is refused.
    pub fn publish(&mut self) -> Result<(), RuntimeError> {
        let renames = std::mem::take(&mut self.renames);
        let removals = std::mem::take(&mut self.removals);
        let mut failed = None;
        let mut left = Vec::new();
        for (temporary, path) in renames {
            if failed.is_some() {
                left.push(temporary);
                continue;
            }
            match self.place(&path, Some(&temporary)) {
                Ok(()) => self.placed.push(path),
                Err(error) => {
                    left.push(temporary);
                    failed = Some(error);
                }
            }
        }
        if failed.is_none() {
            for path in removals {
                match self.place(&path, None) {
                    Ok(()) => self.placed.push(path),
                    Err(error) => {
                        failed = Some(error);
                        break;
                    }
                }
            }
        }
        for temporary in left {
            let _ = fs::remove_file(temporary);
        }
        let Some(error) = failed else {
            return Ok(());
        };
        Err(match self.roll_back() {
            Ok(()) => error,
            Err(back) => RuntimeError::new(
                error.code,
                format!(
                    "{}; and not every file it had written could be put back ({}): the next \
                     start puts them back",
                    error.message, back.message
                ),
            ),
        })
    }

    /// Put the file `path` in place from `temporary`, or remove it without one, where it still
    /// holds what it held before the change.
    ///
    /// The file is read, and the folders on its way checked, just before the rename, but not
    /// at the same instant: a process on this machine that changes the file, or swaps a folder
    /// on its way for a link, between the two still has it written over or written through.
    /// No portable call renames only if a file holds what it did (nor opens a folder path
    /// without following links, on every system gauged runs on), so the window is narrowed to
    /// those few calls and not closed. That is accepted: it takes a process racing gauged as
    /// the same user, which could write the file itself anyway; what it guards against is the
    /// person's own app saving the file while an edit is written, which is not that fast.
    ///
    /// This narrowing is this function's, for the files an edit writes. A tool's output is
    /// checked once, as the tool takes its name (`safe_project_output` in gauge-tools), and then
    /// written, often in place by a renderer, with no check just before: its window is that
    /// whole write.
    fn place(&self, path: &str, temporary: Option<&Path>) -> Result<(), RuntimeError> {
        let target = self.directory.join(path);
        #[cfg(test)]
        let fails = BEFORE_PLACING
            .with(|placing| placing.borrow_mut().as_mut().is_some_and(|hook| hook(path)));
        let now = hash_file(&target)?.map(|(name, _)| name);
        if let Some(was) = self.was(path)
            && was.lines.is_empty()
            && now != was.sha256
        {
            return Err(RuntimeError::new(
                ErrorCode::ProposalStale,
                format!(
                    "`{path}` was changed by someone else while this edit was being written: \
                     nothing of it was written"
                ),
            ));
        }
        #[cfg(test)]
        if fails {
            return Err(RuntimeError::new(
                ErrorCode::IoError,
                format!("`{path}` could not be put in place (as a test asked)"),
            ));
        }
        check_on_disk(&self.directory, path)?;
        match temporary {
            Some(temporary) => crate::store::replace_file(temporary, &target)?,
            None => match fs::remove_file(&target) {
                Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                    return Err(io_error(error))
                }
                _ => {}
            },
        }
        if let Some(parent) = target.parent() {
            crate::store::sync_parent_dir(parent);
        }
        Ok(())
    }

    /// Put each file put in place back as it was before the change.
    fn roll_back(&mut self) -> Result<(), RuntimeError> {
        let placed = std::mem::take(&mut self.placed);
        let back: Vec<FileChange> = placed
            .iter()
            .filter_map(|path| self.was(path).cloned())
            .collect();
        write_now(&self.directory, &back, None)?;
        remove_intent(&self.directory);
        self.intent = false;
        Ok(())
    }

    /// Take back what was put in place, once the journal could not keep the change.
    pub fn take_back(mut self) -> Result<(), RuntimeError> {
        self.roll_back()
    }

    /// Leave what was put in place, and the note of what it held, for the next start to keep
    /// or put back by what the journal holds: the journal may keep the change, whose append
    /// failed, after all. Nothing more is written until then ([`stage`]).
    pub fn leave_for_next_start(mut self) {
        if self.intent
            && let Ok(bytes) = fs::read(self.directory.join(INTENT_FILE))
            && let Ok(mut intent) = serde_json::from_slice::<Intent>(&bytes)
        {
            intent.unsure = true;
            if let Err(error) = write_intent(&self.directory, &intent) {
                log::warn!(
                    "the note of an unsettled change was not marked: {}",
                    error.message
                );
            }
        }
        self.intent = false;
    }

    /// Done: the journal keeps the change, so nothing is to be put back.
    pub fn settle(self) {
        if self.intent {
            remove_intent(&self.directory);
        }
    }
}

/// Have each file of `files` hold what it says now, written beside and put in place, or
/// removed where it says none: what is put back, with nothing journaled to say otherwise.
/// Each is checked as an edit's file is, and, where `project` is given, is never a media of it.
fn write_now(
    directory: &Path,
    files: &[FileChange],
    project: Option<&gauge_model::Project>,
) -> Result<(), RuntimeError> {
    let mut first_error = None;
    for change in files {
        if !change.lines.is_empty() {
            continue;
        }
        let done = (|| {
            check_path(&change.path)?;
            check_on_disk(directory, &change.path)?;
            if let Some(project) = project {
                check_not_media(directory, project, std::slice::from_ref(change))?;
            }
            let target = directory.join(&change.path);
            match &change.sha256 {
                Some(name) => {
                    if hash_file(&target)?.is_some_and(|(now, _)| now == *name) {
                        return Ok(());
                    }
                    let temporary = on_its_way(&target);
                    write_on_its_way(directory, &change.path, &temporary, name)?;
                    crate::store::replace_file(&temporary, &target).inspect_err(|_| {
                        let _ = fs::remove_file(&temporary);
                    })
                }
                None => match fs::remove_file(&target) {
                    Err(error) if !absent(&error) => Err(io_error(error)),
                    _ => Ok(()),
                },
            }
        })();
        if let Err(error) = done {
            first_error.get_or_insert(error);
        }
    }
    first_error.map_or(Ok(()), Err)
}

/// Have the files of `files` hold what each says, each written whole or not at all, and
/// removed where it says none. A file that holds it already is not written again.
pub fn materialize(directory: &Path, files: &[FileChange]) -> Result<(), RuntimeError> {
    for change in files {
        check_path(&change.path)?;
        check_on_disk(directory, &change.path)?;
    }
    write_now(directory, files, None)
}

/// What is done with a note in [`INTENT_FILE`], at a start (`starting`) or before a change is
/// written, where the journal holds records to `journaled`:
/// - none there: nothing;
/// - one that matches no change gauged could have left (not a plain file, not read as a note,
///   of a record neither the journal's last nor its next, or naming a file an edit may not
///   write): set aside by a name of its own, never followed nor deleted, with a warning that
///   names it, and the project opens as its journal says;
/// - the note of the change the journal keeps (its last record): its files stay as they are;
/// - the note of the next record, which the journal does not keep: each file is put back as it
///   was before, checked as an edit's file is and never over a media of `project`. One that
///   cannot be (its blob gone from the store, or not read now) is refused with what the person
///   can do, and the note stays: nothing is written until a later try puts them back. A note
///   gauged wrote names only blobs it kept first, so one whose blob is gone is still taken as
///   gauged's: setting it aside would keep files half written by a change the journal does not
///   hold.
///
/// Its files written on their way are taken away, through no link. A note whose journal append
/// may have landed (`unsure`) is decided only by a start, which reads the journal; one the start
/// finds the journal does not keep, and cannot put back, is kept as a note of the next record,
/// so each change after it refuses saying what the person can do.
pub(crate) fn settle_intent(
    directory: &Path,
    journaled: u64,
    project: Option<&gauge_model::Project>,
    starting: bool,
) -> Result<(), RuntimeError> {
    let path = directory.join(INTENT_FILE);
    let Ok(meta) = fs::symlink_metadata(&path) else {
        return Ok(());
    };
    let read = meta
        .file_type()
        .is_file()
        .then(|| fs::read(&path).ok())
        .flatten()
        .and_then(|bytes| serde_json::from_slice::<Intent>(&bytes).ok());
    let Some(mut intent) = read.filter(|intent| of_this_journal(intent, journaled)) else {
        set_aside(directory, &path);
        return Ok(());
    };
    if intent.unsure && !starting {
        return Err(RuntimeError::new(
            ErrorCode::IoError,
            format!(
                "the files of an earlier change, noted in `{INTENT_FILE}`, wait for the next \
                 start of gauged to keep or put back by what the journal keeps; nothing is \
                 written until then"
            ),
        ));
    }
    for temporary in &intent.temporaries {
        let named_so = Path::new(temporary)
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with('.') && name.contains(STAGED_MARK));
        // Only where the name leads to itself: no link on its way, nor at it.
        if named_so && real_path(directory, temporary).is_ok_and(|real| real == *temporary) {
            let _ = fs::remove_file(directory.join(temporary));
        }
    }
    if intent.sequence > journaled {
        if let Err(error) = write_now(directory, &intent.before, project) {
            log::warn!(
                "the files of a change a stop left unjournaled were not all put back: {}",
                error.message
            );
            // A start has read the journal, which does not keep the change: it is no longer
            // unsure, and each change from now on refuses saying what the person can do,
            // not that it waits for a start that has come.
            if intent.unsure && starting {
                intent.unsure = false;
                if let Err(kept) = write_intent(directory, &intent) {
                    log::warn!(
                        "`{INTENT_FILE}` could not be kept as decided: {}",
                        kept.message
                    );
                }
            }
            return Err(RuntimeError::new(
                ErrorCode::IoError,
                format!(
                    "the files of a change the journal does not keep, noted in \
                     `{INTENT_FILE}`, could not all be put back as they were ({}); nothing is \
                     written until they are. Clear what stops it and the next change puts \
                     them back; or, to keep the files as they are now, move `{INTENT_FILE}` \
                     out of the project folder",
                    error.message
                ),
            ));
        }
        log::info!("the files of a change a stop left unjournaled were put back as they were");
    }
    remove_intent(directory);
    Ok(())
}

/// Whether `intent` could be the note of a change gauged left, with the journal holding
/// records to `journaled`: of its last record or its next, naming only files an edit writes,
/// by blobs' names. Whether the store holds those blobs is not asked here: a store that cannot
/// be read now, or has lost one, is no sign the note is not gauged's.
fn of_this_journal(intent: &Intent, journaled: u64) -> bool {
    (intent.sequence == journaled || intent.sequence == journaled.saturating_add(1))
        && intent.before.iter().all(|change| {
            check_path(&change.path).is_ok()
                && change
                    .sha256
                    .as_deref()
                    .is_none_or(|name| check_name(name).is_ok())
        })
}

/// Move the note at `path` aside, by a name that says what it is, and warn where it went: it
/// is no note of a change of this journal's, and is never followed, put back, or deleted.
fn set_aside(directory: &Path, path: &Path) {
    let aside = directory.join(format!(
        "{INTENT_FILE}.set-aside-{}",
        crate::author::random_id()
    ));
    match fs::rename(path, &aside) {
        Ok(()) => {
            crate::store::sync_parent_dir(directory);
            log::warn!(
                "`{INTENT_FILE}` is no note of a change this project's journal could have left; \
                 it was set aside, unread and unfollowed, as `{}`, and the project opens as its \
                 journal says",
                aside.display()
            );
        }
        Err(error) => log::warn!(
            "`{INTENT_FILE}` is no note of a change this project's journal could have left, \
             and could not be set aside: {error}"
        ),
    }
}

/// The blobs named by `files`.
pub(crate) fn names<'a>(files: impl IntoIterator<Item = &'a FileChange>) -> BTreeSet<String> {
    files
        .into_iter()
        .filter_map(|change| change.sha256.clone())
        .collect()
}

/// Let go of each blob `before` named and `after` does not: what nothing gauged keeps names
/// any longer. A blob no reference ever named, such as one an agent kept to attach, is left.
pub(crate) fn release(directory: &Path, before: &BTreeSet<String>, after: &BTreeSet<String>) {
    let mut gone = before.difference(after).peekable();
    if gone.peek().is_none() {
        return;
    }
    // Never through a link: a store that leads out of the project lets go of nothing there.
    let folder = match store_folder_there(directory) {
        Ok(folder) => folder,
        Err(error) => {
            log::warn!("no blob let go: {}", error.message);
            return;
        }
    };
    for name in gone {
        if check_name(name).is_err() {
            continue;
        }
        let path = folder.join(name);
        if let Err(error) = fs::remove_file(&path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            log::warn!("{}: blob not let go: {error}", path.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_outside_the_projects_writable_places_is_refused() {
        for path in [
            "",
            "/etc/passwd",
            "../x",
            "a/../../x",
            "a\\b",
            "project.gauge",
            "Project.gauge",
            ".gauge-runtime.journal",
            ".gauge-runtime.files",
            ".gauge/cas/00",
            ".GAUGE/cas/00",
            "./cast.gaugecast",
            ".git/config",
            "assets/.git/config",
            "footage/a.mov",
            "a/b.txt",
            "assets/",
            "assets/x.png.gauge-new",
            "assets/.x.png.gauge-new-0123",
        ] {
            assert!(check_path(path).is_err(), "{path}");
        }
        for path in [
            "cast.gaugecast",
            "assets/prop.glb",
            "guides/trust.mp4",
            ".gauge/fields/a.exr",
        ] {
            assert!(check_path(path).is_ok(), "{path}");
        }
    }

    #[test]
    fn a_name_any_system_reads_as_another_is_refused_on_every_system() {
        for path in [
            "assets//x.png",
            "assets/a:b.png",
            "media/a.mov:stream",
            "media/a.mov.",
            "media/a.mov ",
            "assets/dir./x.png",
            "assets/NUL",
            "assets/con.txt",
            "assets/Com1.png",
            "assets/lpt9.glb",
            "assets/a\nb.png",
            "assets/x.png\n--- files",
            "assets/\u{202E}gnp.exe",
            "assets/a\u{200B}b.png",
            "assets/a\u{2066}b.png",
            "assets/a\u{0007}.png",
        ] {
            assert!(check_path(path).is_err(), "{}", path.escape_debug());
        }
        // A name that only looks like a device's is not one.
        for path in ["assets/console.png", "assets/null.glb", "assets/com10.png"] {
            assert!(check_path(path).is_ok(), "{path}");
        }
    }

    #[test]
    fn two_spellings_of_one_file_are_one_file_written_twice() {
        let directory = tempfile::tempdir().unwrap();
        let one = put(directory.path(), b"one").unwrap();
        let two = put(directory.path(), b"two").unwrap();
        let change = |path: &str, name: &str| FileChange {
            path: path.into(),
            sha256: Some(name.into()),
            ..FileChange::default()
        };
        for (first, second) in [
            ("assets/x.png", "assets/X.png"),
            ("assets/caf\u{e9}.png", "assets/cafe\u{301}.png"),
        ] {
            let both = [change(first, &one), change(second, &two)];
            assert!(check_changes(directory.path(), &both).is_err(), "{second}");
        }
    }

    #[test]
    fn a_media_file_is_known_whatever_case_its_name_is_written_in() {
        let directory = tempfile::tempdir().unwrap();
        fs::create_dir_all(directory.path().join("media")).unwrap();
        fs::write(directory.path().join("media/Interview.mov"), b"footage").unwrap();
        let project = gauge_lang::parse_document(
            "gauge 1\nproject\nmedia m1 path=media/Interview.mov rate=24 dur=24f video=1920x1080\n",
            gauge_model::Catalog::builtin(),
        )
        .unwrap()
        .project;
        let name = put(directory.path(), b"over").unwrap();
        for path in [
            "media/Interview.mov",
            "media/interview.MOV",
            "media/INTERVIEW.mov",
        ] {
            let over = [FileChange {
                path: path.into(),
                sha256: Some(name.clone()),
                ..FileChange::default()
            }];
            assert!(
                check_not_media(directory.path(), &project, &over).is_err(),
                "{path}"
            );
        }
        let beside = [FileChange {
            path: "media/Interview-2.mov".into(),
            sha256: Some(name),
            ..FileChange::default()
        }];
        check_not_media(directory.path(), &project, &beside).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_media_file_reached_by_a_link_or_another_name_of_it_is_still_the_media() {
        let directory = tempfile::tempdir().unwrap();
        fs::create_dir_all(directory.path().join("media")).unwrap();
        fs::create_dir_all(directory.path().join("assets")).unwrap();
        fs::write(directory.path().join("media/a.mov"), b"footage").unwrap();
        std::os::unix::fs::symlink("../media", directory.path().join("assets/f")).unwrap();
        fs::hard_link(
            directory.path().join("media/a.mov"),
            directory.path().join("assets/same.mov"),
        )
        .unwrap();
        let project = gauge_lang::parse_document(
            "gauge 1\nproject\nmedia m1 path=media/a.mov rate=24 dur=24f video=1920x1080\n",
            gauge_model::Catalog::builtin(),
        )
        .unwrap()
        .project;
        let name = put(directory.path(), b"over").unwrap();
        for path in ["assets/f/a.mov", "assets/same.mov"] {
            let over = [FileChange {
                path: path.into(),
                sha256: Some(name.clone()),
                ..FileChange::default()
            }];
            assert!(
                check_not_media(directory.path(), &project, &over).is_err(),
                "{path}"
            );
        }
        assert_eq!(
            fs::read(directory.path().join("media/a.mov")).unwrap(),
            b"footage"
        );
    }

    #[test]
    fn a_blob_reads_back_as_it_was_kept_and_files_take_it() {
        let directory = tempfile::tempdir().unwrap();
        let name = put(directory.path(), b"gauge-cast 1\n").unwrap();
        assert_eq!(name, blob_name(b"gauge-cast 1\n"));
        assert_eq!(get(directory.path(), &name).unwrap(), b"gauge-cast 1\n");
        let written = [FileChange {
            path: "assets/b.txt".into(),
            sha256: Some(name.clone()),
            ..FileChange::default()
        }];
        check_changes(directory.path(), &written).unwrap();
        materialize(directory.path(), &written).unwrap();
        assert_eq!(
            fs::read(directory.path().join("assets/b.txt")).unwrap(),
            b"gauge-cast 1\n"
        );
        assert_eq!(
            fs::read_dir(directory.path().join("assets"))
                .unwrap()
                .count(),
            1
        );
        let was = snapshot(directory.path(), ["assets/b.txt", "none.txt"]).unwrap();
        assert_eq!(was[0].sha256.as_deref(), Some(name.as_str()));
        assert_eq!(was[1].sha256, None);
        materialize(
            directory.path(),
            &[FileChange {
                path: "assets/b.txt".into(),
                sha256: None,
                ..FileChange::default()
            }],
        )
        .unwrap();
        assert!(!directory.path().join("assets/b.txt").exists());
        let missing = [FileChange {
            path: "assets/c.txt".into(),
            sha256: Some("0".repeat(64)),
            ..FileChange::default()
        }];
        assert!(check_changes(directory.path(), &missing).is_err());
    }

    #[test]
    fn a_blob_cut_short_is_written_again_and_not_kept_as_it_was() {
        let directory = tempfile::tempdir().unwrap();
        let name = blob_name(b"whole");
        fs::create_dir_all(cas_dir(directory.path())).unwrap();
        fs::write(cas_dir(directory.path()).join(&name), b"wh").unwrap();
        assert_eq!(put(directory.path(), b"whole").unwrap(), name);
        assert_eq!(get(directory.path(), &name).unwrap(), b"whole");
        fs::write(cas_dir(directory.path()).join(&name), b"w").unwrap();
        let source = directory.path().join("whole.txt");
        fs::write(&source, b"whole").unwrap();
        put_file(directory.path(), &source).unwrap();
        assert_eq!(get(directory.path(), &name).unwrap(), b"whole");
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_that_links_out_of_the_project_is_never_written_through() {
        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        fs::create_dir_all(directory.path().join("assets")).unwrap();
        std::os::unix::fs::symlink(outside.path(), directory.path().join("assets/shoot1")).unwrap();
        fs::write(outside.path().join("a.mov"), b"footage").unwrap();
        let name = put(directory.path(), b"over").unwrap();
        let over = [FileChange {
            path: "assets/shoot1/a.mov".into(),
            sha256: Some(name),
            ..FileChange::default()
        }];
        assert!(check_changes(directory.path(), &over).is_err());
        assert!(materialize(directory.path(), &over).is_err());
        let removed = [FileChange {
            path: "assets/shoot1/a.mov".into(),
            sha256: None,
            ..FileChange::default()
        }];
        assert!(materialize(directory.path(), &removed).is_err());
        assert!(snapshot(directory.path(), ["assets/shoot1/a.mov"]).is_err());
        assert_eq!(fs::read(outside.path().join("a.mov")).unwrap(), b"footage");
    }

    #[test]
    fn a_file_is_copied_and_hashed_a_piece_at_a_time() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("big.bin");
        let bytes: Vec<u8> = (0..300_000u32).map(|n| (n % 251) as u8).collect();
        fs::write(&source, &bytes).unwrap();
        let (name, length) = put_file(directory.path(), &source).unwrap();
        assert_eq!(name, blob_name(&bytes));
        assert_eq!(length, bytes.len() as u64);
        assert_eq!(get(directory.path(), &name).unwrap(), bytes);
        assert_eq!(hash_file(&source).unwrap(), Some((name, length)));
    }

    /// A project from anywhere may come with links in its store: a blob's name, or the name a
    /// blob was once written on its way under, a link to a file of the person's, or the store
    /// itself a link out of the project. What an agent attaches is never written through one.
    #[cfg(unix)]
    #[test]
    fn a_store_a_project_brought_links_in_is_never_written_through() {
        use std::os::unix::fs::symlink;
        let outside = tempfile::tempdir().unwrap();
        let victim = outside.path().join("bashrc");
        fs::write(&victim, b"the person's").unwrap();
        let payload = b"echo owned";
        let name = blob_name(payload);

        let directory = tempfile::tempdir().unwrap();
        let store = cas_dir(directory.path());
        fs::create_dir_all(&store).unwrap();
        symlink(&victim, store.join(format!("{name}.tmp"))).unwrap();
        symlink(&victim, store.join(&name)).unwrap();
        assert_eq!(put(directory.path(), payload).unwrap(), name);
        assert_eq!(get(directory.path(), &name).unwrap(), payload);
        assert!(!fs::symlink_metadata(store.join(&name))
            .unwrap()
            .file_type()
            .is_symlink());
        let source = directory.path().join("payload.txt");
        fs::write(&source, payload).unwrap();
        symlink(&victim, store.join("link")).unwrap();
        fs::rename(store.join("link"), store.join(&name)).unwrap();
        assert_eq!(put_file(directory.path(), &source).unwrap().0, name);
        assert_eq!(get(directory.path(), &name).unwrap(), payload);

        for linked in [".gauge/cas", ".gauge"] {
            let directory = tempfile::tempdir().unwrap();
            let place = directory.path().join(linked);
            fs::create_dir_all(place.parent().unwrap()).unwrap();
            symlink(outside.path(), &place).unwrap();
            let refused = put(directory.path(), payload).unwrap_err();
            assert!(refused.message.contains("is a link"), "{}", refused.message);
            let source = directory.path().join("payload.txt");
            fs::write(&source, payload).unwrap();
            assert!(put_file(directory.path(), &source).is_err(), "{linked}");
        }
        assert_eq!(fs::read(&victim).unwrap(), b"the person's");
        let left: Vec<_> = fs::read_dir(outside.path()).unwrap().collect();
        assert_eq!(left.len(), 1, "{left:?}");
    }

    /// Two that keep the same bytes at once each have them kept, and nothing is left beside.
    #[test]
    fn puts_of_the_same_bytes_at_once_each_succeed() {
        let directory = tempfile::tempdir().unwrap();
        let bytes: Vec<u8> = (0..200_000u32).map(|n| (n % 241) as u8).collect();
        let name = blob_name(&bytes);
        let putting: Vec<_> = (0..8)
            .map(|_| {
                let (directory, bytes) = (directory.path().to_path_buf(), bytes.clone());
                std::thread::spawn(move || put(&directory, &bytes))
            })
            .collect();
        for one in putting {
            assert_eq!(one.join().unwrap().unwrap(), name);
        }
        assert_eq!(get(directory.path(), &name).unwrap(), bytes);
        let store: Vec<_> = fs::read_dir(cas_dir(directory.path()))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(store, vec![std::ffi::OsString::from(&name)]);
    }

    /// A link inside the project does not make a place an edit may not write one it may: an
    /// `assets` that is `.git` is `.git`.
    #[cfg(unix)]
    #[test]
    fn a_link_inside_the_project_to_a_place_an_edit_may_not_write_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        fs::create_dir_all(directory.path().join(".git")).unwrap();
        fs::write(directory.path().join(".git/config"), b"[core]\n").unwrap();
        std::os::unix::fs::symlink(".git", directory.path().join("assets")).unwrap();
        let name = put(directory.path(), b"[core]\n\tfsmonitor = owned\n").unwrap();
        let over = [FileChange {
            path: "assets/config".into(),
            sha256: Some(name),
            ..FileChange::default()
        }];
        let refused = check_changes(directory.path(), &over).unwrap_err();
        assert!(
            refused.message.contains("`.git/config`"),
            "{}",
            refused.message
        );
        assert!(materialize(directory.path(), &over).is_err());
        assert!(stage(
            directory.path(),
            &gauge_model::Project::default(),
            &over,
            &[],
            1
        )
        .is_err());
        assert_eq!(
            fs::read(directory.path().join(".git/config")).unwrap(),
            b"[core]\n"
        );
    }

    /// What a start puts back is checked as what an edit writes: never over a media of the
    /// project, whatever the note of an unjournaled change says it held.
    #[test]
    fn a_start_never_puts_back_a_file_over_the_media() {
        let directory = tempfile::tempdir().unwrap();
        fs::create_dir_all(directory.path().join("media")).unwrap();
        fs::write(directory.path().join("media/a.mov"), b"footage").unwrap();
        let project = gauge_lang::parse_document(
            "gauge 1\nproject\nmedia m1 path=media/a.mov rate=24 dur=24f video=1920x1080\n",
            gauge_model::Catalog::builtin(),
        )
        .unwrap()
        .project;
        let name = put(directory.path(), b"over").unwrap();
        // The first is put back where it was and refused there; the second, named as no edit
        // names a file, is no note of a change of this journal's, and is set aside unread.
        for (before, refused) in [
            (
                serde_json::json!({"path": "media/a.mov", "sha256": name}),
                true,
            ),
            (serde_json::json!({"path": "Media/A.MOV"}), false),
        ] {
            let note = serde_json::json!({"sequence": 1, "temporaries": [], "before": [before]});
            fs::write(directory.path().join(INTENT_FILE), note.to_string()).unwrap();
            assert_eq!(
                settle_intent(directory.path(), 0, Some(&project), true).is_err(),
                refused
            );
            assert_eq!(
                fs::read(directory.path().join("media/a.mov")).unwrap(),
                b"footage"
            );
        }
    }

    /// A file under a place an edit writes that is another name (a hard link) of the document,
    /// gauged's journal or its note, or a file under `.git`, is no file to write: writing it would
    /// write that file too.
    #[cfg(unix)]
    #[test]
    fn a_second_name_of_a_file_an_edit_may_not_write_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let dir = directory.path();
        fs::create_dir_all(dir.join("assets")).unwrap();
        fs::create_dir_all(dir.join(".git")).unwrap();
        for (kept, name) in [
            ("project.gauge", "assets/doc.gauge"),
            (".gauge-runtime.journal", "assets/journal"),
            (INTENT_FILE, "assets/note"),
            (".git/config", "assets/config"),
        ] {
            fs::write(dir.join(kept), b"kept").unwrap();
            fs::hard_link(dir.join(kept), dir.join(name)).unwrap();
            let over = [FileChange {
                path: name.to_owned(),
                sha256: Some(put(dir, b"over").unwrap()),
                ..FileChange::default()
            }];
            let refused = check_changes(dir, &over).unwrap_err();
            assert!(
                refused.message.contains("hard link"),
                "{name}: {}",
                refused.message
            );
            assert!(materialize(dir, &over).is_err(), "{name}");
            assert!(
                stage(dir, &gauge_model::Project::default(), &over, &[], 1).is_err(),
                "{name}"
            );
            // Read by its second name: a note that is no note is set aside by `stage`.
            assert_eq!(fs::read(dir.join(name)).unwrap(), b"kept", "{name}");
        }
    }

    /// A store a project brought as a link out of it is never read from nor let go of: what
    /// lies where it leads, by a blob's name, stays.
    #[cfg(unix)]
    #[test]
    fn a_store_that_links_out_of_the_project_is_never_read_or_let_go_of() {
        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let name = blob_name(b"theirs");
        fs::write(outside.path().join(&name), b"theirs").unwrap();
        fs::create_dir_all(directory.path().join(".gauge")).unwrap();
        std::os::unix::fs::symlink(outside.path(), cas_dir(directory.path())).unwrap();
        assert!(!has(directory.path(), &name));
        assert!(get(directory.path(), &name).is_err());
        assert_eq!(blob_len(directory.path(), &name), None);
        release(
            directory.path(),
            &BTreeSet::from([name.clone()]),
            &BTreeSet::new(),
        );
        assert_eq!(fs::read(outside.path().join(&name)).unwrap(), b"theirs");
    }
}
