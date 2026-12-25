//! Files written into a folder that is not wholly Gauge's own: a cache inside a project, which
//! comes from anywhere, or one a variable moved. A name there may already be a link, or a
//! folder on the way may be, and what is written through either lands where it leads.

use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// Write `bytes` as the file `path`: to a file made new beside it, so never through a link at
/// that name, then moved into place. A link or a file at `path` is replaced, never written
/// through, and nothing that shares another name with it changes.
pub fn write_replacing(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let (Some(folder), Some(name)) = (path.parent(), path.file_name()) else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{} names no file", path.display()),
        ));
    };
    let beside = folder.join(format!(
        ".{}.{}-{}.new",
        name.to_string_lossy(),
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let written = (|| {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&beside)?;
        file.write_all(bytes)?;
        std::fs::rename(&beside, path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&beside);
    }
    written
}

/// Whether `folder` is a folder itself, not a link to one, nor missing.
pub fn is_own_folder(folder: &Path) -> bool {
    std::fs::symlink_metadata(folder).is_ok_and(|meta| meta.file_type().is_dir())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn a_link_at_the_name_is_replaced_never_written_through() {
        let folder = std::env::temp_dir().join(format!("gauge-kept-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let kept = folder.join("kept.txt");
        std::fs::write(&kept, b"the person's").unwrap();
        let link = folder.join("index.json");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&kept, &link).unwrap();
        write_replacing(&link, b"{}").unwrap();
        assert_eq!(std::fs::read(&kept).unwrap(), b"the person's");
        assert_eq!(std::fs::read(&link).unwrap(), b"{}");
        assert!(is_own_folder(&folder));
        assert!(!std::fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink());
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
