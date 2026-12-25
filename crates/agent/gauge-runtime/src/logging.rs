//! Where the `log` records of gauged, gauge-mcp and gauge go. With no logger installed the `log`
//! facade drops them all, so each of these programs installs one at its start, as the editor does.
//!
//! What is written is warnings and errors, unless `RUST_LOG` says otherwise (`RUST_LOG=debug`,
//! `RUST_LOG=gauge_runtime=info`). Only the first install in a process takes effect.

use env_logger::{Target, WriteStyle};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// What is written when `RUST_LOG` is not set.
const DEFAULT_FILTER: &str = "warn";

/// gauged's log, in its project folder, out of Git with its other `.gauge-runtime.*` files.
const PROJECT_LOG: &str = ".gauge-runtime.log";

/// Where the log is set aside once it reaches [`SET_ASIDE_AT`], replacing the one set aside before.
const SET_ASIDE_LOG: &str = ".gauge-runtime.log.old";

/// How long the log grows before it is set aside, so a project keeps its newest one to two MiB of
/// lines rather than every line gauged ever wrote.
const SET_ASIDE_AT: u64 = 1024 * 1024;

/// Log to stderr: gauge's, which a person reads, and gauge-mcp's, which the MCP host keeps. Never
/// stdout, which gauge-mcp speaks MCP on.
pub fn to_stderr() {
    let _ = builder().target(Target::Stderr).try_init();
}

/// Log to `.gauge-runtime.log` in the project folder `directory`: gauged's log.
///
/// Not stderr: a client that starts gauged sends its stderr to a file it removes once gauged is up,
/// and reads that file, when gauged stops before then, as the JSON error gauged wrote last.
///
/// The file is made at the first line written, so a project gauged has nothing to say about gets
/// none. A line that cannot be written there is dropped.
///
/// A `RUST_LOG` that does not read is said in the log, and warnings and errors are written. It is
/// read here, not by env_logger, which would say so on stderr, ahead of that JSON error.
pub fn to_project(directory: &Path) {
    let log = ProjectLog {
        path: directory.join(PROJECT_LOG),
        set_aside: directory.join(SET_ASIDE_LOG),
        file: None,
        length: 0,
    };
    let asked = std::env::var("RUST_LOG").ok();
    let refused = asked
        .as_deref()
        .and_then(|asked| env_filter::Builder::new().try_parse(asked).err());
    let filters = match (&asked, &refused) {
        (Some(asked), None) => asked.as_str(),
        _ => DEFAULT_FILTER,
    };
    let installed = env_logger::Builder::new()
        .parse_filters(filters)
        .target(Target::Pipe(Box::new(log)))
        // Never colour escapes in a file, whatever RUST_LOG_STYLE says.
        .write_style(WriteStyle::Never)
        .try_init();
    if let (Ok(()), Some(refused)) = (installed, refused) {
        log::warn!("RUST_LOG was not read, so warnings and errors are written: {refused}");
    }
}

fn builder() -> env_logger::Builder {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(DEFAULT_FILTER))
}

/// gauged's log file, appended to by each gauged the project has had.
struct ProjectLog {
    path: PathBuf,
    set_aside: PathBuf,
    file: Option<File>,
    /// How long the file is, as of the last write.
    length: u64,
}

impl ProjectLog {
    fn file(&mut self) -> io::Result<&mut File> {
        let file = match self.file.take() {
            Some(file) if self.length < SET_ASIDE_AT => file,
            full => {
                // Closed before it is set aside.
                drop(full);
                if fs::metadata(&self.path).is_ok_and(|log| log.len() >= SET_ASIDE_AT) {
                    // Should this fail, the log grows on, and is set aside at a later line.
                    let _ = fs::rename(&self.path, &self.set_aside);
                }
                let file = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&self.path)?;
                self.length = file.metadata()?.len();
                file
            }
        };
        Ok(self.file.insert(file))
    }
}

impl Write for ProjectLog {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.file()?.write(bytes)?;
        self.length += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.as_mut().map_or(Ok(()), File::flush)
    }
}
