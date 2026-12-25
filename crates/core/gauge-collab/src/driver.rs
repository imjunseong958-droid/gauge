//! The git merge driver for `project.gauge`: `<binary> merge-driver %O %A
//! %B %P`. Git runs it at the top of the work tree and hands it the
//! ancestor, ours, and theirs as files; the merged document replaces ours.

use crate::git::{DriverReport, ReportedConflict, MERGE_REPORT_ENV};
use crate::merge::merge_documents;
use gauge_model::Catalog;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

/// Merge the files named by `args` (base, ours, theirs, and optionally the
/// path in the repository) and return the exit status for git: 0 when
/// `ours` now holds the merged document, 1 when it could not be merged and
/// is left as it was.
pub fn run_merge_driver(args: &[String]) -> i32 {
    let [base, ours, theirs, rest @ ..] = args else {
        eprintln!("usage: merge-driver <base> <ours> <theirs> [path]");
        return 2;
    };
    let path = rest
        .first()
        .cloned()
        .unwrap_or_else(|| "project.gauge".into());
    match merge_files(
        Path::new(base),
        Path::new(ours),
        Path::new(theirs),
        Catalog::builtin(),
    ) {
        Ok(report) => {
            for conflict in &report.conflicts {
                eprintln!(
                    "gauge: {path}: {}: {} (kept {})",
                    conflict.path, conflict.what, conflict.kept
                );
            }
            if let Some(target) = std::env::var_os(MERGE_REPORT_ENV) {
                let report = DriverReport { path, ..report };
                if let Ok(line) = serde_json::to_string(&report) {
                    // The merge stands without it; the report only tells
                    // gauged what it kept, so it is said here instead.
                    let written = OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(target)
                        .and_then(|mut file| writeln!(file, "{line}"));
                    if let Err(error) = written {
                        eprintln!(
                            "gauge: {}: what the merge kept was not reported: {error}",
                            report.path
                        );
                    }
                }
            }
            0
        }
        Err(message) => {
            eprintln!("gauge: cannot merge {path}: {message}");
            1
        }
    }
}

fn merge_files(
    base: &Path,
    ours: &Path,
    theirs: &Path,
    catalog: &Catalog,
) -> Result<DriverReport, String> {
    let read = |path: &Path| {
        fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))
    };
    let merged = merge_documents(&read(base)?, &read(ours)?, &read(theirs)?, catalog)?;
    fs::write(ours, merged.text.as_bytes())
        .map_err(|error| format!("{}: {error}", ours.display()))?;
    Ok(DriverReport {
        path: String::new(),
        conflicts: merged
            .conflicts
            .iter()
            .map(ReportedConflict::from)
            .collect(),
        renamed: merged
            .renamed
            .iter()
            .map(|(from, to)| (from.to_string(), to.to_string()))
            .collect(),
    })
}
