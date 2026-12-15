//! `cargo run -p kerf-layers`: the tree checked against its architecture lock, and the lock
//! brought to the tree ([`kerf_layers::lock`]).

use kerf_layers::lock::{self, LOCK};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "\
cargo run -p kerf-layers                      check the tree against its architecture lock
cargo run -p kerf-layers -- tighten           bring the lock down to a tree that has less
cargo run -p kerf-layers -- accept '<line>'   take one thing the tree has more of
cargo run -p kerf-layers -- since <old lock>  what the lock has more and less of than an older one";

fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let done = match arguments[..] {
        [] | ["check"] => {
            lock::check(&root).map(|()| "The tree and its lock say the same.".to_owned())
        }
        ["tighten"] => tighten(&root),
        ["accept", ref lines @ ..] if !lines.is_empty() => accept(&root, lines),
        ["since", older] => since(&root, Path::new(older)),
        _ => Err(USAGE.to_owned()),
    };
    match done {
        Ok(said) => {
            println!("{said}");
            ExitCode::SUCCESS
        }
        Err(said) => {
            eprintln!("{said}");
            ExitCode::FAILURE
        }
    }
}

fn write(root: &Path, facts: &kerf_layers::wiring::Facts) -> Result<(), String> {
    std::fs::write(root.join(LOCK), lock::render(facts))
        .map_err(|error| format!("{LOCK} is not written: {error}"))
}

fn tighten(root: &Path) -> Result<String, String> {
    let (locked, tree) = (lock::locked_facts(root)?, lock::tree_facts(root)?);
    let shrank = lock::compare(&locked, &tree).shrank;
    let tight = lock::tighten(&locked, &tree);
    write(root, &tight)?;
    let left = lock::compare(&tight, &tree);
    let mut said = match shrank.len() {
        0 => "The lock was no looser than the tree.".to_owned(),
        count => format!("The lock is down by {count}:\n  {}", shrank.join("\n  ")),
    };
    if left.is_empty() {
        Ok(said)
    } else {
        said.push_str("\n\n");
        said.push_str(&lock::report(&left));
        Err(said)
    }
}

fn accept(root: &Path, lines: &[&str]) -> Result<String, String> {
    let tree = lock::tree_facts(root)?;
    let mut held = lock::locked_facts(root)?;
    for line in lines {
        held = lock::accept(&held, &tree, line)?;
    }
    write(root, &held)?;
    let left = lock::compare(&held, &tree);
    let said = format!(
        "Taken into {LOCK}:\n  {}\nName {} in your reply or pull request.",
        lines.join("\n  "),
        if lines.len() == 1 { "it" } else { "them" }
    );
    if left.is_empty() {
        Ok(said)
    } else {
        Err(format!("{said}\n\n{}", lock::report(&left)))
    }
}

/// What the lock at `root` has that the one at `older` has not, and the other way: what a pull
/// request changes in the architecture, for whoever reviews it.
fn since(root: &Path, older: &Path) -> Result<String, String> {
    let text = std::fs::read_to_string(older)
        .map_err(|error| format!("{} does not read: {error}", older.display()))?;
    let was = lock::parse(&text).map_err(|error| format!("{}: {error}", older.display()))?;
    let delta = lock::compare(&was, &lock::locked_facts(root)?);
    if delta.is_empty() {
        return Ok("The architecture lock is unchanged.".to_owned());
    }
    let mut said = String::new();
    if !delta.grew.is_empty() {
        said.push_str("The architecture grew:\n");
        for (line, _) in &delta.grew {
            said.push_str(&format!("  + {line}\n"));
        }
    }
    if !delta.shrank.is_empty() {
        said.push_str("The architecture shrank:\n");
        for line in &delta.shrank {
            said.push_str(&format!("  - {line}\n"));
        }
    }
    Ok(said)
}
