//! `cargo run -p gauge-layers`: the tree checked against its architecture lock, and the lock
//! brought to the tree ([`gauge_layers::lock`]).

use gauge_layers::lock::{self, LOCK};
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "\
cargo run -p gauge-layers                      whether the tree has more than its architecture lock holds
cargo run -p gauge-layers -- tighten           bring the lock down to a tree that has less, or has moved
cargo run -p gauge-layers -- accept '<line>'   take one thing the tree has more of
cargo run -p gauge-layers -- since <old lock>  what the lock has more and less of than an older one";

fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let done = match arguments[..] {
        [] | ["check"] => lock::check(&root),
        ["tighten"] => tighten(&root),
        ["accept", line] => accept(&root, line),
        ["accept", _, ..] => Err(
            "One line at a time: each is a change to how Gauge is built, taken by its own \
             command and named in your reply or pull request."
                .to_owned(),
        ),
        ["since", older] => since(&root, Path::new(older)),
        _ => Err(USAGE.to_owned()),
    };
    match done {
        // Whoever reads this may have stopped reading (`| head`): what was to be done is done
        // by now, and saying it to no one is no failure.
        Ok(said) => {
            let _ = writeln!(std::io::stdout(), "{said}");
            ExitCode::SUCCESS
        }
        Err(said) => {
            let _ = writeln!(std::io::stderr(), "{said}");
            ExitCode::FAILURE
        }
    }
}

fn write(root: &Path, facts: &gauge_layers::wiring::Facts) -> Result<(), String> {
    std::fs::write(root.join(LOCK), lock::render(facts))
        .map_err(|error| format!("{LOCK} is not written: {error}"))
}

/// What is still to do once the lock is written, if anything.
fn left(said: String, delta: &lock::Delta) -> String {
    if delta.is_empty() {
        said
    } else {
        format!("{said}\n\n{}", lock::report(delta))
    }
}

fn tighten(root: &Path) -> Result<String, String> {
    let (locked, tree) = (lock::locked_facts(root)?, lock::tree_facts(root)?);
    let shrank = lock::compare(&locked, &tree).shrank;
    let tight = lock::tighten(&locked, &tree);
    write(root, &tight)?;
    let said = match shrank.len() {
        0 => "The lock was no looser than the tree.".to_owned(),
        count => format!("The lock is down by {count}:\n  {}", shrank.join("\n  ")),
    };
    Ok(left(said, &lock::compare(&tight, &tree)))
}

fn accept(root: &Path, line: &str) -> Result<String, String> {
    let tree = lock::tree_facts(root)?;
    let held = lock::accept(&lock::locked_facts(root)?, &tree, line)?;
    write(root, &held)?;
    let said = format!("Taken into {LOCK}:\n  {line}\nName it in your reply or pull request.");
    Ok(left(said, &lock::compare(&held, &tree)))
}

/// What the lock at `root` has that the one at `older` has not, and the other way: what a pull
/// request changes in the architecture, for whoever reviews it.
fn since(root: &Path, older: &Path) -> Result<String, String> {
    let text = std::fs::read_to_string(older)
        .map_err(|error| format!("{} does not read: {error}", older.display()))?;
    let was = lock::parse(&text).map_err(|error| format!("{}: {error}", older.display()))?;
    let delta = lock::since(&was, &lock::locked_facts(root)?);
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
        said.push_str("The architecture shrank or moved:\n");
        for line in &delta.shrank {
            said.push_str(&format!("  - {line}\n"));
        }
    }
    Ok(said)
}
