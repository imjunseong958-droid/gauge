//! What a person lets an agent do without asking: their own
//! `~/.gauge/agent.json` (`GAUGE_AGENT` names another file), outside any
//! project, so a project cannot grant itself an agent that runs its
//! recipes, as it cannot name the programs they run.
//!
//! ```json
//! { "permissions": "auto", "makes": 5 }
//! ```
//!
//! - `ask`, the default: an agent's edit is a proposal the person accepts,
//!   and a making it asks for is one the person runs.
//! - `accept-edits`: an agent's edit is accepted as it is made; a making is
//!   still the person's to run.
//! - `auto`: an edit is accepted, and a making an agent asks for runs, up to
//!   `makes` of them in one session (five unless it says), after which it
//!   asks again.
//!
//! Every edit is still one revision that undo takes back, and a making still
//! writes a new take beside the ones before it, so what was let through is
//! seen and undone as anything else.
//!
//! The editor's chat has the same three modes beside its composer. What is
//! chosen there holds for the turns sent from it, in place of the file's
//! `permissions`: the built-in agent is given it directly, and Claude Code's
//! `gauge-mcp` reads it from `GAUGE_AGENT_PERMISSIONS`, which the editor sets
//! for the turn. The person sets both, never a project.

use serde::Deserialize;
use std::path::{Path, PathBuf};

/// How many makings an agent runs on its own in one session when the file
/// does not say.
pub const DEFAULT_MAKES: u32 = 5;

/// How many low-latency neural previews an agent runs on its own in one session
/// when the file does not say (kept independent of full [`DEFAULT_MAKES`]).
pub const DEFAULT_PREVIEWS: u32 = 30;

/// The variable that names a mode in place of the file's: the editor sets it
/// for the `gauge-mcp` a chat turn on another program (Claude Code, Codex) starts.
pub const MODE_VARIABLE: &str = "GAUGE_AGENT_PERMISSIONS";

/// Optional environment override (`1`/`true`/`0`/`false`) allowing or denying Python `run`
/// script execution independently of `makes` / `Mode::Auto`.
pub const RUN_SCRIPTS_VARIABLE: &str = "GAUGE_AGENT_RUN_SCRIPTS";

/// What an agent may do without a person saying yes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Every edit is proposed, and every making asked for.
    #[default]
    Ask,
    /// Edits are accepted as they are made; makings are asked for.
    AcceptEdits,
    /// Edits are accepted, and makings run, up to the limit.
    Auto,
}

impl Mode {
    /// The name the file gives it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::AcceptEdits => "accept-edits",
            Self::Auto => "auto",
        }
    }

    /// The mode a file, or the editor, names; none for any other word.
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "ask" => Some(Self::Ask),
            "accept-edits" => Some(Self::AcceptEdits),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }
}

/// What a mode lets the tools an agent brings with it do. Gauge's own tools hold to a mode
/// themselves; a program run as the chat's agent (Claude Code, Codex) has tools of its own,
/// and each such program is started with these two answers, in whatever way it is told
/// them: by which tools it is given, or by the sandbox it runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnTools {
    /// Whether it writes files in the project. It reads there in every mode.
    pub writes_project: bool,
    /// Whether it acts on its own beyond the project's files: runs programs as the person,
    /// with the network and whatever else they have.
    pub acts_alone: bool,
}

impl Mode {
    /// What the tools an agent brings with it may do in this mode.
    pub fn own_tools(self) -> OwnTools {
        match self {
            Self::Ask => OwnTools {
                writes_project: false,
                acts_alone: false,
            },
            Self::AcceptEdits => OwnTools {
                writes_project: true,
                acts_alone: false,
            },
            Self::Auto => OwnTools {
                writes_project: true,
                acts_alone: true,
            },
        }
    }
}

/// A person's permissions for the agents on their projects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Permissions {
    pub mode: Mode,
    /// The most makings an agent runs on its own in one session.
    pub makes: u32,
    /// The most neural previews an agent runs on its own in one session.
    pub previews: u32,
    /// Optional explicit override for Python `run` scripts (`None` follows `mode == Mode::Auto`).
    pub runs: Option<bool>,
    /// The file they were read from, there or not.
    pub file: PathBuf,
}

impl Default for Permissions {
    fn default() -> Self {
        Self {
            mode: Mode::Ask,
            makes: DEFAULT_MAKES,
            previews: DEFAULT_PREVIEWS,
            runs: None,
            file: PathBuf::new(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    permissions: Option<String>,
    makes: Option<u32>,
    previews: Option<u32>,
    runs: Option<bool>,
}

impl Permissions {
    /// The person's: the file `GAUGE_AGENT` names, or `~/.gauge/agent.json`.
    /// No file is `ask`.
    pub fn load() -> Result<Self, String> {
        let file = std::env::var_os("GAUGE_AGENT")
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .or_else(|| gauge_paths::user_dir().map(|folder| folder.join("agent.json")))
            .unwrap_or_else(|| PathBuf::from("agent.json"));
        let chosen = std::env::var_os(MODE_VARIABLE).filter(|name| !name.is_empty());
        let runs_env = std::env::var_os(RUN_SCRIPTS_VARIABLE).filter(|v| !v.is_empty());
        Self::read(&file)?
            .in_mode(
                chosen
                    .as_ref()
                    .map(|name| name.to_string_lossy())
                    .as_deref(),
            )?
            .with_runs_env(runs_env.as_ref().map(|v| v.to_string_lossy()).as_deref())
    }

    /// These permissions in `mode`, clearing a file-level `runs: true` override when
    /// downgrading to `Mode::Ask` so choosing `ask` cannot silently execute scripts without
    /// confirmation.
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        if self.mode == Mode::Ask && self.runs == Some(true) {
            self.runs = None;
        }
        self
    }

    /// These permissions in the mode `chosen` names, the one the editor set
    /// for a turn, or as they are with none. A name that is no mode is an
    /// error, never taken as one that lets more through. Explicitly choosing
    /// `ask` also clears a file-level `runs: true` override so downgrading a
    /// turn to `ask` cannot silently execute scripts without confirmation.
    pub fn in_mode(self, chosen: Option<&str>) -> Result<Self, String> {
        match chosen {
            Some(name) => {
                let mode = Mode::named(name).ok_or_else(|| {
                    format!("{MODE_VARIABLE} is ask, accept-edits, or auto, not {name:?}")
                })?;
                Ok(self.with_mode(mode))
            }
            None => Ok(self),
        }
    }

    /// Apply an optional `GAUGE_AGENT_RUN_SCRIPTS` environment override (`true`/`false`/`1`/`0`).
    pub fn with_runs_env(mut self, raw: Option<&str>) -> Result<Self, String> {
        if let Some(text) = raw {
            self.runs = Some(match text.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => true,
                "0" | "false" | "no" | "off" => false,
                _ => {
                    return Err(format!(
                        "{RUN_SCRIPTS_VARIABLE} is true/false or 1/0, not {text:?}"
                    ));
                }
            });
        }
        Ok(self)
    }

    /// The permissions `file` gives. A file that is there and does not read
    /// is an error, never taken as one that lets more through.
    pub fn read(file: &Path) -> Result<Self, String> {
        let text = match std::fs::read_to_string(file) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self {
                    file: file.to_path_buf(),
                    ..Self::default()
                })
            }
            Err(error) => return Err(format!("cannot read {}: {error}", file.display())),
        };
        let read: File = serde_json::from_str(&text)
            .map_err(|error| format!("{} does not read: {error}", file.display()))?;
        let mode = match read.permissions.as_deref() {
            None => Mode::Ask,
            Some(name) => Mode::named(name).ok_or_else(|| {
                format!(
                    "{}: `permissions` is ask, accept-edits, or auto, not {name:?}",
                    file.display()
                )
            })?,
        };
        Ok(Self {
            mode,
            makes: read.makes.unwrap_or(DEFAULT_MAKES),
            previews: read.previews.unwrap_or(DEFAULT_PREVIEWS),
            runs: read.runs,
            file: file.to_path_buf(),
        })
    }

    /// Whether an agent's edit is accepted as it is made.
    pub fn accepts_edits(&self) -> bool {
        matches!(self.mode, Mode::AcceptEdits | Mode::Auto)
    }

    /// Whether a making an agent asks for runs, when it has run `made` this
    /// session.
    pub fn runs_makings(&self, made: u32) -> bool {
        self.mode == Mode::Auto && made < self.makes
    }

    /// Whether a neural preview an agent asks for runs, when it has run `previewed` this
    /// session (tracked independently of full [`Self::runs_makings`]).
    pub fn runs_previews(&self, previewed: u32) -> bool {
        self.mode == Mode::Auto && previewed < self.previews
    }

    /// Whether an agent's `run` Python script executes without asking: explicit `runs`
    /// setting when present, otherwise `mode == Mode::Auto`.
    pub fn runs_scripts(&self) -> bool {
        self.runs.unwrap_or(self.mode == Mode::Auto)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Result<Permissions, String> {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("agent.json");
        std::fs::write(&file, text).unwrap();
        Permissions::read(&file)
    }

    #[test]
    fn no_file_asks() {
        let folder = tempfile::tempdir().unwrap();
        let permissions = Permissions::read(&folder.path().join("agent.json")).unwrap();
        assert_eq!(permissions.mode, Mode::Ask);
        assert!(!permissions.accepts_edits());
        assert!(!permissions.runs_makings(0));
    }

    #[test]
    fn each_mode_lets_through_what_it_says() {
        let edits = read(r#"{"permissions": "accept-edits"}"#).unwrap();
        assert!(edits.accepts_edits());
        assert!(!edits.runs_makings(0));
        let auto = read(r#"{"permissions": "auto", "makes": 2}"#).unwrap();
        assert!(auto.accepts_edits());
        assert!(auto.runs_makings(1));
        // Past its limit a making is asked for again.
        assert!(!auto.runs_makings(2));
        assert_eq!(
            read(r#"{"permissions": "auto"}"#).unwrap().makes,
            DEFAULT_MAKES
        );
    }

    #[test]
    fn a_mode_chosen_in_the_editor_stands_in_for_the_files() {
        let file = read(r#"{"permissions": "auto", "makes": 2}"#).unwrap();
        // Chosen lower, it asks; chosen higher, it lets through, and the
        // file's count of makings still holds.
        let asks = file.clone().in_mode(Some("ask")).unwrap();
        assert!(!asks.accepts_edits());
        let auto = read("{}").unwrap().in_mode(Some("auto")).unwrap();
        assert!(auto.accepts_edits() && auto.runs_makings(0));
        assert_eq!(file.clone().in_mode(Some("accept-edits")).unwrap().makes, 2);
        // None chosen leaves the file's.
        assert_eq!(file.clone().in_mode(None).unwrap(), file);
        let wrong = file.in_mode(Some("everything")).unwrap_err();
        assert!(wrong.contains(MODE_VARIABLE), "{wrong}");
    }

    #[test]
    fn a_file_that_does_not_read_lets_nothing_more_through() {
        let wrong = read(r#"{"permissions": "always"}"#).unwrap_err();
        assert!(
            wrong.contains("`permissions` is ask, accept-edits, or auto"),
            "{wrong}"
        );
        assert!(read(r#"{"permission": "auto"}"#).is_err());
        assert!(read("not json").is_err());
    }

    #[test]
    fn previews_and_runs_are_independent_of_makes() {
        let edits_with_runs = read(r#"{"permissions": "accept-edits", "runs": true}"#).unwrap();
        assert!(edits_with_runs.accepts_edits());
        assert!(edits_with_runs.runs_scripts());
        assert!(!edits_with_runs.runs_makings(0));
        assert!(!edits_with_runs.runs_previews(0));

        let auto =
            read(r#"{"permissions": "auto", "makes": 1, "previews": 4, "runs": false}"#).unwrap();
        assert!(auto.runs_makings(0));
        assert!(!auto.runs_makings(1));
        assert!(auto.runs_previews(3));
        assert!(!auto.runs_previews(4));
        assert!(!auto.runs_scripts());
        assert_eq!(
            read(r#"{"permissions": "auto"}"#).unwrap().previews,
            DEFAULT_PREVIEWS
        );

        // Explicitly downgrading a turn to `ask` clears file-level `runs: true`,
        // while `GAUGE_AGENT_RUN_SCRIPTS` can override explicitly and rejects invalid values.
        let downgraded = edits_with_runs.clone().in_mode(Some("ask")).unwrap();
        assert!(!downgraded.runs_scripts());
        assert!(!edits_with_runs.clone().with_mode(Mode::Ask).runs_scripts());
        assert!(edits_with_runs
            .clone()
            .with_mode(Mode::AcceptEdits)
            .runs_scripts());
        // Explicit `runs: false` opt-out must survive an Ask -> Auto round-trip.
        assert!(!auto
            .clone()
            .with_mode(Mode::Ask)
            .with_mode(Mode::Auto)
            .runs_scripts());
        assert!(downgraded
            .clone()
            .with_runs_env(Some("true"))
            .unwrap()
            .runs_scripts());
        assert!(!edits_with_runs
            .with_runs_env(Some("0"))
            .unwrap()
            .runs_scripts());
        assert!(downgraded.with_runs_env(Some("maybe")).is_err());
    }
}
