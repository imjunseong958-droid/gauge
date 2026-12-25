//! What every agent behind a Gauge chat answers, and the handles its host uses to stop and steer it.
//!
//! A turn is run the same way on each agent. Where they differ is declared here, once, as
//! what a backend can do ([`Capabilities`]) and what it hands its host to stop and steer it
//! by ([`Abort`], [`Steer`]), and is not asked of it by name where a turn is run.

use crate::program;
use crate::AgentEvent;
use gauge_protocol::permissions::Mode;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// Typed failure returned by a [`Backend`] turn.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BackendError {
    /// A resumed/restored provider session was rejected or lost by the backend;
    /// the host may forget the kept session and retry once afresh.
    #[error("{0}")]
    RestoredSessionLost(String),
    /// Any other turn failure, in user-facing words.
    #[error("{0}")]
    TurnFailed(String),
}

/// What a backend can do, for its host to go by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    /// What its context is counted in: the model's `tokens` where the backend says how many
    /// a request read, or Gauge's own `units` of its input allowance.
    pub context_unit: &'static str,
}

/// Which program a session kept by a conversation is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Driver {
    ClaudeCode,
    Codex,
}

/// A backend's own name for its session or thread, as a conversation keeps it: never the
/// conversation's id, which is Gauge's, and only ever handed back to the backend it is of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderRef {
    driver: Driver,
    id: String,
}

/// What begins a kept Codex thread's id. A Claude Code session's has nothing before it, as
/// it was kept before there was another.
const CODEX: &str = "codex:";

impl ProviderRef {
    /// The ref `kept` writes, if it is one. The file is the project's, which may be
    /// another's: an id goes on a command line, where one that reads as a flag would be
    /// taken for one.
    pub fn read(kept: &str) -> Option<Self> {
        let (driver, id) = match kept.strip_prefix(CODEX) {
            Some(id) => (Driver::Codex, id),
            None => (Driver::ClaudeCode, kept),
        };
        let plain = id.len() <= 128
            && id.starts_with(|c: char| c.is_ascii_alphanumeric())
            && id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
        plain.then(|| Self {
            driver,
            id: id.to_owned(),
        })
    }

    /// As a conversation's file keeps it.
    pub fn written(&self) -> String {
        match self.driver {
            Driver::ClaudeCode => self.id.clone(),
            Driver::Codex => format!("{CODEX}{}", self.id),
        }
    }

    /// The session `driver` named `id`, where it named one.
    pub(crate) fn of(driver: Driver, id: Option<&str>) -> Option<Self> {
        id.map(|id| Self {
            driver,
            id: id.to_owned(),
        })
    }

    /// The session's id, where it is `driver`'s: a backend goes on from its own alone.
    pub(crate) fn id_of(&self, driver: Driver) -> Option<&str> {
        (self.driver == driver).then_some(self.id.as_str())
    }
}

/// An agent behind a chat.
pub trait Backend {
    /// What this backend can do.
    fn capabilities(&self) -> Capabilities;

    /// What stops its turn.
    fn abort_handle(&self) -> Abort;

    /// What takes something said while its turn runs.
    fn steer_handle(&self) -> Steer;

    /// What the next turn may do without asking: the mode the person chose in the editor,
    /// or their own file's with none. The session goes on, so a change of mode keeps what
    /// the agent knows of the conversation.
    fn set_permissions(&mut self, mode: Option<Mode>);

    /// One turn: `text` goes to the agent, and what it does comes back as events.
    fn run_with_events(
        &mut self,
        text: &str,
        emit: &mut dyn FnMut(AgentEvent),
    ) -> Result<(), BackendError>;

    /// Go on from what was kept of a conversation: its `kept` session where that is this
    /// backend's, or the transcript at `transcript`. Whether it does go on from it.
    fn restore(&mut self, kept: Option<&ProviderRef>, transcript: Option<&Path>) -> bool;

    /// Keep what the session knows, at the end of a turn: in `transcript`, or as the ref
    /// given back for the conversation's file to hold.
    fn keep(&self, transcript: Option<&Path>) -> Result<Option<ProviderRef>, String>;
}

/// What stops an agent's turn.
#[derive(Clone)]
pub enum Abort {
    /// A flag a loop of Gauge's own looks at between its steps.
    Flag(Arc<AtomicBool>),
    /// A program run beside its host, which is stopped as soon as it is asked.
    Sidecar(program::Abort),
}

impl Abort {
    /// Stop the turn.
    pub fn abort(&self) {
        match self {
            Self::Flag(abort) => abort.store(true, Ordering::SeqCst),
            Self::Sidecar(abort) => abort.abort(),
        }
    }
}

/// Backend-agnostic handle for sending live mid-turn steer messages into a running provider.
pub trait LiveSteer: Send + Sync {
    /// Send `text` into the live running turn. Returns `false` if the stream is closed or failed.
    fn send(&self, text: &str) -> bool;

    /// Close the live steer channel so no further messages can be written.
    fn close(&self);
}

/// What takes something said while an agent's turn runs, by what becomes of it.
#[derive(Clone)]
pub enum Steer {
    /// Taken between the agent's steps: the agent says so itself when it reads it
    /// ([`AgentEvent::Steered`]), and gives back what it never read.
    BetweenSteps(Arc<Mutex<VecDeque<String>>>),
    /// Written straight into the running turn, which says nothing of having read it: the
    /// bridge says it was sent.
    Live(Arc<dyn LiveSteer>),
    /// Not taken: it waits and is the next turn.
    NextTurn,
}

impl Steer {
    /// Whether what is sent is in the turn from then on with nothing said of it by the
    /// agent, so that the bridge says it was sent.
    pub fn said_by_bridge(&self) -> bool {
        matches!(self, Self::Live(_))
    }

    /// Hand `text` to the running turn. Whether it was taken.
    pub fn send(&self, text: &str) -> bool {
        match self {
            Self::BetweenSteps(queue) => {
                queue
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push_back(text.to_owned());
                true
            }
            Self::Live(steer) => steer.send(text),
            Self::NextTurn => false,
        }
    }

    /// No more is said into this turn.
    pub fn close(&self) {
        if let Self::Live(steer) = self {
            steer.close();
        }
    }

    /// What was handed over and never read by the agent, taken back.
    pub fn drain_unconsumed(&self) -> Vec<String> {
        match self {
            Self::BetweenSteps(queue) => queue
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .drain(..)
                .collect(),
            Self::Live(_) | Self::NextTurn => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What conversations already keep goes on being read: a Claude Code session's id as it
    /// is, a Codex thread's after `codex:`. Each is written back as it was read, and what
    /// would read as a flag on a command line is no ref at all.
    #[test]
    fn a_kept_session_reads_as_its_own_backends_and_writes_back_the_same() {
        let id = "0198c2f4-7d1e-7b62-9a3f-5e2c1d0b9a87";
        for (kept, driver) in [
            (id.to_owned(), Driver::ClaudeCode),
            (format!("codex:{id}"), Driver::Codex),
        ] {
            let read = ProviderRef::read(&kept).expect("a ref");
            assert_eq!((read.driver, read.id.as_str()), (driver, id));
            assert_eq!(read.written(), kept);
        }
        for not_one in ["", "--model", "codex:", "codex:--full-auto", "a b", "../x"] {
            assert_eq!(ProviderRef::read(not_one), None, "{not_one:?}");
        }
    }
}
