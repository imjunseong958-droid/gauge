//! What the programs run as a chat's agent (Claude Code, Codex) have in common, whichever
//! one it is: how a turn of theirs is stopped, and how what Gauge's tools answered them is
//! read. What is one program's own way of being told or of saying things stays in its
//! own module.

use crate::{summarize_tool_result, ToolResultSummary};
use gauge_sidecar::{Stopper, GRACE};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;

/// What stops the turns of a session on such a program. The turn running is stopped as
/// soon as it is asked, as a cancelled sidecar is: the program and what it started are
/// asked to end (SIGTERM to their process group on Unix), and what is left
/// of them after [`GRACE`] is killed.
#[derive(Clone, Default)]
pub struct Abort(Arc<Mutex<Stopping>>);

#[derive(Default)]
struct Stopping {
    /// The turn was asked to stop.
    asked: bool,
    /// The program, while it runs the turn.
    running: Option<Stopper>,
}

impl Abort {
    /// Stop the turn running, without waiting for it to end.
    pub fn abort(&self) {
        let mut stopping = self.stopping();
        stopping.asked = true;
        if let Some(program) = stopping.running.take() {
            stop(program);
        }
    }

    fn stopping(&self) -> MutexGuard<'_, Stopping> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A turn begins: what was asked of the one before is over.
    pub(crate) fn begin(&self) {
        *self.stopping() = Stopping::default();
    }

    /// The program has started the turn: stopped at once if it was asked to
    /// stop while it started.
    pub(crate) fn runs(&self, program: Stopper) {
        let mut stopping = self.stopping();
        if stopping.asked {
            stop(program);
        } else {
            stopping.running = Some(program);
        }
    }

    /// The turn is over; whether it was asked to stop.
    pub(crate) fn over(&self) -> bool {
        let mut stopping = self.stopping();
        stopping.running = None;
        stopping.asked
    }
}

/// Ask the program and what it started to end, and kill what is left of
/// them after [`GRACE`], on a thread of its own: whoever asked does not wait.
fn stop(program: Stopper) {
    program.ask_to_end();
    let waiting = thread::Builder::new()
        .name("gauge-agent-stop".into())
        .spawn(move || program.kill_after(GRACE));
    if waiting.is_err() {
        program.kill();
    }
}

/// What Gauge's answer says, from the text blocks of a tool's result.
pub(crate) fn result_summary_of(texts: &[&str], ok: bool) -> ToolResultSummary {
    let values: Vec<Value> = texts
        .iter()
        .map(|text| {
            serde_json::from_str(text).unwrap_or_else(|_| {
                if ok {
                    Value::Null
                } else {
                    json!({"error": text})
                }
            })
        })
        .collect();
    summarize_tool_result(&Value::Array(values))
}
