//! Asking Kerf: why nothing can be asked now ([`Refusal`]), what waits
//! while Kerf works ([`Queued`]), and the view's requests as they go, wait
//! for the turn under way, go again, stop, and come back to the composer
//! when a turn ends troubled; and the Ask popover.

use super::{ChatView, PLACEHOLDER};
use editor_session::session::Focused;
use editor_state::store::Connection;
use gpui::{Context, SharedString, Window};

/// Placeholder while Kerf is actively working in this conversation, signaling
/// that follow-ups send immediately to steer the turn by default.
pub(super) const STEER_PLACEHOLDER: &str = "Send a follow-up to steer Kerf…";

/// A request written while Kerf works, joined to the one already waiting.
pub fn join_queued(waiting: Option<&str>, text: &str) -> String {
    let text = text.trim();
    match waiting.map(str::trim).filter(|waiting| !waiting.is_empty()) {
        Some(waiting) if !text.is_empty() => format!("{waiting}\n\n{text}"),
        Some(waiting) => waiting.to_owned(),
        None => text.to_owned(),
    }
}

/// What waits for Kerf to finish: the requests written while it works,
/// joined as one, and the playhead time the latest of them was written at;
/// while all that waits is one Ask again, also what that request went about
/// the first time ([`Queued::push_again`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Queued(Option<Waiting>);

#[derive(Clone, Debug, PartialEq)]
struct Waiting {
    text: String,
    at: f64,
    about: Option<Focused>,
}

impl Queued {
    /// `text`, written with the playhead at `at`, joins what waits, and the
    /// whole goes with `at`, about the sequence there as the composer's
    /// requests go; nothing written leaves the queue as it is.
    pub fn push(&mut self, text: &str, at: f64) {
        if text.trim().is_empty() {
            return;
        }
        let text = join_queued(self.text(), text);
        self.0 = Some(Waiting {
            text,
            at,
            about: None,
        });
    }

    /// Ask again pressed while Kerf works, with the playhead at `at`: `text`
    /// waits, and while it is all that waits it goes about `about` when the
    /// turn ends (what it went about when this window first sent it, the
    /// Ask popover's clip or scope), else as [`Queued::push`]'s requests
    /// go. Joined with another request, it goes as they do; pressed again
    /// while the same words wait, nothing changes.
    pub fn push_again(&mut self, text: &str, at: f64, about: Option<Focused>) {
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        match &self.0 {
            None => {
                self.0 = Some(Waiting {
                    text: text.to_owned(),
                    at,
                    about,
                })
            }
            Some(waiting) if waiting.text == text => {}
            Some(_) => self.push(text, at),
        }
    }

    /// The request waiting, if one is.
    pub fn text(&self) -> Option<&str> {
        self.0.as_ref().map(|waiting| waiting.text.as_str())
    }

    /// What the request waiting goes about, when it is one Ask again of
    /// words this window sent before; None for the sequence at its time.
    pub fn about(&self) -> Option<&Focused> {
        self.0.as_ref().and_then(|waiting| waiting.about.as_ref())
    }

    /// The request waiting and its playhead time, taken to be sent: nothing
    /// waits after.
    pub fn take(&mut self) -> Option<(String, f64)> {
        self.0.take().map(|waiting| (waiting.text, waiting.at))
    }

    /// Nothing waits any more (Cancel).
    pub fn clear(&mut self) {
        self.0 = None;
    }
}

/// Why the composer cannot ask: what it says in its placeholder's place,
/// and the reason a hover over it (or Return) gives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub placeholder: &'static str,
    pub reason: String,
}

/// Why nothing can be asked now: no folder open, kerfd not connected, or
/// (while Kerf is not working) a connection that cannot take requests,
/// `ask_reason` being the registry's reason for `ai.ask` ("Add your API
/// key in Settings → Chat", the Kerf account's). None when a request can
/// go.
pub fn refusal(
    has_project: bool,
    disconnected: bool,
    busy: bool,
    ask_reason: Option<&str>,
) -> Option<Refusal> {
    let refused = |placeholder, reason: &str| {
        Some(Refusal {
            placeholder,
            reason: reason.to_owned(),
        })
    };
    if !has_project {
        refused(
            "Open a folder to ask Kerf",
            "Open a folder or start a project first",
        )
    } else if disconnected {
        refused("Connect to ask Kerf", "Connect to start editing")
    } else {
        match ask_reason.filter(|reason| !busy && !reason.trim().is_empty()) {
            Some(reason) => refused("Set up Kerf in Settings to ask", reason),
            None => None,
        }
    }
}

/// The registry's reason Ask cannot run on a connection whose access is
/// `access` (`noKey`, or a Kerf account's standing such as `signedOut`),
/// whatever else holds; None for `ready`.
pub fn access_reason(access: &str) -> Option<String> {
    let context = kerf_bridge::CommandContext {
        connected: true,
        ai_access: Some(access.to_owned()),
        ..Default::default()
    };
    let states = kerf_bridge::commands_states_typed(&context);
    editor_session::palette::unavailable_typed(&states, "ai.ask").map(str::to_owned)
}

impl ChatView {
    /// The request waiting for Kerf to finish, if one is.
    pub fn queued(&self) -> Option<&str> {
        self.queued.text()
    }

    /// Why the composer cannot ask now, as last worked out; None when it can.
    pub(super) fn cannot_ask(&self) -> Option<&Refusal> {
        self.refusal.as_ref()
    }

    /// Works out again whether a request can go, and says so in the
    /// composer's placeholder. The connection's access (its key, Kerf's
    /// account) is asked of the registry only when it changes.
    pub(super) fn refresh_placeholder(&mut self, cx: &mut Context<Self>) {
        let session = self.session.read(cx);
        let busy = session.state.work.busy();
        let access = (!busy).then(|| session.ai_access()).flatten();
        if self.access.as_ref() != Some(&access) {
            self.ask_reason = access.as_deref().and_then(access_reason);
            self.access = Some(access);
        }
        self.refusal = refusal(
            session.has_project(),
            // Connecting counts as not connected: a request has nowhere
            // to go until kerfd is ready.
            session.state.connection != Connection::Connected,
            busy,
            self.ask_reason.as_deref(),
        );
        let working_here = busy && session.state.work.conversation == session.conversation;
        let placeholder: SharedString = match self.refusal.as_ref() {
            Some(refused) => refused.placeholder.into(),
            None if working_here => STEER_PLACEHOLDER.into(),
            None => PLACEHOLDER.into(),
        };
        if placeholder != self.placeholder {
            self.placeholder = placeholder.clone();
            self.composer
                .update(cx, |composer, cx| composer.set_placeholder(placeholder, cx));
        }
    }

    /// Sends what is written: while Kerf is working in this conversation,
    /// steers the active turn directly by default (falling back cleanly if the
    /// turn just ended or runs in another conversation).
    pub(super) fn send(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let text = self.composer.read(cx).text().trim().to_owned();
        if text.is_empty() {
            return;
        }
        if self.cannot_ask().is_some() {
            // A key or a choice saved in another window since counts.
            self.session
                .update(cx, |session, _| session.prefs.refresh());
            self.access = None;
            self.refresh_placeholder(cx);
        }
        if let Some(refused) = self.cannot_ask() {
            let reason = refused.reason.clone();
            self.session.update(cx, |session, cx| {
                session.state.notify(&reason, true);
                cx.notify();
            });
            return;
        }
        let (busy, here, at) = {
            let session = self.session.read(cx);
            (
                session.state.work.busy(),
                session.state.work.conversation == session.conversation,
                session.state.position,
            )
        };
        if busy {
            if here && self.steer(&text, at, cx) {
                self.composer.update(cx, |composer, cx| composer.clear(cx));
                self.focus_composer(window, cx);
                cx.notify();
                return;
            }
            // If the turn ended on this exact tick, send as a fresh turn; otherwise
            // (e.g. another conversation or parallel versions running), queue it so
            // nothing is lost.
            if !self.session.read(cx).state.work.busy() {
                if self.ask(&text, Some(at), cx) {
                    self.composer.update(cx, |composer, cx| composer.clear(cx));
                }
                self.focus_composer(window, cx);
                cx.notify();
                return;
            }
            self.queued.push(&text, at);
            self.composer.update(cx, |composer, cx| composer.clear(cx));
            self.focus_composer(window, cx);
            cx.notify();
            return;
        }
        if self.ask(&text, None, cx) {
            self.composer.update(cx, |composer, cx| composer.clear(cx));
        }
        self.focus_composer(window, cx);
        cx.notify();
    }

    /// Steers the running turn in this conversation with `text`, stamped `at`.
    fn steer(&mut self, text: &str, at: f64, cx: &mut Context<Self>) -> bool {
        let sent = self.session.update(cx, |session, cx| {
            let sent = session.steer_at(text, at);
            cx.notify();
            sent
        });
        if sent {
            self.scroll.scroll_to_bottom();
        }
        sent
    }

    /// Asks Kerf `text`, stamped `at` (the playhead time it was written at;
    /// None for now).
    fn ask(&mut self, text: &str, at: Option<f64>, cx: &mut Context<Self>) -> bool {
        let sent = self.session.update(cx, |session, cx| {
            let at = at.unwrap_or(session.state.position);
            let sent = session.ask_at(text, at);
            cx.notify();
            sent
        });
        if sent {
            self.scroll.scroll_to_bottom();
        }
        sent
    }

    /// Asks Kerf `text` about what `about` went about
    /// ([`editor_session::session::Session::ask_as`]).
    fn ask_as(&mut self, text: &str, about: Focused, cx: &mut Context<Self>) -> bool {
        let sent = self.session.update(cx, |session, cx| {
            let sent = session.ask_as(text, about);
            cx.notify();
            sent
        });
        if sent {
            self.scroll.scroll_to_bottom();
        }
        sent
    }

    /// Sends `text` again about what it was about the first time (the Ask
    /// popover's clip or scope, or the sequence frame it was asked at,
    /// [`editor_session::session::Session::ask_again`]): at once, or once the turn
    /// under way ends, still about that ([`Queued::push_again`]).
    pub(super) fn ask_again(&mut self, text: String, cx: &mut Context<Self>) {
        let session = self.session.read(cx);
        if session.state.work.busy() {
            let at = session.state.position;
            let about = session.asked().of(&text).cloned();
            self.queued.push_again(&text, at, about);
        } else {
            let sent = self.session.update(cx, |session, cx| {
                let sent = session.ask_again(&text);
                cx.notify();
                sent
            });
            if sent {
                self.scroll.scroll_to_bottom();
            }
        }
        cx.notify();
    }

    /// Stops Kerf's turn: the work row says "Stopping…" until it ends, and
    /// what waits goes back in the composer then.
    pub fn stop(&mut self, cx: &mut Context<Self>) {
        if self.session.read(cx).state.work.busy() {
            self.stopping = true;
        }
        self.session.update(cx, |session, _| session.stop());
        cx.notify();
    }

    /// The turn ended: what waited goes now, unless the turn was stopped or
    /// failed, when it goes back in the composer to send or change.
    pub(super) fn turn_ended(&mut self, cx: &mut Context<Self>) {
        let stopped = std::mem::take(&mut self.stopping);
        self.clock = None;
        // The crane on the composer calls for an answer, not for a turn
        // stopped or failed.
        let failed = matches!(
            self.session.read(cx).state.work.state.as_str(),
            "aborted" | "failed"
        );
        self.woke = std::time::Instant::now();
        self.answered = (!stopped && !failed).then_some(self.woke);
        let about = self.queued.about().cloned();
        let Some((text, at)) = self.queued.take() else {
            cx.notify();
            return;
        };
        // A stopped turn says "completed" once it ends: `stopping` keeps it.
        let troubled = {
            let session = self.session.read(cx);
            stopped
                || matches!(session.state.work.state.as_str(), "aborted" | "failed")
                || session.state.connection != Connection::Connected
        };
        // An Ask again that waited alone goes about what it went about.
        let sent = !troubled
            && match about {
                Some(about) => self.ask_as(&text, about, cx),
                None => self.ask(&text, Some(at), cx),
            };
        if sent {
            cx.notify();
            return;
        }
        let written = self.composer.read(cx).text().to_owned();
        let back = join_queued(Some(&text), &written);
        self.composer
            .update(cx, |composer, cx| composer.set_text(back, cx));
        cx.notify();
    }
}
