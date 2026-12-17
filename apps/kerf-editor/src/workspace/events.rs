//! What the window hears and does about it: its session (a snapshot, the
//! connection, Kerf's work, the bridge's errors and renders), its own views
//! (All work, the conversation, the title's field), and the window itself
//! (coming to the front, its size, its keys).

use super::bars::{
    bar_takes_error, conversation_error, kept_in_bar, readable_error, ErrorBar, DISCONNECTED,
};
use super::projects::{folder_media, open_conversation_in, window_title};
use super::Workspace;
use editor_chat::chat::{ChatEvent, ChatView};
use editor_session::session::{BridgeEvent, Session};
use editor_sidebar::sidebar::{self, SidebarEvent, SidebarView};
use editor_state::store::Change;
use editor_ui::input::{InputEvent, TextInput};
use editor_ui::theme::motion as scene;
use gpui::{Context, Entity, FocusHandle, Subscription, Window};
use kerf_bridge::event::{AgentState, ConnectionStatus};
use kerf_bridge::{Command, CommandName, ConversationsRequest, Event};

impl Workspace {
    /// What the window hears from its session: each change the session draws
    /// from, its changes, and the bridge's events.
    pub(super) fn follow_session(
        session: &Entity<Session>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Vec<Subscription> {
        vec![
            // The toolbar's tips name the keys of the keymap in use, and
            // what a proposal changed, watched, brings the picture in.
            cx.observe(session, |this, _, cx| {
                this.refresh_keys(cx);
                this.follow_reel(cx);
                cx.notify()
            }),
            cx.subscribe_in(session, window, Self::session_changed),
            cx.subscribe(session, |this, _, event: &BridgeEvent, cx| {
                this.bridge_event(&event.0, cx)
            }),
        ]
    }

    /// What the window hears from its own views: All work, the
    /// conversation, and the field the toolbar's title becomes.
    pub(super) fn follow_views(
        sidebar: &Entity<SidebarView>,
        chat: &Entity<ChatView>,
        title_field: &Entity<TextInput>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Vec<Subscription> {
        vec![
            cx.subscribe_in(
                sidebar,
                window,
                |this, _, event: &SidebarEvent, window, cx| match event {
                    SidebarEvent::Settings => this.show_settings(None, window, cx),
                    SidebarEvent::Hide => this.set_sidebar(false, window, cx),
                    SidebarEvent::Delete(id) => this.confirm_delete(id.clone(), window, cx),
                    SidebarEvent::Done => {
                        if this.modal.is_none() {
                            window.focus(&this.focus_handle, cx);
                            this.settle_focus(window, cx);
                        }
                    }
                    SidebarEvent::MenuOpened => {
                        this.close_title_menu(window, cx);
                        this.close_app_menu(window, cx);
                        cx.notify();
                    }
                    // The sheet goes, and the composer has the keys.
                    SidebarEvent::Chosen => this.set_sidebar(false, window, cx),
                    SidebarEvent::OpenConversationIn { folder, id } => {
                        open_conversation_in(folder.clone(), id.clone(), cx)
                    }
                },
            ),
            // A cut's card pressed: its picture grows out of the card.
            cx.subscribe_in(
                chat,
                window,
                |this, _, event: &ChatEvent, window, cx| match event {
                    ChatEvent::GrowPicture { proposal } => {
                        this.grow_from_card(proposal, window, cx)
                    }
                },
            ),
            cx.subscribe_in(
                title_field,
                window,
                |this, _, event: &InputEvent, window, cx| match event {
                    InputEvent::Submit | InputEvent::Cancel => {
                        this.finish_title_rename(*event == InputEvent::Submit, cx);
                        window.focus(&this.focus_handle, cx);
                        this.settle_focus(window, cx);
                    }
                    InputEvent::Changed => {}
                },
            ),
        ]
    }

    /// What the window hears from itself: coming to the front, its size
    /// changing, the title's field left, nothing having the keys.
    pub(super) fn follow_window(
        title_focus: &FocusHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Vec<Subscription> {
        vec![
            // File ▸ Open Recent checks this window's project while it is in
            // front. The first time, the keys go where they belong; and the
            // conversation looked at again lets its dot go.
            cx.observe_window_activation(window, |this, window, cx| {
                if window.is_window_active() {
                    let project = this.session.read(cx).project.clone();
                    editor_session::commands::refresh_menus(project.as_deref(), cx);
                    if !this.focus_settled {
                        this.focus_settled = true;
                        this.settle_focus(window, cx);
                    }
                    this.session.update(cx, |session, cx| {
                        if let Some(open) = session.conversation.clone()
                            && session.state.settled.contains(&open)
                        {
                            session.state.looked_at(&open);
                            cx.notify();
                        }
                    });
                }
            }),
            // Leaving the title's field keeps what was typed.
            cx.on_blur(title_focus, window, |this, _, cx| {
                this.finish_title_rename(true, cx)
            }),
            // Nothing has the keys (Esc left the composer or a field, what
            // had them went away): they settle again with the window, so
            // playback and palette shortcuts keep working.
            cx.on_focus_lost(window, |this, window, cx| {
                window.focus(&this.focus_handle, cx);
                this.settle_focus(window, cx);
            }),
        ]
    }

    /// Watching changes, the picture comes in (the conversation falls
    /// back by itself, `ChatView` dims).
    pub(super) fn follow_reel(&mut self, cx: &mut Context<Self>) {
        let watching = self.session.read(cx).reel().is_some();
        if watching != (self.reel_reach.target() > 0.5) {
            self.reel_reach
                .go(if watching { 1.0 } else { 0.0 }, scene::PANEL);
            if watching {
                self.reveal_picture(cx);
            }
        }
    }

    fn session_changed(
        &mut self,
        _: &Entity<Session>,
        change: &Change,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if *change == Change::Snapshot {
            // Picture arrives: a project with clips on its timeline opens the
            // preview stage, growing as the conversation gives way.
            let has_clips = self.session.read(cx).timeline().has_clips()
                || self
                    .session
                    .read(cx)
                    .state
                    .snapshot
                    .proposal_timeline
                    .is_some();
            // The window's title follows the project and its sequence.
            let title = {
                let session = self.session.read(cx);
                window_title(&session.project_name(), session.timeline())
            };
            if title != self.window_title {
                window.set_window_title(&title);
                self.window_title = title;
            }
            if has_clips && !self.panel_open && !self.panel_by_hand {
                // The picture grows out of what it came from.
                self.grow_for_cut(cx);
                window.refresh();
                self.settle_focus(window, cx);
            }
            // The first snapshot puts the keys in the composer on a fresh
            // project without a cut, unless something holds them already.
            if !self.keys_found_their_place && self.modal.is_none() {
                self.keys_found_their_place = true;
                let free = window
                    .focused(cx)
                    .is_none_or(|focused| focused == self.focus_handle);
                if !has_clips && free {
                    self.chat
                        .update(cx, |chat, cx| chat.focus_composer(window, cx));
                }
            }
            // A folder that was no project yet: its media comes in now
            // that kerfd has the project.
            if let Some(folder) = self.start_media.take() {
                let files = folder_media(&folder);
                if !files.is_empty() {
                    self.session.update(cx, |session, cx| {
                        for file in &files {
                            session.import(file, true);
                        }
                        cx.notify();
                    });
                }
            }
        }
        match change {
            Change::Connection => self.settle_focus(window, cx),
            // Where Kerf works, for its dot when it ends unseen.
            Change::Work => {
                let session = self.session.read(cx);
                let work = &session.state.work;
                if work.busy() {
                    self.working_in = work
                        .conversation
                        .clone()
                        .or_else(|| session.conversation.clone());
                }
            }
            // A turn that ends in the open conversation while the window is
            // in the back leaves its dot too, until the window comes to the
            // front on it.
            Change::TurnEnded => {
                let ended = self.working_in.take();
                if !window.is_window_active()
                    && let Some(ended) = ended
                {
                    self.session.update(cx, |session, cx| {
                        if !session.state.settled.contains(&ended) {
                            session.state.settled.push(ended);
                            cx.notify();
                        }
                    });
                }
            }
            _ => {}
        }
    }

    /// Keeps the last error in its bar (what a view answers in place
    /// stays there); a failed turn's goes when the next turn starts.
    fn bridge_event(&mut self, event: &Event, cx: &mut Context<Self>) {
        match event {
            // When the project was last edited, for the title's tooltip.
            Event::State { snapshot } => {
                self.revision_time = snapshot
                    .revision_time
                    .as_deref()
                    .and_then(sidebar::parse_time);
            }
            Event::Error(error) => {
                let command = error.command.as_ref();
                if !kept_in_bar(command) {
                    return;
                }
                // As the store said it: a message left out reads as empty.
                let raw = error.message.clone();
                // Changing a conversation failed (renaming, archiving,
                // deleting, opening it): the notice says so, for
                // `scene::NOTICE_HOLD`, and the conversations are listed
                // again, so what was shown at once goes back to what is kept.
                if command == Some(&CommandName::Conversation) {
                    self.session.update(cx, |session, cx| {
                        let said = session
                            .state
                            .notices
                            .iter_mut()
                            .rev()
                            .find(|notice| notice.error && notice.text == raw);
                        if let Some(notice) = said {
                            notice.text = conversation_error(&raw);
                            notice.hold = Some(scene::NOTICE_HOLD);
                        }
                        session.send(Command::Conversations(ConversationsRequest::List));
                        cx.notify();
                    });
                }
                let readable = readable_error(&raw);
                let text = if command == Some(&CommandName::Forward) {
                    format!("Not brought forward · {readable}")
                } else {
                    readable
                };
                // A command sent while kerfd could not be reached: the
                // disconnected bar (or "Connecting…") says so already, so
                // no bar stacks under it, nor a notice over the conversation.
                if !bar_takes_error(&raw, &self.session.read(cx).state.connection) {
                    self.session.update(cx, |session, cx| {
                        session
                            .state
                            .notices
                            .retain(|notice| !(notice.error && notice.text == raw));
                        cx.notify();
                    });
                    return;
                }
                self.errors += 1;
                self.error = Some(ErrorBar {
                    raw,
                    text,
                    from_agent: command == Some(&CommandName::Agent),
                    key: self.errors,
                });
                cx.notify();
            }
            // Connected again: what was refused while kerfd could not be
            // reached is not said over the new connection.
            Event::Connection {
                status: ConnectionStatus::Ready,
                ..
            } if self
                .error
                .as_ref()
                .is_some_and(|error| error.raw == DISCONNECTED) =>
            {
                self.error = None;
                cx.notify();
            }
            Event::AgentState {
                state: AgentState::Running,
                ..
            } if self.error.as_ref().is_some_and(|error| error.from_agent) => {
                self.error = None;
                cx.notify();
            }
            _ => {}
        }
    }
}
