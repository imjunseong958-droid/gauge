//! The conversations as the sheet lists them: every folder's, or the one
//! folder's the list keeps to, the latest first under the day each last
//! changed; how each stands (the dot at its row's end, and its line); how
//! many show ("Show N more"); the archived ones among them when asked for.
//! Those new to the sheet fade in.

use super::ages::{day_words, now_seconds, parse_time};
use super::folders::{chat_named, others_of};
use super::keys::ITEM;
use super::{SidebarEvent, SidebarView};
use editor_state::folders::same_folder;
use editor_state::model::{
    Conversation, ConversationSummary, Proposal, Speaker, SummaryShow, TurnShow,
};
use editor_ui::theme::{self, layout, motion as scene, text};
use editor_ui::ui;
use gpui::{div, prelude::*, px, AnyElement, Context, Div};
use std::path::PathBuf;
use std::time::Instant;

/// How many of a long list show until "Show N more" is pressed.
pub const SHOWN_AT_FIRST: usize = 30;

/// The line under a row's title: how long ago it changed (`age`, "Open
/// now" for the open one), how it stands when that is worth saying,
/// "Archived" for one put away, and the folder it is in.
pub fn row_meta(age: &str, state: RowState, archived: bool, folder: &str) -> String {
    let stands = match state {
        RowState::Working => Some("Working"),
        RowState::Review => Some("Needs review"),
        RowState::Failed => Some("Failed"),
        RowState::Done => Some("Answered"),
        RowState::Idle => None,
    };
    [
        Some(age),
        stands,
        archived.then_some("Archived"),
        Some(folder),
    ]
    .into_iter()
    .flatten()
    .filter(|words| !words.is_empty())
    .collect::<Vec<_>>()
    .join(" · ")
}

/// How a conversation stands, as the dot at its row's end says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowState {
    /// Kerf works in it: its title has the light over it.
    Working,
    /// The open conversation has a proposal waiting for you.
    Review,
    /// The open conversation's last turn failed.
    Failed,
    /// A turn ended in it while you looked elsewhere.
    Done,
    Idle,
}

/// How the conversation `id` stands. Waiting and failing are said only of
/// the open one (`chosen`, as `open` holds it): a proposal of one of its
/// turns still pending, else its last answer an error.
pub fn row_state(
    id: &str,
    chosen: Option<&str>,
    working: bool,
    open: Option<&Conversation>,
    proposals: &[Proposal],
    settled: &[String],
) -> RowState {
    if working {
        return RowState::Working;
    }
    if let Some(open) = open.filter(|open| chosen == Some(id) && open.id == id) {
        let pending = |proposal: &str| {
            proposals
                .iter()
                .any(|known| known.proposal_id == proposal && known.is_pending())
        };
        if open
            .items
            .iter()
            .any(|turn| turn.proposal.as_deref().is_some_and(pending))
        {
            return RowState::Review;
        }
        let failed = open
            .items
            .iter()
            .rev()
            .find(|turn| turn.speaker() == Speaker::Kerf)
            .is_some_and(|turn| turn.error);
        if failed {
            return RowState::Failed;
        }
    }
    if settled.iter().any(|done| done == id) {
        RowState::Done
    } else {
        RowState::Idle
    }
}

/// Whether a title is found by what is typed in Search: anywhere in it,
/// ignoring case. Nothing typed finds every one.
pub fn matches(title: &str, query: &str) -> bool {
    let query = query.trim();
    query.is_empty() || title.to_lowercase().contains(&query.to_lowercase())
}

/// The row after a long list's first few.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum More {
    /// "Show N more".
    Show(usize),
    /// "Show less".
    Less,
}

/// How many of `total` conversations show, and the row after them. A long
/// list shows its first [`SHOWN_AT_FIRST`] unless the rest were asked for,
/// it is searched, or the open one (at `open_at`) is past them.
pub fn shown(
    total: usize,
    searching: bool,
    show_all: bool,
    open_at: Option<usize>,
) -> (usize, Option<More>) {
    if total <= SHOWN_AT_FIRST || searching {
        return (total, None);
    }
    let mut count = total;
    if !show_all {
        count = SHOWN_AT_FIRST;
        if open_at.is_some_and(|at| at >= SHOWN_AT_FIRST) {
            count = total;
        }
    }
    let all = count == total;
    let more = if !all {
        Some(More::Show(total - count))
    } else if show_all {
        Some(More::Less)
    } else {
        None
    };
    (count, more)
}

/// What the row after a long list's first few says.
pub(super) fn more_words(more: More) -> String {
    match more {
        More::Show(count) => format!("Show {count} more"),
        More::Less => "Show less".to_owned(),
    }
}

/// A line on the sheet that says how it stands ("No conversations match").
fn list_note(words: &'static str) -> Div {
    div()
        .pt(px(theme::space::S16))
        .px(px(layout::SHEET_ROW_PAD))
        .child(ui::label(words, text::SIDE_NOTE, theme::ink3()))
}

/// The name of a day over what last changed then; the first has no room
/// over it.
fn day_heading(words: String, first: bool) -> Div {
    div()
        .when(!first, |heading| heading.pt(px(layout::SHEET_DAY)))
        .pb(px(theme::space::S8))
        .px(px(layout::SHEET_ROW_PAD))
        .child(ui::line(words, text::SIDE_NOTE, theme::ink3()))
}

/// A conversation as the list holds it: the folder it is in when that is
/// not the open one, and when it last changed.
struct Listed {
    folder: Option<PathBuf>,
    /// It is another chat's: whether that one still waits for its folder.
    chat: Option<bool>,
    conversation: ConversationSummary,
    when: Option<i64>,
}

impl SidebarView {
    /// Remembers the conversations listed (`listed`: as the bridge listed
    /// them); those new to a list already shown fade in, and those whose
    /// fade has run out are let go.
    pub(super) fn note_arrivals(&mut self, listed: bool, cx: &mut Context<Self>) {
        self.arrivals.retain(|_, at| at.elapsed() < scene::APPEAR);
        let ids: Vec<String> = self
            .session
            .read(cx)
            .state
            .conversations
            .iter()
            .map(|conversation| conversation.id.clone())
            .collect();
        let first = !self.listed;
        let now = Instant::now();
        for id in ids {
            if self.seen.insert(id.clone()) && !first {
                self.arrivals.insert(id, now);
            }
        }
        if listed || !self.seen.is_empty() {
            self.listed = true;
        }
    }

    /// Esc in Search empties it, then puts the sheet away.
    pub(super) fn search_escape(&mut self, cx: &mut Context<Self>) {
        if self.search.read(cx).text().is_empty() {
            cx.emit(SidebarEvent::Hide);
        } else {
            self.search.update(cx, |field, cx| field.clear(cx));
        }
    }

    /// How many of the open folder's conversations are archived.
    pub(super) fn archived_count(&self, cx: &Context<Self>) -> usize {
        let conversations = &self.session.read(cx).state.conversations;
        conversations.iter().filter(|c| c.archived).count()
    }

    /// The list: the conversations of every folder the sheet lists, or of
    /// the one it keeps to, the latest first, each under the name of the
    /// day it last changed (the first few of a long list, unless the rest
    /// were asked for); a note when there are none or none match. It is
    /// drawn again as an age on a row turns over.
    pub(super) fn conversations(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let session = self.session.read(cx);
        let project = session.project_name();
        let current = session.project.clone();
        let others = others_of(session, &self.chat_folders);
        let kept = self.kept_to(current.as_deref(), &others);
        let listed_of = |folder: Option<&PathBuf>| match (&kept, folder) {
            (None, _) => true,
            (Some(kept), None) => current
                .as_deref()
                .is_some_and(|current| same_folder(current, kept)),
            (Some(kept), Some(folder)) => same_folder(folder, kept),
        };
        let chosen = session.conversation.clone();
        let query = self.query.clone();
        let found = |conversation: &&ConversationSummary| {
            matches(conversation.label(), &query) && (!conversation.archived || self.archived_open)
        };
        let listed_as = |folder: Option<&PathBuf>, conversation: &ConversationSummary| Listed {
            folder: folder.cloned(),
            chat: None,
            when: parse_time(&conversation.updated),
            conversation: conversation.clone(),
        };
        let mut listed: Vec<Listed> = Vec::new();
        if listed_of(None) {
            let open = session.state.conversations.iter().filter(found);
            listed.extend(open.map(|conversation| listed_as(None, conversation)));
        }
        for folder in others.iter().filter(|folder| listed_of(Some(folder))) {
            let read = self.read.get(folder).and_then(Option::as_ref);
            let theirs = read.into_iter().flatten().filter(found);
            listed.extend(theirs.map(|conversation| listed_as(Some(folder), conversation)));
        }
        // Every other chat, with all work; a folder kept to has none of them.
        for chat in self.chats.iter().filter(|_| kept.is_none()) {
            let read = self.read.get(&chat.folder).and_then(Option::as_ref);
            let theirs = read.into_iter().flatten().filter(found);
            listed.extend(theirs.map(|conversation| Listed {
                chat: Some(chat.waits),
                ..listed_as(Some(&chat.folder), conversation)
            }));
        }
        // The latest first; one whose time cannot be read, last.
        listed.sort_by_key(|item| std::cmp::Reverse(item.when.unwrap_or(i64::MIN)));

        let busy = session.state.work.busy();
        let working_in = session.state.work.conversation.clone();
        let open_conversation = session.state.open_conversation.clone();
        let proposals = session.state.snapshot.proposals.clone();
        let settled = session.state.settled.clone();
        let state_of = |conversation: &ConversationSummary| {
            let id = conversation.id.as_str();
            let working = busy
                && (working_in.as_deref() == Some(id)
                    || (working_in.is_none() && chosen.as_deref() == Some(id)));
            row_state(
                id,
                chosen.as_deref(),
                working,
                open_conversation.as_ref(),
                &proposals,
                &settled,
            )
        };
        let open_at = listed.iter().position(|item| {
            item.folder.is_none() && chosen.as_deref() == Some(item.conversation.id.as_str())
        });
        let (count, more) = shown(listed.len(), !query.is_empty(), self.show_all, open_at);
        let now = now_seconds();
        let shown_ones = listed.iter().take(count);
        self.follow_ages(shown_ones.map(|item| &item.conversation), now, cx);

        let mut rows: Vec<AnyElement> = Vec::with_capacity(count + 8);
        let mut day: Option<String> = None;
        for (index, item) in listed.iter().take(count).enumerate() {
            let words = item
                .when
                .map(|when| day_words(when, now, self.zone_offset))
                .unwrap_or_else(|| "Earlier".to_owned());
            if day.as_ref() != Some(&words) {
                rows.push(day_heading(words.clone(), day.is_none()).into_any_element());
                day = Some(words);
            }
            rows.push(match &item.folder {
                None => {
                    let state = state_of(&item.conversation);
                    // A chat's row says its folder only where its title
                    // does not; one that waits for its folder has none.
                    let folder = match (self.open_chat, current.as_deref()) {
                        (Some(true), _) => String::new(),
                        (Some(false), Some(folder)) => {
                            chat_named(folder, item.conversation.label())
                        }
                        _ => project.clone(),
                    };
                    self.row(&item.conversation, index, state, now, &folder, cx)
                        .into_any_element()
                }
                Some(folder) => {
                    self.folder_row(index, folder, &item.conversation, item.chat, now, cx)
                }
            });
        }
        let nothing = listed.is_empty();
        let column = div()
            .w_full()
            .max_w(px(layout::SHEET_COLUMN))
            .px(px(layout::SHEET_MARGIN))
            .flex_none()
            .flex()
            .flex_col()
            .children(rows)
            .when_some(more, |column, more| column.child(Self::show_more(more, cx)))
            .when(nothing && query.is_empty(), |column| {
                column.child(list_note("What you say to Kerf stays here."))
            })
            .when(nothing && !query.is_empty(), |column| {
                column.child(list_note("No conversations match"))
            })
            // Room under the last row.
            .child(div().flex_none().h(px(layout::SHEET_MARGIN)));
        div()
            .id("conversations")
            .track_scroll(&self.list_scroll)
            .flex_1()
            .min_h_0()
            .w_full()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .items_center()
            .child(column)
    }

    /// The line after a long list's first rows: pressed, the rest show,
    /// or go again.
    fn show_more(more: More, cx: &Context<Self>) -> impl IntoElement + use<> {
        Self::keyed(div().id("show-more"), ITEM)
            .flex()
            .items_center()
            .self_start()
            .h(px(theme::height::H32))
            .px(px(layout::SHEET_ROW_PAD))
            .mt(px(theme::space::S8))
            .rounded(px(theme::radius::CONTROL))
            .cursor_pointer()
            .hover(|row| row.bg(theme::raised()))
            .child(ui::line(more_words(more), text::SIDE_NOTE, theme::ink3()))
            .on_click(cx.listener(|this, _, _, cx| {
                this.show_all = !this.show_all;
                cx.notify();
            }))
    }

    /// "Archived · N" over the list: pressed, the archived ones join it
    /// (each says so in its line), or leave it.
    pub(super) fn archived_toggle(
        &self,
        count: usize,
        cx: &Context<Self>,
    ) -> impl IntoElement + use<> {
        let open = self.archived_open;
        Self::keyed(div().id("archived"), ITEM)
            .flex_none()
            .px(px(10.0))
            .h(px(theme::height::H32))
            .flex()
            .items_center()
            .rounded(px(theme::radius::CONTROL))
            .cursor_pointer()
            .when(open, |toggle| toggle.bg(theme::raised()))
            .hover(|toggle| toggle.bg(theme::raised()))
            .child(ui::line(
                format!("Archived · {count}"),
                text::SIDE_NOTE,
                if open { theme::ink() } else { theme::ink3() },
            ))
            .on_click(cx.listener(|this, _, _, cx| {
                this.archived_open = !this.archived_open;
                this.unfoldings += 1;
                cx.notify();
            }))
    }
}
