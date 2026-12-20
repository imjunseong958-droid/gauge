//! All work: every conversation of the open folder and of the other
//! folders worked on here, as one list on a sheet over the whole window,
//! the latest first under the day each last changed. It took the
//! sidebar's place, so nothing stands beside the conversation while one
//! works: the toolbar's All work opens it, a row (or Esc, or its Back)
//! puts it away. Search is at its top, with the keys as it opens; under
//! it a tab for each folder, which the list keeps to when one is pressed,
//! and New, which starts a conversation in the open folder. Settings is
//! at its head.
//!
//! A conversation Kerf works in has a band of light passing over its title
//! once each `TITLE_SHIMMER`, then resting; under Reduce Motion the title is
//! simply in ink. Done while you looked elsewhere, waiting for you, or
//! failed: a dot at the row's end, there at once, and a word in its line.
//! A conversation new to the sheet fades in where it is; archived
//! conversations fade in where they are, one after another, as they join
//! the list. A title is renamed where it is (Rename… in its menu, or F2),
//! and deleting one asks first, over the window.
//!
//! A folder's tab, chosen, opens its menu: the open folder's has the
//! folders and the ways to another; another's has its own (Remove from
//! All Work). Tab reaches the rows and buttons from the window, with a
//! ring; Enter or Space presses them, Shift+F10 or the Menu key opens a
//! row's menu, the arrows move in menus.

mod account;
mod ages;
mod app_menu;
mod conversation_files;
mod entries;
mod folders;
mod keys;
mod list;
mod menus;
mod row;

pub use account::{account_line, account_of};
pub use ages::{ago, day_words, local_day, parse_time, relative_time, relative_time_changes};
pub use app_menu::{app_menu_items, app_rows, AppDoes, AppMenuInput, AppRow, ChooseKeymap};
pub use conversation_files::{conversation_summary, folder_conversations, CONVERSATIONS};
pub use entries::{
    chat_entries, folder_entries, menu_step, other_folder_entries, recent_folders, reveal_words,
    row_entries, Entry, MenuEntry,
};
pub use folders::{chat_named, forget_folder};
pub use keys::{
    bind_keys, key_bindings, DeleteRow, FocusNext, FocusPrevious, Fold, MenuChoose, MenuClose,
    MenuDown, MenuUp, OpenMenu, RenameRow, Unfold, CONTEXT, FOLDER, FOLDER_KEYS, ITEM, MENU, ROW,
    ROW_KEYS,
};
pub use list::{matches, row_meta, row_state, shown, More, RowState, SHOWN_AT_FIRST};
pub use menus::{menu_item, menu_panel, menu_separator};
pub use row::{renamed, shimmer_step, TITLE_SHIMMER_STEPS};

use editor_session::session::Session;
use editor_state::model::ConversationSummary;
use editor_state::store::Change;
use editor_ui::icons::Icon;
use editor_ui::input::{InputEvent, TextInput};
use editor_ui::theme::{self, layout, text};
use editor_ui::ui::{self, icon_button};
use gpui::{
    div, prelude::*, px, Context, Entity, EventEmitter, FocusHandle, Focusable, MouseButton,
    Pixels, Point, Subscription, Task, Window,
};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;

pub enum SidebarEvent {
    Settings,
    /// Back, or Esc with nothing typed in Search: the sheet goes.
    Hide,
    /// Delete this conversation, once the person has said so.
    Delete(String),
    /// A field the sheet had the keys in is done: the window takes them back.
    Done,
    /// One of its menus opened: the window puts its own away.
    MenuOpened,
    /// A conversation was chosen, or a new one in a folder: the window puts
    /// the sheet away and gives the composer the keys, so what is typed
    /// next is the request.
    Chosen,
    /// Another folder's conversation `id` (None: a new one) was chosen: the
    /// window has it opened in `folder`'s window once `OpenRecent`,
    /// dispatched right after, has run
    /// (`kerf_editor::workspace::open_conversation_in`).
    OpenConversationIn {
        folder: PathBuf,
        id: Option<String>,
    },
    /// New: a chat of its own, in a place of its own, which the window
    /// opens in its own place.
    NewChat,
    /// Delete the chat titled `title` whose folder is `folder` (one this
    /// window is not on), with that folder, once the person has said so.
    DeleteChat {
        folder: PathBuf,
        title: String,
    },
}

impl EventEmitter<SidebarEvent> for SidebarView {}

/// Which of the sheet's menus is open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SidebarMenu {
    /// A conversation's, by its id.
    Row(String),
    /// The open folder's name: the folders, and the ways to another.
    Folder,
    /// Another folder's, by its path.
    Other(PathBuf),
    /// Another chat's: its folder, its conversation's id and title, and
    /// whether it still waits for a folder of its own.
    Chat {
        folder: PathBuf,
        id: String,
        title: String,
        waits: bool,
    },
}

pub struct SidebarView {
    session: Entity<Session>,
    /// The conversations' list, for its fades.
    list_scroll: gpui::ScrollHandle,
    archived_open: bool,
    /// How many times the archived ones were unfolded: each unfolding
    /// staggers them in afresh.
    unfoldings: u64,
    /// The menu open, if one is, and the item of it the arrows are on.
    menu: Option<SidebarMenu>,
    menu_chosen: Option<usize>,
    /// An open menu holds the keys; it gives them back to what had them
    /// (`menu_return`) when it closes from the keys or by a choice.
    menu_focus: FocusHandle,
    menu_return: Option<FocusHandle>,
    /// Where a right-click opened the menu open, in the window: it opens
    /// at the pointer there, as a context menu does. None: anchored under
    /// its row (its ⋯ button, the keys).
    menu_at: Option<Point<Pixels>>,
    /// Keys to give back once the menu that had them is gone.
    refocus: Option<FocusHandle>,
    /// An item was chosen from the keys: the menu, gone, holds them until
    /// that key comes up, then gives them back to what had them (None:
    /// nothing did). Given back at once, the key coming up would press
    /// what had them, which opens the menu again or the folder it was for.
    give_back_on_key_up: Option<Option<FocusHandle>>,
    shimmer_since: Instant,
    search: Entity<TextInput>,
    query: String,
    rename: Entity<TextInput>,
    /// The conversation whose title is being edited.
    renaming: Option<String>,
    /// A long list shows all of itself.
    show_all: bool,
    /// The folder the list keeps to; None for every folder's.
    tab: Option<PathBuf>,
    /// The other folders' conversations as read when the sheet last came
    /// over the window (None while they are being read, away from it).
    read: HashMap<PathBuf, Option<Vec<ConversationSummary>>>,
    /// The chats that have a place of their own (`editor_state::folders`),
    /// but for the one this window is on, as found when the sheet last
    /// came over the window; every chat's folder, however written, so that
    /// none is listed as a folder too; whether the open project is a chat,
    /// and one that still waits for its folder; and the project they were
    /// found for.
    chats: Vec<editor_state::folders::Chat>,
    chat_folders: HashSet<PathBuf>,
    open_chat: Option<bool>,
    read_for: Option<PathBuf>,
    /// How far east of UTC the person is, in seconds: the days the list
    /// names are theirs.
    zone_offset: i64,
    /// Every conversation the list has held, and whether it has been
    /// listed at all: what was there at first shows at once.
    seen: HashSet<String>,
    listed: bool,
    /// Conversations new to the list, and when they came.
    arrivals: HashMap<String, Instant>,
    /// The sheet is over the window: put away, its titles' light rests.
    shown: bool,
    /// Draws the working titles' light again, a step at a time, while Kerf
    /// works, the sheet shows and motion is on ([`Self::follow_shimmer`]).
    shimmer_tick: Option<Task<()>>,
    /// Drawn again as a conversation's age in its tip ("4m") turns over.
    ages: editor_ui::motion::Redraw,
    _subscriptions: Vec<Subscription>,
}

impl SidebarView {
    pub fn new(session: Entity<Session>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        bind_keys(cx);
        let search = cx.new(|cx| TextInput::new(cx, "Search all work").with_style(text::READING));
        let rename = cx.new(|cx| TextInput::new(cx, "Conversation title").with_style(text::SIDE));
        let rename_focus = rename.read(cx).focus_handle(cx);
        let menu_focus = cx.focus_handle();
        let subscriptions = vec![
            // A menu that loses the keys to something else goes; one
            // waiting for a key to come up gives them back if the window
            // goes to the back first.
            cx.on_blur(&menu_focus, window, |this, window, cx| {
                if this.give_back_on_key_up.is_some() {
                    if window.is_window_active() {
                        this.give_back_on_key_up = None;
                    } else {
                        this.give_back_keys(window, cx);
                    }
                } else {
                    this.close_menus(cx);
                }
            }),
            // A letter typed in an open menu goes to its next item that
            // starts with it, as in the kit's menus; nothing else typed
            // there reaches the window under it.
            menus::letters_in_menu(menu_focus.clone(), cx),
            // The light over a working title follows Kerf's work.
            // And the chats are found again once the project is another
            // folder (a chat given its own).
            cx.observe(&session, |this, session, cx| {
                this.follow_shimmer(cx);
                if this.shown && session.read(cx).project != this.read_for {
                    this.read_folders(cx);
                }
                cx.notify();
            }),
            cx.subscribe(&session, |this, _, change: &Change, cx| {
                if *change == Change::Conversations {
                    this.note_arrivals(true, cx);
                }
            }),
            cx.observe_global::<editor_session::session::UpdateGlobal>(|_, cx| cx.notify()),
            cx.subscribe_in(&search, window, |this, field, event: &InputEvent, _, cx| {
                match event {
                    InputEvent::Changed => {
                        this.query = field.read(cx).text().trim().to_owned();
                        cx.notify();
                    }
                    // Esc empties the field, then puts the sheet away.
                    InputEvent::Cancel => this.search_escape(cx),
                    InputEvent::Submit => {}
                }
            }),
            cx.subscribe_in(
                &rename,
                window,
                |this, _, event: &InputEvent, _, cx| match event {
                    InputEvent::Submit => this.finish_rename(true, true, cx),
                    InputEvent::Cancel => this.finish_rename(false, true, cx),
                    InputEvent::Changed => {}
                },
            ),
            // Leaving the field keeps what was typed.
            cx.on_blur(&rename_focus, window, |this, _, cx| {
                this.finish_rename(true, false, cx)
            }),
            // Tab from the window itself (nothing in it holding the keys)
            // comes into the sheet while it shows; a field, a menu or what
            // is over the window keeps its own Tab.
            {
                let this = cx.weak_entity();
                let handle = window.window_handle();
                cx.intercept_keystrokes(move |event, window, cx| {
                    let keystroke = &event.keystroke;
                    let modifiers = keystroke.modifiers;
                    if window.window_handle() != handle
                        || keystroke.key != "tab"
                        || modifiers.control
                        || modifiers.alt
                        || modifiers.platform
                        || modifiers.function
                    {
                        return;
                    }
                    let at_window = window.context_stack().last().is_none_or(|context| {
                        context.contains(editor_session::commands::WORKSPACE)
                    });
                    let shown = this.read_with(cx, |this, _| this.shown).unwrap_or(false);
                    if at_window && shown {
                        if modifiers.shift {
                            window.focus_prev(cx);
                        } else {
                            window.focus_next(cx);
                        }
                        cx.stop_propagation();
                    }
                })
            },
        ];
        let mut sidebar = Self {
            session,
            list_scroll: gpui::ScrollHandle::new(),
            archived_open: false,
            unfoldings: 0,
            menu: None,
            menu_chosen: None,
            menu_focus,
            menu_return: None,
            menu_at: None,
            refocus: None,
            give_back_on_key_up: None,
            shimmer_since: Instant::now(),
            search,
            query: String::new(),
            rename,
            renaming: None,
            show_all: false,
            tab: None,
            read: HashMap::new(),
            chats: Vec::new(),
            chat_folders: HashSet::new(),
            open_chat: None,
            read_for: None,
            zone_offset: 0,
            seen: HashSet::new(),
            listed: false,
            arrivals: HashMap::new(),
            shown: false,
            shimmer_tick: None,
            ages: editor_ui::motion::Redraw::default(),
            _subscriptions: subscriptions,
        };
        sidebar.note_arrivals(false, cx);
        sidebar.follow_shimmer(cx);
        sidebar
    }

    /// Whether the sheet is over the window; put away, it asks for no
    /// frames of its own (its titles' light rests), takes its menus with
    /// it, and what was typed in Search is let go.
    pub fn set_shown(&mut self, shown: bool, cx: &mut Context<Self>) {
        if self.shown != shown {
            self.shown = shown;
            if !shown {
                self.close_menus(cx);
                if !self.query.is_empty() {
                    self.search.update(cx, |field, cx| field.clear(cx));
                    self.query.clear();
                }
            } else {
                self.read_folders(cx);
            }
            self.follow_shimmer(cx);
            cx.notify();
        }
    }

    /// Finds the chats and reads the other folders' conversations again:
    /// one of them was taken away.
    pub fn read_again(&mut self, cx: &mut Context<Self>) {
        self.read_folders(cx);
        cx.notify();
    }

    /// How far east of UTC the person is, in seconds, as the window finds
    /// it when the sheet opens.
    pub fn set_zone_offset(&mut self, seconds: i64) {
        self.zone_offset = seconds;
    }

    /// The keys go to Search, as the sheet opens: what is typed finds.
    pub fn focus_search(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.search.update(cx, |field, cx| field.focus(window, cx));
    }

    /// The sheet's head, as tall as the toolbar it covers: Back, and
    /// Settings at its end.
    fn head(window: &Window, cx: &Context<Self>) -> impl IntoElement + use<> {
        div()
            .h(px(layout::TOOLBAR))
            .flex_none()
            .flex()
            .items_center()
            // On macOS outside full screen the window buttons sit here, so
            // Back starts past them, and the row's empty stretch moves and
            // zooms the window.
            .pl(px(editor_ui::chrome::title_bar_lead(window)))
            .pr(px(theme::space::S8))
            .gap(px(theme::space::S8))
            .child(
                icon_button("hide-sidebar", Icon::ChevronLeft)
                    .tooltip("Back to the conversation")
                    .key(editor_state::shortcuts::shown_keys("Escape"))
                    .on_click(cx.listener(|_, _, _, cx| cx.emit(SidebarEvent::Hide))),
            )
            .child(editor_ui::chrome::title_bar_stretch(
                div().flex_1().h_full(),
            ))
            .child(
                Self::keyed(div().id("settings"), ITEM)
                    .flex()
                    .flex_none()
                    .items_center()
                    .gap(px(theme::space::S8))
                    .h(px(theme::height::H32))
                    .px(px(10.0))
                    .rounded(px(theme::radius::CONTROL))
                    .cursor_pointer()
                    .hover(|button| button.bg(theme::raised()))
                    .child(Icon::Gear.view(16.0, theme::ink2()))
                    .child(ui::line("Settings", text::SIDE_NOTE, theme::ink2()))
                    .on_click(cx.listener(|_, _, _, cx| cx.emit(SidebarEvent::Settings))),
            )
    }

    /// Over the list, as wide as it: the sheet's name with Search at its
    /// end; under them the folders' tabs, and at their end the archived
    /// ones' switch (while the open folder has any) and New.
    fn top(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let archived = self.archived_count(cx);
        let search = div()
            .flex_none()
            .w(px(layout::SHEET_SEARCH_WIDE))
            .h(px(layout::SHEET_SEARCH))
            .flex()
            .items_center()
            .gap(px(theme::space::S8))
            .px(px(theme::space::S12))
            .rounded(px(theme::radius::CONTROL))
            .bg(theme::raised())
            .border_1()
            .border_color(theme::line2())
            .child(Icon::Search.view(16.0, theme::ink3()))
            .child(div().flex_1().min_w_0().child(self.search.clone()));
        let new = Self::keyed(div().id("new-conversation"), ITEM)
            .flex()
            .flex_none()
            .items_center()
            .gap(px(theme::space::S6))
            .h(px(theme::height::H32))
            .px(px(theme::space::S12))
            .rounded(px(theme::radius::CONTROL))
            .cursor_pointer()
            .bg(theme::ink())
            .hover(|button| button.bg(theme::ink2()))
            .child(Icon::Plus.view(14.0, theme::surround()))
            .child(ui::line("New", text::SIDE_NAME, theme::surround()))
            .relative()
            .child(ui::tip_zone(
                "new-conversation-tip",
                Some(ui::Tip::new("New chat")),
            ))
            .on_click(cx.listener(|_, _, _, cx| cx.emit(SidebarEvent::NewChat)));
        div().flex_none().w_full().flex().justify_center().child(
            div()
                .w_full()
                .max_w(px(layout::SHEET_COLUMN))
                .px(px(layout::SHEET_MARGIN))
                .pt(px(theme::space::S12))
                .pb(px(theme::space::S16))
                .flex()
                .flex_col()
                .gap(px(theme::space::S16))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(theme::space::S16))
                        .pl(px(layout::SHEET_ROW_PAD))
                        .child(
                            ui::line("All work", text::SHEET_TITLE, theme::ink())
                                .flex_1()
                                .min_w_0(),
                        )
                        .child(search),
                )
                .child(
                    div()
                        .flex()
                        .items_start()
                        .gap(px(theme::space::S8))
                        .child(div().flex_1().min_w_0().child(self.tabs(cx)))
                        .when(archived > 0, |row| {
                            row.child(self.archived_toggle(archived, cx))
                        })
                        .child(new),
                ),
        )
    }
}

impl Render for SidebarView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // The light over a working title rests under Reduce Motion, read as
        // the sheet draws.
        self.follow_shimmer(cx);
        // A menu that had the keys has gone: they go back where they were,
        // once what closed it has run its course (a press elsewhere giving
        // them to what it pressed, the app's menu opening in its place).
        if let Some(back) = self.refocus.take()
            && self.menu_focus.is_focused(window)
        {
            cx.defer_in(window, move |_, window, cx| window.focus(&back, cx));
        }
        // A menu gone by a key still down holds the keys, unseen, until it
        // comes up; Enter and Space press nothing meanwhile.
        let key_down_after_choice = self.held_keys(window, cx);
        let top = self.top(cx);
        let list = self.conversations(cx);

        div()
            .size_full()
            .relative()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme::surround())
            // Nothing under the sheet is pressed or scrolled through it.
            .occlude()
            .key_context(CONTEXT)
            .on_action(cx.listener(|_, _: &FocusNext, window, cx| window.focus_next(cx)))
            .on_action(cx.listener(|_, _: &FocusPrevious, window, cx| window.focus_prev(cx)))
            .children(key_down_after_choice)
            .child(Self::head(window, cx))
            .child(top)
            .child(list)
            // Over the rows: a fade where one is cut at the top, and at
            // the foot while there is more.
            .child(ui::scroll_fade(&self.list_scroll, theme::surround()))
            .on_mouse_down(MouseButton::Right, |_, _, _| {})
    }
}
