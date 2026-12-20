//! The editor's window: one room, and in it the conversation with Kerf
//! alone, the picture coming up in its column once there is a cut to show.
//! Every other conversation and folder is on All work, a sheet that comes
//! over the whole window from the toolbar and goes as one is chosen. What
//! one goes into (Settings) is over the window, which dims.
//!
//! Every region moves by a [`Tween`] of its own: All work fades in over the
//! room, and the picture comes up over the composer. State changes at once;
//! motion follows.
//!
//! Under the toolbar, bars say what stands in the way until it is dealt
//! with: kerfd gone (Reconnect), project.kerf changed on disk (keep the
//! editor's version or load the file's), the last error (Dismiss). What
//! cannot be undone, and a folder that is not a project yet, are asked
//! first, over the window ([`Confirm`]).
//!
//! A command that cannot run now says why, as a notice, and the toolbar's
//! buttons are greyed with the reason (and their keys) in their tooltips.
//! Another project, new, chosen or recent, opens in place of this window.

mod app_menu;
mod asked;
mod bars;
mod events;
mod flights;
mod inspector;
mod keys;
mod modal;
mod panel;
mod projects;
mod run;
mod title;
mod toolbar;

pub use app_menu::{app_menu_left, app_menu_place, app_menu_room};
pub use asked::{CloseConfirm, Confirm, ConfirmDefault};
pub use bars::{
    bar_takes_error, conversation_error, first_line, kept_in_bar, notice_bottom, readable_error,
    standing_problem, StandingInput,
};
pub use flights::{
    back_flight_at, grow_flight_at, grow_shows, lerp_bounds, let_go_flight_at, FlightKind,
};
pub use keys::{escape_goes, holds_keys_itself, settle_keys, EscapeAt, EscapeGoes, Holder, KeysGo};
pub use panel::{dock_bar, dock_card, dock_rest, dock_room, picture_in, picture_within};
pub use projects::{
    folder_media, open_conversation_in, open_folder, open_folder_in, open_folder_with,
    window_title, FOLDER_MEDIA,
};
pub use run::frame_step;
pub use title::{
    edited_ago, edited_ago_changes, edited_ago_changes_in, edited_ago_in, local_day, title_tip,
};
pub use toolbar::running_words;

/// How long a stand-in holds and fades (kept here for the tests and views
/// that name them so).
pub use editor_stage::stage::{render_card_shows, render_stop_holds, RenderCard};
pub use editor_ui::theme::motion::{STAND_IN_MOST, STAND_IN_RELEASE};

use bars::{ErrorBar, BAR};
use editor_chat::chat::ChatView;
use editor_session::commands::WORKSPACE;
use editor_session::session::Session;
use editor_sidebar::sidebar::SidebarView;
use editor_stage::stage::StageView;
use editor_ui::input::TextInput;
use editor_ui::motion::Tween;
use editor_ui::theme::{self, layout, motion as scene, text};
use editor_ui::ui;
use flights::{flown, Flight};
use gpui::{
    div, prelude::*, px, AnyElement, AnyView, App, Bounds, Context, Entity, FocusHandle, Focusable,
    Pixels, StyleRefinement, Subscription, Window,
};
use std::cell::Cell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Instant;
use title::under_title;

pub struct Workspace {
    session: Entity<Session>,
    sidebar: Entity<SidebarView>,
    chat: Entity<ChatView>,
    stage: Entity<StageView>,
    /// What one has gone into (Settings, the palette, a dialog), over the
    /// window, and how many times one has been opened.
    modal: Option<(AnyView, u64)>,
    modals_opened: u64,
    focus_handle: FocusHandle,
    /// All work is over the window (the view is still named for the
    /// sidebar whose place it took), and how far it has come in.
    sidebar_open: bool,
    sidebar_shown: Tween,
    /// The picture's card over the composer is open (the picture, not its
    /// bar), and how far it has opened; how much of the card there is at
    /// all (none in a conversation Kerf has made no picture in); and the
    /// conversation it was last kept for.
    panel_open: bool,
    panel_shown: Tween,
    card_shown: Tween,
    card_for: Option<String>,
    /// The chat this window is on has no folder of its own yet: its entry
    /// among the chats (`editor_state::folders`). Once it has made
    /// something and rests (`work_rested`: since when), its place is moved
    /// among the person's projects (`folder_moving` while it is), unless
    /// that was refused once (`folder_refused`). `folder_look`: it is
    /// looked at again shortly.
    chat_entry: Option<PathBuf>,
    work_rested: Option<Instant>,
    folder_look: bool,
    folder_moving: bool,
    folder_refused: bool,
    /// The conversation's menu, from the chevron after its title.
    title_menu: Option<Entity<ui::Menu>>,
    /// The app's menu while it is open, under the toolbar's ⋯.
    app_menu: Option<Entity<ui::Menu>>,
    /// How tall the app's menu was laid out, once it has been: where it
    /// sits in the room the window has for it follows.
    app_menu_tall: Rc<Cell<Option<f32>>>,
    /// How far the wheel has moved it in its room, when it is taller.
    app_menu_scrolled: Rc<Cell<f32>>,
    title_field: Entity<TextInput>,
    /// The conversation whose title the toolbar edits in place.
    renaming_title: Option<String>,
    error: Option<ErrorBar>,
    errors: u64,
    /// A folder that was no project yet: its media comes in once kerfd has it.
    start_media: Option<PathBuf>,
    window_title: String,
    /// Activity, from the title's menu: what the window and Kerf did.
    activity_open: bool,
    /// What travels over the window: the picture growing out of what it
    /// came from or going back into its card.
    flights: Vec<Flight>,
    /// The picture growing out of what it came from, since when.
    grow: Option<Instant>,
    /// What was called off before it landed (a stand-in a new one takes
    /// over from, one yet to leave as its pane went): it leaves the window
    /// as it next draws, a frame it carried with it ([`Workspace::flights_now`]).
    called_off: Vec<Flight>,
    /// The picture going back into its card, or its stand-in let go as the
    /// picture went before it had grown, since when: the stage is not drawn
    /// meanwhile.
    going_back: Option<Instant>,
    /// Each command's keys in the keymap they were read for, as the system
    /// writes them, for the toolbar's tooltips.
    keys: (String, HashMap<String, Vec<String>>),
    /// The keys have been settled once, as the window first came to the
    /// front ([`Workspace::settle_focus`]); and they are to be settled again
    /// once this frame is drawn (a region that held them has folded away).
    focus_settled: bool,
    settle_soon: bool,
    /// The toolbar's own Tab stops that are not the kit's: All work and
    /// the title.
    all_work_focus: FocusHandle,
    title_stop: FocusHandle,
    /// Where the toolbar's title starts, in the window: its menu and
    /// Activity open under it.
    title_at: Rc<Cell<f32>>,
    /// The first snapshot has settled the keys: in the composer when opening
    /// a fresh project without a cut.
    keys_found_their_place: bool,
    /// The conversation Kerf works in, while it does: a turn that ends in
    /// it while the window is in the back leaves its dot.
    working_in: Option<String>,
    /// When the project was last edited (`revisionTime`), seconds since 1970.
    revision_time: Option<i64>,
    /// Whether what a proposal changed is being watched (1) or not (0):
    /// the picture is brought in as watching starts.
    reel_reach: Tween,
    /// Drawn again as the title tip's "Edited 2 min ago" turns over.
    ages: editor_ui::motion::Redraw,
    _subscriptions: Vec<Subscription>,
}

/// Where the window's regions are this frame, each where its tween has
/// got to: worked out as the window draws, and never kept.
struct Regions {
    window_height: f32,
    /// How far All work has come in over the window.
    sheet: f32,
    /// The room: the whole window, from its left edge.
    main_left: f32,
    main_width: f32,
    /// The bars under the toolbar, and the room under them.
    bars_height: f32,
    content_height: f32,
    /// The picture's card over the composer: how much of it there is, how
    /// far it has opened from its bar, where it rests once open, and where
    /// it is now.
    card_shows: f32,
    panel: f32,
    dock: Bounds<Pixels>,
    card: Bounds<Pixels>,
    conversation_width: f32,
    /// Where the toolbar's title starts: its menu and Activity open there.
    title_left: f32,
}

impl Workspace {
    pub fn new(session: Entity<Session>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let sidebar = cx.new(|cx| SidebarView::new(session.clone(), window, cx));
        let chat = cx.new(|cx| ChatView::new(session.clone(), window, cx));
        let stage = cx.new(|cx| StageView::new(session.clone(), window, cx));
        let title_field =
            cx.new(|cx| TextInput::new(cx, "Conversation title").with_style(text::TITLE));
        let title_focus = title_field.read(cx).focus_handle(cx);
        let mut subscriptions = Self::follow_session(&session, window, cx);
        subscriptions.extend(Self::follow_views(
            &sidebar,
            &chat,
            &title_field,
            window,
            cx,
        ));
        subscriptions.extend(Self::follow_window(&title_focus, window, cx));
        subscriptions.push(Self::escape_first(window, cx));
        subscriptions
            .push(cx.observe_global::<editor_session::session::UpdateGlobal>(|_, cx| cx.notify()));
        // The conversation and All work keep what they drew until they
        // say they changed (`still`): the window saying it changed says so
        // for them too, as what they draw of it (an update ready, a pane
        // opened) they do not follow.
        subscriptions.push(cx.observe_self(|this, cx| {
            this.chat.update(cx, |_, cx| cx.notify());
            this.sidebar.update(cx, |_, cx| cx.notify());
        }));
        let focus_handle = cx.focus_handle();
        subscriptions.push(cx.on_focus(&focus_handle, window, |this, _, cx| this.settle_soon(cx)));
        window.focus(&focus_handle, cx);
        let mut this = Self {
            session,
            sidebar,
            chat,
            stage,
            modal: None,
            modals_opened: 0,
            focus_handle,
            sidebar_open: false,
            sidebar_shown: Tween::at(0.0),
            panel_open: false,
            panel_shown: Tween::at(0.0),
            card_shown: Tween::at(0.0),
            card_for: None,
            chat_entry: None,
            work_rested: None,
            folder_look: false,
            folder_moving: false,
            folder_refused: false,
            title_menu: None,
            app_menu: None,
            app_menu_tall: Rc::new(Cell::new(None)),
            app_menu_scrolled: Rc::new(Cell::new(0.0)),
            title_field,
            renaming_title: None,
            error: None,
            errors: 0,
            start_media: None,
            window_title: String::new(),
            activity_open: false,
            flights: Vec::new(),
            grow: None,
            called_off: Vec::new(),
            going_back: None,
            keys: (String::new(), HashMap::new()),
            focus_settled: false,
            settle_soon: false,
            all_work_focus: cx.focus_handle().tab_stop(true),
            title_stop: cx.focus_handle().tab_stop(true),
            title_at: Rc::new(Cell::new(0.0)),
            keys_found_their_place: false,
            working_in: None,
            revision_time: None,
            reel_reach: Tween::at(0.0),
            ages: editor_ui::motion::Redraw::default(),
            _subscriptions: subscriptions,
        };
        // What the window's first frame would otherwise have had to set: the
        // keys the toolbar's tips name, the picture brought in for a change
        // being watched, and whether the picture shows, told to the session.
        this.refresh_keys(cx);
        this.follow_reel(cx);
        this.tell_picture_open(cx);
        this.chat_entry = this.waiting_entry(cx);
        this
    }

    pub fn session(&self) -> &Entity<Session> {
        &self.session
    }

    /// Marks a folder that was no project yet so its media imports once kerfd
    /// sends the first snapshot.
    pub(crate) fn set_start_media(&mut self, folder: PathBuf) {
        if self.start_media.is_none() {
            self.start_media = Some(folder);
        }
    }

    /// Whether Kerf works in conversation `id` now.
    fn conversation_working(&self, id: &str, cx: &App) -> bool {
        let session = self.session.read(cx);
        let work = &session.state.work;
        work.busy()
            && (work.conversation.as_deref() == Some(id)
                || (work.conversation.is_none() && session.conversation.as_deref() == Some(id)))
    }

    /// Brings All work over the window, the keys in its Search, or puts it
    /// away, the keys back in the composer: what is typed next is the
    /// request.
    fn set_sidebar(&mut self, open: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.sidebar_open == open {
            return;
        }
        self.sidebar_open = open;
        self.close_menus(window, cx);
        self.sidebar.update(cx, |sidebar, cx| {
            if open {
                // The days the list names are the person's own.
                let zone = jiff::tz::TimeZone::system();
                let offset = zone.to_offset(jiff::Timestamp::now()).seconds();
                sidebar.set_zone_offset(i64::from(offset));
            }
            sidebar.set_shown(open, cx);
            if open {
                sidebar.focus_search(window, cx);
            }
        });
        self.sidebar_shown
            .go(if open { 1.0 } else { 0.0 }, scene::FADE);
        if !open && self.modal.is_none() {
            self.chat
                .update(cx, |chat, cx| chat.focus_composer(window, cx));
        }
        cx.notify();
    }

    /// Where the window's regions are this frame, with `bars` bars under
    /// the toolbar: each where its tween has got to.
    fn regions(&self, bars: usize, foot_update: bool, window: &Window, cx: &App) -> Regions {
        let session = self.session.read(cx);
        let viewport = window.viewport_size();
        let (window_width, window_height) = (f32::from(viewport.width), f32::from(viewport.height));
        let sheet = self.sidebar_shown.sample(window);
        let panel = self.panel_shown.sample(window);
        let (main_left, main_width) = (0.0, window_width);
        let bars_height = BAR * bars as f32;
        let update_foot = if foot_update {
            editor_launcher::settings::UPDATE_STRIP_HEIGHT
        } else {
            0.0
        };
        let content_height = (window_height - layout::TOOLBAR - bars_height - update_foot).max(0.0);
        // The conversation keeps the room's whole width: the picture's
        // card stands inside it, over its composer.
        let conversation_width = main_width;
        let room = self.chat.read(cx).dock_at();
        let content_top = layout::TOOLBAR + bars_height;
        let dock = panel::dock_rest(
            room,
            editor_stage::stage::shown_aspect(session),
            main_left,
            main_width,
            content_top,
            content_height,
        );
        let bar = panel::dock_bar(room, main_left, main_width, content_top, content_height);
        Regions {
            window_height,
            sheet,
            main_left,
            main_width,
            bars_height,
            content_height,
            card_shows: self.card_shown.sample(window),
            panel,
            dock,
            card: panel::dock_card(bar, dock, panel),
            conversation_width,
            title_left: self.title_at.get(),
        }
    }

    /// All work, fading in over the whole window and rising into place.
    fn sheet_layer(&self, regions: &Regions) -> impl IntoElement + use<> {
        div()
            .absolute()
            .top(px(scene::MENU_RISE * (1.0 - regions.sheet)))
            .bottom_0()
            .left_0()
            .right_0()
            .opacity(regions.sheet)
            .child(still(&self.sidebar))
    }

    /// The room: the toolbar, the bars under it, and the conversation with
    /// the picture in its column.
    fn main_column(
        &self,
        regions: &Regions,
        bars: Vec<AnyElement>,
        update_foot: Option<AnyElement>,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        div()
            .absolute()
            .top_0()
            .bottom_0()
            .left(px(regions.main_left))
            .w(px(regions.main_width))
            .flex()
            .flex_col()
            // Under All work at rest, nothing of the room is a Tab stop.
            .when(regions.sheet >= 1.0, |room| room.invisible())
            .child(self.toolbar(window, cx))
            .children(bars)
            .child(
                div()
                    .relative()
                    .h(px(regions.content_height))
                    .w_full()
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .bottom_0()
                            .left_0()
                            .w(px(regions.conversation_width))
                            .child(still(&self.chat)),
                    )
                    .when(regions.card_shows > 0.001, |content| {
                        // The picture's card stands over the composer, in
                        // the room the conversation keeps for it there.
                        let top = f32::from(regions.card.origin.y);
                        content.child(
                            div()
                                .absolute()
                                .top(px(top - layout::TOOLBAR - regions.bars_height))
                                .left(px(f32::from(regions.card.origin.x) - regions.main_left))
                                .occlude()
                                .opacity(regions.card_shows)
                                .child(self.panel(regions)),
                        )
                    }),
            )
            .when_some(update_foot, |column, button| {
                column.child(
                    div()
                        .h(px(editor_launcher::settings::UPDATE_STRIP_HEIGHT))
                        .flex_none()
                        .w_full()
                        .px(px(theme::space::S8))
                        .border_t_1()
                        .border_color(theme::line())
                        .flex()
                        .items_center()
                        .child(div().w(px(248.0)).max_w_full().child(button)),
                )
            })
    }
}

impl Focusable for Workspace {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for Workspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // A region folded away gave back the keys it held: they settle now
        // that it is laid out as it is.
        if std::mem::take(&mut self.settle_soon) {
            cx.defer_in(window, |this, window, cx| this.settle_focus(window, cx));
        }
        // The menu bar greys and ticks the registry's rows as this window,
        // in front, has them.
        if cfg!(target_os = "macos") && window.is_window_active() {
            let states = self.menu_states(cx);
            let project = self.session.read(cx).project.clone();
            editor_session::commands::set_menu_states(states, project.as_deref(), cx);
        }
        let bars = self.bars(cx);
        let has_update =
            editor_session::session::update_banner(&editor_session::session::update_status(cx))
                .is_some();
        self.keep_card(cx);
        let regions = self.regions(bars.len(), has_update, window, cx);
        // The conversation keeps the card's room over its composer.
        let room = panel::dock_room(regions.card) * regions.card_shows;
        let kept = self.card_shown.target() > 0.5;
        self.chat
            .update(cx, |chat, cx| chat.set_dock(room, kept, cx));
        let update_foot = has_update
            .then(|| {
                let project_path = self.session.read(cx).project.clone();
                editor_launcher::settings::update_button("workspace-update", project_path, cx)
            })
            .flatten();
        // Where the picture will be once the panel has come to rest, for
        // what grows into it.
        let picture_home = self.picture_home(&regions, cx);
        let flights = self.flights_now(Some(picture_home), window, cx);
        // While the picture grows the stage is not drawn until its
        // stand-in lands; going back into its card, the stage is not drawn.
        let stage_shows = self.panel_shows();
        // The stage is the card's bar while it is closed, its picture open.
        self.stage.update(cx, |stage, cx| {
            stage.set_form(regions.panel, stage_shows, cx);
        });

        Self::actions(
            div().key_context(WORKSPACE).track_focus(&self.focus_handle),
            cx,
        )
        .size_full()
        .relative()
        .overflow_hidden()
        .bg(theme::surround())
        .font(theme::ui_font(gpui::FontWeight::NORMAL))
        .text_color(theme::ink())
        .child(self.main_column(&regions, bars, update_foot, window, cx))
        .when(regions.sheet > 0.0, |root| {
            root.child(self.sheet_layer(&regions))
        })
        .when_some(self.title_menu.clone(), |root, menu| {
            root.child(under_title(regions.title_left, menu))
        })
        .when(self.activity_open, |root| {
            root.child(under_title(regions.title_left, self.activity_view(cx)))
        })
        .when_some(self.app_menu.clone(), |root, menu| {
            root.child(self.app_menu_layer(menu, &regions, window))
        })
        // What travels over the window: frames going home, the picture
        // growing or going back.
        .children(flights.into_iter().map(flown))
        .children(self.modal(window, cx))
        // Notices sit over the conversation, above what is open over the window.
        .child(
            div()
                .absolute()
                .top(px(layout::TOOLBAR + regions.bars_height))
                .bottom_0()
                .left(px(regions.main_left))
                .w(px(regions.conversation_width))
                .child(self.notices(window, cx)),
        )
    }
}

/// Pixels as points.
pub fn points(value: Pixels) -> f32 {
    f32::from(value)
}

/// `view` filling its place, drawn again only when it says it changed (or its place does):
/// what it laid out and painted last is used again meanwhile. Playback draws the window
/// many times a second, and the conversation and All work, which lay out all they hold,
/// change in few of them.
fn still<V: Render>(view: &Entity<V>) -> gpui::ViewElement<AnyView> {
    AnyView::from(view.clone()).cached(StyleRefinement::default().size_full())
}
