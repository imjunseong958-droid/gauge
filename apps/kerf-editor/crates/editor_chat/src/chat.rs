//! The conversation with Kerf: what you asked, what Kerf did and said, the
//! cut it proposes, and the composer.
//!
//! Your request and Kerf's answer fade in where they are; the list keeps to
//! the latest unless you scrolled away. While Kerf works, under your request
//! one line says what it is at ("Thinking", the step it is on, "Writing") and
//! for how long, its letters brightening in a wave (`WORK_SHIMMER`, still
//! under Reduce Motion), with the words it is writing under it; the line
//! unfolds the turn so far, its reasoning, steps and what it said between
//! them. Done, the line is "Worked for …" over the answer, which unfolds what
//! it thought and its steps with true succeeded/failed icons, the chevron
//! turning over `FADE`.
//!
//! What Kerf writes reads as written: bold, code, lists, blockquotes, rules,
//! and the timecodes it names as links that move the playhead there. Under a
//! finished answer, Copy (revealed on hover); under a failed or stopped one,
//! Ask again. While Kerf works, Stop and Send stay side-by-side and sending
//! steers the active turn immediately by default.
//!
//! Proposal cards say what each proposal does and the clips it changes (a
//! colour change on one clip in a line of its own), with its versions; the
//! open one nearest the playhead is pinned. A proposal has one card, under
//! the newest turn that names it; an earlier one that named it says so in a
//! line. Esc puts a menu of the conversation away first.
//!
//! A conversation not yet begun has nothing over its composer but the
//! pack's line, what Kerf has put on the composer's box ([`pack`]), and the
//! composer stands in the middle of the room; as the conversation begins
//! it comes down to the foot, and the line and the pack go: a conversation
//! under way has only the work in it.
//!
//! Over the composer is what the conversation has made: the room of the
//! picture's card where Kerf made or changed a picture in it (the window
//! draws the stage there, a bar that opens into the picture), else the
//! bar of what Kerf's last turn did ([`ChatView::work_bar`]). The
//! conversation has what is over that.
//!
//! The composer's chips name the folder, the model (Claude Code's chosen
//! there) and what Kerf does without asking, that one with its mode's icon
//! and tone ([`permission_look`]). Where nothing can be asked (no
//! folder, kerfd gone, no key or no Kerf account) its placeholder says so,
//! a hover says why, and Send is off. A request written while Kerf works
//! keeps the playhead time it was written at.

mod asking;
mod cards;
mod composer;
mod files;
mod menus;
pub mod pack;
mod picture;
mod prose;
mod rim;
mod script;
mod spans;
mod turns;
mod working;

pub use asking::{access_reason, join_queued, refusal, Queued, Refusal};
pub use cards::{
    previewing, settled_age, settled_age_changes, settled_words, strays_note, strip_plate,
    PREVIEW_TIP, SCRIPT_TIP, VERSIONS_TIP,
};
pub use composer::{
    over_composer, COMPOSER_MOST, FOLDER_CHIP_MOST, OVER_COMPOSER, OVER_COMPOSER_RISE,
};
pub use editor_state::book::{
    card_turns, changes_span, distance, pin_order, ProposalBook, Version,
};
pub use editor_state::prefs::model_label;
/// The conversation while what a proposal changed is watched: it falls
/// back, so the picture holds the eye.
pub use editor_ui::theme::motion::CHAT_BEHIND;
pub use files::{file_meta, file_name, file_path, file_size, is_video, FileFacts};
pub use menus::{
    model_choices, next_permissions, permission_look, permission_words, say_permissions, MODE_HOLD,
};
pub use picture::{
    card_picture_size, cut_frames, finish_drawn, finishing, in_sight, length_badge, shown_frame,
    Finish, CARD_CROSSFADE, CARD_DONE, CARD_DONE_FADE, CARD_MARKS_AFTER, CARD_MARKS_FADE,
    CARD_PICTURE_RING, CARD_PICTURE_TALLEST, CARD_PICTURE_WIDEST, CARD_PLAY_MARK, CARD_RING,
    CARD_TURN,
};
pub use rim::rim_point;
pub use script::{
    change_rows, clock_time, colour_change, describe_script_line, effect_label, file_rows,
    media_stem, script_seconds, script_summary, script_words, signed_seconds, world_rows,
};
pub use spans::{spans, timecode_position, timecode_seconds, Span};
pub use turns::{
    request_before, stamp_tip, work_bar_words, work_length, worked_headline, COPIED_HOLD,
};
pub use working::{mark_light, work_clock, FOOTAGE_MOST, FOOTAGE_TILE};

use cards::CardKeys;
use menus::Menu;
use turns::Cards;

use editor_session::session::{BridgeEvent, Session};
use editor_state::model::Proposal;
use editor_state::store::Change;
use editor_ui::icons::Icon;
use editor_ui::input::{InputEvent, TextInput};
use editor_ui::motion::{self, Tween};
use editor_ui::selectable::{self, Selections};
use editor_ui::theme::{self, layout, motion as scene, text};
use editor_ui::ui;
use gpui::{
    anchored, deferred, div, prelude::*, px, radians, AnimationExt, App, ClipboardItem, Context,
    Entity, EventEmitter, FocusHandle, Focusable, KeyBinding, Rgba, ScrollHandle, SharedString,
    Subscription, Task, Transformation, Window,
};
use kerf_bridge::event::AgentState;
use kerf_bridge::Event;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

/// The key context of the composer's box, where Shift-Tab changes what
/// Kerf does without asking.
pub const COMPOSER_CONTEXT: &str = "Composer";

gpui::actions!(chat, [CyclePermissions]);

/// The composer's keys: `keymap::bind` binds them right after the
/// field's ([`editor_ui::input::key_bindings`]) whenever it binds a keymap.
pub fn key_bindings() -> Vec<KeyBinding> {
    vec![
        // In the composer, what Kerf does without asking goes round
        // (after the field's own Shift-Tab, so it comes first there).
        KeyBinding::new(
            "shift-tab",
            CyclePermissions,
            Some(format!("{COMPOSER_CONTEXT} > {}", editor_ui::input::KEYS).as_str()),
        ),
    ]
}

/// What the conversation asks of the window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatEvent {
    /// A cut's card was pressed: its picture grows out of the card into the
    /// stage (`proposal` names the cut).
    GrowPicture { proposal: String },
}

// ---------------------------------------------------------------- the view

/// What the conversation draws of the playhead: the open proposals nearest
/// it first (the first is pinned), and the time the composer's stamp says
/// struck through while requests go without it.
type PlayheadShown = (Vec<String>, Option<String>);

pub struct ChatView {
    session: Entity<Session>,
    composer: Entity<TextInput>,
    scroll: ScrollHandle,
    /// Proposals whose script shows, by proposal id.
    scripts: HashSet<String>,
    /// What folds (a turn's steps, a card's changes), each with its
    /// chevron's turn: 1 open.
    folds: HashMap<String, Tween>,
    /// The version a card shows where it is not the newest, by proposal id.
    shown: HashMap<String, String>,
    book: ProposalBook,
    /// What the conversation last drew of the playhead ([`Self::playhead_shown`]).
    playhead_drawn: PlayheadShown,
    /// A request written while Kerf worked, to go when the turn ends, and
    /// the playhead time it goes with.
    queued: Queued,
    /// The turn under way was stopped, here or from a menu or the palette,
    /// and has not ended yet.
    stopping: bool,
    /// The answer just copied, which says so for a moment.
    copied: Option<String>,
    /// What is known of each file the conversation's turns made, by where
    /// it is on disk ([`Self::follow_files`]).
    files: HashMap<std::path::PathBuf, FileFacts>,
    menu: Option<Menu>,
    /// The open menu's rows, as the kit's menu (all but the context card's).
    kit_menu: Option<Entity<ui::Menu>>,
    /// Esc just put a menu of the conversation away: that Esc is the
    /// menu's alone, and the window's own Esc order takes it as a menu's
    /// ([`ChatView::take_escape`]), not as a render's to stop.
    escape_took_menu: bool,
    /// The menu of the conversation's words (Copy, Select All) a
    /// right-click on them opened, and where, while it is open.
    words_menu: Option<(Entity<ui::Menu>, gpui::Point<gpui::Pixels>)>,
    /// The menu a press outside it closed, and when: that press on its own
    /// chip does not open it again.
    menu_closed: Option<(Menu, Instant)>,
    placeholder: SharedString,
    /// Why nothing can be asked now (its placeholder, and the reason), as
    /// last worked out; the connection's access (None: it can take
    /// requests) it was worked out for, and the registry's reason for it.
    refusal: Option<Refusal>,
    access: Option<Option<String>>,
    ask_reason: Option<String>,
    /// Under Reduce Motion the working clock goes on once a second: the one
    /// timer that says so, while Kerf works ([`Self::follow_clock`]).
    clock: Option<Task<()>>,
    /// The keys a card's Accept and Reject name, as the keymap they were
    /// read from has them: read as a card first names them, and again once
    /// the keymap has changed.
    keys: std::cell::RefCell<Option<CardKeys>>,
    /// The cut whose picture went to the stage from its card.
    stage_proposal: Option<String>,
    /// Whether the picture showed as last seen.
    picture_seen: Option<bool>,
    /// A cut's picture under the pointer: the proposal, and how far across.
    scrub: Option<(String, f32)>,
    /// Where each cut's picture was last laid out, by proposal id, for the
    /// pointer's place over it.
    pictures: std::rc::Rc<std::cell::RefCell<HashMap<String, gpui::Bounds<gpui::Pixels>>>>,
    /// The first cut Kerf is making, while it does; and the one it just
    /// finished, and when, which says Done for a moment.
    building: Option<String>,
    built: Option<(String, Instant)>,
    /// The poster a building cut showed before its newest clip, and when
    /// the newest began to show over it.
    turning: Option<(String, Instant)>,
    /// The media of the newest clip a building cut's picture shows.
    newest: Option<String>,
    /// The footage gathered as Kerf starts on a project with no cut, and
    /// when it gathered.
    footage: Option<(Vec<String>, Instant)>,
    /// Whether footage is to gather for the turn under way, once its
    /// posters have come.
    footage_wanted: bool,
    /// The turn last seen starting.
    turn_seen: Option<Instant>,
    /// When the view began: what repeats goes on from here.
    started_at: Instant,
    /// How far the conversation sits back while a change reel plays.
    behind: Tween,
    /// What is chosen of the requests' and answers' words.
    selections: selectable::Shared,
    /// Kerf had made or changed a picture in the conversation as it was
    /// last drawn: the window keeps the picture's bar over its composer.
    made: bool,
    /// Where the composer was last laid out, and its box.
    composer_at: std::rc::Rc<std::cell::Cell<Option<gpui::Bounds<gpui::Pixels>>>>,
    box_at: std::rc::Rc<std::cell::Cell<Option<gpui::Bounds<gpui::Pixels>>>>,
    /// How far up from the foot the composer stands: 1 over a conversation
    /// not yet begun, 0 once it has. None until it is first drawn, so a
    /// conversation opened under way never shows its composer coming down.
    lifted: Option<Tween>,
    /// How much of the pack and its line shows: 1 over a conversation not
    /// yet begun, 0 once it has. None until it is first drawn.
    fresh: Option<Tween>,
    /// The room kept over the composer for the picture's card, as tall as
    /// the window last asked ([`ChatView::set_dock`]), whether the card is
    /// kept there or is going, and where the room was laid out: the window
    /// draws the stage there. And where the bar of what Kerf did last was
    /// laid out, where there is that instead.
    dock: f32,
    docked: bool,
    work_at: std::rc::Rc<std::cell::Cell<Option<gpui::Bounds<gpui::Pixels>>>>,
    dock_at: std::rc::Rc<std::cell::Cell<Option<gpui::Bounds<gpui::Pixels>>>>,
    focus_handle: FocusHandle,
    /// Drawn again as a settled card's age ("· 4 min") turns over.
    ages: editor_ui::motion::Redraw,
    _subscriptions: Vec<Subscription>,
}

impl EventEmitter<ChatEvent> for ChatView {}

const PLACEHOLDER: &str = "Ask Kerf to cut, trim, find, or make…";

impl ChatView {
    pub fn new(session: Entity<Session>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let composer = cx.new(|cx| {
            TextInput::new(cx, PLACEHOLDER)
                .multiline()
                .max_height(px(COMPOSER_MOST))
        });
        let composer_focus = composer.read(cx).focus_handle(cx);
        let selections = Selections::shared();
        let playhead = session.read(cx).playhead.clone();
        let subscriptions = vec![
            // The card pinned is the one nearest the playhead, and the
            // composer's struck-through stamp says its time: drawn again
            // only when either is another, not for each of playback's
            // frames (the whole conversation is laid out each time).
            cx.observe(&playhead, |this, _, cx| {
                if this.playhead_shown(cx) != this.playhead_drawn {
                    cx.notify();
                }
            }),
            // What the view follows of the session, followed as it changes.
            cx.observe(&session, |this, _, cx| {
                this.follow_session(cx);
                cx.notify()
            }),
            cx.on_focus(&composer_focus, window, |_, _, cx| cx.notify()),
            cx.on_blur(&composer_focus, window, |_, _, cx| cx.notify()),
            cx.subscribe(&session, |this, _, change: &Change, cx| {
                this.hear_change(change, cx)
            }),
            cx.subscribe(&session, |this, _, event: &BridgeEvent, cx| {
                this.hear_bridge(event, cx)
            }),
            cx.subscribe_in(
                &composer,
                window,
                |this, _, event: &InputEvent, window, cx| this.hear_composer(event, window, cx),
            ),
            copy_keys(&selections, window, cx),
            menus::escape_keys(window, cx),
        ];
        // A right-click on the conversation's words opens their menu.
        {
            let this = cx.weak_entity();
            selections
                .borrow_mut()
                .on_menu(std::rc::Rc::new(move |run, at, window, cx| {
                    let _ = this.update(cx, |chat, cx| chat.open_words_menu(run, at, window, cx));
                }));
        }
        // A conversation opens at its latest.
        let scroll = ScrollHandle::new();
        scroll.scroll_to_bottom();
        let mut view = Self {
            session,
            composer,
            scroll,
            scripts: HashSet::new(),
            folds: HashMap::new(),
            shown: HashMap::new(),
            book: ProposalBook::default(),
            playhead_drawn: PlayheadShown::default(),
            queued: Queued::default(),
            stopping: false,
            copied: None,
            files: HashMap::new(),
            menu: None,
            escape_took_menu: false,
            words_menu: None,
            kit_menu: None,
            menu_closed: None,
            placeholder: PLACEHOLDER.into(),
            refusal: None,
            access: None,
            ask_reason: None,
            clock: None,
            keys: Default::default(),
            stage_proposal: None,
            picture_seen: None,
            scrub: None,
            pictures: Default::default(),
            building: None,
            built: None,
            turning: None,
            newest: None,
            footage: None,
            footage_wanted: false,
            turn_seen: None,
            started_at: Instant::now(),
            behind: Tween::at(1.0),
            selections,
            made: false,
            composer_at: Default::default(),
            box_at: Default::default(),
            lifted: None,
            fresh: None,
            dock: 0.0,
            docked: false,
            work_at: Default::default(),
            dock_at: Default::default(),
            focus_handle: cx.focus_handle(),
            ages: editor_ui::motion::Redraw::default(),
            _subscriptions: subscriptions,
        };
        view.follow_session(cx);
        view
    }

    /// Follows the session as it changes, before the conversation is drawn
    /// again: whether a request can go, the turn under way and the first
    /// cut it makes ([`ChatView::follow_turn`]), and whether the
    /// conversation falls back for a change reel.
    fn follow_session(&mut self, cx: &mut Context<Self>) {
        self.refresh_placeholder(cx);
        self.follow_turn(cx);
        self.follow_files(cx);
        self.fall_back(cx);
    }

    /// While what a proposal changed plays, the conversation falls back to
    /// `CHAT_BEHIND` over `SETTLE`, and comes forward as the reel ends.
    fn fall_back(&mut self, cx: &App) {
        let watching = self.session.read(cx).reel().is_some();
        let behind = if watching { CHAT_BEHIND } else { 1.0 };
        if (self.behind.target() - behind).abs() > f32::EPSILON {
            self.behind.go(behind, scene::SETTLE);
        }
    }

    /// What the session says changed: a turn ended, and what waited goes;
    /// and while the list is at its foot, it keeps to the latest.
    fn hear_change(&mut self, change: &Change, cx: &mut Context<Self>) {
        if *change == Change::TurnEnded {
            self.turn_ended(cx);
        }
        if matches!(
            change,
            Change::Conversation(_) | Change::Work | Change::TurnEnded
        ) && self.near_bottom()
        {
            self.scroll.scroll_to_bottom();
            cx.notify();
        }
    }

    /// What the bridge says that the conversation keeps: the proposals'
    /// book, Kerf's account, and a turn stopped
    /// from anywhere.
    fn hear_bridge(&mut self, event: &BridgeEvent, cx: &mut Context<Self>) {
        match &*event.0 {
            Event::State { snapshot } => {
                self.book = ProposalBook::read(snapshot);
                cx.notify();
            }
            Event::AgentState {
                state: AgentState::Aborted,
                ..
            } => {
                // Stopped from anywhere (here, a menu, the palette). The
                // turn says "completed" after this, so it is kept here
                // until the turn ends, which only a turn under way says.
                self.stopping = true;
                cx.notify();
            }
            _ => {}
        }
    }

    fn near_bottom(&self) -> bool {
        let offset = -f32::from(self.scroll.offset().y);
        let most = f32::from(self.scroll.max_offset().y);
        most - offset < 48.0
    }

    fn is_open(&self, key: &str) -> bool {
        self.folds
            .get(key)
            .is_some_and(|tween| tween.target() > 0.5)
    }

    fn toggle_fold(&mut self, key: &str, cx: &mut Context<Self>) {
        let open = self.is_open(key);
        self.folds
            .entry(key.to_owned())
            .or_insert_with(|| Tween::at(0.0))
            .go(if open { 0.0 } else { 1.0 }, scene::FADE);
        cx.notify();
    }

    /// A fold's chevron, down when closed and turned over when open.
    fn chevron(&self, key: &str, color: Rgba, window: &Window) -> gpui::Svg {
        let turn = self
            .folds
            .get(key)
            .map_or(0.0, |tween| tween.sample(window));
        Icon::ChevronDown
            .view(12.0, color)
            .with_transformation(Transformation::rotate(radians(std::f32::consts::PI * turn)))
    }

    /// The conversation's list: its turns, the request under way and what
    /// Kerf is doing, the open proposals no turn shows yet (the pinned
    /// first), and the cards of what Kerf is asked to make; whether there
    /// is nothing in it yet, the conversation not begun; and whether Kerf
    /// has made or changed a picture in it (one of its turns names a
    /// proposal, one is open that no turn shows yet, or the turn under way
    /// here has a cut).
    fn list(&self, window: &mut Window, cx: &mut Context<Self>) -> (gpui::Div, bool, bool) {
        let session = self.session.read(cx);
        let turns = session
            .state
            .open_conversation
            .as_ref()
            .map(|c| c.items.clone())
            .unwrap_or_default();
        let proposals = session.state.snapshot.proposals.clone();
        let request = session.state.work.request.clone();
        let busy = session.state.work.busy();
        // The turn under way shows in its own conversation only (a request
        // sent with none open goes on in the new one it starts).
        let showing_this = session.state.work.conversation == session.conversation;
        // A conversation chosen whose turns have not come yet: its title is
        // in the toolbar, and nothing here says it is empty.
        let loading = session.state.chosen.is_some() && session.state.open_conversation.is_none();
        let pins = pin_order(
            &proposals,
            &self.book,
            session.timeline(),
            session.state.snapshot.proposal_timeline.as_ref(),
            session.state.position,
        );
        let pinned = pins.first().cloned();
        // An open proposal no turn shows yet shows at the end, the pinned first.
        let holders = card_turns(&turns, &proposals, &self.book);
        let loose = self.loose(&pins, &holders, &proposals);
        // A turn under way elsewhere leaves a new conversation as it is.
        let live_here = showing_this && (busy || request.is_some());
        let nothing = !loading && turns.is_empty() && !live_here && loose.is_empty();
        let made = !loose.is_empty()
            || turns.iter().any(|turn| turn.proposal.is_some())
            || (live_here && session.state.snapshot.proposal_timeline.is_some());

        let mut list = div()
            .flex()
            .flex_col()
            .gap(px(22.0))
            .pt(px(24.0))
            .pb(px(24.0));
        let cards = Cards {
            proposals: &proposals,
            holders: &holders,
            pinned: pinned.as_deref(),
        };
        for index in 0..turns.len() {
            list = list.child(self.turn(index, &turns, &cards, window, cx));
        }
        if let Some(request) = request.filter(|_| showing_this) {
            list = list.child(self.you(&request, None, "live", cx).with_animation(
                "request",
                motion::animation(scene::APPEAR),
                |turn, t| turn.opacity(t),
            ));
        }
        if busy
            && showing_this
            && let Some(working) = self.working(window, cx)
        {
            list = list.child(working);
        }
        if !loose.is_empty() {
            // While a turn runs, what it stages has no turn yet to sit under.
            if !busy {
                list = list.child(ui::label(strays_note(&loose), text::BODY, theme::ink3()));
            }
            for proposal in &loose {
                let pinned = pinned.as_deref() == Some(proposal.proposal_id.as_str());
                list = list.child(self.proposal_card(proposal, pinned, window, cx));
            }
        }
        (list, nothing, made)
    }

    /// How far up from the foot the composer stands now: all the way over
    /// a conversation not yet begun (`start`), coming down over
    /// `COMPOSER_SETTLE` as it begins.
    fn lift(&mut self, start: bool, window: &Window) -> f32 {
        settle(&mut self.lifted, start, window)
    }

    /// How much of the pack and its line shows now: all of it over a
    /// conversation not yet begun (`start`), going over `COMPOSER_SETTLE`
    /// as it begins.
    fn fresh(&mut self, start: bool, window: &Window) -> f32 {
        settle(&mut self.fresh, start, window)
    }

    /// Whether Kerf had made or changed a picture in the conversation as
    /// it was last drawn. A conversation it has made none in shows none:
    /// the project's picture is not its work.
    pub fn made_picture(&self) -> bool {
        self.made
    }

    /// Over a conversation not yet begun: the pack's line, `shown` of it,
    /// standing clear of what the pack has on the box and in the air over
    /// it.
    fn opening(&self, shown: f32) -> impl IntoElement + use<> {
        div()
            .w_full()
            .px(px(layout::LINE_MARGIN))
            .pb(px(pack::LINE_OVER))
            .opacity(shown)
            .child(div().w_full().child(pack::line()).with_animation(
                "opening",
                motion::animation(scene::RISE),
                |line, t| line.opacity(t),
            ))
    }

    /// The open proposals in pin order (`pins`) that no turn holds the
    /// card of (`holders`), but the cut Kerf is making.
    fn loose(
        &self,
        pins: &[String],
        holders: &HashMap<String, usize>,
        proposals: &[Proposal],
    ) -> Vec<Proposal> {
        pins.iter()
            .filter(|id| !holders.contains_key(*id))
            // The cut Kerf is making is its card at work, in the live answer.
            .filter(|id| {
                self.building
                    .as_deref()
                    .is_none_or(|building| !self.book.same(building, id))
            })
            .filter_map(|id| {
                proposals
                    .iter()
                    .find(|proposal| &proposal.proposal_id == id)
            })
            .cloned()
            .collect()
    }

    /// Keeps `height` of room over the composer for the picture's card,
    /// which is `kept` there or is going.
    pub fn set_dock(&mut self, height: f32, kept: bool, cx: &mut Context<Self>) {
        // Under half a point there is no room: where a card's going ends a
        // hair short of nothing, no sliver is left to stand for it.
        let height = if height < 0.5 { 0.0 } else { height };
        if (self.dock - height).abs() > 0.01 || self.docked != kept {
            self.dock = height;
            self.docked = kept;
            cx.notify();
        }
    }

    /// Where the picture's room was last laid out, in the window: as wide
    /// as the conversation's column, its foot on the composer's.
    pub fn dock_at(&self) -> Option<gpui::Bounds<gpui::Pixels>> {
        self.dock_at.get()
    }

    /// The room of the picture's card over the composer: empty, for the
    /// window to draw the stage over.
    fn dock_room(&self) -> impl IntoElement + use<> {
        let at = self.dock_at.clone();
        div()
            .flex_none()
            .w_full()
            .flex()
            .justify_center()
            .px(px(24.0))
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .max_w(px(layout::CONVERSATION_COLUMN))
                    .h(px(self.dock))
                    .child(
                        gpui::canvas(move |bounds, _, _| at.set(Some(bounds)), |_, _, _, _| {})
                            .size_full(),
                    ),
            )
    }

    /// The list, scrolling in the conversation's column.
    fn scroller(&self, list: gpui::Div) -> impl IntoElement + use<> {
        div()
            .id("conversation")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .track_scroll(&self.scroll)
            .child(
                div().w_full().flex().justify_center().px(px(24.0)).child(
                    // Its words wrap to the column: what they would be
                    // on one line never widens it.
                    div()
                        .w_full()
                        .min_w_0()
                        .max_w(px(layout::CONVERSATION_COLUMN))
                        .child(list),
                ),
            )
    }
}

/// Where `tween` has got to on its way to 1 (`on`) or 0: it starts where
/// it is to be, and goes over `COMPOSER_SETTLE` when that changes.
fn settle(tween: &mut Option<Tween>, on: bool, window: &Window) -> f32 {
    let to = if on { 1.0 } else { 0.0 };
    let tween = tween.get_or_insert_with(|| Tween::at(to));
    if (tween.target() - to).abs() > f32::EPSILON {
        tween.go(to, scene::COMPOSER_SETTLE);
    }
    tween.sample(window)
}

/// ⌘C (Ctrl+C) copies the words chosen in the conversation (`chosen`),
/// wherever the keys are: a press anywhere else would have let them go,
/// and so does any other key a field takes (what is typed or chosen there
/// is then what is copied).
fn copy_keys(
    chosen: &selectable::Shared,
    window: &Window,
    cx: &mut Context<ChatView>,
) -> Subscription {
    let chosen = chosen.clone();
    let handle = window.window_handle();
    cx.intercept_keystrokes(move |event, window, cx| {
        if window.window_handle() != handle {
            return;
        }
        let keystroke = &event.keystroke;
        let copy = keystroke.key == "c"
            && keystroke.modifiers.secondary(cx)
            && !keystroke.modifiers.shift
            && !keystroke.modifiers.alt;
        if !copy {
            let in_a_field = event
                .context_stack
                .iter()
                .any(|context| context.contains(editor_ui::input::CONTEXT));
            if in_a_field && chosen.borrow_mut().clear() {
                window.refresh();
            }
            return;
        }
        let Some(words) = chosen.borrow().copied() else {
            return;
        };
        cx.write_to_clipboard(ClipboardItem::new_string(words));
        cx.stop_propagation();
    })
}

impl Focusable for ChatView {
    fn focus_handle(&self, _cx: &gpui::App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl ChatView {
    /// What the conversation would draw of the playhead where it is now.
    fn playhead_shown(&self, cx: &App) -> PlayheadShown {
        let session = self.session.read(cx);
        let snapshot = &session.state.snapshot;
        let pins = pin_order(
            &snapshot.proposals,
            &self.book,
            session.timeline(),
            snapshot.proposal_timeline.as_ref(),
            session.state.position,
        );
        let unstamped =
            (!session.prefs.send_playhead && session.picture_open != Some(false)).then(|| {
                editor_state::model::timecode(session.state.position, session.timeline().rate())
            });
        (pins, unstamped)
    }
}

impl Render for ChatView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.follow_newest(cx);
        self.follow_clock(cx);
        self.playhead_drawn = self.playhead_shown(cx);
        // What is laid out this frame says again where it is.
        self.selections.borrow_mut().begin_frame();
        self.pictures.borrow_mut().clear();
        let (list, nothing, made) = self.list(window, cx);
        if self.made != made {
            // The window lays its picture's card out by this.
            self.made = made;
            window.refresh();
        }
        // A conversation not yet begun starts in the middle of the room,
        // unless the picture is open over its composer.
        let start = nothing && !self.docked;
        let under = layout::START_UNDER * self.lift(start, window);
        // The pack and its line are the start's: they go as the
        // conversation begins.
        let fresh = self.fresh(start, window);
        let composer = self.composer(start, fresh, window, cx);
        // What Kerf did last has its bar over the composer where no
        // picture's card stands there.
        self.work_at.set(None);
        let work = if self.docked || self.dock > 0.0 || nothing {
            None
        } else {
            self.work_bar(window, cx)
        };
        // While what a proposal changed plays, the conversation falls back
        // (`fall_back`, as the reel starts and ends).
        let opacity = self.behind.sample(window);

        // The room over the composer and the room under it share what the
        // composer leaves, so it comes down as the room under it closes.
        // What is over the composer keeps to its room: under a picture in
        // a short window the line is cut rather than set on the picture.
        let mut over = div()
            .relative()
            .min_h_0()
            .flex_basis(px(0.0))
            .flex()
            .flex_col()
            .overflow_hidden();
        over.style().flex_grow = Some(1.0 - under);
        let over = over
            .when(!nothing, |over| over.child(self.scroller(list)))
            // The line stands at the room's foot, and goes where it stood
            // as the first words come.
            .when(fresh > 0.0, |over| {
                over.child(
                    div()
                        .absolute()
                        .bottom_0()
                        .left_0()
                        .right_0()
                        .child(self.opening(fresh)),
                )
            });
        let mut room_under = div().min_h_0().flex_basis(px(0.0));
        room_under.style().flex_grow = Some(under);

        div()
            .size_full()
            .flex()
            .flex_col()
            .opacity(opacity)
            .child(over)
            // Its fades: where an answer is cut at the top, and at the foot
            // while there is more below.
            .when(!nothing, |chat| {
                chat.child(ui::scroll_fade(&self.scroll, theme::surround()))
            })
            // The room of the picture's card, between the conversation and
            // the composer.
            .child(self.dock_room())
            .children(work)
            .child(self.composer_foot(composer))
            .child(room_under)
            .children(self.words_menu.as_ref().map(|(menu, at)| {
                deferred(
                    anchored()
                        .position(*at)
                        .snap_to_window_with_margin(px(theme::space::S8))
                        .child(menu.clone()),
                )
                .with_priority(2)
            }))
    }
}
