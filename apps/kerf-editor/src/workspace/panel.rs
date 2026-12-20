//! The picture in the conversation: where Kerf has made one, the studio
//! video monitor (`StageView`) rests over the composer as a bar one line tall
//! ([`dock_bar`]), which leaves the conversation its room, and opens there
//! into the picture itself ([`dock_rest`]) when it is asked for; no panel
//! opens beside the conversation. Open all the while, at the foot or at the top of the
//! column, it took the room the words were to be read in.
//! Where the stage puts the picture in its slot ([`picture_in`]).

use super::flights::lerp_bounds;
use super::{Regions, Workspace};
use editor_ui::theme::{self, layout, motion as scene};
use gpui::{div, point, prelude::*, px, size, AnyElement, Bounds, Context, Pixels};
use std::time::Duration;

impl Workspace {
    /// The preview panel's switch: comes in or goes cleanly.
    pub fn set_panel(&mut self, open: bool, cx: &mut Context<Self>) {
        if open {
            self.open_panel(scene::PANEL, cx);
            return;
        }
        // The picture goes back into its cut's card, while that is in sight;
        // what else flew into the panel is let go where it is.
        self.send_picture_back(cx);
        self.let_flights_go();
        self.panel_open = false;
        self.panel_shown.go(0.0, scene::PANEL);
        self.settle_soon(cx);
        self.tell_picture_open(cx);
    }

    /// Whether the picture shows: its card is over the composer, open or
    /// as its bar, which has the picture small and the time it is at.
    fn picture_in_view(&self) -> bool {
        self.panel_open || self.card_shown.target() > 0.5
    }

    /// The session knows whether the picture shows: a request is stamped
    /// with the playhead, and a cut's card says "On the stage", only while
    /// it does. However the card came or went, it is told once, when what
    /// changed it is done with: as it then stands.
    pub(super) fn tell_picture_open(&self, cx: &mut Context<Self>) {
        let this = cx.weak_entity();
        let session = self.session.clone();
        cx.defer(move |cx| {
            let Some(picture) = this.upgrade().map(|this| this.read(cx).picture_in_view()) else {
                return;
            };
            session.update(cx, |session, cx| {
                if session.picture_open != Some(picture) {
                    session.picture_open = Some(picture);
                    cx.notify();
                }
            });
        });
    }

    /// Opens the preview panel over `duration`.
    pub(super) fn open_panel(&mut self, duration: Duration, cx: &mut Context<Self>) {
        if !self.panel_open {
            // Coming in anew, nothing in it is growing or going back.
            self.grow = None;
            self.going_back = None;
        }
        self.panel_open = true;
        self.panel_shown.go(1.0, duration);
        self.tell_picture_open(cx);
        cx.notify();
    }

    /// Looking at something (a timecode, a Preview, a change reel) brings
    /// the preview panel in.
    pub(super) fn reveal_picture(&mut self, cx: &mut Context<Self>) {
        if !self.panel_open {
            self.open_panel(scene::PANEL, cx);
        }
    }

    /// Where the stage's slot is once the panel has come to rest, as
    /// `regions` lay the window out now: what the picture grows into.
    pub(super) fn picture_slot(&self, regions: &Regions) -> Bounds<Pixels> {
        regions.dock
    }

    /// The picture's card comes over the composer, or goes: there is one
    /// while the picture is open, and its bar in a conversation Kerf has
    /// made or changed a picture in, while there is a picture (the project
    /// has clips, or a proposal's cut is shown). A conversation it has
    /// made none in has no card: a new one starts with its composer in the
    /// middle of the room, and what an earlier one made is not shown as
    /// its own.
    pub(super) fn keep_card(&mut self, cx: &mut Context<Self>) {
        let session = self.session.read(cx);
        let picture =
            session.timeline().has_clips() || session.state.snapshot.proposal_timeline.is_some();
        let kept = self.panel_open || (picture && self.chat.read(cx).made_picture());
        let to = if kept { 1.0 } else { 0.0 };
        if (self.card_shown.target() - to).abs() > f32::EPSILON {
            self.card_shown.go(to, scene::COMPOSER_SETTLE);
            self.tell_picture_open(cx);
        }
    }

    /// Another conversation is opened: a picture left open over the last
    /// one's composer closes, and one left playing stops, as it was looked
    /// at there. The first request of a new conversation names it, which
    /// opens no other.
    pub(super) fn follow_conversation(&mut self, cx: &mut Context<Self>) {
        let now = self.session.read(cx).conversation.clone();
        if now == self.card_for {
            return;
        }
        let named = self.card_for.is_none() && now.is_some();
        self.card_for = now;
        if named {
            return;
        }
        if self.panel_open {
            self.set_panel(false, cx);
        }
        if self.session.read(cx).state.playing {
            self.session.update(cx, |session, cx| {
                session.toggle_playback();
                cx.notify();
            });
        }
    }

    /// The picture's card over the composer, as large as `regions` have it
    /// now: the stage inside is its bar while the card is closed and the
    /// picture once it is open, and nothing stands round either.
    pub(super) fn panel(&self, regions: &Regions) -> AnyElement {
        div()
            .w(regions.card.size.width)
            .h(regions.card.size.height)
            .rounded(px(theme::radius::PANEL))
            .overflow_hidden()
            // The open picture's shadow is the deepest in the room.
            .shadow(theme::lift(6.0 + 18.0 * regions.panel.clamp(0.0, 1.0)))
            .child(self.stage.clone())
            .into_any_element()
    }
}

/// Where the stage puts a `width` × `height` picture within `slot` (the
/// stage): as large as it goes in there at its own aspect, centred.
pub fn picture_within(slot: Bounds<Pixels>, width: u32, height: u32) -> Bounds<Pixels> {
    let aspect = if width == 0 || height == 0 {
        16.0 / 9.0
    } else {
        width as f32 / height as f32
    };
    picture_in(slot, aspect)
}

/// [`picture_within`] for a picture `aspect` wide to its height.
pub fn picture_in(slot: Bounds<Pixels>, aspect: f32) -> Bounds<Pixels> {
    let area_height = f32::from(slot.size.height).max(1.0);
    let room_width = f32::from(slot.size.width).max(1.0);
    let room_height = area_height;
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        16.0 / 9.0
    };
    let (shown_width, shown_height) = if room_width / room_height > aspect {
        (room_height * aspect, room_height)
    } else {
        (room_width, room_width / aspect)
    };
    Bounds::new(
        point(
            slot.origin.x + px((f32::from(slot.size.width) - shown_width) / 2.0),
            slot.origin.y + px((area_height - shown_height) / 2.0),
        ),
        size(px(shown_width), px(shown_height)),
    )
}

/// What the picture's bar and its box both stand on: the conversation's
/// column (its left edge and its width) and the foot of the room it keeps
/// over its composer (`room`, where it was last laid out), else the middle
/// of the main column and where a composer of one line would begin.
fn dock_frame(
    room: Option<Bounds<Pixels>>,
    main_left: f32,
    main_width: f32,
    content_top: f32,
    content_height: f32,
) -> (f32, f32, f32) {
    match room {
        Some(room) => (
            f32::from(room.origin.x),
            f32::from(room.size.width).max(1.0),
            f32::from(room.origin.y + room.size.height),
        ),
        None => {
            let width = (main_width - 48.0).clamp(1.0, layout::CONVERSATION_COLUMN);
            (
                main_left + (main_width - width) / 2.0,
                width,
                content_top + content_height - COMPOSER_ROOM,
            )
        }
    }
}

/// Where the picture's bar rests in the window while its card is closed:
/// as wide as the conversation's column and `RESULT_BAR` tall, a little
/// over the composer.
pub fn dock_bar(
    room: Option<Bounds<Pixels>>,
    main_left: f32,
    main_width: f32,
    content_top: f32,
    content_height: f32,
) -> Bounds<Pixels> {
    let (left, width, foot) = dock_frame(room, main_left, main_width, content_top, content_height);
    Bounds::new(
        point(px(left), px(foot - layout::DOCK_UNDER - layout::RESULT_BAR)),
        size(px(width), px(layout::RESULT_BAR)),
    )
}

/// Where the picture's card rests in the window once it is open: on the
/// same foot as its bar, the picture and no more. It is `aspect` wide to
/// its height, as wide as the column where that is at most `DOCK_MOST` of
/// the room's height (`content_height`) and leaves the conversation
/// `CONVERSATION_LEAST` over it, else as tall as that and in the middle of
/// the column.
pub fn dock_rest(
    room: Option<Bounds<Pixels>>,
    aspect: f32,
    main_left: f32,
    main_width: f32,
    content_top: f32,
    content_height: f32,
) -> Bounds<Pixels> {
    let (left, width, foot) = dock_frame(room, main_left, main_width, content_top, content_height);
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        16.0 / 9.0
    };
    let most = (content_height * layout::DOCK_MOST)
        .min(
            content_height
                - layout::DOCK_GAP
                - layout::DOCK_UNDER
                - COMPOSER_ROOM
                - layout::CONVERSATION_LEAST,
        )
        .max(layout::DOCK_LEAST);
    let height = (width / aspect).min(most);
    let shown = (height * aspect).min(width);
    Bounds::new(
        point(
            px(left + (width - shown) / 2.0),
            px(foot - layout::DOCK_UNDER - height),
        ),
        size(px(shown), px(height)),
    )
}

/// Where the picture's card is `open` of the way from its `bar` to its
/// box at `rest`: both stand on one foot, so its foot does not move.
pub fn dock_card(bar: Bounds<Pixels>, rest: Bounds<Pixels>, open: f32) -> Bounds<Pixels> {
    // At either end it is the bar or the box to the point, not nearly.
    if open <= 0.0 {
        bar
    } else if open >= 1.0 {
        rest
    } else {
        lerp_bounds(bar, rest, open)
    }
}

/// The room the conversation keeps over its composer for a `card`: the
/// air between its words and the card, the card, and the air under it.
pub fn dock_room(card: Bounds<Pixels>) -> f32 {
    f32::from(card.size.height) + layout::DOCK_GAP + layout::DOCK_UNDER
}

/// The room a composer of one line takes at the window's foot: its box,
/// the chips under it, and the air under those.
const COMPOSER_ROOM: f32 = 150.0;
