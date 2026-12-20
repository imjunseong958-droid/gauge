//! The picture in the conversation: the studio video monitor (`StageView`)
//! comes down at the top of the conversation's column, under the toolbar
//! ([`dock_rest`]), and the conversation has the room between it and the
//! composer; no panel opens beside the conversation. Over the composer it
//! took the room the words were to be read in.
//! Where the stage puts the picture in its slot ([`picture_in`]).

use super::{Regions, Workspace};
use editor_ui::theme::{self, layout, motion as scene};
use gpui::{canvas, div, point, prelude::*, px, size, AnyElement, Bounds, Context, Pixels};
use std::time::Duration;

/// Where the panel's top edge was drawn as the stage was last laid out,
/// and where it was to come to rest: kept for the next frame.
#[derive(Clone, Copy)]
pub(super) struct StageSlot {
    pub(super) panel_top: (f32, f32),
}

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
        self.panel_by_hand = true;
        self.panel_shown.go(0.0, scene::PANEL);
        self.settle_soon(cx);
        self.tell_picture_open(cx);
    }

    /// Whether the picture shows: the preview panel is open.
    fn picture_in_view(&self) -> bool {
        self.panel_open
    }

    /// The session knows whether the picture shows: a request is stamped
    /// with the playhead, and a cut's card says "On the stage", only while
    /// it does. However the panel came or went, it is told once, when what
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
        self.panel_by_hand = false;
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

    /// The picture's card in the conversation's column, its top at `top`
    /// in the window: as much of it as has come up, the stage laid out
    /// whole inside. `stage_shows` is how much of the stage is drawn
    /// (whole, except while the picture grows or goes back into its card).
    pub(super) fn panel(&self, regions: &Regions, top: f32, stage_shows: f32) -> AnyElement {
        let width = f32::from(regions.dock.size.width);
        let height = f32::from(regions.dock.size.height);
        let panel_top = (top, f32::from(regions.dock.origin.y));
        div()
            .w(px(width))
            .h(px((height * regions.panel).max(0.0)))
            .relative()
            // The card is the picture and nothing round it: its corners
            // and its shadow, the deepest in the room.
            .rounded(px(theme::radius::PANEL))
            .overflow_hidden()
            .shadow(theme::lift(24.0))
            .opacity(stage_shows.min(regions.panel.clamp(0.0, 1.0)))
            .child(
                div()
                    .absolute()
                    .top_0()
                    .left_0()
                    .w(px(width))
                    .h(px(height))
                    .child(self.stage.clone())
                    // Where the stage is, for a frame to fly from,
                    // and where the panel was as it was laid out.
                    .child({
                        let slot = self.stage_slot.clone();
                        canvas(
                            move |_, _, _| slot.set(Some(StageSlot { panel_top })),
                            |_, _, _, _| {},
                        )
                        .absolute()
                        .inset_0()
                    }),
            )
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

/// Where the picture's card rests in the window: at the top of the
/// conversation's column where the conversation last kept its room
/// (`room`: its top is the room's, under the toolbar and its bars), else
/// in the middle of the main column under `content_top`. The card is the
/// picture and no more: `aspect` wide to its height, as wide as the column
/// where that is at most `DOCK_MOST` of the room's height
/// (`content_height`) and leaves the conversation `CONVERSATION_LEAST`
/// over its composer, else as tall as that and in the middle of the
/// column.
pub fn dock_rest(
    room: Option<Bounds<Pixels>>,
    aspect: f32,
    main_left: f32,
    main_width: f32,
    content_top: f32,
    content_height: f32,
) -> Bounds<Pixels> {
    let (left, width, top) = match room {
        Some(room) => (
            f32::from(room.origin.x),
            f32::from(room.size.width),
            f32::from(room.origin.y),
        ),
        None => {
            let width = (main_width - 48.0).clamp(1.0, layout::CONVERSATION_COLUMN);
            (main_left + (main_width - width) / 2.0, width, content_top)
        }
    };
    let width = width.max(1.0);
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        16.0 / 9.0
    };
    let most = (content_height * layout::DOCK_MOST)
        .min(content_height - layout::DOCK_GAP * 2.0 - COMPOSER_ROOM - layout::CONVERSATION_LEAST)
        .max(layout::DOCK_LEAST);
    let height = (width / aspect).min(most);
    let shown = (height * aspect).min(width);
    Bounds::new(
        point(px(left + (width - shown) / 2.0), px(top + layout::DOCK_GAP)),
        size(px(shown), px(height)),
    )
}

/// The room the conversation keeps at the top of its column for a card
/// resting at `dock` that has come down `shown` of the way: the air over
/// the card, the card, and the air between it and the conversation's
/// words.
pub fn dock_room(dock: Bounds<Pixels>, shown: f32) -> f32 {
    (f32::from(dock.size.height) + layout::DOCK_GAP * 2.0) * shown.clamp(0.0, 1.0)
}

/// Where the top of a card resting at `dock` is in the window once it has
/// come down `shown` of the way from under the toolbar: all the way its
/// foot is as much of the gap over the foot of the room kept for it
/// ([`dock_room`]) as its top is under the room's top.
pub fn dock_top(dock: Bounds<Pixels>, shown: f32) -> f32 {
    f32::from(dock.origin.y) - layout::DOCK_GAP * (1.0 - shown.clamp(0.0, 1.0))
}

/// The room a composer of one line takes at the window's foot: its box,
/// the chips under it, and the air under those.
const COMPOSER_ROOM: f32 = 150.0;
