//! The picture in the conversation: the studio video monitor (`StageView`)
//! comes up in the conversation's column, over the composer, as an answer
//! does ([`dock_rest`]); no panel opens beside the conversation.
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
            .rounded(px(theme::radius::PANEL))
            .overflow_hidden()
            .border_1()
            .border_color(theme::line())
            // The monitor is what the room is for: the deepest shadow in it.
            .shadow(theme::lift(24.0))
            .opacity(stage_shows.min(regions.panel.clamp(0.0, 1.0)))
            .child(
                // Inside the card's line, which the stage's foot would
                // otherwise paint over.
                div()
                    .absolute()
                    .top(px(1.0))
                    .left(px(1.0))
                    .w(px((width - 2.0).max(0.0)))
                    .h(px((height - 2.0).max(0.0)))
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
/// stage, its transport under it): in its room, inset as the
/// stage insets its studio mat, at its own aspect, centred.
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
    let area_height = (f32::from(slot.size.height) - STAGE_FOOT).max(1.0);
    let inset = STAGE_MARGIN + STAGE_MAT;
    let room_width = (f32::from(slot.size.width) - inset * 2.0).max(1.0);
    let room_height = (area_height - inset * 2.0).max(1.0);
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

/// The stage's air round its studio frame, and the frame's neutral mat
/// (matching `editor_stage::stage::picture::place`).
const STAGE_MARGIN: f32 = layout::PICTURE_RIM;
const STAGE_MAT: f32 = 0.0;

/// What stands under the picture in the stage: its transport.
const STAGE_FOOT: f32 = layout::TRANSPORT;

/// Where the picture's card rests in the window: in the conversation's
/// column where the conversation last kept its room (`room`: its foot is
/// the composer's top), else in the middle of the main column over where
/// the composer stands; as tall as a picture `aspect` wide to its height
/// needs with the transport under it, at most `DOCK_MOST` of the
/// conversation's height.
pub fn dock_rest(
    room: Option<Bounds<Pixels>>,
    aspect: f32,
    main_left: f32,
    main_width: f32,
    window_height: f32,
    content_height: f32,
) -> Bounds<Pixels> {
    let (left, width, foot) = match room {
        Some(room) => (
            f32::from(room.origin.x),
            f32::from(room.size.width),
            f32::from(room.origin.y + room.size.height),
        ),
        None => {
            let width = (main_width - 48.0).clamp(1.0, layout::CONVERSATION_COLUMN);
            (
                main_left + (main_width - width) / 2.0,
                width,
                window_height - COMPOSER_ROOM,
            )
        }
    };
    let width = width.max(1.0);
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        16.0 / 9.0
    };
    let inset = (STAGE_MARGIN + STAGE_MAT) * 2.0;
    let wanted = (width - inset).max(1.0) / aspect + inset + STAGE_FOOT;
    let most = (content_height * layout::DOCK_MOST).max(layout::DOCK_LEAST);
    let height = wanted.min(most);
    Bounds::new(
        point(px(left), px(foot - layout::DOCK_GAP - height)),
        size(px(width), px(height)),
    )
}

/// The room the conversation keeps over its composer for a card resting
/// at `dock` that has come up `shown` of the way: the card and the air
/// under it.
pub fn dock_room(dock: Bounds<Pixels>, shown: f32) -> f32 {
    (f32::from(dock.size.height) + layout::DOCK_GAP) * shown.clamp(0.0, 1.0)
}

/// Where the top of a card resting at `dock` is in the window once it has
/// come up `shown` of the way from the composer's top.
pub fn dock_top(dock: Bounds<Pixels>, shown: f32) -> f32 {
    f32::from(dock.origin.y + dock.size.height) + layout::DOCK_GAP - dock_room(dock, shown)
}

/// Where the composer's top stands above the window's foot before the
/// conversation has been laid out.
const COMPOSER_ROOM: f32 = 132.0;
