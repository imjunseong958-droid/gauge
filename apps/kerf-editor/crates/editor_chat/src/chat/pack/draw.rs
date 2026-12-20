//! Drawing the pack: its scene over the composer's box, cell by cell
//! ([`ChatView::pack_layer`]), and its line over a new conversation's
//! composer ([`line`]).
//!
//! The scene is one canvas the size of the box, drawn over it and out
//! past its top edge; it takes no presses. The view is drawn again only
//! when a cell is due to change: with each of the window's frames while a
//! crane walks or anything falls, else at the next beat or blink; and not
//! at all while its window is behind another.

use super::super::ChatView;
use super::scene::{scene, Scene};
use super::{ink, CELL, ON};
use editor_ui::motion;
use editor_ui::theme::{self, motion::PERCH_FRAME, text};
use gpui::{
    canvas, fill, point, prelude::*, px, size, Bounds, Context, Pixels, SharedString, TextAlign,
    TextRun, Window,
};
use std::time::Instant;

impl ChatView {
    /// The pack on the composer's box: laid over the box, drawn out past
    /// its top edge, `shown` of it there (all of it over a conversation
    /// not yet begun, less as it goes while one begins).
    pub(in super::super) fn pack_layer(
        &self,
        shown: f32,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let still = motion::reduced();
        let width = self.box_at.get().map(|bounds| f32::from(bounds.size.width));
        let drawn = width.map(|width| scene(ON, width, self.started_at.elapsed(), still));
        // Drawn again when a cell is due to change; a window behind
        // another keeps the picture it has until it comes forward, which
        // draws it again.
        let next = drawn.as_ref().and_then(|scene| scene.next);
        match next.filter(|_| !still && window.is_window_active()) {
            // Something is on its way: its next place is drawn with the
            // window's next frame, in step with the screen, where a timer
            // would land between two frames and the way would judder.
            Some(next) if next <= PERCH_FRAME => window.request_animation_frame(),
            Some(next) => self.ages.at(Instant::now() + next, cx),
            None => {}
        }
        let at = self.box_at.clone();
        canvas(
            move |bounds, window, _| {
                // The scene was made for the box as it was last laid out:
                // laid out another width, it is made again for this one.
                let known = at.replace(Some(bounds));
                if known.is_none_or(|known| known.size.width != bounds.size.width) {
                    window.request_animation_frame();
                }
            },
            move |bounds, _, window, _| {
                if let Some(scene) = &drawn {
                    paint_scene(scene, shown, bounds, window);
                }
            },
        )
        .absolute()
        .inset_0()
    }
}

/// Paints `shown` of `scene` on a box at `bounds`: each run of cells a
/// quad, its sides on whole device pixels, so a cell is sharp at any scale
/// and no two leave a seam between them.
fn paint_scene(scene: &Scene, shown: f32, bounds: Bounds<Pixels>, window: &mut Window) {
    let scale = window.scale_factor();
    let snap = |at: f32| (at * scale).round() / scale;
    let left = f32::from(bounds.left()) + scene.first;
    let top = f32::from(bounds.top());
    for blot in &scene.blots {
        let Some(color) = ink(blot.ink) else {
            continue;
        };
        let from = snap(left + blot.column * CELL);
        let to = snap(left + (blot.column + blot.across as f32) * CELL);
        let over = snap(top + blot.row * CELL);
        let under = snap(top + (blot.row + 1.0) * CELL);
        window.paint_quad(fill(
            Bounds::new(
                point(px(from), px(over)),
                size(px(to - from), px(under - over)),
            ),
            theme::with_alpha(color, blot.solid * shown),
        ));
    }
}

/// The pack's line, over a new conversation's composer: one line always,
/// in the middle of its room, set smaller where the room is too narrow
/// for it whole.
pub(in super::super) fn line() -> impl IntoElement {
    let words: SharedString = ON.line.into();
    canvas(
        move |bounds, window, _| {
            let shape = |size: f32, window: &mut Window| {
                let run = TextRun {
                    len: words.len(),
                    font: theme::ui_font(text::LINE.weight),
                    color: theme::ink().into(),
                    background_color: None,
                    underline: None,
                    strikethrough: None,
                };
                window
                    .text_system()
                    .shape_line(words.clone(), px(size), &[run], None)
            };
            let most = text::LINE.px;
            let whole = shape(most, window);
            let room = f32::from(bounds.size.width);
            let wide = f32::from(whole.width);
            if wide > room && wide > 0.0 {
                let size = (most * room / wide).floor().max(text::LINE_LEAST);
                (shape(size, window), size / most)
            } else {
                (whole, 1.0)
            }
        },
        move |bounds, (words, shrunk), window, cx| {
            let tall = px(text::LINE.line * shrunk);
            let origin = point(
                bounds.center().x - words.width / 2.0,
                bounds.bottom() - tall,
            );
            let _ = words.paint(origin, tall, TextAlign::Left, None, window, cx);
        },
    )
    .w_full()
    .h(px(text::LINE.line))
}
