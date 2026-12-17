//! Drawing the pack: its scene over the composer's box, cell by cell
//! ([`ChatView::pack_layer`]), and its line over a new conversation's
//! composer ([`line`]).
//!
//! The scene is one canvas the size of the box, drawn over it and out
//! past its top edge; it takes no presses. The view is drawn again only
//! when a cell is due to change (a beat of a walk, a blink), and not at
//! all while its window is behind another.

use super::super::ChatView;
use super::scene::{ready_takes, scene, Perch, Scene};
use super::{ink, CELL, ON};
use editor_ui::motion;
use editor_ui::theme::{self, motion::PERCH_SLEEPS_AFTER, text};
use gpui::{
    canvas, fill, point, prelude::*, px, size, App, Bounds, ContentMask, Context, Pixels,
    SharedString, TextAlign, TextRun, Window,
};
use std::time::{Duration, Instant};

impl ChatView {
    /// How the pair stands now, and how long until it stands another way
    /// with nothing else having happened (the call over, sleep come).
    fn perch(&self, roams: bool, cx: &App) -> (Perch, Option<Duration>) {
        if roams {
            return (Perch::Roam, None);
        }
        let session = self.session.read(cx);
        let work = &session.state.work;
        if work.busy() && work.conversation == session.conversation {
            let since = work
                .started
                .map_or(Duration::ZERO, |started| started.elapsed());
            return (Perch::Work(since), None);
        }
        if let Some(since) = self.answered.map(|answered| answered.elapsed())
            && since < ready_takes()
        {
            return (Perch::Ready(since), Some(ready_takes() - since));
        }
        let alone = self.woke.elapsed();
        if alone >= PERCH_SLEEPS_AFTER {
            (Perch::Rest(alone - PERCH_SLEEPS_AFTER), None)
        } else {
            (Perch::Idle, Some(PERCH_SLEEPS_AFTER - alone))
        }
    }

    /// The pack on the composer's box: laid over the box, drawn out past
    /// its top edge. `roams` over a new conversation.
    pub(in super::super) fn pack_layer(
        &self,
        roams: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let still = motion::reduced();
        let (perch, turns) = self.perch(roams, cx);
        let width = self.box_at.get().map(|bounds| f32::from(bounds.size.width));
        let drawn = width.map(|width| scene(ON, perch, width, self.started_at.elapsed(), still));
        // Drawn again when a cell is due to change; a window behind
        // another keeps the picture it has until it comes forward, which
        // draws it again.
        let next = [drawn.as_ref().and_then(|scene| scene.next), turns]
            .into_iter()
            .flatten()
            .min();
        if let Some(next) = next.filter(|_| !still && window.is_window_active()) {
            self.ages.at(Instant::now() + next, cx);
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
                    paint_scene(scene, bounds, window);
                }
            },
        )
        .absolute()
        .inset_0()
    }
}

/// Paints `scene` on a box at `bounds`: each run of cells a quad, its
/// sides on whole device pixels, so a cell is sharp at any scale and no
/// two leave a seam between them.
fn paint_scene(scene: &Scene, bounds: Bounds<Pixels>, window: &mut Window) {
    let scale = window.scale_factor();
    let snap = |at: f32| (at * scale).round() / scale;
    let left = f32::from(bounds.left()) + scene.first;
    let top = f32::from(bounds.top());
    for blot in &scene.blots {
        let Some(color) = ink(blot.ink) else {
            continue;
        };
        let from = snap(left + blot.column as f32 * CELL);
        let to = snap(left + (blot.column + blot.across) as f32 * CELL);
        let over = snap(top + blot.row as f32 * CELL);
        let under = snap(top + (blot.row + 1) as f32 * CELL);
        window.paint_quad(fill(
            Bounds::new(
                point(px(from), px(over)),
                size(px(to - from), px(under - over)),
            ),
            theme::with_alpha(color, blot.solid),
        ));
    }
}

/// The pack's line, over a new conversation's composer: one line always,
/// in the middle of its room, set smaller where the room is too narrow
/// for it whole. It is cut across at a slight tilt, as a blade leaves it:
/// lighter above the cut, darker below.
pub(in super::super) fn line() -> impl IntoElement {
    let words: SharedString = ON.line.into();
    canvas(
        move |bounds, window, _| {
            let shape = |size: f32, color: gpui::Rgba, window: &mut Window| {
                let run = TextRun {
                    len: words.len(),
                    font: theme::line_font(),
                    color: color.into(),
                    background_color: None,
                    underline: None,
                    strikethrough: None,
                };
                window
                    .text_system()
                    .shape_line(words.clone(), px(size), &[run], None)
            };
            let most = text::LINE.px;
            let whole = shape(most, theme::line_over(), window);
            let room = f32::from(bounds.size.width);
            let wide = f32::from(whole.width);
            let size = if wide > room && wide > 0.0 {
                (most * room / wide).floor().max(text::LINE_LEAST)
            } else {
                most
            };
            (
                shape(size, theme::line_over(), window),
                shape(size, theme::line_under(), window),
                size / most,
            )
        },
        move |bounds, (over, under, shrunk), window, cx| {
            let tall = text::LINE.line * shrunk;
            let wide = over.width;
            let origin = point(bounds.center().x - wide / 2.0, bounds.bottom() - px(tall));
            // The cut's line across the words' box: as far along the
            // slope as `CUT_AT` of the way down, `CUT_GAP` thick.
            let (sin, cos) = theme::layout::LINE_CUT_TILT.to_radians().sin_cos();
            let along = f32::from(wide) * sin + tall * cos;
            let gap = px(theme::layout::LINE_CUT_GAP * along / cos);
            let cut_at = |x: Pixels| {
                let from_middle = f32::from(x) - f32::from(wide) / 2.0;
                px(tall / 2.0
                    + ((theme::layout::LINE_CUT_AT - 0.5) * along - sin * from_middle) / cos)
            };
            // A letter at a time, each cut where the line crosses its middle.
            let text = ON.line;
            let mut letters = text.char_indices().peekable();
            while let Some((index, letter)) = letters.next() {
                let next = letters.peek().map_or(text.len(), |(next, _)| *next);
                if letter.is_whitespace() {
                    continue;
                }
                let from = over.x_for_index(index);
                let to = if next >= text.len() {
                    wide
                } else {
                    over.x_for_index(next)
                };
                let cut = cut_at((from + to) / 2.0);
                let parts = [
                    (&over, px(0.0), cut),
                    (&under, cut + gap, px(tall) + px(tall)),
                ];
                for (shaped, top, bottom) in parts {
                    let mask = ContentMask {
                        bounds: Bounds::from_corners(
                            point(origin.x + from, origin.y + top),
                            point(origin.x + to, origin.y + bottom),
                        ),
                    };
                    window.with_content_mask(Some(mask), |window| {
                        let _ = shaped.paint(origin, px(tall), TextAlign::Left, None, window, cx);
                    });
                }
            }
        },
    )
    .w_full()
    .h(px(text::LINE.line))
}
