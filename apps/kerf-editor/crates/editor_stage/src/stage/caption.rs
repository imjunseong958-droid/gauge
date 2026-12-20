//! The caption at the playhead over the frame, kept inside the picture so it
//! stays in sight zoomed in: its foot on title safe (one line on a wide
//! picture, balanced lines on a vertical or square one).

use super::picture::{wide, zoomed, TITLE_SAFE};
use super::StageView;
use editor_ui::theme::{self, over_picture, text};
use editor_ui::ui;
use gpui::{
    div, point, prelude::*, px, size, App, Bounds, Div, Pixels, SharedString, TextRun, Window,
};

/// Points either side of the caption's words, and over and under them.
const CAPTION_PAD: (f32, f32) = (8.0, 2.0);

impl StageView {
    /// Where the caption at the playhead sits over `picture` (in the
    /// stage's own points): centred, its foot on title safe. On a wide
    /// picture it is one line cut at title safe; on a vertical, square or
    /// near-square one ([`wide`]) it wraps within title safe, balanced: the
    /// narrowest width that keeps the lines the widest needs. Its foot is
    /// `lift` over the picture's where that is higher than title safe: over
    /// the transport while that shows.
    fn caption_box(
        &self,
        window: &Window,
        picture: Bounds<Pixels>,
        vertical: bool,
        words: SharedString,
        lift: f32,
    ) -> Bounds<Pixels> {
        let style = text::CAPTION;
        let (w, h) = (
            f32::from(picture.size.width),
            f32::from(picture.size.height),
        );
        let (tx, ty) = ((w * TITLE_SAFE).round(), (h * TITLE_SAFE).round());
        let runs = [TextRun {
            len: words.len(),
            font: theme::ui_font(style.weight),
            color: over_picture::caption_ink().into(),
            background_color: None,
            underline: None,
            strikethrough: None,
        }];
        let font_size = px(style.px);
        let (across, lines) = if vertical {
            let most = (w - 2.0 * tx - 16.0 - 2.0 * CAPTION_PAD.0).max(1.0);
            // Worked out again only for other words or another room.
            let key = (words.clone(), most.round() as i32);
            let kept = self
                .caption_fit
                .borrow()
                .as_ref()
                .filter(|(cached, at, _, _)| (cached, at) == (&key.0, &key.1))
                .map(|(_, _, across, lines)| (*across, *lines));
            match kept {
                Some(fit) => fit,
                None => {
                    let lines_at = |width: f32| {
                        window
                            .text_system()
                            .shape_text(words.clone(), font_size, &runs, Some(px(width)), None)
                            .map(|lines| {
                                lines
                                    .iter()
                                    .map(|line| line.wrap_boundaries().len() + 1)
                                    .sum::<usize>()
                            })
                            .unwrap_or(1)
                            .max(1)
                    };
                    let lines = lines_at(most);
                    let (mut low, mut high) = (1.0_f32, most);
                    for _ in 0..24 {
                        if high - low <= 0.5 {
                            break;
                        }
                        let middle = (low + high) / 2.0;
                        if lines_at(middle) <= lines {
                            high = middle;
                        } else {
                            low = middle;
                        }
                    }
                    let fit = (high.ceil().min(most), lines);
                    *self.caption_fit.borrow_mut() = Some((key.0, key.1, fit.0, fit.1));
                    fit
                }
            }
        } else {
            let most = (w - 2.0 * tx - 2.0 * CAPTION_PAD.0).max(1.0);
            let shaped = window
                .text_system()
                .shape_line(words, font_size, &runs, None);
            (f32::from(shaped.width).ceil().min(most), 1)
        };
        let shown = size(
            px(across + 2.0 * CAPTION_PAD.0),
            px(lines as f32 * style.line + 2.0 * CAPTION_PAD.1),
        );
        Bounds::new(
            point(
                picture.origin.x + px(((w - f32::from(shown.width)) / 2.0).round()),
                picture.origin.y + px(h - ty.max(lift)) - shown.height,
            ),
            shown,
        )
    }

    /// The caption over the frame as drawn over `card` (the picture, in the
    /// stage's own points), kept inside the picture: zoomed in, the frame is
    /// bigger than the picture, and it goes with its edges. `lift` is how
    /// much of the picture's foot the transport has now.
    pub(super) fn on_frame(
        &self,
        card: Bounds<Pixels>,
        aspect: f32,
        frame_size: (u32, u32),
        lift: f32,
        window: &mut Window,
        cx: &App,
    ) -> Div {
        let frame_at = zoomed(card, frame_size, self.zoom, window.scale_factor());
        let picture = Bounds::new(
            point(
                frame_at.origin.x - card.origin.x,
                frame_at.origin.y - card.origin.y,
            ),
            frame_at.size,
        );
        let mut on_frame = div()
            .absolute()
            .left(card.origin.x)
            .top(card.origin.y)
            .w(card.size.width)
            .h(card.size.height)
            .overflow_hidden();
        let words: SharedString = self
            .session
            .read(cx)
            .state
            .caption
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .into();
        if !words.is_empty() {
            let shown = self.caption_box(window, picture, !wide(aspect), words.clone(), lift);
            on_frame = on_frame.child(
                div()
                    .absolute()
                    .left(shown.origin.x)
                    .top(shown.origin.y)
                    .w(shown.size.width)
                    .h(shown.size.height)
                    .px(px(CAPTION_PAD.0))
                    .py(px(CAPTION_PAD.1))
                    .bg(over_picture::caption_ground())
                    .child(
                        theme::type_style(div(), text::CAPTION)
                            .w_full()
                            .text_center()
                            .text_color(over_picture::caption_ink())
                            .map(|line| {
                                if wide(aspect) {
                                    line.whitespace_nowrap()
                                        .overflow_hidden()
                                        .child(ui::cut_line(words))
                                } else {
                                    line.child(words)
                                }
                            }),
                    ),
            );
        }
        on_frame
    }
}
