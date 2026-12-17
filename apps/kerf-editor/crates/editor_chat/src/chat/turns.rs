//! The conversation's turns: your request, set off on the right with the
//! playhead time it was asked at; Kerf's answer with how long it worked
//! ("Worked for …", which unfolds its steps), the card of what it proposed,
//! the cards of what it asked to have made and the files it made for you to
//! take; and under each, Copy, or Ask again where it failed or was stopped.

use super::working::{step_icon, thought_headline};
use super::ChatView;
use editor_session::commands::RevealPicture;
use editor_state::model::{self, Proposal, Speaker, Turn, TurnShow};
use editor_ui::icons::Icon;
use editor_ui::motion;
use editor_ui::selectable;
use editor_ui::theme::{self, motion as scene, text};
use editor_ui::ui;
use gpui::{
    div, prelude::*, px, AnimationExt, AnyElement, ClipboardItem, Context, ElementId, SharedString,
    Window,
};
use std::collections::HashMap;

/// How long Copy under an answer says "Copied" (`theme::motion`).
pub use editor_ui::theme::motion::COPIED_HOLD;

/// How long a turn worked, as its fold says it: "41s", "1m 12s", "1h 4m";
/// never less than a second.
pub fn work_length(seconds: f64) -> String {
    let whole = if seconds.is_finite() {
        seconds.max(0.0).round().max(1.0) as u64
    } else {
        1
    };
    if whole < 60 {
        format!("{whole}s")
    } else if whole < 3600 {
        format!("{}m {}s", whole / 60, whole % 60)
    } else {
        format!("{}h {}m", whole / 3600, (whole % 3600) / 60)
    }
}

/// "Worked for 1m 12s · 6 steps": what a finished turn folds to.
pub fn worked_headline(seconds: Option<f64>, steps: usize) -> String {
    let length = work_length(seconds.unwrap_or(0.0));
    match steps {
        0 => format!("Worked for {length}"),
        1 => format!("Worked for {length} · 1 step"),
        many => format!("Worked for {length} · {many} steps"),
    }
}

/// The request a Kerf turn answered: the last of yours before it.
pub fn request_before(turns: &[Turn], index: usize) -> Option<&str> {
    turns[..index.min(turns.len())]
        .iter()
        .rev()
        .find(|turn| turn.speaker() == Speaker::You)
        .map(|turn| turn.text.as_str())
        .filter(|text| !text.trim().is_empty())
}

/// What the request bubble's timecode chip says on a rest: where pressing
/// it goes ("Go to 00:00:17:08").
pub fn stamp_tip(timecode: &str) -> String {
    format!("Go to {timecode}")
}

/// What every turn reads of the proposals, gathered once for the list:
/// the proposals, which turn holds each one's card (`card_turns`), and the
/// one pinned.
pub(super) struct Cards<'a> {
    pub(super) proposals: &'a [Proposal],
    pub(super) holders: &'a HashMap<String, usize>,
    pub(super) pinned: Option<&'a str>,
}

impl ChatView {
    fn copy(&mut self, turn: String, words: String, cx: &mut Context<Self>) {
        cx.write_to_clipboard(ClipboardItem::new_string(words.trim().to_owned()));
        self.copied = Some(turn.clone());
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(COPIED_HOLD).await;
            let _ = this.update(cx, |this, cx| {
                if this.copied.as_deref() == Some(turn.as_str()) {
                    this.copied = None;
                    cx.notify();
                }
            });
        })
        .detach();
        cx.notify();
    }

    /// Turn `index` of `turns`, fading in where it is: your request, or
    /// Kerf's answer with how it worked, the card it holds (`cards`), and
    /// the cards of what it asked to have made.
    pub(super) fn turn(
        &self,
        index: usize,
        turns: &[Turn],
        cards: &Cards<'_>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let turn = &turns[index];
        let id = SharedString::from(format!("turn-{}", turn.id));
        let group = SharedString::from(format!("turn-grp-{}", turn.id));
        let body = match turn.speaker() {
            // A request can be copied, as an answer can.
            Speaker::You => {
                let copy = (!turn.text.trim().is_empty()).then(|| turn.text.clone());
                let actions = self.turn_actions(&turn.id, copy, None, group.clone(), cx);
                self.you(&turn.text, turn.timecode, &turn.id, cx)
                    .group(group)
                    .child(actions)
            }
            Speaker::Kerf => {
                let mut column = div().flex().flex_col().gap(px(10.0)).group(group.clone());
                if let Some(thinking) = turn
                    .thinking
                    .as_deref()
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                {
                    column = column.child(self.thought_fold(
                        &turn.id,
                        thinking,
                        turn.thought_seconds,
                        window,
                        cx,
                    ));
                }
                if !turn.steps.is_empty() || turn.seconds.is_some() {
                    column = column.child(self.worked(turn, window, cx));
                }
                let troubled = turn.error || turn.stopped;
                if turn.error {
                    column = column.child(ui::label(
                        "Couldn't finish",
                        text::META_STRONG,
                        theme::neg(),
                    ));
                } else if turn.stopped {
                    column = column.child(ui::label("Stopped", text::META_STRONG, theme::ink3()));
                }
                if !turn.text.trim().is_empty() {
                    let ink = if troubled {
                        theme::ink2()
                    } else {
                        theme::ink()
                    };
                    column = column.child(self.prose(&turn.text, &turn.id, ink, cx));
                }
                if let Some((named, proposal)) = turn.proposal.as_deref().and_then(|named| {
                    self.book
                        .find(cards.proposals, named)
                        .map(|proposal| (named, proposal))
                }) {
                    // The newest turn that names it holds its card.
                    if cards.holders.get(&proposal.proposal_id) == Some(&index) {
                        let pinned = cards.pinned == Some(proposal.proposal_id.as_str());
                        column = column.child(self.proposal_card(proposal, pinned, window, cx));
                    } else {
                        column = column.child(self.proposal_named(proposal, named));
                    }
                }
                // What it made for you to take, under what it said of it.
                for (at, file) in turn.files.iter().enumerate() {
                    column = column.child(self.file_row(&turn.id, at, file, cx));
                }
                let again = troubled
                    .then(|| request_before(turns, index))
                    .flatten()
                    .map(str::to_owned);
                let copy = (!turn.text.trim().is_empty()).then(|| turn.text.clone());
                if again.is_some() || copy.is_some() {
                    column = column.child(self.turn_actions(&turn.id, copy, again, group, cx));
                }
                column
            }
        };
        // Coming in together, the request leads and Kerf's answer follows
        // it by `ANSWER_AFTER`.
        let after = match turn.speaker() {
            Speaker::You => std::time::Duration::ZERO,
            Speaker::Kerf => scene::ANSWER_AFTER,
        };
        body.with_animation(id, arriving(after), |turn, t| {
            turn.opacity(t).mt(px(scene::APPEAR_RISE * (1.0 - t)))
        })
        .into_any_element()
    }

    /// Under an answer: Copy (revealed on hover or while "Copied"), and Ask
    /// again (always visible where it failed or was stopped).
    fn turn_actions(
        &self,
        turn: &str,
        copy: Option<String>,
        again: Option<String>,
        group: SharedString,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let copied = self.copied.as_deref() == Some(turn);
        let always_visible = copied || again.is_some();
        div()
            .flex()
            .items_center()
            .gap(px(theme::space::S12))
            .when(!always_visible, |row| {
                row.opacity(0.0).group_hover(group, |row| row.opacity(1.0))
            })
            .when_some(copy, |row, words| {
                let turn = turn.to_owned();
                row.child(
                    link(
                        ElementId::Name(format!("copy-{turn}").into()),
                        if copied { "Copied" } else { "Copy" },
                        copied,
                    )
                    .on_click(
                        cx.listener(move |this, _, _, cx| {
                            this.copy(turn.clone(), words.clone(), cx)
                        }),
                    ),
                )
            })
            .when_some(again, |row, request| {
                row.child(
                    link(
                        ElementId::Name(format!("again-{turn}").into()),
                        "Ask again",
                        false,
                    )
                    .on_click(
                        cx.listener(move |this, _, _, cx| this.ask_again(request.clone(), cx)),
                    ),
                )
            })
    }

    /// Your request, set off on the right, with the playhead time it was
    /// asked at over it, which goes there. Its words can be chosen with
    /// the pointer.
    pub(super) fn you(
        &self,
        words: &str,
        timecode: Option<f64>,
        key: &str,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let fps = self.session.read(cx).timeline().rate();
        let session = self.session.clone();
        div()
            .flex()
            .flex_col()
            .items_end()
            .gap(px(theme::space::S4))
            .when_some(timecode.filter(|at| at.is_finite()), |column, at| {
                let timecode = model::timecode(at, fps);
                let tip = ui::Tip::new(stamp_tip(&timecode));
                column.child(ui::tip_on(
                    theme::type_style(div(), text::MONO_SMALL)
                        .id(ElementId::Name(format!("stamp-{key}").into()))
                        .flex()
                        .items_center()
                        .h(px(20.0))
                        .px(px(theme::space::S6))
                        .rounded(px(theme::radius::SMALL))
                        .bg(theme::card())
                        .border_1()
                        .border_color(theme::line())
                        .text_color(theme::accent_ink())
                        .cursor_pointer()
                        .hover(|chip| chip.bg(theme::hover2()))
                        .child(timecode)
                        .on_click(move |_, window, cx| {
                            session.update(cx, |session, _| session.seek(at, false));
                            window.dispatch_action(Box::new(RevealPicture), cx);
                        }),
                    Some(tip),
                ))
            })
            .child(
                theme::reading(div())
                    .max_w(gpui::relative(0.8))
                    .px(px(14.0))
                    .py(px(10.0))
                    .rounded(px(theme::radius::PANEL + 2.0))
                    .bg(theme::raised())
                    .border_1()
                    .border_color(theme::line())
                    .text_color(theme::ink())
                    .child(selectable::selectable(
                        &self.selections,
                        ElementId::Name(format!("you-words-{key}").into()),
                        format!("you-{key}"),
                        0,
                        words.to_owned(),
                    )),
            )
    }

    /// Saved reasoning for a completed turn, collapsed to "Thought for …" by default.
    fn thought_fold(
        &self,
        turn_id: &str,
        thinking: &str,
        seconds: Option<f64>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let key = format!("think-{turn_id}");
        let open = self.is_open(&key);
        let toggle = key.clone();
        let mut column = div().flex().flex_col().gap(px(theme::space::S6)).child(
            div()
                .id(ElementId::Name(key.clone().into()))
                .flex()
                .items_center()
                .gap(px(theme::space::S6))
                .cursor_pointer()
                .hover(|row| row.text_color(theme::ink2()))
                .child(Icon::Sparkle.view(11.0, theme::ink3()))
                .child(ui::label(
                    thought_headline(seconds),
                    text::META,
                    theme::ink3(),
                ))
                .child(self.chevron(&key, theme::ink3(), window))
                .on_click(cx.listener(move |this, _, _, cx| this.toggle_fold(&toggle, cx))),
        );
        if open {
            column = column.child(
                div()
                    .pl(px(10.0))
                    .py(px(2.0))
                    .border_l_1()
                    .border_color(theme::line())
                    .child(
                        theme::type_style(div(), text::CONTROL)
                            .text_color(theme::ink3())
                            .child(selectable::selectable(
                                &self.selections,
                                ElementId::Name(format!("{key}-body").into()),
                                key.clone(),
                                0,
                                thinking.to_owned(),
                            )),
                    )
                    .with_animation(
                        ElementId::Name(format!("{key}-open").into()),
                        motion::animation(scene::FADE),
                        |body, t| body.opacity(t),
                    ),
            );
        }
        column
    }

    /// "Worked for …", which unfolds the steps the turn took with true
    /// succeeded vs failed status icons.
    fn worked(&self, turn: &Turn, window: &mut Window, cx: &mut Context<Self>) -> gpui::Div {
        let key = format!("steps-{}", turn.id);
        let open = self.is_open(&key);
        let failed_count = turn.failed_steps.len();
        let headline = div()
            .flex()
            .items_center()
            .gap(px(theme::space::S6))
            .child(Icon::Clock.view(12.0, theme::ink3()))
            .child(ui::label(
                worked_headline(turn.seconds, turn.steps.len()),
                text::META,
                theme::ink3(),
            ))
            .when(failed_count > 0, |row| {
                row.child(ui::label(
                    format!("· {failed_count} failed"),
                    text::META,
                    theme::neg(),
                ))
            });
        let hairline = || div().h(px(1.0)).flex_1().bg(theme::line());
        let mut column = div().flex().flex_col().gap(px(theme::space::S8));
        if turn.steps.is_empty() {
            return column.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(theme::space::S8))
                    .child(headline)
                    .child(hairline()),
            );
        }
        let toggle = key.clone();
        column = column.child(
            div()
                .flex()
                .items_center()
                .gap(px(theme::space::S8))
                .child(
                    headline
                        .id(ElementId::Name(key.clone().into()))
                        .cursor_pointer()
                        .child(self.chevron(&key, theme::ink3(), window))
                        .on_click(cx.listener(move |this, _, _, cx| this.toggle_fold(&toggle, cx))),
                )
                .child(hairline()),
        );
        if open {
            column = column.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(theme::space::S4))
                    .pl(px(10.0))
                    .border_l_1()
                    .border_color(theme::line())
                    .children(turn.steps.iter().enumerate().map(|(step_index, step)| {
                        let failed = turn.failed_steps.contains(&step_index);
                        let (icon, icon_color, ink) = if failed {
                            (Icon::Close, theme::neg(), theme::neg())
                        } else {
                            (step_icon(step), theme::ink3(), theme::ink2())
                        };
                        div()
                            .flex()
                            .items_center()
                            .gap(px(theme::space::S6))
                            .child(icon.view(12.0, icon_color))
                            .child(ui::line(step.clone(), text::CONTROL, ink))
                    }))
                    .with_animation(
                        ElementId::Name(format!("{key}-open").into()),
                        motion::animation(scene::FADE),
                        |steps, t| steps.opacity(t),
                    ),
            );
        }
        column
    }
}

/// A turn coming in over `APPEAR`, on the one curve, once it has waited
/// `after`; at once under Reduce Motion.
fn arriving(after: std::time::Duration) -> gpui::Animation {
    let whole = scene::APPEAR + after;
    let waits = after.as_secs_f32() / whole.as_secs_f32();
    gpui::Animation::new(motion::duration(whole).max(std::time::Duration::from_millis(1)))
        .with_easing(move |t| motion::ease(((t - waits) / (1.0 - waits)).clamp(0.0, 1.0)))
}

/// Words that do something when pressed: a fold, Copy, Ask again. `on` is
/// held in ink.
pub(super) fn link(id: ElementId, words: &'static str, on: bool) -> gpui::Stateful<gpui::Div> {
    ui::label(
        words,
        text::CONTROL,
        if on { theme::ink() } else { theme::ink3() },
    )
    .id(id)
    .cursor_pointer()
    .hover(|link| link.text_color(theme::ink()))
}
