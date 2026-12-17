//! The composer ([`ChatView::composer`]): Kerf's next steps and what the
//! last check found failing over it, each filling it with its request;
//! what waits to be asked ("Next: …"); the box, the words in it over Add
//! and Send or Stop, with what Kerf has put on it ([`super::pack`]); and
//! under the box its chips (the folder, the playhead's time when it is not
//! sent, the model, what Kerf does without asking) and the context meter.
//! Where it was laid out is kept for what leaves from over it
//! ([`over_composer`]).

use super::menus::{
    fade_in, menu_frame, next_permissions, permission_look, permission_words, Menu,
};
use super::{pack, ChatView, CyclePermissions, COMPOSER_CONTEXT};
use editor_session::commands::RunCommand;
use editor_state::model;
use editor_state::prefs::{model_label, Provider};
use editor_state::store::{ContextLevel, ContextUse};
use editor_ui::icons::Icon;
use editor_ui::input::InputEvent;
use editor_ui::motion;
use editor_ui::theme::{self, layout, motion as scene, text};
use editor_ui::ui;
use gpui::{
    anchored, deferred, div, point, prelude::*, px, Anchor, AnimationExt, AnyElement, App, Context,
    Edges, ElementId, Focusable, Rgba, Window,
};

/// The most the composer's text grows to before it scrolls, in points.
pub const COMPOSER_MOST: f32 = 130.0;

/// The widest the composer's folder chip grows before its name is cut.
pub use editor_ui::theme::layout::COMPOSER_FOLDER_MOST as FOLDER_CHIP_MOST;

/// The room over the composer a flight leaves from, and how far above the
/// composer's top it starts.
pub use editor_ui::theme::layout::{OVER_COMPOSER, OVER_COMPOSER_RISE};

/// Where what comes from the conversation with no tile of its own leaves
/// from, over a composer laid out at `composer`: a poster's room,
/// `OVER_COMPOSER` big, centred over it and `OVER_COMPOSER_RISE` above its
/// top.
pub fn over_composer(composer: gpui::Bounds<gpui::Pixels>) -> gpui::Bounds<gpui::Pixels> {
    let (width, height) = OVER_COMPOSER;
    gpui::Bounds::new(
        point(
            composer.center().x - px(width / 2.0),
            composer.top() - px(OVER_COMPOSER_RISE),
        ),
        gpui::size(px(width), px(height)),
    )
}

/// What the composer says, read once for its parts.
struct ComposerFacts {
    busy: bool,
    empty: bool,
    focused: bool,
    /// Why nothing can be asked now, if so: said over the words and Send.
    refused: Option<String>,
    /// What to ask next: Kerf's next steps, then what the last check found
    /// failing; the words shown, and the request each fills the box with.
    next: Vec<(String, String)>,
    /// The live time, struck through, while the stamp is taken off.
    unstamped: Option<String>,
    /// The folder chip's words and tip, the model chip's, and the mode
    /// chip's, with its icon and tone.
    folder_words: String,
    folder_tip: String,
    model_words: String,
    model_tip: String,
    mode_words: &'static str,
    mode_icon: Icon,
    mode_tone: Option<Rgba>,
    mode_tip: ui::Tip,
    context: Option<ContextUse>,
    /// What waits for Kerf to finish.
    queued: Option<String>,
    stopping: bool,
}

impl ChatView {
    pub fn focus_composer(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.composer
            .update(cx, |composer, cx| composer.focus(window, cx));
    }

    /// A suggestion fills the composer, to be changed before it is sent.
    /// Puts `words` in the composer and gives it the keys, to be sent or
    /// changed first.
    pub fn fill(&mut self, words: String, window: &mut Window, cx: &mut Context<Self>) {
        self.composer
            .update(cx, |composer, cx| composer.set_text(words, cx));
        self.focus_composer(window, cx);
        cx.notify();
    }

    /// The box's own keys: Return sends; Esc stops Kerf while it works,
    /// else leaves the box.
    pub(super) fn hear_composer(
        &mut self,
        event: &InputEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.woke = std::time::Instant::now();
        match event {
            InputEvent::Submit => self.send(window, cx),
            // Esc stops Kerf while it works; else leaves the box and
            // puts away what the window has open (a preview rendering),
            // as it would outside the box.
            InputEvent::Cancel => {
                if self.session.read(cx).state.work.busy() {
                    self.stop(cx);
                } else {
                    // From the box, so it reaches the window, before
                    // the box lets the keys go.
                    window.dispatch_action(Box::new(editor_session::commands::Escape), cx);
                    window.blur(cx);
                }
            }
            InputEvent::Changed => cx.notify(),
        }
    }

    /// The composer: what to ask next (unless Kerf works) and what waits
    /// to be asked, the box with its words and Send, and under the box the
    /// line that says where a request goes and how.
    ///
    /// The box's top edge is the cranes' ground. In a conversation under
    /// way they keep to its far end, and what there is to ask next stands
    /// over the box beside them; over one not yet begun (`start`) they
    /// have the whole edge, and it stands under the box instead.
    pub(super) fn composer(
        &self,
        start: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let mut facts = self.composer_facts(window, cx);
        let next = std::mem::take(&mut facts.next);
        let queued = facts.queued.take();
        let mut asides: Vec<AnyElement> = Vec::new();
        if !next.is_empty() && !facts.busy {
            asides.push(suggestions(next, cx).into_any_element());
        }
        // What waits for Kerf to finish: "Next: …" and Cancel.
        if let Some(queued) = queued {
            asides.push(queued_row(&queued, cx).into_any_element());
        }
        let rows = |asides: Vec<AnyElement>| {
            div()
                .flex()
                .flex_col()
                .gap(px(theme::space::S8))
                .children(asides)
        };
        let (over, under) = if start {
            (None, (!asides.is_empty()).then(|| rows(asides)))
        } else {
            // The room the cranes take is kept whether or not anything
            // stands beside them, so nothing over the composer is under them.
            let beside = rows(asides)
                .justify_end()
                .min_h(px(pack::PERCH_ROOM - theme::space::S8))
                .pr(px(pack::FAR_ROOM));
            (Some(beside), None)
        };
        let on_box = self.pack_layer(start, window, cx).into_any_element();
        div()
            .flex()
            .flex_col()
            .gap(px(theme::space::S8))
            .children(over)
            .child(self.composer_box(&facts, on_box, cx))
            .child(self.composer_chips(facts, cx))
            .children(under)
            .into_any_element()
    }

    /// What the composer says now: whether Kerf works and the box is empty
    /// or has the keys, why nothing can be asked, what to ask next, and
    /// what its chips say.
    fn composer_facts(&self, window: &Window, cx: &App) -> ComposerFacts {
        let session = self.session.read(cx);
        let busy = session.state.work.busy();
        let empty = self.composer.read(cx).text().trim().is_empty();
        let typing_in = self.composer.read(cx).focus_handle(cx).is_focused(window);
        let refused = self.cannot_ask().map(|refused| refused.reason.clone());
        let provider = session.prefs.provider;
        let model = session.prefs.model().to_owned();
        let permissions = session.prefs.permissions;
        let context = session.state.context_shown().cloned();
        // What to ask next: Kerf's next steps; each fills the composer to be
        // changed before it is sent.
        let next: Vec<(String, String)> = session
            .state
            .next_steps
            .iter()
            .map(|step| (step.label.clone(), step.request.clone()))
            .collect();
        // With the stamp taken off (and a picture to stamp), its chip says so
        // with the live time, struck through; pressed, the time goes again.
        let unstamped = (!session.prefs.send_playhead && session.picture_open != Some(false))
            .then(|| model::timecode(session.state.position, session.timeline().rate()));
        let model_words = if model.is_empty() {
            provider.label().to_owned()
        } else {
            format!("{} · {}", provider.label(), model_label(&model))
        };
        // Where there is a choice it is named as one.
        let model_tip = if provider == Provider::ClaudeCode {
            format!(
                "Model · {}",
                model_label(if model.is_empty() { "default" } else { &model })
            )
        } else {
            format!("Answers come from {model_words}")
        };
        // Where a request goes: the open folder, or the way to one.
        let (folder_words, folder_tip) = match session.project.as_deref() {
            Some(project) => (
                project
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| project.display().to_string()),
                project.display().to_string(),
            ),
            None => ("No folder".to_owned(), "Open a folder".to_owned()),
        };
        let (mode_words, mode_line) = permission_words(permissions);
        let (mode_icon, mode_tone) = permission_look(permissions);
        let mode_tip = ui::Tip::new(format!("{mode_words} · {mode_line}")).key("⇧Tab");
        ComposerFacts {
            busy,
            empty,
            focused: typing_in,
            refused,
            next,
            unstamped,
            folder_words,
            folder_tip,
            model_words,
            model_tip,
            mode_words,
            mode_icon,
            mode_tone,
            mode_tip,
            context,
            queued: self.queued.text().map(str::to_owned),
            stopping: self.stopping,
        }
    }

    /// The box: Shift-Tab in it goes round what Kerf does without asking;
    /// the words, and under them Add at the near end and Send (with Stop
    /// while Kerf works) at the far one; and over it all `on_box`, what
    /// Kerf has put on the box. A press anywhere in it gives the words the
    /// keys.
    fn composer_box(
        &self,
        facts: &ComposerFacts,
        on_box: AnyElement,
        cx: &Context<Self>,
    ) -> gpui::Div {
        let border = if facts.focused {
            theme::lineh()
        } else {
            theme::line2()
        };
        let add = ui::icon_button("composer-add", Icon::Plus)
            .size(SEND)
            .tooltip("Add footage, sound or a folder")
            .on_click(|_, window, cx| {
                window.dispatch_action(Box::new(RunCommand::new("file.import")), cx)
            });
        div()
            .relative()
            .key_context(COMPOSER_CONTEXT)
            .on_action(cx.listener(|this, _: &CyclePermissions, _, cx| {
                let next = next_permissions(this.session.read(cx).prefs.permissions);
                this.set_permissions(next, cx);
            }))
            .on_mouse_down(
                gpui::MouseButton::Left,
                cx.listener(|this, _, window, cx| this.focus_composer(window, cx)),
            )
            .flex()
            .flex_col()
            .gap(px(theme::space::S8))
            .pt(px(theme::space::S16))
            .pb(px(BOX_PAD))
            .rounded(px(theme::radius::COMPOSER))
            .bg(theme::card())
            .border_1()
            .border_color(border)
            .shadow(theme::lift(16.0))
            .child(
                div()
                    .px(px(theme::space::S16 + theme::space::S2))
                    .child(self.composer_field(facts.refused.clone())),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .px(px(BOX_PAD))
                    .child(add)
                    .child(div().flex_1())
                    .child(composer_actions(
                        facts.busy,
                        facts.stopping,
                        facts.empty,
                        facts.refused.clone(),
                        cx,
                    )),
            )
            .child(on_box)
    }

    /// The words being written; refused, a hover over them says why.
    fn composer_field(&self, refused: Option<String>) -> AnyElement {
        // Refused, a hover over the words says why.
        let field = div()
            .id("composer-field")
            .w_full()
            .child(self.composer.clone());
        match refused {
            Some(reason) => {
                ui::tipped("composer-field-tip", ui::Tip::new(reason), field).into_any_element()
            }
            None => field.into_any_element(),
        }
    }

    /// The line under the box: the folder and the stamp taken off at its
    /// start; at its end the model, what Kerf does without asking, and the
    /// context meter.
    fn composer_chips(&self, facts: ComposerFacts, cx: &Context<Self>) -> gpui::Div {
        let ComposerFacts {
            unstamped,
            folder_words,
            folder_tip,
            model_words,
            model_tip,
            mode_words,
            mode_icon,
            mode_tone,
            mode_tip,
            context,
            ..
        } = facts;
        div()
            .flex()
            .items_center()
            .gap(px(theme::space::S4))
            .h(px(theme::height::H24))
            .px(px(theme::space::S8))
            .child(self.menu_chip(
                Menu::Folder,
                "folder-chip",
                (Some(Icon::Folder), folder_words, ui::Tip::new(folder_tip)),
                None,
                cx,
            ))
            .when_some(unstamped, |row, timecode| {
                row.child(stamp_chip(timecode, cx))
            })
            .child(div().flex_1())
            .child(self.menu_chip(
                Menu::Model,
                "model-chip",
                (None, model_words, ui::Tip::new(model_tip)),
                None,
                cx,
            ))
            .child(self.menu_chip(
                Menu::Permissions,
                "permissions-chip",
                (Some(mode_icon), mode_words.to_owned(), mode_tip),
                mode_tone,
                cx,
            ))
            .when_some(context, |row, context| {
                row.child(self.context_meter(context, cx))
            })
    }

    /// A chip in the composer's row that opens its menu over it: its icon
    /// (if any) and words, and what a hover over it says.
    fn menu_chip(
        &self,
        menu: Menu,
        id: &'static str,
        (icon, words, tip): (Option<Icon>, String, ui::Tip),
        tone: Option<Rgba>,
        cx: &Context<Self>,
    ) -> AnyElement {
        let open = self.menu.as_ref() == Some(&menu);
        let toggle = menu.clone();
        // A chip with a tone of its own (the permission mode's) keeps it,
        // open or not, its icon too, so a mode where Kerf does more on its
        // own always stands out.
        let ink = match tone {
            Some(tone) => tone,
            None if open => theme::ink(),
            None => theme::ink3(),
        };
        // Where the row is short of room the model's words are cut
        // ("OpenAI · fake-mo…"); the folder's are cut only past
        // `FOLDER_CHIP_MOST`, and the mode is said whole.
        let shrink = if menu == Menu::Model { 1.0 } else { 0.0 };
        let chip =
            theme::type_style(div(), text::META)
                .flex()
                .min_w_0()
                .items_center()
                .gap(px(theme::space::S4))
                .h(px(theme::height::H24))
                .pl(px(theme::space::S6))
                .rounded(px(theme::radius::CONTROL))
                .when(open, |chip| chip.bg(theme::on()))
                .text_color(ink)
                .when_some(icon, |chip, icon| {
                    chip.child(
                        div()
                            .flex_none()
                            .child(icon.view(12.0, tone.unwrap_or(theme::ink3()))),
                    )
                })
                .child(
                    div()
                        .min_w_0()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .child(ui::cut_line(words)),
                )
                .id(id)
                .pr(px(3.0))
                .cursor_pointer()
                .hover(move |chip| {
                    let chip = chip.bg(theme::hover2());
                    if tone.is_some() {
                        chip
                    } else {
                        chip.text_color(theme::ink2())
                    }
                })
                .child(
                    div()
                        .flex_none()
                        .child(Icon::ChevronDown.view(12.0, theme::ink3())),
                )
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.toggle_menu(toggle.clone(), window, cx)
                }));
        // Its menu says all the tip would, so the tip waits while it is open.
        let chip = ui::tip_on(chip, (!open).then_some(tip));
        let mut wrapper = div()
            .relative()
            .min_w_0()
            .when(menu == Menu::Folder, |wrapper| {
                wrapper.max_w(px(FOLDER_CHIP_MOST))
            })
            .child(chip);
        wrapper.style().flex_shrink = Some(shrink);
        if let Some(body) = self.kit_menu.clone().filter(|_| open) {
            wrapper = wrapper.child(
                // Over the chip, its left edge on the chip's, over everything.
                div().absolute().bottom_full().left_0().child(
                    deferred(
                        anchored()
                            .anchor(Anchor::BottomLeft)
                            .offset(point(px(0.0), px(-theme::space::S4)))
                            .snap_to_window_with_margin(Edges::all(px(theme::space::S8)))
                            .child(body),
                    )
                    .with_priority(1),
                ),
            );
        }
        wrapper.into_any_element()
    }

    /// How full Kerf's context is, beside Send: its ring, and pressed, its
    /// card ("Context 34%", a bar, what that is of) over it.
    fn context_meter(&self, context: ContextUse, cx: &Context<Self>) -> AnyElement {
        let open = self.menu.as_ref() == Some(&Menu::Context);
        let color = context_color(context.level());
        let fraction = context.fraction() as f32;
        let meter = div()
            .id("context-meter")
            .size(px(24.0))
            .flex_none()
            .rounded(px(theme::radius::CONTROL))
            .cursor_pointer()
            .hover(|meter| meter.bg(theme::hover2()))
            .child(context_ring(fraction, color))
            .on_click(
                cx.listener(|this, _, window, cx| this.toggle_menu(Menu::Context, window, cx)),
            );
        let meter = if open {
            meter.into_any_element()
        } else {
            ui::tipped("context-meter-tip", ui::Tip::new(context.describe()), meter)
                .into_any_element()
        };
        let mut wrapper = div().relative().flex_none().child(meter);
        if open {
            let card = menu_frame(px(260.0), cx)
                .p(px(theme::space::S12))
                .gap(px(theme::space::S8))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .child(ui::label("Context", text::MENU_ITEM, theme::ink()).flex_1())
                        .child(ui::label(
                            format!("{}%", context.percent()),
                            text::MENU_QUIET,
                            theme::ink3(),
                        )),
                )
                .child(
                    div()
                        .h(px(4.0))
                        .w_full()
                        .rounded_full()
                        .bg(theme::track())
                        .child(
                            div()
                                .h_full()
                                .min_w(px(4.0))
                                .w(gpui::relative(fraction))
                                .rounded_full()
                                .bg(color),
                        ),
                )
                .child(
                    theme::type_style(div(), text::MENU_QUIET)
                        .text_color(theme::ink3())
                        .child(context.note()),
                );
            wrapper = wrapper.child(
                div().absolute().bottom_full().right_0().child(
                    deferred(
                        anchored()
                            .anchor(Anchor::BottomRight)
                            .offset(point(px(0.0), px(-theme::space::S4)))
                            .snap_to_window_with_margin(Edges::all(px(theme::space::S8)))
                            .child(fade_in(card, "context-card".to_owned())),
                    )
                    .with_priority(1),
                ),
            );
        }
        wrapper.into_any_element()
    }

    /// The composer at the foot of the conversation's column, and where it
    /// was laid out, for what comes from over it.
    pub(super) fn composer_foot(&self, composer: AnyElement) -> impl IntoElement + use<> {
        div()
            .flex_none()
            .w_full()
            .flex()
            .justify_center()
            .px(px(24.0))
            // The line under the box is on the middle of the sidebar's foot.
            .pb(px(
                layout::INSET + (layout::SIDEBAR_FOOT - theme::height::H24) / 2.0
            ))
            .child(
                div()
                    .relative()
                    .w_full()
                    .min_w_0()
                    .max_w(px(layout::CONVERSATION_COLUMN))
                    .child(composer)
                    // Where it is, for what comes from over it.
                    .child({
                        let at = self.composer_at.clone();
                        gpui::canvas(move |bounds, _, _| at.set(Some(bounds)), |_, _, _, _| {})
                            .absolute()
                            .inset_0()
                    }),
            )
    }

    /// Where what comes from the conversation with no tile of its own
    /// leaves from: a poster's room over the composer's middle.
    pub fn over_composer(&self) -> Option<gpui::Bounds<gpui::Pixels>> {
        self.composer_at.get().map(over_composer)
    }

    /// The top of the composer with what stands over it (Kerf's next steps,
    /// Run QC, what waits to be asked, the cranes on its box), as last laid
    /// out: the window's notices sit above it rather than over them.
    pub fn composer_top(&self) -> Option<f32> {
        let column = f32::from(self.composer_at.get()?.origin.y);
        let perch = self
            .box_at
            .get()
            .map(|bounds| f32::from(bounds.origin.y) - pack::PERCH_ROOM);
        Some(perch.map_or(column, |perch| perch.min(column)))
    }
}

/// What to ask next, over the box (`next`: the words shown, and the
/// request each fills it with).
fn suggestions(next: Vec<(String, String)>, cx: &Context<ChatView>) -> gpui::Div {
    div()
        .flex()
        .flex_wrap()
        .gap(px(theme::space::S6))
        .on_any_mouse_down(|_, window, _| window.prevent_default())
        .children(
            next.into_iter()
                .enumerate()
                .map(|(index, (words, request))| {
                    ui::button(ElementId::Name(format!("next-{index}").into()), words)
                        .small()
                        .icon(Icon::Sparkle)
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.fill(request.clone(), window, cx)
                        }))
                }),
        )
}

/// What waits for Kerf to finish (`queued`), over the box: "Next: …" and
/// Cancel.
fn queued_row(queued: &str, cx: &Context<ChatView>) -> impl IntoElement + use<> {
    let line = queued.split_whitespace().collect::<Vec<_>>().join(" ");
    div()
        .flex()
        .items_center()
        .gap(px(theme::space::S8))
        .px(px(10.0))
        .py(px(6.0))
        .rounded(px(theme::radius::CARD))
        .bg(theme::card())
        .border_1()
        .border_color(theme::line())
        .child(Icon::Clock.view(12.0, theme::ink3()))
        .child(
            ui::line(format!("Next: {line}"), text::META, theme::ink2())
                .flex_1()
                .min_w_0(),
        )
        .child(
            ui::button("queued-cancel", "Cancel")
                .small()
                .ghost()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.queued.clear();
                    cx.notify();
                })),
        )
        .with_animation("queued", motion::animation(scene::APPEAR), |row, t| {
            row.opacity(t)
        })
}

/// How wide and tall Send and Stop are, and how far in from the box's
/// edge they stand.
const SEND: f32 = 34.0;
const BOX_PAD: f32 = 7.0;

/// Composer primary actions: Send is always available (steering immediately by
/// default while Kerf works), paired cleanly beside Stop while a turn runs.
fn composer_actions(
    busy: bool,
    stopping: bool,
    empty: bool,
    refused: Option<String>,
    cx: &Context<ChatView>,
) -> AnyElement {
    let live = !empty && refused.is_none();
    let send_tip = match refused {
        Some(reason) => ui::Tip::new(reason),
        None if busy => ui::Tip::new("Send follow-up").key("↩"),
        None => ui::Tip::new("Send").key("↩"),
    };
    let send = div()
        .id("send")
        .size(px(SEND))
        .flex()
        .items_center()
        .justify_center()
        .rounded_full()
        .bg(if live { theme::accent() } else { theme::on() })
        .when(live, |send| {
            send.cursor_pointer()
                .hover(|send| send.bg(theme::accent_hover()))
        })
        .child(Icon::Send.view(
            15.0,
            if live {
                theme::accent_text()
            } else {
                theme::dis()
            },
        ))
        .on_click(cx.listener(|this, _, window, cx| this.send(window, cx)));
    let send = ui::tipped("send-tip", send_tip, send);

    if !busy {
        return send.into_any_element();
    }

    let stop = div()
        .id("stop")
        .size(px(SEND))
        .flex()
        .items_center()
        .justify_center()
        .rounded_full()
        .bg(theme::on())
        .border_1()
        .border_color(theme::line2())
        .when(!stopping, |button| {
            button
                .cursor_pointer()
                .hover(|button| button.bg(theme::hover2()).border_color(theme::lineh()))
        })
        .when(stopping, |button| button.opacity(0.55))
        .child(Icon::Stop.view(12.0, if stopping { theme::dis() } else { theme::ink() }))
        .on_click(cx.listener(|this, _, _, cx| {
            if !this.stopping {
                this.stop(cx);
            }
        }));
    let stop = ui::tipped(
        "stop-tip",
        ui::Tip::new(if stopping { "Stopping…" } else { "Stop Kerf" }).key("Esc"),
        stop,
    );

    div()
        .flex()
        .items_center()
        .gap(px(theme::space::S6))
        .child(stop)
        .child(send)
        .into_any_element()
}

/// The stamp: the request goes without the playhead's time, which shows
/// struck through; pressed, the time goes with requests again.
fn stamp_chip(timecode: String, cx: &Context<ChatView>) -> AnyElement {
    let chip = theme::type_style(div(), text::TIMECODE)
        .id("composer-stamp")
        .flex()
        .flex_none()
        .items_center()
        .gap(px(theme::space::S4))
        .h(px(theme::height::H24))
        .px(px(theme::space::S6))
        .rounded(px(theme::radius::CONTROL))
        .text_color(theme::ink3())
        .cursor_pointer()
        .hover(|chip| chip.bg(theme::hover2()))
        .child(Icon::Clock.view(12.0, theme::ink3()))
        .child(div().line_through().child(timecode))
        .on_click(cx.listener(|this, _, _, cx| {
            this.session.update(cx, |session, cx| {
                session.prefs.send_playhead = true;
                session.save_prefs();
                cx.notify();
            });
            cx.notify();
        }));
    ui::tipped(
        "composer-stamp-tip",
        ui::Tip::new("Time not sent · click to send"),
        chip,
    )
    .into_any_element()
}

/// The context ring: a 14 pt circle filled clockwise from the top as the
/// conversation fills what a request can hold, in `color`.
fn context_ring(fraction: f32, color: Rgba) -> impl IntoElement {
    gpui::canvas(
        |_, _, _| {},
        move |bounds, _, window, _| {
            let across = 14.0;
            let stroke = 2.0;
            let center = bounds.center();
            let radius = (across - stroke) / 2.0;
            let ring = |from: f32, to: f32| {
                let steps = ((to - from) * 72.0).ceil().max(2.0) as usize;
                (0..=steps)
                    .map(|step| {
                        let turn = from + (to - from) * step as f32 / steps as f32;
                        let angle = turn * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
                        point(
                            center.x + px(radius * angle.cos()),
                            center.y + px(radius * angle.sin()),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let mut track = gpui::PathBuilder::stroke(px(stroke));
            track.add_polygon(&ring(0.0, 1.0), true);
            if let Ok(path) = track.build() {
                window.paint_path(path, theme::track());
            }
            if fraction > 0.0 {
                let mut arc = gpui::PathBuilder::stroke(px(stroke));
                arc.add_polygon(&ring(0.0, fraction.max(0.03)), false);
                if let Ok(path) = arc.build() {
                    window.paint_path(path, color);
                }
            }
        },
    )
    .size(px(24.0))
}

/// The ring's colour for how full the context is.
fn context_color(level: ContextLevel) -> Rgba {
    match level {
        ContextLevel::Room => theme::ink2(),
        ContextLevel::Filling => theme::warn(),
        ContextLevel::Full => theme::neg(),
    }
}
