//! The transport over the foot of the picture, on a shade that goes up
//! into the picture to nothing: a bar that says how far through the program
//! the playhead is and takes it where it is pressed or dragged; and under
//! the bar Play (its command, its key in its tip, greyed with why while it
//! cannot run), the tabular timecode, preview status when relevant, Loop,
//! the viewer's zoom menu, and the audio monitor's mute and VU meter. It
//! shows while the picture rests or the pointer is over it, and goes while
//! it plays untouched. Going to the start or end and stepping a frame keep
//! their commands and keys ([`TRANSPORT`]).

use super::picture::{zoom_words, ZOOMS};
use super::StageView;
use editor_state::model;
use editor_state::store::Connection;
use editor_ui::icons::Icon;
use editor_ui::theme::{self, layout, text};
use editor_ui::ui::{self, icon_button};
use gpui::{
    canvas, div, linear_color_stop, linear_gradient, prelude::*, px, relative, AnyElement, App,
    Context, DismissEvent, DispatchPhase, Div, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, Pixels, Stateful, Window,
};
use serde_json::Value;
use std::collections::HashMap;

/// The transport's controls: Go to start, Previous frame, Play, Next
/// frame, Go to end; each its command, name and icon.
pub const TRANSPORT: [(&str, &str, Icon); 5] = [
    ("playback.goToStart", "Go to start", Icon::StepBack),
    (
        "playback.previousFrame",
        "Previous frame",
        Icon::ChevronLeft,
    ),
    ("playback.toggle", "Play", Icon::Play),
    ("playback.nextFrame", "Next frame", Icon::ChevronRight),
    ("playback.goToEnd", "Go to end", Icon::StepForward),
];

/// The transport's other commands whose keys its tips say: Loop and the
/// viewer's zoom.
const TRANSPORT_MORE: [&str; 2] = ["playback.loop", "viewer.zoom"];

/// The command whose leave the bar goes by: where the playhead cannot be
/// sent to the start, it cannot be sent anywhere.
const SEEKS: &str = "playback.goToStart";

/// How far over the foot of the zoom's button its menu opens.
const ZOOM_MENU_OVER: f32 = 28.0;

/// The command that opens the stage from its bar into the picture, and
/// closes it into the bar again.
const OPENS: &str = "view.picture";

/// What opens and closes the stage, in the bar and over the picture.
const FORM_BUTTON: f32 = 28.0;

/// How far through the program a pointer at `x` is on a bar that starts at
/// `left` and is `width` wide: none before it, all of it past its end.
pub fn seek_share(x: f32, left: f32, width: f32) -> f64 {
    // A bar with no width, or none that is a number, has no place on it.
    if width.is_nan() || width <= 0.0 {
        return 0.0;
    }
    f64::from(((x - left) / width).clamp(0.0, 1.0))
}

/// Converts a peak meter reading in dBFS (`-60..=0`) to a normalized `0.0..=1.0` bar fill.
pub fn meter_bar_fill(db: f64) -> f32 {
    if !db.is_finite() || db <= -60.0 {
        0.0
    } else if db >= 0.0 {
        1.0
    } else {
        ((db + 60.0) / 60.0) as f32
    }
}

/// Compact transport label for the playback monitor volume / mute state.
pub fn volume_button_label(volume: f32, muted: bool) -> String {
    if muted || !volume.is_finite() || volume <= 0.005 {
        "Muted".to_owned()
    } else {
        format!("{:.0}%", (volume.clamp(0.0, 1.0) * 100.0).round())
    }
}

/// Steps the monitor volume through standard attenuation presets (`100% → 75% → 50% → 25% → 100%`).
pub fn next_volume_step(volume: f32) -> f32 {
    if !volume.is_finite() || volume > 0.875 {
        0.75
    } else if volume > 0.625 {
        0.5
    } else if volume > 0.375 {
        0.25
    } else {
        1.0
    }
}

/// What a transport control's tip says: its name while it can be pressed;
/// greyed, its name and why not.
pub fn transport_tip(name: &str, reason: Option<&str>) -> String {
    match reason.filter(|reason| !reason.is_empty()) {
        Some(reason) => format!("{name} · {reason}"),
        None => name.to_owned(),
    }
}

/// Why each transport control cannot run in `context` (the registry's
/// command context, `Session::command_context`), by its command: no
/// kerfd, or a timeline that plays only once a preview is rendered.
pub fn transport_reasons(context: &Value) -> HashMap<&'static str, String> {
    let states = kerf_bridge::commands_states(context);
    TRANSPORT
        .iter()
        .filter_map(|(id, _, _)| {
            let reason = editor_session::palette::unavailable(&states, id)?;
            Some((*id, reason.to_owned()))
        })
        .collect()
}

/// Zero-JSON typed variant of [`transport_reasons`].
pub fn transport_reasons_typed(
    context: &kerf_bridge::CommandContext,
) -> HashMap<&'static str, String> {
    let states = kerf_bridge::commands_states_typed(context);
    TRANSPORT
        .iter()
        .filter_map(|(id, _, _)| {
            let reason = editor_session::palette::unavailable_typed(&states, id)?;
            Some((*id, reason.to_owned()))
        })
        .collect()
}

impl StageView {
    /// Why each transport control cannot run now (no kerfd; a preview to
    /// render first): asked of the registry again only when what it is
    /// asked about changes, not on every frame played.
    pub(super) fn follow_transport(&mut self, cx: &mut Context<Self>) {
        let context = self.session.read(cx).command_context_typed();
        if self
            .transport_asked
            .as_ref()
            .is_none_or(|(asked, _)| *asked != context)
        {
            let reasons = transport_reasons_typed(&context);
            self.transport_asked = Some((context, reasons));
        }
    }

    /// The transport's keys, read again when the keymap has changed;
    /// whether it had.
    pub(super) fn follow_keymap(&mut self, cx: &App) -> bool {
        let keymap = self.session.read(cx).prefs.keymap.wire();
        let changed = self.keys.0 != keymap;
        if changed {
            let keys = editor_session::commands::catalog(keymap)
                .into_iter()
                .filter(|command| {
                    TRANSPORT.iter().any(|(id, _, _)| *id == command.id)
                        || TRANSPORT_MORE.contains(&command.id.as_str())
                })
                .filter_map(|command| {
                    let key = command
                        .keys
                        .first()
                        .map(|key| editor_state::shortcuts::shown_keys(key))?;
                    Some((command.id, key))
                })
                .collect();
            self.keys = (keymap.to_owned(), keys);
        }
        changed
    }

    /// The transport over the picture's foot, `shown` of the way in: its
    /// shade, its bar, and under that its controls in one row. A picture
    /// `width` across that is under `TRANSPORT_ROOMY` keeps Play, the time
    /// and the sound only.
    pub(super) fn transport(
        &self,
        width: f32,
        shown: f32,
        cx: &Context<Self>,
    ) -> impl IntoElement + use<> {
        let keys = self.keys.1.clone();
        let reasons = self
            .transport_asked
            .as_ref()
            .map(|(_, reasons)| reasons.clone())
            .unwrap_or_default();
        let session = self.session.read(cx);
        let fps = session.timeline().rate();
        let position = model::timecode(session.state.position, fps);
        let length = model::timecode(session.state.program_length(), fps);
        let playing = session.state.playing;
        let (mark_in, mark_out, looping) = session.marks();
        let marked = mark_in.is_some() || mark_out.is_some();
        let roomy = width >= layout::TRANSPORT_ROOMY;
        let preview_control = roomy.then(|| self.preview_control(cx)).flatten();
        let seek = self.seek_bar(reasons.get(SEEKS).cloned(), cx);
        let at = self.transport_at.clone();
        let shade = theme::over_picture::shade();
        div()
            .absolute()
            .left_0()
            .right_0()
            .bottom_0()
            .h(px(layout::TRANSPORT_SHADE))
            // The picture's own corners at its foot.
            .rounded_b(px(theme::radius::PANEL))
            .opacity(shown)
            .flex()
            .flex_col()
            .justify_end()
            .bg(linear_gradient(
                180.0,
                linear_color_stop(theme::with_alpha(shade, 0.0), 0.0),
                linear_color_stop(shade, 1.0),
            ))
            .child(
                div()
                    .relative()
                    .h(px(layout::TRANSPORT))
                    .flex_none()
                    .flex()
                    .flex_col()
                    // Where a press is the transport's, not the picture's.
                    .child(
                        canvas(move |bounds, _, _| at.set(Some(bounds)), |_, _, _, _| {})
                            .absolute()
                            .inset_0(),
                    )
                    .child(seek)
                    .child(
                        div()
                            .flex_1()
                            .min_h_0()
                            .flex()
                            .items_center()
                            .gap(px(theme::space::S8))
                            .px(px(theme::space::S8))
                            .pb(px(theme::space::S4))
                            .child(play_button(playing, &keys, &reasons))
                            .child(
                                div()
                                    .flex_none()
                                    .flex()
                                    .items_center()
                                    .gap(px(theme::space::S4))
                                    .child(ui::label(
                                        position,
                                        text::TIMECODE_STRONG,
                                        theme::over_picture::tag_ink(),
                                    ))
                                    .when(roomy, |time| {
                                        time.child(ui::label(
                                            "/",
                                            text::TIMECODE,
                                            theme::over_picture::quiet_ink(),
                                        ))
                                        .child(ui::label(
                                            length,
                                            text::TIMECODE,
                                            theme::over_picture::quiet_ink(),
                                        ))
                                    }),
                            )
                            .child(div().flex_1().min_w_0())
                            .children(preview_control)
                            .when(roomy, |row| {
                                row.child(loop_button(looping, marked, &keys, cx))
                                    .child(self.zoom_button(&keys, cx))
                            })
                            .child(self.audio_controls(roomy, cx)),
                    ),
            )
    }

    /// The stage closed: one line with the `picture` small at its left
    /// (`aspect` wide to its height), Play, the time, the bar that moves
    /// through the program, and what opens the picture. A press on the
    /// small picture or on the time opens it too. A program with no
    /// picture in it (sound alone) has a sound's mark in the picture's
    /// place and nothing to open: its bar is the whole of its player.
    pub(super) fn result_bar(
        &self,
        picture: AnyElement,
        aspect: f32,
        cx: &Context<Self>,
    ) -> impl IntoElement + use<> {
        let keys = self.keys.1.clone();
        let reasons = self
            .transport_asked
            .as_ref()
            .map(|(_, reasons)| reasons.clone())
            .unwrap_or_default();
        let session = self.session.read(cx);
        let fps = session.timeline().rate();
        let position = model::timecode(session.state.position, fps);
        let length = model::timecode(session.state.program_length(), fps);
        let playing = session.state.playing;
        let pictured = session
            .timeline()
            .tracks
            .iter()
            .any(|track| track.kind == model::TrackKind::Video && !track.clips.is_empty())
            || session.state.snapshot.proposal_timeline.is_some();
        let seek = self.seek_bar(reasons.get(SEEKS).cloned(), cx);
        let tall = layout::RESULT_THUMB;
        let wide = (tall * aspect).clamp(tall * 0.6, tall * 2.4);
        let time = div()
            .id("result-time")
            .flex_none()
            .flex()
            .items_center()
            .gap(px(theme::space::S4))
            .child(ui::label(position, text::TIMECODE_STRONG, theme::ink()))
            .child(ui::label("/", text::TIMECODE, theme::ink3()))
            .child(ui::label(length, text::TIMECODE, theme::ink3()));
        let row = div()
            .size_full()
            .flex()
            .items_center()
            .gap(px(theme::space::S8))
            .px(px(theme::space::S8));
        if !pictured {
            return row
                .child(
                    div()
                        .flex_none()
                        .size(px(tall))
                        .rounded(px(theme::radius::SMALL))
                        .bg(theme::raised())
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(Icon::Audio.view(14.0, theme::ink2())),
                )
                .child(play_button(playing, &keys, &reasons))
                .child(time)
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .pr(px(theme::space::S4))
                        .child(seek),
                );
        }
        row.child(opens(
            div()
                .id("result-picture")
                .flex_none()
                .relative()
                .w(px(wide))
                .h(px(tall))
                .rounded(px(theme::radius::SMALL))
                .overflow_hidden()
                .bg(theme::surround())
                .child(picture),
        ))
        .child(play_button(playing, &keys, &reasons))
        .child(opens(time))
        .child(div().flex_1().min_w_0().child(seek))
        .child(ui::tip_on(
            opens(
                div()
                    .id("result-open")
                    .flex_none()
                    .size(px(FORM_BUTTON))
                    .rounded_full()
                    .flex()
                    .items_center()
                    .justify_center()
                    .hover(|button| button.bg(theme::hover2()))
                    .child(Icon::ChevronUp.view(16.0, theme::ink2())),
            ),
            Some(ui::Tip::new("Open picture").maybe_key(keys.get(OPENS).cloned())),
        ))
    }

    /// What closes the open picture into its bar: at the picture's top
    /// right, `shown` as much as the transport is. Where it was laid out
    /// is kept, as a press there is not the picture's.
    pub(super) fn close_button(&self, shown: f32) -> impl IntoElement + use<> {
        let at = self.close_at.clone();
        let key = self.keys.1.get(OPENS).cloned();
        div()
            .absolute()
            .top(px(theme::space::S8))
            .right(px(theme::space::S8))
            .opacity(shown)
            .child(ui::tip_on(
                opens(
                    div()
                        .id("stage-close")
                        .relative()
                        .size(px(FORM_BUTTON))
                        .rounded_full()
                        .flex()
                        .items_center()
                        .justify_center()
                        .bg(theme::over_picture::shade())
                        .hover(|button| button.bg(theme::over_picture::tag()))
                        .child(Icon::ChevronDown.view(16.0, theme::over_picture::tag_ink()))
                        .child(
                            canvas(move |bounds, _, _| at.set(Some(bounds)), |_, _, _, _| {})
                                .absolute()
                                .inset_0(),
                        ),
                ),
                Some(ui::Tip::new("Close picture").maybe_key(key)),
            ))
    }

    /// The transport's bar: how far through the program the playhead is,
    /// filled from its start. A press on it takes the playhead there, and
    /// held, along with the pointer wherever in the window that goes, the
    /// picture roughly while it moves and exactly once it rests. `held`:
    /// why the playhead cannot be moved now, when it cannot.
    fn seek_bar(&self, held: Option<String>, cx: &Context<Self>) -> impl IntoElement + use<> {
        let session = self.session.read(cx);
        let length = session.state.program_length();
        let through = if length > 0.0 {
            (session.state.position / length).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let can = held.is_none() && length > 0.0;
        let seeking = self.seeking;
        let knob = layout::TRANSPORT_SEEK_KNOB;
        let at = self.seek_at.clone();
        let stage = cx.entity().downgrade();
        let bar = div()
            .id("transport-seek")
            .group("transport-seek")
            .relative()
            .flex_none()
            .h(px(layout::TRANSPORT_SEEK))
            .mx(px(theme::space::S12))
            .flex()
            .items_center()
            .when(!can, |bar| bar.opacity(0.4))
            .when(can, |bar| {
                bar.cursor_pointer()
                    .on_mouse_down(MouseButton::Left, cx.listener(Self::seek_press))
            })
            .child(
                div()
                    .w_full()
                    .h(px(layout::TRANSPORT_SEEK_BAR))
                    .rounded_full()
                    .bg(theme::over_picture::rail())
                    .overflow_hidden()
                    .child(
                        div()
                            .h_full()
                            .w(relative(through))
                            .bg(theme::over_picture::tag_ink()),
                    ),
            )
            // The knob shows under the pointer and while it is held.
            .when(can, |bar| {
                bar.child(
                    div()
                        .absolute()
                        .top(px((layout::TRANSPORT_SEEK - knob) / 2.0))
                        .left(relative(through))
                        .ml(px(-knob / 2.0))
                        .size(px(knob))
                        .rounded_full()
                        .bg(theme::over_picture::tag_ink())
                        .opacity(if seeking { 1.0 } else { 0.0 })
                        .group_hover("transport-seek", |knob| knob.opacity(1.0)),
                )
            })
            .child(
                canvas(
                    move |bounds, _, _| at.set(Some(bounds)),
                    move |_, _, window, _| {
                        if !seeking {
                            return;
                        }
                        // Held, the pointer is followed wherever it goes.
                        let moved = stage.clone();
                        window.on_mouse_event(move |event: &MouseMoveEvent, phase, _, cx| {
                            if phase != DispatchPhase::Bubble {
                                return;
                            }
                            let held = event.pressed_button == Some(MouseButton::Left);
                            let _ = moved.update(cx, |stage, cx| {
                                stage.seek_to(event.position.x, held, cx);
                            });
                        });
                        let let_go = stage.clone();
                        window.on_mouse_event(move |event: &MouseUpEvent, phase, _, cx| {
                            if phase != DispatchPhase::Bubble || event.button != MouseButton::Left {
                                return;
                            }
                            let _ = let_go.update(cx, |stage, cx| {
                                stage.seek_to(event.position.x, false, cx);
                            });
                        });
                    },
                )
                .absolute()
                .inset_0(),
            );
        ui::tip_on(
            bar,
            held.map(|why| ui::Tip::new(transport_tip("Seek", Some(&why)))),
        )
    }

    /// A press on the bar: the playhead goes there, and along with the
    /// pointer until it is let go.
    fn seek_press(&mut self, event: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        window.prevent_default();
        self.seek_to(event.position.x, true, cx);
    }

    /// Takes the playhead to where `x` is along the bar. `held`: the press
    /// is still down, and the picture follows roughly; let go, it is the
    /// frame there exactly.
    fn seek_to(&mut self, x: Pixels, held: bool, cx: &mut Context<Self>) {
        self.seeking = held;
        cx.notify();
        let Some(bar) = self.seek_at.get() else {
            return;
        };
        let through = seek_share(
            f32::from(x),
            f32::from(bar.left()),
            f32::from(bar.size.width),
        );
        self.session.update(cx, |session, cx| {
            let length = session.state.program_length();
            session.seek(through * length, held);
            cx.notify();
        });
    }

    /// Live stereo VU meter (`Event::Meter`) + monitor mute/volume controls
    /// (`Command::Volume`); the mute alone where the picture is not `roomy`.
    fn audio_controls(&self, roomy: bool, cx: &Context<Self>) -> Div {
        let session = self.session.read(cx);
        let connected = session.state.connection == Connection::Connected;
        let volume = session.volume;
        let muted = session.muted;
        let meter = session.state.meter;
        let silent = muted || volume <= 0.005;
        let (left_db, right_db) = meter
            .map(|[l, r]| (l, r))
            .unwrap_or((f64::NEG_INFINITY, f64::NEG_INFINITY));
        let left_fill = if silent { 0.0 } else { meter_bar_fill(left_db) };
        let right_fill = if silent {
            0.0
        } else {
            meter_bar_fill(right_db)
        };
        let bar_color = |db: f64| {
            if db >= -1.0 {
                theme::neg()
            } else if db >= -6.0 {
                theme::warn()
            } else {
                theme::pos()
            }
        };
        let meter_tip = match meter {
            Some([l, r]) if l.is_finite() || r.is_finite() => {
                let fmt = |v: f64| {
                    if v.is_finite() && v > -120.0 {
                        format!("{v:.1}")
                    } else {
                        "−∞".to_owned()
                    }
                };
                format!("Stereo peak: L {} · R {} dBFS", fmt(l), fmt(r))
            }
            _ => "Stereo peak meter (dBFS)".to_owned(),
        };
        let mute_btn = icon_button(
            "transport-mute",
            if silent { Icon::Mute } else { Icon::Audio },
        )
        .on(muted)
        .disabled(!connected)
        .tooltip(if muted {
            "Unmute monitor"
        } else {
            "Mute monitor"
        })
        .reason("Connect to kerfd to control monitor volume")
        .on_click(cx.listener(|this, _, _, cx| {
            this.session.update(cx, |session, cx| {
                session.toggle_mute();
                cx.notify();
            });
        }));
        let vol_label = volume_button_label(volume, muted);
        let bar_w = 28.0_f32;
        let vu_meter = ui::tip_on(
            div()
                .id("transport-vu-meter")
                .w(px(bar_w))
                .h(px(22.0))
                .flex()
                .flex_col()
                .justify_center()
                .gap(px(2.0))
                .px(px(2.0))
                .rounded(px(theme::radius::CONTROL))
                .when(connected, |el| {
                    el.cursor_pointer()
                        .hover(|s| s.bg(theme::raised()))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.session.update(cx, |session, cx| {
                                let target = if session.muted {
                                    session.volume.max(0.25)
                                } else {
                                    next_volume_step(session.volume)
                                };
                                session.set_volume(target);
                                cx.notify();
                            });
                        }))
                })
                .child(
                    div()
                        .w_full()
                        .h(px(3.0))
                        .rounded(px(1.5))
                        .bg(theme::raised())
                        .overflow_hidden()
                        .child(
                            div()
                                .h_full()
                                .w(px(((bar_w - 4.0) * left_fill).round()))
                                .bg(bar_color(left_db)),
                        ),
                )
                .child(
                    div()
                        .w_full()
                        .h(px(3.0))
                        .rounded(px(1.5))
                        .bg(theme::raised())
                        .overflow_hidden()
                        .child(
                            div()
                                .h_full()
                                .w(px(((bar_w - 4.0) * right_fill).round()))
                                .bg(bar_color(right_db)),
                        ),
                ),
            Some(ui::Tip::new(format!(
                "{meter_tip} · Monitor {vol_label} (click to step)"
            ))),
        );
        div()
            .flex_none()
            .flex()
            .items_center()
            .gap(px(theme::space::S2))
            .child(mute_btn)
            .when(roomy, |audio| audio.child(vu_meter))
    }

    /// The viewer's zoom ("Fit", "50%"), which opens its menu over it.
    fn zoom_button(&self, keys: &HashMap<String, String>, cx: &Context<Self>) -> Div {
        div()
            .relative()
            .child(ui::tip_on(
                theme::type_style(
                    ui::capture_trigger("viewer-zoom", {
                        let this = cx.entity().downgrade();
                        move |_, window, cx| {
                            this.update(cx, |this, cx| this.toggle_zoom_menu(window, cx))
                                .ok();
                        }
                    }),
                    text::CONTROL,
                )
                .flex()
                .items_center()
                .h(px(22.0))
                .px(px(7.0))
                .rounded(px(theme::radius::CONTROL))
                .cursor_pointer()
                .text_color(if self.zoom_menu.is_some() || self.zoom > 0.0 {
                    theme::over_picture::tag_ink()
                } else {
                    theme::over_picture::quiet_ink()
                })
                .when(self.zoom_menu.is_some(), |button| button.bg(theme::on()))
                .hover(|style| {
                    style
                        .bg(theme::over_picture::hover())
                        .text_color(theme::over_picture::tag_ink())
                })
                .child(zoom_words(self.zoom)),
                self.zoom_menu.is_none().then(|| {
                    ui::Tip::new("Viewer zoom").maybe_key(keys.get("viewer.zoom").cloned())
                }),
            ))
            .children(self.zoom_menu())
    }

    /// The viewer's zoom: 0 is Fit.
    pub fn zoom(&self) -> f32 {
        self.zoom
    }

    /// Draws the frame at `zoom` (0 fits it to the picture), and closes the
    /// zoom's menu.
    pub fn set_zoom(&mut self, zoom: f32, cx: &mut Context<Self>) {
        self.zoom = zoom.max(0.0);
        self.zoom_menu = None;
        cx.notify();
    }

    /// Opens the zoom's menu (Fit, 50%, 100%, 200%) over the transport, or
    /// closes it: View ▸ Viewer Zoom… (`viewer.zoom`, ⇧Z) calls it, and the
    /// transport's zoom.
    pub fn toggle_zoom_menu(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.zoom_menu.take().is_some() {
            cx.notify();
            return;
        }
        let this = cx.entity().downgrade();
        let items = ZOOMS
            .map(|zoom| {
                let this = this.clone();
                let item = ui::MenuItem::new(zoom_words(zoom))
                    .checked((zoom - self.zoom).abs() < f32::EPSILON)
                    .on_choose(move |_, cx| {
                        let _ = this.update(cx, |stage, cx| stage.set_zoom(zoom, cx));
                    });
                if zoom <= 0.0 {
                    item.key(editor_state::shortcuts::shown_keys("Shift+Z"))
                } else {
                    item
                }
            })
            .to_vec();
        let menu = cx.new(|cx| ui::Menu::new(items, window, cx).width(168.0).from_keys());
        let dismissed = cx.subscribe(&menu, |this, _, _: &DismissEvent, cx| {
            this.zoom_menu = None;
            cx.notify();
        });
        self.zoom_menu = Some((menu, dismissed));
        cx.notify();
    }

    /// The zoom's menu, over the transport's zoom.
    fn zoom_menu(&self) -> Option<impl IntoElement + use<>> {
        let (menu, _) = self.zoom_menu.as_ref()?;
        Some(
            div()
                .absolute()
                .bottom(px(ZOOM_MENU_OVER))
                .right(px(0.0))
                .child(menu.clone()),
        )
    }
}

/// `element` opens the stage into the picture, or closes it into its
/// bar, when it is pressed.
fn opens(element: Stateful<Div>) -> Stateful<Div> {
    element.cursor_pointer().on_click(|_, window, cx| {
        window.dispatch_action(
            Box::new(editor_session::commands::RunCommand::new(OPENS)),
            cx,
        );
    })
}

/// Play (Pause while `playing`): white over the picture's foot. It runs its
/// command, its key (`keys`) in its tip, greyed with why while it cannot
/// run (`reasons`).
fn play_button(
    playing: bool,
    keys: &HashMap<String, String>,
    reasons: &HashMap<&'static str, String>,
) -> impl IntoElement + use<> {
    const ID: &str = "playback.toggle";
    let (name, icon) = if playing {
        ("Pause", Icon::Pause)
    } else {
        ("Play", Icon::Play)
    };
    let reason = reasons.get(ID);
    let tip = match reason {
        Some(reason) => ui::Tip::new(transport_tip(name, Some(reason))),
        None => ui::Tip::new(name).maybe_key(keys.get(ID).cloned()),
    };
    let greyed = reason.is_some();
    ui::tip_on(
        div()
            .id("transport-playback.toggle")
            .flex_none()
            .size(px(layout::TRANSPORT_PLAY))
            .rounded_full()
            .flex()
            .items_center()
            .justify_center()
            .when(greyed, |button| button.opacity(0.4))
            .when(!greyed, |button| {
                button
                    .cursor_pointer()
                    .hover(|button| button.bg(theme::over_picture::hover()))
                    .on_click(|_, window, cx| {
                        window.dispatch_action(
                            Box::new(editor_session::commands::RunCommand::new(ID)),
                            cx,
                        );
                    })
            })
            .child(icon.view(16.0, theme::over_picture::tag_ink())),
        Some(tip),
    )
}

/// Loop, held down while it is on: "Loop in to out" with marks set.
fn loop_button(
    looping: bool,
    marked: bool,
    keys: &HashMap<String, String>,
    cx: &Context<StageView>,
) -> Div {
    div().child(
        icon_button("loop-playback", Icon::Loop)
            .on(looping)
            .tooltip(if looping && marked {
                "Loop in to out"
            } else {
                "Loop"
            })
            .when_some(keys.get("playback.loop").cloned(), |button, key| {
                button.key(key)
            })
            .on_click(cx.listener(|_, _, window, cx| {
                window.dispatch_action(
                    Box::new(editor_session::commands::RunCommand::new("playback.loop")),
                    cx,
                );
            })),
    )
}
