//! Unified project Inspector modal over the window:
//! - **Audio & Timing**: Sequence Tempo (BPM) & TimeWarp controls, per-track Solo/Mute,
//!   Track insert FX chain (add/enable/remove), and Track & Bus parallel Aux Sends (level dB,
//!   pre/post fader, add/remove) dispatching typed `EditOp`s directly to `kerfd`.
//! - **Geometry Spreadsheet**: 4-class Houdini-style `GeoTable` attribute inspector
//!   (`Detail` / `Primitive` / `Point` / `Vertex`) with groups, world AABB bounds, Merkle hash,
//!   and `ManifoldReport` topological health for procedural `gen=mesh@1` clips at the playhead.
//!
//! Obeys `editor_ui::motion` ("One room", neutral surface, Reduce Motion, `theme::motion`, Kit
//! controls, Esc and click-outside dismiss via `Workspace::open_modal`).

use editor_session::session::Session;
use editor_state::inspector::{
    active_sequence, bounds_label, current_bpm, manifold_badge, op_add_track_fx,
    op_remove_bus_send, op_remove_track_fx, op_remove_track_send, op_set_bus_send,
    op_set_sequence_tempo, op_set_sequence_warp, op_set_track_muted, op_set_track_send,
    op_set_track_solo, op_toggle_track_fx, param_number, spreadsheet_rows, warp_summary,
    GeoAttrClass, InspectorTab, QUICK_TRACK_FX,
};
use editor_state::model::{Bus, EditOp, GeoSpreadsheet, Track, TrackKind};
use editor_ui::icons::Icon;
use editor_ui::motion;
use editor_ui::theme::{self, motion as scene, radius, space, text};
use editor_ui::ui;
use gpui::{
    div, prelude::*, px, AnimationExt, AnyElement, App, ClickEvent, Context, DismissEvent,
    EventEmitter, FocusHandle, Focusable, KeyBinding, SharedString, Window,
};

/// Maximum dimensions `(width, height)` for the Inspector modal placed by `ui::modal_bounds`.
pub const MOST: (f32, f32) = (780.0, 580.0);

const INSPECTOR: &str = "Inspector";

gpui::actions!(kerf, [CloseInspector]);

fn bind_inspector(cx: &mut App) {
    cx.bind_keys([KeyBinding::new("escape", CloseInspector, Some(INSPECTOR))]);
}

/// Unified Audio/Timing & Geometry Spreadsheet inspector opened over the window via
/// [`super::Workspace::open_modal`].
pub struct InspectorView {
    session: gpui::Entity<Session>,
    focus_handle: FocusHandle,
    tab: InspectorTab,
    tab_switch: u64,
    attr_class: GeoAttrClass,
    selected_clip: Option<String>,
    _observe: gpui::Subscription,
}

impl EventEmitter<DismissEvent> for InspectorView {}

impl InspectorView {
    pub fn new(session: gpui::Entity<Session>, cx: &mut Context<Self>) -> Self {
        bind_inspector(cx);
        let observe = cx.observe(&session, |_, _, cx| cx.notify());
        session.update(cx, |s, _| s.refresh_geo_spreadsheet(None, 16));
        Self {
            session,
            focus_handle: cx.focus_handle(),
            tab: InspectorTab::AudioTiming,
            tab_switch: 0,
            attr_class: GeoAttrClass::Point,
            selected_clip: None,
            _observe: observe,
        }
    }

    pub fn show_tab(&mut self, tab: InspectorTab, cx: &mut Context<Self>) {
        if self.tab != tab {
            self.tab = tab;
            self.tab_switch += 1;
        }
        if tab == InspectorTab::Geometry {
            self.session
                .update(cx, |s, _| s.refresh_geo_spreadsheet(None, 16));
        }
        cx.notify();
    }

    fn apply(&self, op: EditOp, cx: &mut Context<Self>) {
        self.session.update(cx, |s, _| s.apply_ops(vec![op]));
    }

    fn render_audio_timing(&self, cx: &mut Context<Self>) -> AnyElement {
        let session = self.session.read(cx);
        if !session.state.has_snapshot {
            return div()
                .p(px(space::S16))
                .child(ui::label(
                    "Connect to kerfd to inspect audio tracks, buses, tempo, and time warp.",
                    text::BODY,
                    theme::ink3(),
                ))
                .into_any_element();
        }
        let tl = &session.state.snapshot.timeline;
        let seq = active_sequence(tl);
        let seq_id = seq.map(|s| s.id.clone());
        let seq_dur = seq.map_or(4.0, |s| s.duration.max(1.0));
        let bpm = seq.and_then(current_bpm);
        let warp_text = seq
            .map(warp_summary)
            .unwrap_or_else(|| "Linear (1.00×)".to_owned());
        let has_warp = seq.and_then(|s| s.warp.as_ref()).is_some();

        let audio_tracks: Vec<Track> = tl
            .tracks
            .iter()
            .filter(|t| t.kind == TrackKind::Audio)
            .cloned()
            .collect();
        let buses: Vec<Bus> = tl.buses.clone();
        let bus_ids: Vec<String> = buses.iter().map(|b| b.id.clone()).collect();

        let timing_card =
            self.render_timing_card(seq_id.clone(), seq_dur, bpm, &warp_text, has_warp, cx);

        let mut tracks_col = div().flex().flex_col().gap(px(space::S8));
        if audio_tracks.is_empty() {
            tracks_col = tracks_col.child(ui::label(
                "No audio tracks in this sequence.",
                text::BODY,
                theme::ink3(),
            ));
        } else {
            for track in &audio_tracks {
                tracks_col =
                    tracks_col.child(self.render_track_card(track, &bus_ids, seq_id.clone(), cx));
            }
        }

        let mut buses_col = div().flex().flex_col().gap(px(space::S8));
        if buses.is_empty() {
            buses_col = buses_col.child(ui::label(
                "No mixing buses declared yet (add a bus to route Track & Bus Aux Sends).",
                text::META,
                theme::ink3(),
            ));
        } else {
            for bus in &buses {
                buses_col =
                    buses_col.child(self.render_bus_card(bus, &bus_ids, seq_id.clone(), cx));
            }
        }

        div()
            .id("inspector-audio-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(space::S12))
            .p(px(space::S16))
            .child(timing_card)
            .child(ui::label(
                "AUDIO TRACKS · SOLO / FX / AUX SENDS",
                text::META_STRONG,
                theme::ink3(),
            ))
            .child(tracks_col)
            .child(ui::label(
                "MIX BUSES · AUX SENDS",
                text::META_STRONG,
                theme::ink3(),
            ))
            .child(buses_col)
            .into_any_element()
    }

    fn render_timing_card(
        &self,
        seq_id: Option<String>,
        seq_dur: f64,
        bpm: Option<f64>,
        warp_text: &str,
        has_warp: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let bpm_label = bpm.map_or_else(|| "Unset".to_owned(), |v| format!("{v:.1} BPM"));
        let base_bpm = bpm.unwrap_or(120.0);

        let mut tempo_btns = div().flex().items_center().gap(px(space::S4));
        for &(label, delta_or_abs, is_abs) in &[
            ("−5", -5.0, false),
            ("+5", 5.0, false),
            ("90", 90.0, true),
            ("120", 120.0, true),
            ("140", 140.0, true),
        ] {
            let target = if is_abs {
                delta_or_abs
            } else {
                (base_bpm + delta_or_abs).clamp(20.0, 300.0)
            };
            let seq = seq_id.clone();
            tempo_btns = tempo_btns.child(
                ui::button(SharedString::from(format!("tempo-{label}")), label)
                    .small()
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.apply(op_set_sequence_tempo(Some(target), seq.as_deref()), cx);
                    })),
            );
        }
        if bpm.is_some() {
            let seq = seq_id.clone();
            tempo_btns =
                tempo_btns.child(ui::button("tempo-clear", "Clear").small().ghost().on_click(
                    cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.apply(op_set_sequence_tempo(None, seq.as_deref()), cx);
                    }),
                ));
        }

        let mut warp_btns = div().flex().items_center().gap(px(space::S4));
        for &(label, rate) in &[("0.5×", 0.5), ("0.75×", 0.75), ("1.5×", 1.5), ("2.0×", 2.0)] {
            let seq = seq_id.clone();
            warp_btns = warp_btns.child(
                ui::button(SharedString::from(format!("warp-{label}")), label)
                    .small()
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.apply(
                            op_set_sequence_warp(Some(rate), seq_dur, seq.as_deref()),
                            cx,
                        );
                    })),
            );
        }
        if has_warp {
            let seq = seq_id.clone();
            warp_btns =
                warp_btns.child(ui::button("warp-clear", "Clear").small().ghost().on_click(
                    cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.apply(op_set_sequence_warp(None, seq_dur, seq.as_deref()), cx);
                    }),
                ));
        }

        div()
            .rounded(px(radius::CARD))
            .bg(theme::card())
            .border_1()
            .border_color(theme::line())
            .p(px(space::S12))
            .flex()
            .flex_col()
            .gap(px(space::S8))
            .child(ui::label(
                "SEQUENCE TEMPO & TIMEWARP",
                text::META_STRONG,
                theme::ink3(),
            ))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(space::S8))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(space::S8))
                            .child(ui::label("Tempo", text::BODY_NAME, theme::ink()))
                            .child(ui::label(bpm_label, text::TIMECODE, theme::accent_ink())),
                    )
                    .child(tempo_btns),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(space::S8))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(space::S8))
                            .child(ui::label("TimeWarp", text::BODY_NAME, theme::ink()))
                            .child(ui::label(
                                warp_text.to_owned(),
                                text::TIMECODE,
                                if has_warp {
                                    theme::warn()
                                } else {
                                    theme::ink2()
                                },
                            )),
                    )
                    .child(warp_btns),
            )
            .into_any_element()
    }

    fn render_track_card(
        &self,
        track: &Track,
        bus_ids: &[String],
        seq_id: Option<String>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let tid = track.id.clone();
        let next_solo = !track.solo;
        let next_muted = !track.muted;
        let seq_solo = seq_id.clone();
        let seq_mute = seq_id.clone();
        let tid_solo = tid.clone();
        let tid_mute = tid.clone();

        let route_label = track
            .bus
            .as_deref()
            .map_or_else(|| "→ Master".to_owned(), |b| format!("→ Bus {b}"));

        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(space::S8))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(space::S8))
                    .child(ui::label(track.id.clone(), text::BODY_NAME, theme::ink()))
                    .child(ui::label(route_label, text::META, theme::ink3())),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(space::S4))
                    .child(
                        ui::button(SharedString::from(format!("solo-{tid}")), "Solo")
                            .small()
                            .kind(if track.solo {
                                ui::Kind::Primary
                            } else {
                                ui::Kind::Secondary
                            })
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.apply(
                                    op_set_track_solo(&tid_solo, next_solo, seq_solo.as_deref()),
                                    cx,
                                );
                            })),
                    )
                    .child(
                        ui::button(SharedString::from(format!("mute-{tid}")), "Mute")
                            .small()
                            .kind(if track.muted {
                                ui::Kind::Danger
                            } else {
                                ui::Kind::Secondary
                            })
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.apply(
                                    op_set_track_muted(&tid_mute, next_muted, seq_mute.as_deref()),
                                    cx,
                                );
                            })),
                    ),
            );

        // Track FX chain
        let mut fx_row = div().flex().flex_wrap().items_center().gap(px(space::S4));
        fx_row = fx_row.child(ui::label("FX:", text::META_STRONG, theme::ink3()));
        for (idx, fx) in track.effects.iter().enumerate() {
            let tid_tog = tid.clone();
            let tid_rem = tid.clone();
            let seq_tog = seq_id.clone();
            let seq_rem = seq_id.clone();
            let next_en = !fx.enabled;
            let fx_name = fx.fx.clone();
            fx_row = fx_row.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(space::S2))
                    .rounded(px(radius::SMALL))
                    .bg(theme::well())
                    .border_1()
                    .border_color(theme::line())
                    .px(px(space::S4))
                    .py(px(space::S2))
                    .child(
                        ui::button(
                            SharedString::from(format!("tfx-tog-{tid}-{idx}")),
                            if fx.enabled {
                                fx_name
                            } else {
                                format!("{fx_name} (off)")
                            },
                        )
                        .small()
                        .ghost()
                        .on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                this.apply(
                                    op_toggle_track_fx(&tid_tog, idx, next_en, seq_tog.as_deref()),
                                    cx,
                                );
                            },
                        )),
                    )
                    .child(
                        ui::icon_button(
                            SharedString::from(format!("tfx-del-{tid}-{idx}")),
                            Icon::Close,
                        )
                        .tooltip("Remove effect")
                        .on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                this.apply(
                                    op_remove_track_fx(&tid_rem, idx, seq_rem.as_deref()),
                                    cx,
                                );
                            },
                        )),
                    ),
            );
        }
        for &(fx_id, label) in QUICK_TRACK_FX {
            let tid_add = tid.clone();
            let seq_add = seq_id.clone();
            fx_row = fx_row.child(
                ui::button(
                    SharedString::from(format!("tfx-add-{tid}-{label}")),
                    format!("+{label}"),
                )
                .small()
                .ghost()
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.apply(op_add_track_fx(&tid_add, fx_id, seq_add.as_deref()), cx);
                })),
            );
        }

        // Track Aux Sends
        let mut sends_row = div().flex().flex_wrap().items_center().gap(px(space::S4));
        sends_row = sends_row.child(ui::label("Sends:", text::META_STRONG, theme::ink3()));
        for send in &track.sends {
            let db = param_number(&send.level, -6.0);
            let pre = send.pre_fader;
            let to = send.to.clone();
            let (t1, t2, t3, t4) = (tid.clone(), tid.clone(), tid.clone(), tid.clone());
            let (b1, b2, b3, b4) = (to.clone(), to.clone(), to.clone(), to.clone());
            let (s1, s2, s3, s4) = (
                seq_id.clone(),
                seq_id.clone(),
                seq_id.clone(),
                seq_id.clone(),
            );
            sends_row = sends_row.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(space::S2))
                    .rounded(px(radius::SMALL))
                    .bg(theme::well())
                    .border_1()
                    .border_color(theme::line())
                    .px(px(space::S6))
                    .py(px(space::S2))
                    .child(ui::label(
                        format!("{to} {db:+.0}dB"),
                        text::MONO_SMALL,
                        theme::ink(),
                    ))
                    .child(
                        ui::button(SharedString::from(format!("tsnd-dn-{tid}-{to}")), "−3")
                            .small()
                            .ghost()
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.apply(
                                    op_set_track_send(&t1, &b1, db - 3.0, pre, s1.as_deref()),
                                    cx,
                                );
                            })),
                    )
                    .child(
                        ui::button(SharedString::from(format!("tsnd-up-{tid}-{to}")), "+3")
                            .small()
                            .ghost()
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.apply(
                                    op_set_track_send(&t2, &b2, db + 3.0, pre, s2.as_deref()),
                                    cx,
                                );
                            })),
                    )
                    .child(
                        ui::button(
                            SharedString::from(format!("tsnd-pre-{tid}-{to}")),
                            if pre { "Pre" } else { "Post" },
                        )
                        .small()
                        .ghost()
                        .on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                this.apply(
                                    op_set_track_send(&t3, &b3, db, !pre, s3.as_deref()),
                                    cx,
                                );
                            },
                        )),
                    )
                    .child(
                        ui::icon_button(
                            SharedString::from(format!("tsnd-del-{tid}-{to}")),
                            Icon::Close,
                        )
                        .tooltip("Remove send")
                        .on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                this.apply(op_remove_track_send(&t4, &b4, s4.as_deref()), cx);
                            },
                        )),
                    ),
            );
        }
        for bus_id in bus_ids {
            if track.sends.iter().any(|s| s.to == *bus_id) {
                continue;
            }
            let tid_add = tid.clone();
            let bid_add = bus_id.clone();
            let seq_add = seq_id.clone();
            sends_row = sends_row.child(
                ui::button(
                    SharedString::from(format!("tsnd-add-{tid}-{bus_id}")),
                    format!("+{bus_id}"),
                )
                .small()
                .ghost()
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.apply(
                        op_set_track_send(&tid_add, &bid_add, -6.0, false, seq_add.as_deref()),
                        cx,
                    );
                })),
            );
        }

        div()
            .rounded(px(radius::CARD))
            .bg(theme::card())
            .border_1()
            .border_color(theme::line())
            .p(px(space::S12))
            .flex()
            .flex_col()
            .gap(px(space::S8))
            .child(header)
            .child(fx_row)
            .child(sends_row)
            .into_any_element()
    }

    fn render_bus_card(
        &self,
        bus: &Bus,
        bus_ids: &[String],
        seq_id: Option<String>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let bid = bus.id.clone();
        let route = bus
            .to
            .as_deref()
            .map_or_else(|| "→ Master".to_owned(), |t| format!("→ Bus {t}"));

        let mut sends_row = div().flex().flex_wrap().items_center().gap(px(space::S4));
        sends_row = sends_row.child(ui::label("Aux Sends:", text::META_STRONG, theme::ink3()));
        for send in &bus.sends {
            let db = param_number(&send.level, -6.0);
            let pre = send.pre_fader;
            let to = send.to.clone();
            let (b1, b2, b3, b4) = (bid.clone(), bid.clone(), bid.clone(), bid.clone());
            let (t1, t2, t3, t4) = (to.clone(), to.clone(), to.clone(), to.clone());
            let (s1, s2, s3, s4) = (
                seq_id.clone(),
                seq_id.clone(),
                seq_id.clone(),
                seq_id.clone(),
            );
            sends_row = sends_row.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(space::S2))
                    .rounded(px(radius::SMALL))
                    .bg(theme::well())
                    .border_1()
                    .border_color(theme::line())
                    .px(px(space::S6))
                    .py(px(space::S2))
                    .child(ui::label(
                        format!("{to} {db:+.0}dB"),
                        text::MONO_SMALL,
                        theme::ink(),
                    ))
                    .child(
                        ui::button(SharedString::from(format!("bsnd-dn-{bid}-{to}")), "−3")
                            .small()
                            .ghost()
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.apply(
                                    op_set_bus_send(&b1, &t1, db - 3.0, pre, s1.as_deref()),
                                    cx,
                                );
                            })),
                    )
                    .child(
                        ui::button(SharedString::from(format!("bsnd-up-{bid}-{to}")), "+3")
                            .small()
                            .ghost()
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.apply(
                                    op_set_bus_send(&b2, &t2, db + 3.0, pre, s2.as_deref()),
                                    cx,
                                );
                            })),
                    )
                    .child(
                        ui::button(
                            SharedString::from(format!("bsnd-pre-{bid}-{to}")),
                            if pre { "Pre" } else { "Post" },
                        )
                        .small()
                        .ghost()
                        .on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                this.apply(op_set_bus_send(&b3, &t3, db, !pre, s3.as_deref()), cx);
                            },
                        )),
                    )
                    .child(
                        ui::icon_button(
                            SharedString::from(format!("bsnd-del-{bid}-{to}")),
                            Icon::Close,
                        )
                        .tooltip("Remove bus send")
                        .on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                this.apply(op_remove_bus_send(&b4, &t4, s4.as_deref()), cx);
                            },
                        )),
                    ),
            );
        }
        for target_bus in bus_ids {
            if *target_bus == bid || bus.sends.iter().any(|s| s.to == *target_bus) {
                continue;
            }
            let b_add = bid.clone();
            let t_add = target_bus.clone();
            let s_add = seq_id.clone();
            sends_row = sends_row.child(
                ui::button(
                    SharedString::from(format!("bsnd-add-{bid}-{target_bus}")),
                    format!("+{target_bus}"),
                )
                .small()
                .ghost()
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.apply(
                        op_set_bus_send(&b_add, &t_add, -6.0, false, s_add.as_deref()),
                        cx,
                    );
                })),
            );
        }

        div()
            .rounded(px(radius::CARD))
            .bg(theme::card())
            .border_1()
            .border_color(theme::line())
            .p(px(space::S12))
            .flex()
            .flex_col()
            .gap(px(space::S6))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(space::S8))
                            .child(ui::label(
                                format!("Bus {}", bus.id),
                                text::BODY_NAME,
                                theme::ink(),
                            ))
                            .child(ui::label(route, text::META, theme::ink3())),
                    )
                    .child(ui::label(
                        format!("{} FX", bus.effects.len()),
                        text::META,
                        theme::ink2(),
                    )),
            )
            .child(sends_row)
            .into_any_element()
    }

    fn render_geometry_spreadsheet(&self, cx: &mut Context<Self>) -> AnyElement {
        let session = self.session.read(cx);
        let sheets: Vec<(String, GeoSpreadsheet)> = session
            .geo_spreadsheets
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let playhead = session.state.position;

        let mut clip_bar = div().flex().flex_wrap().items_center().gap(px(space::S4));
        let active_clip_id = self
            .selected_clip
            .as_ref()
            .filter(|id| sheets.iter().any(|(k, _)| k == *id))
            .cloned()
            .or_else(|| sheets.first().map(|(k, _)| k.clone()));

        for (cid, _) in &sheets {
            let selected = active_clip_id.as_deref() == Some(cid.as_str());
            let cid_click = cid.clone();
            clip_bar = clip_bar.child(
                ui::button(SharedString::from(format!("geo-clip-{cid}")), cid.clone())
                    .small()
                    .kind(if selected {
                        ui::Kind::Primary
                    } else {
                        ui::Kind::Secondary
                    })
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.selected_clip = Some(cid_click.clone());
                        cx.notify();
                    })),
            );
        }
        clip_bar = clip_bar.child(
            ui::button("geo-refresh", format!("Refresh @ {playhead:.2}s"))
                .small()
                .ghost()
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.session
                        .update(cx, |s, _| s.refresh_geo_spreadsheet(None, 16));
                })),
        );

        let entity = cx.entity().clone();
        let class_switch = ui::segmented(
            "geo-attr-class",
            &[
                (GeoAttrClass::Detail, "Detail"),
                (GeoAttrClass::Primitive, "Primitive"),
                (GeoAttrClass::Point, "Point"),
                (GeoAttrClass::Vertex, "Vertex"),
            ],
            self.attr_class,
            move |next, _, cx| {
                entity.update(cx, |this, cx| {
                    this.attr_class = next;
                    cx.notify();
                });
            },
        );

        let body = if let Some((_, sheet)) = active_clip_id
            .as_deref()
            .and_then(|id| sheets.iter().find(|(k, _)| k == id))
        {
            let rows = spreadsheet_rows(sheet, self.attr_class);
            let manifold_color = if sheet.manifold.watertight {
                theme::pos()
            } else if sheet.manifold.non_manifold_edges > 0 {
                theme::neg()
            } else {
                theme::warn()
            };
            let hash_short: String = sheet.content_hash.chars().take(12).collect();

            let summary = div()
                .rounded(px(radius::CARD))
                .bg(theme::card())
                .border_1()
                .border_color(theme::line())
                .p(px(space::S12))
                .flex()
                .flex_col()
                .gap(px(space::S6))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(ui::label(
                            format!(
                                "{} pts · {} verts · {} prims ({} poly / {} curve)",
                                sheet.point_count,
                                sheet.vertex_count,
                                sheet.prim_count,
                                sheet.polygon_count,
                                sheet.polyline_count
                            ),
                            text::TIMECODE,
                            theme::ink(),
                        ))
                        .child(ui::chip(manifold_badge(sheet), manifold_color)),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(ui::label(
                            format!("Bounds: {}", bounds_label(sheet)),
                            text::MONO_SMALL,
                            theme::ink2(),
                        ))
                        .child(ui::label(
                            format!("Hash: {hash_short}"),
                            text::MONO_SMALL,
                            theme::ink3(),
                        )),
                );

            let mut table = div()
                .rounded(px(radius::CARD))
                .bg(theme::well())
                .border_1()
                .border_color(theme::line())
                .flex()
                .flex_col()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(space::S8))
                        .px(px(space::S12))
                        .py(px(space::S6))
                        .border_b_1()
                        .border_color(theme::line())
                        .child(div().w(px(140.0)).child(ui::label(
                            "ATTRIBUTE",
                            text::META_STRONG,
                            theme::ink3(),
                        )))
                        .child(div().w(px(90.0)).child(ui::label(
                            "TYPE",
                            text::META_STRONG,
                            theme::ink3(),
                        )))
                        .child(div().w(px(64.0)).child(ui::label(
                            "COUNT",
                            text::META_STRONG,
                            theme::ink3(),
                        )))
                        .child(div().flex_1().child(ui::label(
                            "SAMPLE",
                            text::META_STRONG,
                            theme::ink3(),
                        ))),
                );

            if rows.is_empty() {
                table = table.child(div().p(px(space::S12)).child(ui::label(
                    format!("No {} attributes on this clip.", self.attr_class.label()),
                    text::META,
                    theme::ink3(),
                )));
            } else {
                for row in rows {
                    table = table.child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(space::S8))
                            .px(px(space::S12))
                            .py(px(space::S6))
                            .border_b_1()
                            .border_color(theme::line())
                            .child(div().w(px(140.0)).child(ui::label(
                                row.name,
                                text::TIMECODE_STRONG,
                                theme::ink(),
                            )))
                            .child(div().w(px(90.0)).child(ui::label(
                                row.kind,
                                text::MONO_SMALL,
                                theme::accent_ink(),
                            )))
                            .child(div().w(px(64.0)).child(ui::label(
                                row.count.to_string(),
                                text::MONO_SMALL,
                                theme::ink2(),
                            )))
                            .child(div().flex_1().overflow_hidden().child(ui::label(
                                row.preview,
                                text::MONO_SMALL,
                                theme::ink2(),
                            ))),
                    );
                }
            }

            div()
                .flex()
                .flex_col()
                .gap(px(space::S12))
                .child(summary)
                .child(class_switch)
                .child(table)
                .into_any_element()
        } else {
            div()
                .rounded(px(radius::CARD))
                .bg(theme::card())
                .border_1()
                .border_color(theme::line())
                .p(px(space::S16))
                .child(ui::label(
                    "No procedural `gen=mesh@1` clips active in this sequence.",
                    text::BODY,
                    theme::ink3(),
                ))
                .into_any_element()
        };

        div()
            .id("inspector-geo-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(space::S12))
            .p(px(space::S16))
            .child(clip_bar)
            .child(body)
            .into_any_element()
    }
}

impl Focusable for InspectorView {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for InspectorView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let entity = cx.entity().clone();
        let tabs = ui::segmented(
            "inspector-tabs",
            &[
                (InspectorTab::AudioTiming, "Audio & Timing"),
                (InspectorTab::Geometry, "Geometry Spreadsheet"),
            ],
            self.tab,
            move |next, _, cx| {
                entity.update(cx, |this, cx| this.show_tab(next, cx));
            },
        );
        let content = match self.tab {
            InspectorTab::AudioTiming => self.render_audio_timing(cx),
            InspectorTab::Geometry => self.render_geometry_spreadsheet(cx),
        };
        div()
            .key_context(INSPECTOR)
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|_, _: &CloseInspector, _, cx| cx.emit(DismissEvent)))
            .on_mouse_down_out(cx.listener(|_, _, _, cx| {
                cx.stop_propagation();
                cx.emit(DismissEvent);
            }))
            .size_full()
            .bg(theme::chrome())
            .flex()
            .flex_col()
            .child(
                div()
                    .flex_none()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(space::S12))
                    .px(px(space::S16))
                    .py(px(space::S12))
                    .border_b_1()
                    .border_color(theme::line())
                    .child(ui::label("Inspector", text::TITLE, theme::ink()))
                    .child(tabs)
                    .child(
                        ui::icon_button("inspector-close", Icon::Close)
                            .tooltip("Close Inspector")
                            .key("Esc")
                            .on_click(cx.listener(|_, _: &ClickEvent, _, cx| {
                                cx.emit(DismissEvent);
                            })),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .child(content)
                    .with_animation(
                        ("inspector-tab", self.tab_switch),
                        motion::animation(scene::APPEAR),
                        |body, t| body.opacity(t),
                    ),
            )
    }
}
