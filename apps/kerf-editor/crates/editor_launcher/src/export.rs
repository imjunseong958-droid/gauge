//! Export: the toolbar's split button and its popover. The button's main part
//! renders the chosen quality in one press (Master or Draft into deliveries/);
//! the chevron opens the popover to switch quality, render a preview or
//! master, export SRT/VTT captions, and monitor/cancel/reveal jobs in the
//! render queue. Esc or clicking outside dismisses it.

use editor_session::commands::RunCommand;
use editor_session::session::Session;
use editor_state::delivery::{export_of, export_request, shown_folder, Quality};
use editor_state::model::{RenderJob, RenderJobShow, RenderQuality, RenderStatus};
use editor_state::store::Change;
use editor_ui::icons::Icon;
use editor_ui::theme::{self, height, radius, text};
use editor_ui::ui;
use gpui::{
    actions, div, prelude::*, px, App, Context, ElementId, Entity, EventEmitter, FocusHandle,
    FontWeight, KeyBinding, Rgba, SharedString, Subscription, Window,
};
use kerf_bridge::{CaptionsRequest, Command};
use serde_json::Value;
use std::path::Path;

actions!(export, [Close, ExportChosen]);

/// The key context the popover answers in.
const CONTEXT: &str = "ExportPopover";
/// The popover's width, and the most its queue takes before it scrolls.
pub const WIDTH: f32 = 340.0;
const QUEUE_MOST: f32 = 280.0;
/// The widest a row's aside (what it makes, or why it cannot) is before it is cut.
const ASIDE_MOST: f32 = 200.0;

/// What Export's menu says beside its title: where one press of the
/// toolbar's Export puts `quality` in `project` ("Into deliveries/").
pub fn export_into(quality: Quality, project: Option<&Path>) -> Option<String> {
    let command = export_request(project, quality.wire());
    export_of(&command)
        .and_then(|request| request.output.as_deref())
        .filter(|folder| !folder.is_empty())
        .map(|folder| format!("Into {}", shown_folder(folder)))
}

/// Renders the project's master into deliveries/ ([`export_request`]),
/// leaving "Export started (Master)" in Activity.
pub fn render_master(session: &mut Session) -> bool {
    let command = export_request(session.project.as_deref(), Quality::Master.wire());
    let sent = session.send(command);
    if sent {
        session.activity.push("export", "Export started (Master)");
    }
    sent
}

/// What the toolbar's Export says when the pointer rests on it: what one
/// press renders, and why it cannot now ("Export master · Kerf is offline").
pub fn export_tip(quality: Quality, reason: Option<&str>) -> String {
    match reason.filter(|reason| !reason.trim().is_empty()) {
        Some(reason) => format!("{} · {reason}", quality.action()),
        None => quality.action().to_owned(),
    }
}

pub enum ExportEvent {
    Dismiss,
}

pub struct ExportView {
    session: Entity<Session>,
    focus_handle: FocusHandle,
    /// What had the keys before the popover took them, to give them back.
    previous_focus: Option<FocusHandle>,
    _subscriptions: Vec<Subscription>,
}

impl EventEmitter<ExportEvent> for ExportView {}

impl ExportView {
    pub fn new(session: Entity<Session>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        bind_close(cx);
        let subscriptions = vec![cx.subscribe(&session, |_, _, change: &Change, cx| {
            if matches!(change, Change::Renders | Change::Connection) {
                cx.notify();
            }
        })];
        let focus_handle = cx.focus_handle();
        let previous_focus = window.focused(cx);
        window.focus(&focus_handle, cx);
        Self {
            session,
            focus_handle,
            previous_focus,
            _subscriptions: subscriptions,
        }
    }

    fn dismiss(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(previous) = self.previous_focus.take() {
            window.focus(&previous, cx);
        }
        cx.emit(ExportEvent::Dismiss);
    }

    fn command(&mut self, action: &RunCommand, window: &mut Window, cx: &mut Context<Self>) {
        if action.id.as_ref() == "file.export" {
            self.dismiss(window, cx);
        }
        cx.propagate();
    }

    fn export_chosen(&mut self, _: &ExportChosen, window: &mut Window, cx: &mut Context<Self>) {
        self.dismiss(window, cx);
        cx.propagate();
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a distinct part of the row"
    )]
    fn row(
        &self,
        id: impl Into<ElementId>,
        words: &'static str,
        aside: SharedString,
        checked: Option<bool>,
        able: bool,
        press: impl Fn(&mut Self, &mut Window, &mut Context<Self>) + 'static,
        cx: &Context<Self>,
    ) -> impl IntoElement {
        div()
            .id(id.into())
            .mx(px(theme::space::S6))
            .px(px(theme::space::S8))
            .h(px(height::H32))
            .flex()
            .items_center()
            .gap(px(theme::space::S8))
            .rounded(px(radius::CONTROL))
            .when_some(checked, |row, checked| {
                row.child(if checked {
                    Icon::Check.view(14.0, theme::ink()).into_any_element()
                } else {
                    div().size(px(14.0)).flex_none().into_any_element()
                })
            })
            .child(
                ui::line(
                    words,
                    text::MENU_ITEM,
                    if able { theme::ink() } else { theme::dis() },
                )
                .flex_1(),
            )
            .child(
                ui::line(aside, text::META, theme::ink3())
                    .flex_none()
                    .max_w(px(ASIDE_MOST)),
            )
            .when(able, |row| {
                row.cursor_pointer()
                    .hover(|style| style.bg(theme::popup_hover()))
                    .on_click(cx.listener(move |this, _, window, cx| press(this, window, cx)))
            })
    }

    fn qualities(&self, cx: &Context<Self>) -> Vec<gpui::AnyElement> {
        let chosen = self.session.read(cx).export_quality;
        Quality::ALL
            .into_iter()
            .enumerate()
            .map(|(index, quality)| {
                self.row(
                    ElementId::named_usize("export-quality", index),
                    quality.name(),
                    quality.makes().into(),
                    Some(quality == chosen),
                    true,
                    move |this, window, cx| {
                        this.session.update(cx, |session, cx| {
                            session.export_quality = quality;
                            cx.notify();
                        });
                        this.dismiss(window, cx);
                    },
                    cx,
                )
                .into_any_element()
            })
            .collect()
    }

    fn captions(&self, enabled: bool, cx: &Context<Self>) -> impl IntoElement + use<> {
        let format = |id: &'static str, label: &'static str, format: &'static str| {
            ui::button(id, label)
                .small()
                .disabled(!enabled)
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.session.update(cx, |session, _| {
                        session.send(Command::ExportCaptions(CaptionsRequest {
                            format: format.to_owned(),
                            ..CaptionsRequest::default()
                        }));
                    });
                }))
        };
        div()
            .mx(px(theme::space::S6))
            .px(px(theme::space::S8))
            .h(px(height::H32))
            .flex()
            .items_center()
            .gap(px(theme::space::S6))
            .child(
                ui::line(
                    "Captions",
                    text::MENU_ITEM,
                    if enabled { theme::ink() } else { theme::dis() },
                )
                .flex_1(),
            )
            .child(format("export-srt", "SRT", "srt"))
            .child(format("export-vtt", "VTT", "vtt"))
    }

    fn job(&self, index: usize, job: &RenderJob, cx: &Context<Self>) -> impl IntoElement + use<> {
        let (said, color) = job_status(job);
        let running = job.status == RenderStatus::Running;
        let file = Path::new(job.output_path.as_deref().unwrap_or_default())
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let action = if job.is_active() {
            let id = job.job_id.clone();
            Some(
                ui::button(ElementId::named_usize("export-cancel", index), "Cancel")
                    .small()
                    .ghost()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.session
                            .update(cx, |session, _| session.cancel_export(&id));
                    }))
                    .into_any_element(),
            )
        } else if job.status == RenderStatus::Completed
            && job
                .output_path
                .as_deref()
                .is_some_and(|path| !path.is_empty())
        {
            let path = job.output_path.clone().unwrap_or_default();
            Some(
                ui::button(
                    ElementId::named_usize("export-reveal", index),
                    "Show in Folder",
                )
                .small()
                .ghost()
                .on_click(move |_, _, cx| cx.reveal_path(Path::new(&path)))
                .into_any_element(),
            )
        } else {
            None
        };
        div()
            .px(px(theme::space::S16 - 2.0))
            .py(px(theme::space::S8))
            .flex()
            .flex_col()
            .gap(px(theme::space::S4))
            .when(index > 0, |row| {
                row.border_t_1().border_color(theme::line())
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(theme::space::S8))
                    .child(
                        ui::line(job_name(job), text::BODY, theme::ink())
                            .flex_1()
                            .min_w_0(),
                    )
                    .child(ui::line(said, text::META, color).flex_none()),
            )
            .when(running, |row| {
                row.child(ui::progress(job.progress, theme::activity::gpu()))
            })
            .when_some(
                job.error
                    .clone()
                    .filter(|_| job.status == RenderStatus::Failed),
                |row, error| row.child(ui::label(error, text::META, theme::neg())),
            )
            .when(!file.is_empty() || action.is_some(), |row| {
                row.child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(theme::space::S8))
                        .min_h(px(height::H24))
                        .child(
                            ui::line(file, text::MONO_SMALL, theme::ink3())
                                .flex_1()
                                .min_w_0(),
                        )
                        .children(action),
                )
            })
    }
}

impl Render for ExportView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let states = self.session.read(cx).command_states();
        let reason = |id: &str| unavailable(&states, id);
        let preview_reason = reason("sequence.renderPreview");
        let master_reason = reason("export.master");
        let session = self.session.read(cx);
        let enabled = session.state.connection == editor_state::store::Connection::Connected;
        let jobs: Vec<RenderJob> = session.state.renders.iter().rev().cloned().collect();
        let active = jobs.iter().filter(|job| job.is_active()).count();
        let project = session.project.clone();
        let into = export_into(session.export_quality, project.as_deref());
        let qualities = self.qualities(cx);
        div()
            .key_context(CONTEXT)
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|this, _: &Close, window, cx| this.dismiss(window, cx)))
            .on_action(cx.listener(Self::command))
            .on_action(cx.listener(Self::export_chosen))
            .on_mouse_down_out(cx.listener(|this, _, window, cx| {
                cx.stop_propagation();
                this.dismiss(window, cx);
            }))
            .occlude()
            .w(px(WIDTH))
            .flex()
            .flex_col()
            .py(px(theme::space::S6))
            .rounded(px(radius::CARD))
            .bg(theme::popup())
            .border_1()
            .border_color(theme::line2())
            .shadow_lg()
            .font(theme::ui_font(FontWeight::NORMAL))
            .text_color(theme::ink())
            .child(
                div()
                    .px(px(theme::space::S16 - 2.0))
                    .h(px(height::H28))
                    .flex()
                    .items_center()
                    .gap(px(theme::space::S8))
                    .child(ui::label("Export", text::TITLE, theme::ink()).flex_1())
                    .children(into.map(|into| {
                        ui::line(into, text::META, theme::ink3())
                            .flex_none()
                            .max_w(px(ASIDE_MOST))
                    })),
            )
            .children(qualities)
            .child(
                self.row(
                    "export-render-preview",
                    "Render preview",
                    preview_reason
                        .clone()
                        .unwrap_or_else(|| "Draft from proxies".into()),
                    Some(false),
                    preview_reason.is_none(),
                    |this, window, cx| {
                        window.dispatch_action(
                            Box::new(RunCommand::new("sequence.renderPreview")),
                            cx,
                        );
                        this.dismiss(window, cx);
                    },
                    cx,
                ),
            )
            .child(div().my(px(theme::space::S6)).child(ui::hairline(true)))
            .child(
                self.row(
                    "export-render-master",
                    "Render master",
                    master_reason
                        .clone()
                        .unwrap_or_else(|| Quality::Master.makes().into()),
                    None,
                    master_reason.is_none(),
                    |this, _, cx| {
                        this.session.update(cx, |session, cx| {
                            render_master(session);
                            cx.notify();
                        });
                    },
                    cx,
                ),
            )
            .child(self.captions(enabled, cx))
            .child(div().my(px(theme::space::S6)).child(ui::hairline(true)))
            .child(
                div()
                    .px(px(theme::space::S16 - 2.0))
                    .h(px(height::H24))
                    .flex()
                    .items_center()
                    .child(ui::label("Queue", text::META_STRONG, theme::ink3()).flex_1())
                    .when(active > 0, |head| {
                        head.child(ui::label(
                            if active == 1 {
                                "1 to go".to_owned()
                            } else {
                                format!("{active} to go")
                            },
                            text::META,
                            theme::activity::gpu(),
                        ))
                    }),
            )
            .when(jobs.is_empty(), |popover| {
                popover.child(
                    ui::label("Nothing rendered yet", text::CONTROL, theme::ink3())
                        .px(px(theme::space::S16 - 2.0))
                        .py(px(theme::space::S6)),
                )
            })
            .when(!jobs.is_empty(), |popover| {
                popover.child(
                    div()
                        .id("export-queue")
                        .max_h(px(QUEUE_MOST))
                        .overflow_y_scroll()
                        .flex()
                        .flex_col()
                        .children(
                            jobs.iter()
                                .enumerate()
                                .map(|(index, job)| self.job(index, job, cx)),
                        ),
                )
            })
    }
}

fn unavailable(states: &Value, id: &str) -> Option<SharedString> {
    states
        .get(id)
        .and_then(Value::as_str)
        .map(|reason| SharedString::from(reason.to_owned()))
}

fn job_name(job: &RenderJob) -> SharedString {
    if !job.name.trim().is_empty() {
        return job.name.clone().into();
    }
    match &job.quality {
        Some(RenderQuality::Master) => "Master",
        Some(RenderQuality::Review) => "Review copy",
        Some(RenderQuality::Full) => "Full render",
        Some(RenderQuality::Preview) => "Preview",
        _ => "Render",
    }
    .into()
}

fn job_status(job: &RenderJob) -> (SharedString, Rgba) {
    match &job.status {
        RenderStatus::Queued => ("Waiting".into(), theme::ink2()),
        RenderStatus::Running => (
            format!("Rendering {:.0}%", job.progress.clamp(0.0, 1.0) * 100.0).into(),
            theme::activity::gpu(),
        ),
        RenderStatus::Completed => ("Done".into(), theme::pos()),
        RenderStatus::Failed => ("Failed".into(), theme::neg()),
        RenderStatus::Cancelled => ("Cancelled".into(), theme::ink3()),
        other @ RenderStatus::Other(_) => (other.as_str().to_owned().into(), theme::ink3()),
    }
}

/// Esc puts the popover away, before the window's own Esc has it.
pub fn bind_close(cx: &mut App) {
    if !crate::settings::escape_bound(cx, &Close) {
        cx.bind_keys([KeyBinding::new("escape", Close, Some(CONTEXT))]);
    }
}
