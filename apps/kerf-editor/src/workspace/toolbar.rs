//! The toolbar over the room: All work at its start, the open
//! conversation's title in its middle, and at its end what renders and ⋯,
//! the app's menu. Undo, Redo, the inspector and the picture have their
//! keys, the app's menu and the palette, and no button here; a file to
//! take away is Kerf's to make, asked for in the conversation. Its own Tab
//! stops ([`toolbar_stop`]) and its tips.

use super::Workspace;
use editor_state::model::{RenderJobShow, RenderQuality, RenderStatus};
use editor_ui::icons::Icon;
use editor_ui::theme::{self, layout, text};
use editor_ui::ui::{self, icon_button};
use gpui::{
    canvas, div, prelude::*, px, ClickEvent, Context, FocusHandle, MouseDownEvent, Stateful, Window,
};

impl Workspace {
    /// The toolbar over the room: All work; the title, in the middle;
    /// what renders, and ⋯.
    pub(super) fn toolbar(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let session = self.session.read(cx);
        // What renders, queued exports too ("Draft export · 42%").
        let rendering = running_words(&session.state.renders, &session.state.preview);
        let app_menu_open = self.app_menu.is_some();
        // On macOS the window buttons' room comes first.
        let lead = editor_ui::chrome::title_bar_lead(window);
        // The title's start, for what opens under it.
        let title_at = self.title_at.clone();
        // Its two sides share what the title leaves, so the title stands
        // in the toolbar's middle; their empty stretches, on macOS where
        // the toolbar is the title bar, move the window and zoom it.
        let side = || {
            div()
                .flex_1()
                .flex_basis(px(0.0))
                .min_w_0()
                .h_full()
                .flex()
                .items_center()
        };
        div()
            .h(px(layout::TOOLBAR))
            .flex_none()
            .flex()
            .items_center()
            .gap(px(theme::space::S8))
            .pl(px(lead))
            .pr(px(theme::space::S8))
            .child(side().child(self.all_work_button(window, cx)).child(
                editor_ui::chrome::title_bar_stretch(div().flex_1().h_full()),
            ))
            .when(self.title_shows(cx), |bar| {
                bar.child(
                    div()
                        .relative()
                        .flex_none()
                        .max_w(gpui::relative(0.5))
                        .min_w_0()
                        .child(self.title_row(window, cx))
                        .child(
                            canvas(
                                move |placed, _, _| title_at.set(f32::from(placed.origin.x)),
                                |_, _, _, _| {},
                            )
                            .absolute()
                            .size_full(),
                        ),
                )
            })
            .child(
                side()
                    .gap(px(theme::space::S4))
                    .child(editor_ui::chrome::title_bar_stretch(
                        div().flex_1().h_full(),
                    ))
                    .when_some(rendering, |bar, rendering| {
                        bar.child(
                            ui::chip(rendering, theme::activity::gpu())
                                .child(ui::dot(theme::activity::gpu(), 6.0)),
                        )
                    })
                    .child(
                        ui::capture_trigger(
                            "toolbar-app-menu",
                            cx.listener(|this, _: &MouseDownEvent, window, cx| {
                                this.toggle_app_menu(false, window, cx)
                            }),
                        )
                        .child(
                            // Its menu says all the tooltip would, so the
                            // tooltip waits while it is open.
                            icon_button("toolbar-app-menu-button", Icon::More)
                                .when(!app_menu_open, |button| button.tooltip("Settings and more"))
                                .on(app_menu_open)
                                // From the keys (the press is the trigger's).
                                .on_click(cx.listener(|this, event: &ClickEvent, window, cx| {
                                    if event.is_keyboard() {
                                        this.toggle_app_menu(true, window, cx);
                                    }
                                })),
                        ),
                    ),
            )
    }

    /// All work, at the toolbar's start: pressed, the sheet with every
    /// conversation comes over the window.
    fn all_work_button(&self, window: &Window, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let button = bar_button(
            "all-work",
            &self.all_work_focus,
            Icon::Grid,
            "All work",
            self.sidebar_open,
            window,
        )
        .on_click(cx.listener(|this, _, window, cx| this.set_sidebar(true, window, cx)));
        ui::tipped(
            "all-work-tip",
            ui::Tip::new("Every conversation and folder").maybe_key(self.shown_key("view.sidebar")),
            button,
        )
    }

    /// Whether the toolbar names the conversation: one is open or being
    /// renamed, Kerf works on a first request, or something stands in the
    /// way and is said beside the title. A new conversation's room has no
    /// title over it.
    fn title_shows(&self, cx: &Context<Self>) -> bool {
        let session = self.session.read(cx);
        session.conversation.is_some()
            || session.state.work.busy()
            || self.renaming_title.is_some()
            || self.title_menu.is_some()
            || self.activity_open
            || self.standing_problem(session, cx).is_some()
    }
}

/// One of the toolbar's own buttons, an icon and its name: All work. Held
/// (`on`) while what it opens is open.
fn bar_button(
    id: &'static str,
    focus: &FocusHandle,
    icon: Icon,
    name: &'static str,
    on: bool,
    window: &Window,
) -> Stateful<gpui::Div> {
    toolbar_stop(div().id(id), focus, theme::radius::CONTROL, true, window)
        .flex()
        .flex_none()
        .items_center()
        .gap(px(theme::space::S8))
        .h(px(theme::height::H32))
        .px(px(10.0))
        .rounded(px(theme::radius::CONTROL))
        .cursor_pointer()
        .when(on, |button| button.bg(theme::on()))
        .hover(|button| button.bg(theme::raised()))
        .child(icon.view(16.0, theme::ink2()))
        .child(ui::line(name, text::SIDE_NOTE, theme::ink2()))
}

/// What the toolbar says renders: the newest export in the queue, a running one
/// before a queued one ("Draft export · 42%", "Master export · 0%" while it
/// waits, or the job's name), else the preview rendering ("Rendering preview ·
/// 42%"). None when nothing does.
pub fn running_words(
    jobs: &[editor_state::model::RenderJob],
    preview: &editor_state::store::Preview,
) -> Option<String> {
    let percent = |fraction: f64| (fraction.clamp(0.0, 1.0) * 100.0).floor() as i64;
    let latest = jobs
        .iter()
        .enumerate()
        .filter(|(_, job)| job.is_active())
        .max_by_key(|(at, job)| (job.status == RenderStatus::Running, *at))
        .map(|(_, job)| job);
    if let Some(job) = latest {
        let quality = job.quality.as_ref();
        let label = if matches!(
            quality,
            Some(RenderQuality::Review | RenderQuality::Preview)
        ) {
            "Draft export".to_owned()
        } else if quality == Some(&RenderQuality::Master) && job.name.is_empty() {
            "Master export".to_owned()
        } else if !job.name.is_empty() {
            job.name.clone()
        } else {
            "Export".to_owned()
        };
        return Some(format!("{label} · {}%", percent(job.progress)));
    }
    preview.rendering().then(|| {
        format!(
            "Rendering preview · {}%",
            percent(preview.progress.unwrap_or(0.0))
        )
    })
}

/// `element`, a Tab stop of the toolbar's own (not a kit control): its
/// keys tracked by `focus`, the kit's ring just inside its edge (`corner`
/// round) while it has them, and the pointer's press leaving them where
/// they were. Not a stop while it cannot be pressed (`able` false).
pub(super) fn toolbar_stop(
    element: Stateful<gpui::Div>,
    focus: &FocusHandle,
    corner: f32,
    able: bool,
    window: &Window,
) -> Stateful<gpui::Div> {
    if !able {
        return element;
    }
    element
        .relative()
        .track_focus(focus)
        .key_context(ui::CONTROL)
        .capture_any_mouse_down(|_, window, _| window.prevent_default())
        .on_action(|_: &ui::FocusNext, window, cx| ui::tab_to(true, window, cx))
        .on_action(|_: &ui::FocusPrevious, window, cx| ui::tab_to(false, window, cx))
        .when(focus.is_focused(window), |element| {
            element.child(ui::ring(corner))
        })
}
