//! What one goes into over the window, which dims: Settings, the palette, a
//! dialog; one at a time, placed by [`ui::modal_bounds`] when it has a size
//! of its own, its body rising into place. And the question that opens there:
//! deleting a conversation.

use super::asked::Confirm;
use super::inspector::{self, InspectorView};
use super::Workspace;
use editor_launcher::settings::{Page, SettingsEvent, SettingsView};
use editor_state::model::SummaryShow;
use editor_ui::motion;
use editor_ui::theme::{self, layout, motion as scene};
use editor_ui::ui;
use gpui::{
    div, prelude::*, px, size, AnimationExt, AnyElement, AnyView, App, Context, DismissEvent,
    Entity, EventEmitter, Focusable, MouseButton, Pixels, Window,
};

impl Workspace {
    /// Whether the unified Audio/Timing & Geometry Spreadsheet Inspector modal is currently open.
    pub fn inspector_open(&self) -> bool {
        self.modal
            .as_ref()
            .is_some_and(|(view, _)| view.clone().downcast::<InspectorView>().is_ok())
    }

    /// Toggle the unified Inspector modal over the window (Audio & Timing + Geometry Spreadsheet).
    pub fn toggle_inspector(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some((view, _)) = self.modal.as_ref()
            && view.clone().downcast::<InspectorView>().is_ok()
        {
            let id = view.entity_id();
            self.close_modal_of(id, window, cx);
            return;
        }
        let session = self.session.clone();
        let inspector = cx.new(|cx| InspectorView::new(session, cx));
        self.open_modal(inspector, window, cx);
    }

    /// Opens Settings over the window, on `page` (None: where Settings
    /// opens by itself, Chat). Open already, it goes to `page`; anything
    /// else open over the window gives way to it.
    pub fn show_settings(
        &mut self,
        page: Option<Page>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let open = self
            .modal
            .as_ref()
            .and_then(|(view, _)| view.clone().downcast::<SettingsView>().ok());
        if let Some(settings) = open {
            if let Some(page) = page {
                settings.update(cx, |settings, cx| settings.show_page(page, cx));
            }
            return;
        }
        let session = self.session.clone();
        let settings = cx.new(|cx| match page {
            Some(page) => SettingsView::new_at(session, page, window, cx),
            None => SettingsView::new(session, window, cx),
        });
        cx.subscribe_in(
            &settings,
            window,
            |this, settings, event: &SettingsEvent, window, cx| match event {
                SettingsEvent::Dismiss => this.close_modal_of(settings.entity_id(), window, cx),
            },
        )
        .detach();
        window.focus(&settings.focus_handle(cx), cx);
        self.put_modal(settings.into(), window, cx);
    }

    /// Goes into `view` over the window: the window dims at once and the
    /// view rises into its middle. It gives the window back by emitting
    /// [`DismissEvent`]. One is open at a time.
    pub fn open_modal<V>(&mut self, view: Entity<V>, window: &mut Window, cx: &mut Context<Self>)
    where
        V: Render + Focusable + EventEmitter<DismissEvent>,
    {
        cx.subscribe_in(&view, window, |this, view, _: &DismissEvent, window, cx| {
            this.close_modal_of(view.entity_id(), window, cx)
        })
        .detach();
        window.focus(&view.focus_handle(cx), cx);
        self.put_modal(view.into(), window, cx);
    }

    fn put_modal(&mut self, view: AnyView, window: &mut Window, cx: &mut Context<Self>) {
        self.close_menus(window, cx);
        self.modals_opened += 1;
        self.modal = Some((view, self.modals_opened));
        cx.notify();
    }

    /// Gives the window back from `view`, if it is what is open over the
    /// window still: one another has taken the place of (Settings opened
    /// from the palette) has nothing to give back.
    fn close_modal_of(
        &mut self,
        view: gpui::EntityId,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self
            .modal
            .as_ref()
            .is_some_and(|(open, _)| open.entity_id() == view)
        {
            self.modal = None;
            // What it held goes with it: the keys settle afresh. Settings
            // may have chosen another keymap, which the toolbar's tips
            // name from now on.
            self.refresh_keys(cx);
            window.focus(&self.focus_handle, cx);
            self.settle_focus(window, cx);
            cx.notify();
        }
    }

    /// Asks, over the window, before deleting conversation `id`; not while
    /// Kerf works in it.
    pub(super) fn confirm_delete(
        &mut self,
        id: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.modal.is_some() || self.conversation_working(&id, cx) {
            return;
        }
        let Some(title) = self
            .session
            .read(cx)
            .state
            .conversations
            .iter()
            .find(|conversation| conversation.id == id)
            .map(|conversation| conversation.label().to_owned())
        else {
            return;
        };
        // The only conversation of a chat's own folder takes the folder
        // with it, where there is a Trash for it to go to (the place of a
        // chat that made nothing is simply removed); any other leaves its
        // project as it is.
        let chat = {
            let session = self.session.read(cx);
            let alone = session.state.conversations.len() == 1;
            let project = session.project.clone();
            project
                .filter(|_| alone)
                .zip(editor_state::folders::chats_home())
                .and_then(|(project, home)| editor_state::folders::chat_of(&home, &project))
                .filter(|chat| chat.waits || editor_ui::chrome::HAS_TRASH)
        };
        let words = super::projects::delete_words(chat.as_ref());
        let session = self.session.clone();
        let this = cx.weak_entity();
        let confirm = cx.new(|cx| {
            Confirm::new(
                cx,
                format!("Delete “{title}”?"),
                Some(words.as_str()),
                "Delete",
                true,
                false,
                move |window, cx| match chat.clone() {
                    Some(chat) => {
                        let _ = this.update(cx, |this, cx| this.delete_chat(chat, window, cx));
                    }
                    None => session.update(cx, |session, _| session.delete_conversation(&id)),
                },
            )
        });
        self.open_modal(confirm, window, cx);
    }

    /// Asks, over the window, before deleting the chat whose folder is
    /// `folder` (one this window is not on), with that folder.
    pub(super) fn confirm_delete_chat(
        &mut self,
        folder: std::path::PathBuf,
        title: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.modal.is_some() {
            return;
        }
        let Some(chat) = editor_state::folders::chats_home()
            .and_then(|home| editor_state::folders::chat_of(&home, &folder))
        else {
            return;
        };
        let words = super::projects::delete_words(Some(&chat));
        let sidebar = self.sidebar.downgrade();
        let this = cx.weak_entity();
        let confirm = cx.new(|cx| {
            Confirm::new(
                cx,
                format!("Delete “{title}”?"),
                Some(words.as_str()),
                "Delete",
                true,
                false,
                move |window, cx| {
                    let chat = chat.clone();
                    let sidebar = sidebar.clone();
                    let _ = this.update(cx, |this, cx| this.forget_recent(&chat.folder, cx));
                    let taken =
                        cx.background_spawn(async move { super::projects::take_chat_away(&chat) });
                    window
                        .spawn(cx, async move |cx| {
                            if let Err(error) = taken.await {
                                log::error!("a chat was not taken away: {error}");
                            }
                            let _ = sidebar.update(cx, |sidebar, cx| sidebar.read_again(cx));
                        })
                        .detach();
                },
            )
        });
        self.open_modal(confirm, window, cx);
    }

    /// What is open over the window, on the dim. A panel of a known size
    /// (Settings) is placed by [`ui::modal_bounds`]: at most that size, else
    /// the window less `MODAL_MARGIN` all round, with `MODAL_ABOVE` of the
    /// height to spare above it. Any other keeps its own size, held to the
    /// same room and sat as high.
    pub(super) fn modal(&self, window: &Window, cx: &mut Context<Self>) -> Option<AnyElement> {
        let (view, opened) = self.modal.as_ref()?;
        let key = *opened;
        let viewport = window.viewport_size();
        let most = modal_most(view, cx);
        let margin = layout::MODAL_MARGIN * 2.0;
        let panel = div()
            .relative()
            .rounded(px(theme::radius::PANEL))
            .overflow_hidden()
            .border_1()
            .border_color(theme::line2())
            .shadow_2xl()
            .child(view.clone());
        let panel = match most {
            Some(most) => {
                let placed = ui::modal_bounds(most, viewport);
                div()
                    .absolute()
                    .left(placed.origin.x)
                    .top(placed.origin.y)
                    .w(placed.size.width)
                    .h(placed.size.height)
                    .child(panel.size_full())
            }
            None => div()
                .absolute()
                .inset_0()
                .flex()
                .flex_col()
                .items_center()
                // MODAL_ABOVE of the height to spare above it, the rest below.
                .child(spacer(layout::MODAL_ABOVE))
                .child(
                    panel
                        .flex_none()
                        .max_w(viewport.width - px(margin))
                        .max_h(viewport.height - px(margin)),
                )
                .child(spacer(1.0 - layout::MODAL_ABOVE)),
        };
        Some(
            div()
                .id("scrim")
                .absolute()
                .inset_0()
                // The window dims at once.
                .bg(theme::with_alpha(theme::scrim(), scene::SCRIM))
                // Nothing under the dim answers the pointer, not even its hover.
                .occlude()
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .child(
                    // Its body comes up into place.
                    panel.with_animation(
                        ("settings-rise", key),
                        motion::animation(scene::PAGE),
                        |body, t| {
                            body.mt(px(scene::PAGE_RISE * (1.0 - t)))
                                .opacity(0.2 + 0.8 * t)
                        },
                    ),
                )
                .into_any_element(),
        )
    }
}

/// The most a panel that fills what it is given is over the window:
/// Settings (`settings::MOST`) or Inspector (`inspector::MOST`).
fn modal_most(view: &AnyView, _cx: &App) -> Option<gpui::Size<Pixels>> {
    let most = if view.clone().downcast::<SettingsView>().is_ok() {
        editor_launcher::settings::MOST
    } else if view.clone().downcast::<InspectorView>().is_ok() {
        inspector::MOST
    } else {
        return None;
    };
    Some(size(px(most.0), px(most.1)))
}

/// Room that grows by `weight` against the others in its column.
fn spacer(weight: f32) -> gpui::Div {
    let mut spacer = div().flex_basis(px(0.0)).min_h_0();
    spacer.style().flex_grow = Some(weight);
    spacer
}
