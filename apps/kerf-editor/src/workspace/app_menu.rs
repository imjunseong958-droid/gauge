//! The app's menu: under the toolbar's ⋯ at its end, headed by who chat
//! runs on (Settings…, Account…, Media, View ▸, Keyboard ▸, Sync ▸, the
//! registry's menus where there is no menu bar, Sign Out); kept inside the
//! window's room for it ([`app_menu_room`], [`app_menu_place`]), cut to it
//! and scrolled by the wheel in a short window. And what puts every one of
//! the window's menus away.

use super::{Regions, Workspace};
use editor_sidebar::sidebar;
use editor_ui::theme::layout;
use editor_ui::ui;
use gpui::{
    canvas, div, prelude::*, px, App, Context, DismissEvent, DispatchPhase, Entity, ScrollEvent,
    Window,
};

impl Workspace {
    /// The app's menu, `menu`, over the window: under the toolbar's ⋯, its
    /// right edge with the toolbar's end, inside the room the window has
    /// for it (`app_menu_room`). Taller than the room (a short window), it
    /// is cut to it and the wheel over it moves it, so every row can be
    /// reached. It fades and rises in by itself (the kit's menu); until it
    /// has been laid out once, and its height is known, it is not seen.
    pub(super) fn app_menu_layer(
        &self,
        menu: Entity<ui::Menu>,
        regions: &Regions,
        window: &Window,
    ) -> impl IntoElement + use<> {
        let left = app_menu_left(regions.main_width);
        let (top, room) = app_menu_room(regions.window_height);
        let tall = self.app_menu_tall.get();
        if tall.is_none() {
            window.request_animation_frame();
        }
        let (down, scrolls) = app_menu_place(room, tall.unwrap_or(0.0));
        let most = (tall.unwrap_or(0.0) - room).max(0.0);
        let scrolled = self.app_menu_scrolled.get().clamp(0.0, most);
        let measured = self.app_menu_tall.clone();
        let wheel = self.app_menu_scrolled.clone();
        let placed = div()
            .absolute()
            .top(px(down - scrolled))
            .left(px(left))
            .when(tall.is_none(), |placed| placed.opacity(0.0))
            .child(menu)
            .child(
                canvas(
                    move |bounds, _, _| {
                        measured.set(Some(f32::from(bounds.size.height)));
                        bounds
                    },
                    move |_, bounds, window, _| {
                        if !scrolls {
                            return;
                        }
                        // The menu holds the pointer itself (it
                        // occludes), so its wheel is heard here.
                        let (room_top, room_foot) = (px(top), px(top + room));
                        let wheel = wheel.clone();
                        window.on_mouse_event(move |event: &ScrollEvent, phase, window, _| {
                            let at = event.position;
                            if phase != DispatchPhase::Bubble
                                || at.x < bounds.left()
                                || at.x > bounds.right()
                                || at.y < room_top
                                || at.y > room_foot
                            {
                                return;
                            }
                            let delta = event.delta.pixel_delta(window.line_height());
                            let to = (wheel.get() - f32::from(delta.y)).clamp(0.0, most);
                            if to != wheel.get() {
                                wheel.set(to);
                                window.refresh();
                            }
                        });
                    },
                )
                .absolute()
                .top_0()
                .left_0()
                .size_full(),
            );
        div()
            .absolute()
            .top(px(top))
            .h(px(room))
            // The window's whole width: its submenus open beside it, to
            // the left where its own place leaves them no room.
            .left_0()
            .right_0()
            .when(scrolls, |room| room.overflow_hidden())
            .child(placed)
    }

    /// The app's menu as the window stands now ([`sidebar::app_rows`]).
    fn app_rows(&self, cx: &App) -> Vec<sidebar::AppRow> {
        let session = self.session.read(cx);
        let keymap = session.prefs.keymap;
        let commands = editor_session::commands::catalog(keymap.wire());
        let menus: Vec<String> = kerf_bridge::commands_catalog(keymap.wire())["menus"]
            .as_array()
            .map(|menus| {
                menus
                    .iter()
                    .filter_map(serde_json::Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let states = self.command_states(cx);
        let checked = self.checked_commands(cx);
        sidebar::app_rows(&sidebar::AppMenuInput {
            keymap,
            commands: &commands,
            menus: &menus,
            states: &states,
            checked: &checked,
            viewer_pass: session.viewer_pass(),
            zoom: self.stage.read(cx).zoom(),
            // Only macOS draws a menu bar.
            menu_bar: cfg!(target_os = "macos"),
            recent: &session.prefs.recent,
            current: session.project.as_deref(),
        })
    }

    /// Opens the app's menu under the toolbar's ⋯, its first row lit when
    /// opened from the keys; open, it goes.
    pub(super) fn toggle_app_menu(
        &mut self,
        from_keys: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.app_menu.is_some() {
            self.close_app_menu(window, cx);
            return;
        }
        self.close_title_menu(window, cx);
        self.activity_open = false;
        self.sidebar
            .update(cx, |sidebar, cx| sidebar.close_menus(cx));
        let items = sidebar::app_menu_items(&self.app_rows(cx));
        let (title, _) = sidebar::account_of(self.session.read(cx));
        let menu = cx.new(|cx| {
            let menu = ui::Menu::new(items, window, cx)
                .header(title)
                .width(APP_MENU_WIDTH);
            if from_keys {
                menu.from_keys()
            } else {
                menu
            }
        });
        cx.subscribe_in(&menu, window, |this, menu, _: &DismissEvent, _, cx| {
            if this.app_menu.as_ref() == Some(menu) {
                this.app_menu = None;
                cx.notify();
            }
        })
        .detach();
        self.app_menu = Some(menu);
        self.app_menu_tall.set(None);
        self.app_menu_scrolled.set(0.0);
        cx.notify();
    }

    /// Puts the app's menu away, the keys back where they were.
    pub(super) fn close_app_menu(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(menu) = self.app_menu.take() {
            menu.update(cx, |menu, cx| menu.close(window, cx));
            cx.notify();
        }
    }

    /// View ▸ Keyboard: the editor answers to `keymap`'s keys from now on,
    /// in every window (the menus and the tooltips follow).
    pub(super) fn choose_keymap(
        &mut self,
        keymap: editor_state::prefs::Keymap,
        cx: &mut Context<Self>,
    ) {
        self.session.update(cx, |session, cx| {
            session.prefs.keymap = keymap;
            session.save_prefs();
            cx.notify();
        });
        // Binding the keymap clears every binding; it binds the views' own again.
        crate::keymap::bind(keymap.wire(), cx);
        let project = self.session.read(cx).project.clone();
        editor_session::commands::refresh_menus(project.as_deref(), cx);
        self.refresh_keys(cx);
        cx.notify();
    }

    /// Puts away whichever menu is open: the title's, Activity, the app
    /// menu (the keys going back to what had them), All work's. Whether
    /// one was.
    pub(super) fn close_menus(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let mine = self.title_menu.is_some() || self.app_menu.is_some() || self.activity_open;
        if mine {
            self.close_title_menu(window, cx);
            self.activity_open = false;
            self.close_app_menu(window, cx);
            cx.notify();
        }
        let sidebar = self
            .sidebar
            .update(cx, |sidebar, cx| sidebar.close_menus(cx));
        mine || sidebar
    }
}

/// The app's menu, and its submenus: room for a command and its keys.
const APP_MENU_WIDTH: f32 = 248.0;
/// How far the app's menu keeps from the window's foot, and from its
/// right edge (the toolbar's own 8).
const APP_MENU_GAP: f32 = 4.0;
const APP_MENU_EDGE: f32 = 8.0;

/// Where the app's menu starts in a window `window_width` wide: its right
/// edge with the toolbar's end, and never past the window's left edge.
pub fn app_menu_left(window_width: f32) -> f32 {
    (window_width - APP_MENU_WIDTH - APP_MENU_EDGE).max(APP_MENU_EDGE)
}

/// The room a window `window_height` tall has for the app's menu, its top
/// and height: from the toolbar's foot to just over the window's.
pub fn app_menu_room(window_height: f32) -> (f32, f32) {
    let top = layout::TOOLBAR - 2.0;
    (top, (window_height - top - APP_MENU_GAP).max(0.0))
}

/// Where the app's menu, `tall` points tall, sits in its room, `room`
/// points tall: how far down from the room's top, and whether it scrolls
/// there. It hangs from the room's top; taller than the room it scrolls,
/// so that every row can be reached.
pub fn app_menu_place(room: f32, tall: f32) -> (f32, bool) {
    (0.0, room < tall)
}
