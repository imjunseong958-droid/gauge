//! The folders on the sheet: a tab for each over the list (All, the open
//! folder, and the others worked on here), which the list keeps to when
//! one is pressed; a folder's menu from its tab; and the other folders'
//! conversations, read from where their projects keep them, as rows of
//! the list, each opening its project on it.

use super::ages::{ago, parse_time};
use super::conversation_files::folder_conversations;
use super::entries::Entry;
use super::keys::{OpenMenu, ITEM};
use super::list::{row_meta, RowState};
use super::{SidebarMenu, SidebarView};
use editor_session::session::Session;
use editor_state::folders::same_folder;
use editor_state::model::{ConversationSummary, SummaryShow};
use editor_ui::icons::Icon;
use editor_ui::theme::{self, layout, text};
use editor_ui::ui;
use gpui::{
    deferred, div, prelude::*, px, AnyElement, Context, ElementId, MouseButton, MouseDownEvent,
    SharedString, Stateful,
};
use std::path::{Path, PathBuf};

/// The recent folders with `folder` taken off, however written.
pub fn forget_folder(recent: &[PathBuf], folder: &Path) -> Vec<PathBuf> {
    recent
        .iter()
        .filter(|known| !editor_state::folders::same_folder(known, folder))
        .cloned()
        .collect()
}

/// A folder's name, else all of its path.
pub(super) fn folder_name(folder: &Path) -> String {
    folder
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| folder.display().to_string())
}

/// How many other folders the sheet lists with the open one.
const OTHERS_MOST: usize = 6;

/// A tab's height, and the widest a folder's name is in one before it is cut.
const TAB: f32 = theme::height::H32;
const TAB_NAME_MOST: f32 = 220.0;

/// The other folders worked on here that are still there, newest first.
pub(super) fn others_of(session: &Session) -> Vec<PathBuf> {
    let current = session.project.as_deref();
    session
        .prefs
        .recent
        .iter()
        .filter(|folder| {
            !current.is_some_and(|current| same_folder(current, folder)) && folder.is_dir()
        })
        .take(OTHERS_MOST)
        .cloned()
        .collect()
}

impl SidebarView {
    /// The folder the list keeps to, of those the sheet lists (`current`,
    /// the open one, and `others`); None for every folder, as when the one
    /// it kept to is no longer listed.
    pub(super) fn kept_to(&self, current: Option<&Path>, others: &[PathBuf]) -> Option<PathBuf> {
        let tab = self.tab.as_deref()?;
        current
            .into_iter()
            .chain(others.iter().map(PathBuf::as_path))
            .find(|folder| same_folder(folder, tab))
            .map(Path::to_path_buf)
    }

    /// The tabs over the list: All, the open folder, then the others. One
    /// pressed, the list keeps to that folder; a folder's tab, chosen, has
    /// a chevron that opens its menu, as a right-click on it does.
    pub(super) fn tabs(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let session = self.session.read(cx);
        let current = session.project.clone();
        let project = session.project_name();
        let others = others_of(session);
        let kept = self.kept_to(current.as_deref(), &others);
        let mut tabs = vec![self.tab_view(0, None, "All".into(), kept.is_none(), cx)];
        let folders = current
            .map(|folder| (folder, project, SidebarMenu::Folder))
            .into_iter()
            .chain(others.into_iter().map(|folder| {
                let name = folder_name(&folder);
                let menu = SidebarMenu::Other(folder.clone());
                (folder, name, menu)
            }));
        for (at, (folder, name, menu)) in folders.enumerate() {
            let chosen = kept
                .as_deref()
                .is_some_and(|kept| same_folder(kept, &folder));
            tabs.push(self.tab_view(at + 1, Some((folder, menu)), name, chosen, cx));
        }
        div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(theme::space::S4))
            .children(tabs)
    }

    /// One tab, the `at`th: every folder's (`folder` None) or one's, with
    /// the menu it opens.
    fn tab_view(
        &self,
        at: usize,
        folder: Option<(PathBuf, SidebarMenu)>,
        name: String,
        chosen: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let menu = folder.as_ref().map(|(_, menu)| menu.clone());
        let menu_open = menu.as_ref().is_some_and(|menu| self.menu_is(menu));
        let keep = folder.as_ref().map(|(folder, _)| folder.clone());
        let path = folder.map(|(folder, _)| folder.display().to_string());
        let mut tab = Self::keyed(div().id(ElementId::Name(format!("tab-{at}").into())), ITEM)
            .relative()
            .flex()
            .flex_none()
            .items_center()
            .gap(px(theme::space::S4))
            .h(px(TAB))
            .px(px(10.0))
            .rounded(px(theme::radius::CONTROL))
            .cursor_pointer()
            .when(chosen || menu_open, |tab| tab.bg(theme::raised()))
            .when(!chosen, |tab| tab.hover(|tab| tab.bg(theme::raised())))
            .child(
                ui::line(
                    name,
                    if chosen { text::SIDE_NAME } else { text::SIDE },
                    if chosen { theme::ink() } else { theme::ink2() },
                )
                .max_w(px(TAB_NAME_MOST)),
            )
            // Its path, the kit's tip, under its chevron.
            .child(ui::tip_zone(
                ElementId::Name(format!("tab-tip-{at}").into()),
                path.filter(|_| !menu_open).map(ui::Tip::new),
            ))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.tab = keep.clone();
                this.show_all = false;
                cx.notify();
            }));
        let Some(menu) = menu else {
            return tab.into_any_element();
        };
        if chosen {
            tab = tab.child(
                ui::capture_trigger(
                    ElementId::Name(format!("tab-menu-{at}").into()),
                    cx.listener({
                        let menu = menu.clone();
                        move |this, _: &MouseDownEvent, window, cx| {
                            this.toggle_menu(menu.clone(), false, window, cx)
                        }
                    }),
                )
                .flex()
                .items_center()
                .justify_center()
                .size(px(18.0))
                .rounded(px(theme::radius::SMALL))
                .hover(|chevron| chevron.bg(theme::on()))
                .child(Icon::ChevronDown.view(12.0, theme::ink3())),
            );
        }
        let tab = Self::tab_answering(tab, &menu, cx);
        div()
            .relative()
            .flex_none()
            .child(tab)
            .when(menu_open, |wrapper| {
                wrapper.child(match self.menu_at {
                    // At the pointer, where a right-click opened it.
                    Some(_) => self.placed_menu(&menu, TAB + 2.0, 240.0, cx),
                    None => deferred(
                        div()
                            .absolute()
                            .top(px(TAB + 2.0))
                            .left_0()
                            .child(self.menu_view(&menu, None, 240.0, cx)),
                    )
                    .with_priority(1)
                    .into_any_element(),
                })
            })
            .into_any_element()
    }

    /// What a folder's tab answers besides its press: a right-click opens
    /// its menu at the pointer, Shift+F10 or the Menu key under the tab.
    fn tab_answering(
        tab: Stateful<gpui::Div>,
        menu: &SidebarMenu,
        cx: &Context<Self>,
    ) -> Stateful<gpui::Div> {
        tab.on_mouse_down(
            MouseButton::Right,
            cx.listener({
                let menu = menu.clone();
                move |this, event: &MouseDownEvent, window, cx| {
                    cx.stop_propagation();
                    this.open_menu(menu.clone(), false, window, cx);
                    // At the pointer, kept inside the window.
                    this.menu_at = Some(event.position);
                }
            }),
        )
        .on_action(cx.listener({
            let menu = menu.clone();
            move |this, _: &OpenMenu, window, cx| this.open_menu(menu.clone(), true, window, cx)
        }))
    }

    /// Reads `folder`'s conversations away from the window (a folder can
    /// keep many long ones); they join the list once they are read. What
    /// was read before stays until the new reading is in.
    fn read_folder(&mut self, folder: &Path, cx: &mut Context<Self>) {
        self.read.entry(folder.to_path_buf()).or_insert(None);
        let folder = folder.to_path_buf();
        let reading = cx.background_executor().spawn({
            let folder = folder.clone();
            async move { folder_conversations(&folder) }
        });
        cx.spawn(async move |this, cx| {
            let read = reading.await;
            let _ = this.update(cx, |this, cx| {
                if let Some(shown) = this.read.get_mut(&folder) {
                    *shown = Some(read);
                    cx.notify();
                }
            });
        })
        .detach();
    }

    /// The other folders' conversations, read as the sheet comes over the
    /// window: again each time, as another window may have changed them.
    /// What is kept of a folder no longer listed is let go.
    pub(super) fn read_folders(&mut self, cx: &mut Context<Self>) {
        let others = others_of(self.session.read(cx));
        self.read
            .retain(|folder, _| others.iter().any(|other| same_folder(other, folder)));
        for folder in others {
            self.read_folder(&folder, cx);
        }
    }

    /// One of another folder's conversations, the `at`th row of the list:
    /// its title, and under it its age at `now` and its folder's name;
    /// pressed, its project opens on it.
    pub(super) fn folder_row(
        at: usize,
        folder: &Path,
        conversation: &ConversationSummary,
        now: i64,
        cx: &Context<Self>,
    ) -> Stateful<gpui::Div> {
        let title: SharedString = conversation.label().to_owned().into();
        let age = parse_time(&conversation.updated)
            .map(|when| ago(when, now))
            .unwrap_or_default();
        let meta = row_meta(
            &age,
            RowState::Idle,
            conversation.archived,
            &folder_name(folder),
        );
        let open = Entry::OpenConversation(folder.to_path_buf(), conversation.id.clone());
        Self::keyed(
            div().id(ElementId::Name(format!("other-conversation-{at}").into())),
            ITEM,
        )
        .relative()
        .w_full()
        .min_h(px(layout::SHEET_ROW))
        .flex()
        .flex_col()
        .justify_center()
        .gap(px(2.0))
        .px(px(layout::SHEET_ROW_PAD))
        .rounded(px(theme::radius::CONTROL))
        .cursor_pointer()
        .hover(|row| row.bg(theme::raised()))
        .child(ui::line(title.clone(), text::SHEET_NAME, theme::ink()))
        .child(ui::line(meta, text::SIDE_NOTE, theme::ink3()))
        .child(ui::tip_zone(
            ElementId::Name(format!("other-conversation-tip-{at}").into()),
            Some(ui::Tip::new(title)),
        ))
        .on_click(
            cx.listener(move |this, _, window, cx| this.run_entry(open.clone(), false, window, cx)),
        )
    }
}
