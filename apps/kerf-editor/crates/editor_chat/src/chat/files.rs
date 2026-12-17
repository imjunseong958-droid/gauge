//! The files a turn made for the person to take (the cut rendered whole, a
//! timeline for another editor, captions): a row each under Kerf's answer,
//! with the file's name, the folder it is in and how large it is. A press
//! opens it in the program the system gives its kind; the folder at its
//! end shows where it is. A file since moved or deleted says so, and opens
//! nothing.
//!
//! Whether a file is there, and its size, are read off the window's thread
//! (a project may be on a disk that answers slowly), and again as its row
//! is pressed.

use super::ChatView;
use editor_ui::icons::Icon;
use editor_ui::theme::{self, layout, radius, text};
use editor_ui::ui;
use gpui::{div, prelude::*, px, Context, ElementId};
use std::path::{Path, PathBuf};

/// What is known of a file a turn made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileFacts {
    /// It is being read.
    Reading,
    /// It is there, this many bytes.
    There(u64),
    /// It was moved or deleted.
    Gone,
}

/// A file's size as its row says it, in the units a file manager uses:
/// "640 bytes", "812 KB", "148 MB", "1.4 GB".
pub fn file_size(bytes: u64) -> String {
    const KB: f64 = 1000.0;
    let size = bytes as f64;
    if size < KB {
        format!("{bytes} bytes")
    } else if size < KB * KB {
        format!("{:.0} KB", size / KB)
    } else if size < KB * KB * KB {
        format!("{:.0} MB", size / (KB * KB))
    } else {
        format!("{:.1} GB", size / (KB * KB * KB))
    }
}

/// The name of a turn's `file`, as its row says it.
pub fn file_name(file: &str) -> String {
    Path::new(file).file_name().map_or_else(
        || file.to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// What a row says under its file's name: the folder the file is in and,
/// once read, its size; or that it is gone.
pub fn file_meta(file: &str, facts: FileFacts) -> String {
    if facts == FileFacts::Gone {
        return "Moved or deleted".to_owned();
    }
    let folder = Path::new(file)
        .parent()
        .and_then(Path::file_name)
        .map(|folder| folder.to_string_lossy().into_owned());
    let size = match facts {
        FileFacts::There(bytes) => Some(file_size(bytes)),
        _ => None,
    };
    [folder, size]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" · ")
}

/// Whether `file` is a picture that plays, by its name: its row has the
/// film, and any other file the hand-off's arrow.
pub fn is_video(file: &str) -> bool {
    Path::new(file)
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            ["mp4", "mov", "m4v", "mkv", "webm", "mxf"]
                .iter()
                .any(|video| extension.eq_ignore_ascii_case(video))
        })
}

/// Where a turn's `file` is on disk: in the project's folder, unless it
/// names a place of its own.
pub fn file_path(project: &Path, file: &str) -> PathBuf {
    project.join(file)
}

/// What is on disk at `path`: a file and its size, or nothing.
fn read(path: &Path) -> FileFacts {
    match std::fs::metadata(path) {
        Ok(found) if found.is_file() => FileFacts::There(found.len()),
        _ => FileFacts::Gone,
    }
}

impl ChatView {
    /// Reads what is not yet known of the files the open conversation's
    /// turns made.
    pub(super) fn follow_files(&mut self, cx: &mut Context<Self>) {
        let session = self.session.read(cx);
        let Some(project) = session.project.as_deref() else {
            return;
        };
        let unread: Vec<PathBuf> = session
            .state
            .open_conversation
            .iter()
            .flat_map(|conversation| &conversation.items)
            .flat_map(|turn| &turn.files)
            .map(|file| file_path(project, file))
            .filter(|path| !self.files.contains_key(path))
            .collect();
        for path in &unread {
            self.files.insert(path.clone(), FileFacts::Reading);
        }
        self.read_files(unread, None, cx);
    }

    /// Reads `paths` off the window's thread, keeps what was found and,
    /// where `then` names one of them that is there, does it: opens the
    /// file, or shows where it is.
    fn read_files(&mut self, paths: Vec<PathBuf>, then: Option<Then>, cx: &mut Context<Self>) {
        if paths.is_empty() {
            return;
        }
        let reading = cx.background_executor().spawn(async move {
            paths
                .into_iter()
                .map(|path| {
                    let facts = read(&path);
                    (path, facts)
                })
                .collect::<Vec<_>>()
        });
        cx.spawn(async move |this, cx| {
            let found = reading.await;
            let _ = this.update(cx, |this, cx| {
                for (path, facts) in found {
                    if let (Some(then), FileFacts::There(_)) = (then, facts) {
                        match then {
                            Then::Open => cx.open_with_system(&path),
                            Then::Show => cx.reveal_path(&path),
                        }
                    }
                    this.files.insert(path, facts);
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// The row of `file`, the `index`th the turn `turn` made.
    pub(super) fn file_row(
        &self,
        turn: &str,
        index: usize,
        file: &str,
        cx: &mut Context<Self>,
    ) -> gpui::Stateful<gpui::Div> {
        let project = self.session.read(cx).project.clone().unwrap_or_default();
        let path = file_path(&project, file);
        let facts = self.files.get(&path).copied().unwrap_or(FileFacts::Reading);
        let gone = facts == FileFacts::Gone;
        let icon = if is_video(file) {
            Icon::Film
        } else {
            Icon::Export
        };
        let name_ink = if gone { theme::ink3() } else { theme::ink() };
        let id = |part: &str| ElementId::Name(format!("file-{part}-{turn}-{index}").into());
        let open = path.clone();
        let row = div()
            .id(id("row"))
            .w_full()
            .max_w(px(layout::FILE_ROW_WIDE))
            .h(px(layout::FILE_ROW))
            .px(px(theme::space::S12))
            .flex()
            .items_center()
            .gap(px(theme::space::S12))
            .rounded(px(radius::CARD))
            .border_1()
            .border_color(theme::line())
            .child(
                div()
                    .flex_none()
                    .size(px(layout::FILE_ROW - 2.0 * theme::space::S12))
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded(px(radius::CONTROL))
                    .bg(theme::raised())
                    .child(icon.view(16.0, theme::ink2())),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .child(ui::line(file_name(file), text::SIDE_NAME, name_ink))
                    .child(ui::line(file_meta(file, facts), text::BODY, theme::ink3())),
            );
        if gone {
            return row;
        }
        let (show, pressed) = (path.clone(), path);
        row.cursor_pointer()
            .hover(|row| row.bg(theme::raised()))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.read_files(vec![pressed.clone()], Some(Then::Open), cx);
            }))
            .child(
                div()
                    .flex_none()
                    .flex()
                    .items_center()
                    .gap(px(theme::space::S4))
                    // A press on one of these is its own, not also the row's.
                    .on_mouse_down(gpui::MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        ui::button(id("open"), "Open")
                            .small()
                            .ghost()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.read_files(vec![open.clone()], Some(Then::Open), cx);
                            })),
                    )
                    .child(
                        ui::icon_button(id("show"), Icon::Folder)
                            .tooltip(editor_sidebar::sidebar::reveal_words())
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.read_files(vec![show.clone()], Some(Then::Show), cx);
                            })),
                    ),
            )
    }
}

/// What a press on a file's row asks for, once the file is found there.
#[derive(Clone, Copy)]
enum Then {
    Open,
    Show,
}
