//! Another project in place of this window: opened from a folder (asked
//! about first when it is no project yet), New Project's launcher, File ▸
//! Open Recent, another folder's conversation on All work; media brought
//! in from files chosen or from a folder that becomes a project; and a
//! chat's own folder (`editor_state::folders`): a new chat in this
//! window's place, the folder it is given once it has made something, and
//! the chat taken away with it.

use super::asked::Confirm;
use super::Workspace;
use editor_session::session::Session;
use editor_state::folders;
use gpui::{prelude::*, App, Context, PathPromptOptions, Window, WindowBounds};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// How long a chat that has made something rests before its place is moved
/// among the person's projects: what its turn wrote last is kept by then.
const FOLDER_SETTLE: Duration = Duration::from_millis(700);

/// How long kerfd is waited for to leave a folder about to be moved or
/// taken away.
const LEAVE_PATIENCE: Duration = Duration::from_secs(8);

/// A chat's own folder, or the place it waits in, taken away with it:
/// kerfd leaves it first; it goes to the Trash where there is one (else
/// only a waiting place, no folder of the person's, is removed, and a
/// folder is refused); and its entry among the chats is forgotten. An
/// error says what stayed.
pub fn take_chat_away(chat: &folders::Chat) -> std::io::Result<()> {
    kerf_bridge::let_go(&chat.folder, LEAVE_PATIENCE);
    if editor_ui::chrome::HAS_TRASH || !chat.waits {
        editor_ui::chrome::trash(&chat.folder)?;
    }
    folders::forget_chat(&chat.entry)
}

/// What Delete says it does to the chat titled by the question over it
/// (None: a conversation whose project stays): where it goes, and its
/// folder named where it has one of its own.
pub fn delete_words(chat: Option<&folders::Chat>) -> String {
    match chat {
        Some(chat) if chat.waits && editor_ui::chrome::HAS_TRASH => {
            "Its messages move to the Trash.".to_owned()
        }
        Some(chat) if chat.waits => "Its messages are removed. This can't be undone.".to_owned(),
        Some(chat) => {
            let name = chat
                .folder
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| chat.folder.display().to_string());
            format!(
                "Its folder “{name}”, with the project and everything in it, moves to the Trash."
            )
        }
        None => "Its messages are removed from this project. This can't be undone.".to_owned(),
    }
}

impl Workspace {
    /// The entry of the chat this window is on, while it has no folder of
    /// its own yet.
    pub(super) fn waiting_entry(&self, cx: &App) -> Option<PathBuf> {
        let project = self.session.read(cx).project.clone()?;
        folders::waiting_entry(&folders::chats_home()?, &project)
    }

    /// New: a chat of its own, which will have a folder of its own. A chat
    /// that has not begun and has made nothing is the new one already;
    /// else one is opened in this window's place ([`crate::app::open_chat`]).
    pub(super) fn new_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let session = self.session.read(cx);
        let unused = self.chat_entry.is_some()
            && session.state.conversations.is_empty()
            && !session.made_work()
            && !session.state.work.busy();
        if unused {
            self.session.update(cx, |session, cx| {
                session.open_conversation(None);
                cx.notify();
            });
            self.set_sidebar(false, window, cx);
            return;
        }
        let kerfd = session.kerfd().map(Path::to_path_buf);
        let place = Some(window.window_bounds());
        crate::app::open_chat(kerfd, place, Some(window.window_handle()), cx);
    }

    /// A chat that has made something gets a folder of its own, once it
    /// rests: its place is moved among the person's projects under its
    /// name. Talk alone makes none.
    pub(super) fn keep_chat_folder(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.chat_entry.is_none() || self.folder_moving || self.folder_refused {
            return;
        }
        let ready = {
            let session = self.session.read(cx);
            session.made_work() && session.at_rest()
        };
        if !ready {
            self.work_rested = None;
            return;
        }
        let rested = self.work_rested.get_or_insert_with(Instant::now).elapsed();
        if rested >= FOLDER_SETTLE {
            self.give_folder(window, cx);
        } else if !self.folder_look {
            self.folder_look = true;
            let wait = FOLDER_SETTLE - rested;
            cx.spawn_in(window, async move |this, cx| {
                cx.background_executor().timer(wait).await;
                let _ = this.update_in(cx, |this, window, cx| {
                    this.folder_look = false;
                    this.keep_chat_folder(window, cx);
                });
            })
            .detach();
        }
    }

    /// Moves the chat's place among the person's projects, named by the
    /// conversation: the session lets go of it, kerfd leaves it, it is
    /// moved whole, and the session goes on there.
    fn give_folder(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(entry) = self.chat_entry.clone() else {
            return;
        };
        let (from, to) = {
            let session = self.session.read(cx);
            let Some(from) = session.project.clone() else {
                return;
            };
            // The conversation's title as it is kept (one with none makes
            // an Untitled folder), else the first one's.
            let kept = &session.state.conversations;
            let chosen = session.conversation.as_deref();
            let title = kept
                .iter()
                .find(|conversation| Some(conversation.id.as_str()) == chosen)
                .or_else(|| kept.first())
                .map(|conversation| conversation.title.clone())
                .unwrap_or_default();
            let location = editor_launcher::launcher::default_location(&session.prefs);
            (from, folders::chat_folder(&location, &title))
        };
        self.folder_moving = true;
        self.session.update(cx, |session, cx| {
            session.release();
            cx.notify();
        });
        let (source, target) = (from.clone(), to.clone());
        let moved = cx.background_spawn(async move {
            if !kerf_bridge::let_go(&source, LEAVE_PATIENCE) {
                return Err(std::io::Error::other("kerfd is still at work in it"));
            }
            folders::move_folder(&source, &target)?;
            if let Err(error) = folders::chat_went(&entry, &target) {
                log::warn!("where a chat's folder went was not kept: {error}");
            }
            Ok(())
        });
        cx.spawn_in(window, async move |this, cx| {
            let moved = moved.await;
            let _ = this.update_in(cx, |this, window, cx| {
                this.folder_given(from, to, moved, window, cx);
            });
        })
        .detach();
    }

    /// The chat's place was moved to `to`, or could not be and is still
    /// `from`: the session goes on where it is. A move refused is said
    /// once and not tried again in this window.
    fn folder_given(
        &mut self,
        from: PathBuf,
        to: PathBuf,
        moved: std::io::Result<()>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.folder_moving = false;
        self.work_rested = None;
        let place = if moved.is_ok() { to } else { from };
        self.session.update(cx, |session, cx| {
            session.bind(place.clone(), window, cx);
            match &moved {
                Ok(()) => {
                    session.prefs.refresh();
                    session.prefs.opened(&place);
                    session.prefs.save();
                }
                Err(error) => {
                    log::error!("a chat's folder could not be made: {error}");
                    session.state.notify(
                        &format!("This work could not be given a folder of its own: {error}"),
                        true,
                    );
                }
            }
            cx.notify();
        });
        if moved.is_ok() {
            self.chat_entry = None;
            crate::app::project_moved(&place, window, cx);
        } else {
            self.folder_refused = true;
        }
        cx.notify();
    }

    /// Takes `folder`, a chat's being taken away, off the recent projects.
    pub(super) fn forget_recent(&mut self, folder: &Path, cx: &mut Context<Self>) {
        let project = self.session.update(cx, |session, _| {
            session.prefs.refresh();
            session.prefs.recent =
                editor_sidebar::sidebar::forget_folder(&session.prefs.recent, folder);
            session.save_prefs();
            session.project.clone()
        });
        editor_session::commands::refresh_menus(project.as_deref(), cx);
    }

    /// Deletes the chat this window is on, with its folder: a new chat
    /// takes the window's place, and the old one is taken away once
    /// nothing holds it.
    pub(super) fn delete_chat(
        &mut self,
        chat: folders::Chat,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.session.update(cx, |session, _| session.release());
        self.forget_recent(&chat.folder, cx);
        cx.background_spawn(async move {
            if let Err(error) = take_chat_away(&chat) {
                log::error!("{} was not taken away: {error}", chat.folder.display());
            }
        })
        .detach();
        let kerfd = self.session.read(cx).kerfd().map(Path::to_path_buf);
        let place = Some(window.window_bounds());
        crate::app::open_chat(kerfd, place, Some(window.window_handle()), cx);
    }

    /// File ▸ Import Media…: the files chosen come into the project's media.
    /// No chooser to ask (no portal), or a name kerfd cannot be sent, says so.
    pub(super) fn import(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let chosen = editor_launcher::launcher::choose_paths(
            cx,
            PathPromptOptions {
                files: true,
                directories: false,
                multiple: true,
                prompt: Some("Import".into()),
            },
        );
        let session = self.session.downgrade();
        cx.spawn_in(window, async move |_, cx| {
            let answer = chosen.await;
            let _ = session.update(cx, |session, cx| {
                if let Some(paths) = chosen_paths(answer, session) {
                    for path in &paths {
                        session.import(path, false);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Opens a folder in place of this project. One that is not a project
    /// yet is asked about first; this project is open already.
    pub(super) fn open_project(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let chosen = editor_launcher::launcher::choose_paths(
            cx,
            PathPromptOptions {
                files: false,
                directories: true,
                multiple: false,
                prompt: Some("Open".into()),
            },
        );
        let current = self.session.read(cx).project.clone();
        let session = self.session.downgrade();
        cx.spawn_in(window, async move |this, cx| {
            let answer = chosen.await;
            let Ok(Some(paths)) = session.update(cx, |session, cx| {
                cx.notify();
                chosen_paths(answer, session)
            }) else {
                return;
            };
            let Some(project) = paths.into_iter().next() else {
                return;
            };
            if current
                .as_deref()
                .is_some_and(|current| editor_state::folders::same_folder(current, &project))
            {
                return;
            }
            let _ = this.update_in(cx, |this, window, cx| this.open_chosen(project, window, cx));
        })
        .detach();
    }

    /// Opens `project` in place of this window: one that is not a project
    /// yet is asked about first; this window's own project stays as it is.
    pub(super) fn open_chosen(
        &mut self,
        project: PathBuf,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if editor_state::folders::needs_start(&project) {
            self.ask_to_start(project, window, cx);
        } else {
            self.replace_with(project, false, window, cx);
        }
    }

    /// Opens `project` in a window of its own with this window's kerfd,
    /// and closes this one: another project takes its place.
    /// This window's own project stays open.
    fn replace_with(
        &mut self,
        project: PathBuf,
        starts: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let session = self.session.read(cx);
        if session
            .project
            .as_deref()
            .is_some_and(|current| editor_state::folders::same_folder(current, &project))
        {
            window.activate_window();
            return;
        }
        let kerfd = session.kerfd().map(Path::to_path_buf);
        open_folder_in(project, starts, kerfd, Some(window.window_bounds()), cx);
        window.remove_window();
    }

    /// New Project: the launcher, in a window of its own. What it opens
    /// takes this window's place, with this window's kerfd; closed with
    /// nothing chosen, this window stays.
    pub(super) fn new_project(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let session = self.session.read(cx);
        let kerfd = session.kerfd().map(Path::to_path_buf);
        let current = session.project.clone();
        let replaced = window.window_handle();
        let prefs = editor_state::prefs::Prefs::load();
        // Over this window, where it is; what it opens takes this window's place.
        let options = crate::app::launcher_options(Some(window.window_bounds()), cx);
        crate::app::begin_window_open(cx);
        let opened = cx.open_window(options, move |launcher_window, cx| {
            let launcher = cx.new(|cx| {
                editor_launcher::launcher::LauncherView::new(prefs, launcher_window, cx)
                    .with_kerfd(kerfd.clone())
                    .over_editor()
            });
            let handle = launcher_window.window_handle();
            cx.subscribe(
                &launcher,
                move |_, event: &editor_launcher::launcher::LauncherEvent, cx| match event {
                    editor_launcher::launcher::LauncherEvent::Open {
                        project,
                        starts,
                        warnings,
                    } => {
                        crate::app::warn_when_open(project, warnings.clone(), cx);
                        let here = current.as_deref().is_some_and(|current| {
                            editor_state::folders::same_folder(current, project)
                        });
                        if !here {
                            let place = replaced
                                .update(cx, |_, window, _| window.window_bounds())
                                .ok();
                            open_folder_in(project.clone(), *starts, kerfd.clone(), place, cx);
                            let _ = replaced.update(cx, |_, window, _| window.remove_window());
                        } else {
                            let _ = replaced.update(cx, |_, window, _| window.activate_window());
                        }
                        let _ = handle.update(cx, |_, window, _| window.remove_window());
                    }
                    // Given up: this window comes back and the launcher's
                    // goes, leaving the person where they were. With this
                    // window closed meanwhile, the launcher stays, the only
                    // window left.
                    editor_launcher::launcher::LauncherEvent::Cancel => {
                        if replaced
                            .update(cx, |_, window, _| window.activate_window())
                            .is_ok()
                        {
                            let _ = handle.update(cx, |_, window, _| window.remove_window());
                        }
                    }
                },
            )
            .detach();
            launcher
        });
        cx.spawn(async move |_, cx| {
            if let Err(error) = opened.await {
                log::error!("could not open the launcher: {error}");
            }
            cx.update(crate::app::finish_window_open);
        })
        .detach();
    }

    /// "“X” is not a project yet. Start one here, with its media?"
    fn ask_to_start(&mut self, project: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        if self.modal.is_some() {
            return;
        }
        let name = project
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| project.display().to_string());
        let kerfd = self.session.read(cx).kerfd().map(Path::to_path_buf);
        let confirm = cx.new(|cx| {
            Confirm::new(
                cx,
                format!("“{name}” is not a project yet."),
                Some("Start one here, with its media?"),
                "Start",
                false,
                true,
                move |window, cx| {
                    open_folder_in(project, true, kerfd, Some(window.window_bounds()), cx);
                    window.remove_window();
                },
            )
        });
        self.open_modal(confirm, window, cx);
    }
}

/// The paths a file chooser gave; None, with a notice in `session`'s window
/// saying why where there is something to say (no chooser could open, a
/// name kerfd cannot be sent), when there are none to use.
fn chosen_paths(
    answer: editor_launcher::launcher::Picked,
    session: &mut Session,
) -> Option<Vec<PathBuf>> {
    use editor_launcher::launcher::Picked;
    match answer {
        Picked::Paths(paths) => Some(paths),
        Picked::Failed(error) => {
            session
                .state
                .notify(&format!("No file chooser could open: {error}"), true);
            None
        }
        Picked::Unusable(words) => {
            session.state.notify(&words, true);
            None
        }
        Picked::Nothing => None,
    }
}

/// The media files a folder that becomes a project brings in.
pub const FOLDER_MEDIA: [&str; 7] = ["mov", "mp4", "m4v", "mkv", "webm", "wav", "mp3"];

/// The media files directly in `folder`, by name.
pub fn folder_media(folder: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .filter(|path| {
            path.extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| {
                    FOLDER_MEDIA.contains(&extension.to_ascii_lowercase().as_str())
                })
        })
        .collect();
    files.sort();
    files
}

/// The window's title: the project, and its sequence when that is named
/// otherwise ("Atlas · 30 s spot v7").
pub fn window_title(project: &str, timeline: &editor_state::model::Timeline) -> String {
    let sequence = timeline
        .sequence
        .as_deref()
        .and_then(|id| timeline.sequences.iter().find(|sequence| sequence.id == id))
        .map(|sequence| sequence.name.trim())
        .unwrap_or_default();
    if sequence.is_empty() || sequence == project {
        project.to_owned()
    } else if project.is_empty() {
        sequence.to_owned()
    } else {
        format!("{project} · {sequence}")
    }
}

/// Opens `project` in a window of its own. `starts` when it was no project
/// yet: once kerfd has it, its folder's media comes in (the launcher's
/// `LauncherEvent::Open { starts }` means the same).
pub fn open_folder(project: PathBuf, starts: bool, cx: &mut App) {
    open_folder_with(project, starts, None, cx);
}

/// [`open_folder`] with the kerfd the project is opened with (None finds
/// one as at launch): a window opening another project keeps its own.
pub fn open_folder_with(project: PathBuf, starts: bool, kerfd: Option<PathBuf>, cx: &mut App) {
    open_folder_in(project, starts, kerfd, None, cx);
}

/// [`open_folder_with`], in `place`: the bounds of the window it takes
/// the place of (`window.window_bounds()`), so it opens where that one
/// was, at its size, maximized if it was, and the window the person
/// placed does not move.
pub fn open_folder_in(
    project: PathBuf,
    starts: bool,
    kerfd: Option<PathBuf>,
    place: Option<WindowBounds>,
    cx: &mut App,
) {
    crate::app::open_in_place_starting(project, starts, kerfd, place, cx);
}

/// Opens conversation `id` (None: a new one) in the window whose project
/// is `folder`, once what opens it there has run (`OpenRecent`, which
/// opens the folder's project in place of this window, or brings its own
/// window to the front).
pub fn open_conversation_in(folder: PathBuf, id: Option<String>, cx: &mut App) {
    for handle in cx.windows() {
        let Some(workspace) = handle.downcast::<Workspace>() else {
            continue;
        };
        let mut matched = false;
        let _ = workspace.update(cx, |workspace, _, cx| {
            let session = workspace.session().clone();
            session.update(cx, |session, cx| {
                let here = session
                    .project
                    .as_deref()
                    .is_some_and(|open| editor_state::folders::same_folder(open, &folder));
                if here {
                    matched = true;
                    session.open_conversation(id.clone());
                    cx.notify();
                }
            });
        });
        if matched {
            return;
        }
    }
    // Not open yet: queue for `app::open_at`'s async `open_window` builder.
    crate::app::open_conversation_on_open(folder, id, cx);
}
