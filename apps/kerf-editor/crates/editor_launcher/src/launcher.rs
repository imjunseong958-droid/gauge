//! The project launcher: what New Project… opens, and what the editor
//! starts on when the chat it would start itself cannot be made
//! ([`chat_plan`], [`untitled_plan`]). Kerf's mark and one question, the ways to begin
//! (New Project or Open Folder…), and recent projects with staggered
//! entrance motion. Settings opens over it as over a project's window.
//!
//! Full keyboard navigation: Tab and Shift-Tab move across controls, Up and
//! Down pick among recent projects, Return creates or opens, and Esc puts
//! the form away (or returns to the editor behind it).

mod details;
mod form;
mod keys;
mod plan;
mod recent;
mod tasks;

pub use form::field;
pub use keys::{
    launcher_escape, Back, Choose, ChosenDown, ChosenUp, Earlier, Later, LauncherEscape,
    NextControl, Press, PreviousControl,
};
pub(crate) use plan::home_relative;
pub use plan::{default_location, details_problem, Plan};
pub(crate) use recent::ago;

use crate::settings::{Page, SettingsEvent, SettingsView};
use details::RATES;
use editor_session::commands::{RunCommand, WORKSPACE};
use editor_session::session::Session;
use editor_state::prefs::Prefs;
use editor_ui::icons::Icon;
use editor_ui::input::{InputEvent, TextInput};
use editor_ui::motion;
use editor_ui::theme::{self, radius, text};
use editor_ui::ui;
use form::Format;
use gpui::{
    div, img, prelude::*, px, AnimationExt, App, Context, Entity, EventEmitter, FocusHandle,
    Focusable, FontWeight, MouseButton, PathPromptOptions, PromptButton, PromptLevel, SharedString,
    Subscription, Task, Window,
};
use keys::{bind_keys, Stop};
use plan::{folder_of, untitled};
use recent::Recent;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// What a file/folder chooser answered.
pub enum Picked {
    /// Paths whose names are UTF-8 text (see [`path_refusal`]).
    Paths(Vec<PathBuf>),
    /// Cancelled.
    Nothing,
    /// No chooser could open, and why.
    Failed(String),
    /// What was chosen cannot be named to the bridge ([`path_refusal`]).
    Unusable(String),
}

/// Why Kerf cannot use `path`: the bridge takes paths as text, so a name
/// that is not UTF-8 cannot be sent to it. None for any other path.
pub fn path_refusal(path: &Path) -> Option<String> {
    path.to_str().is_none().then(|| {
        format!(
            "Kerf cannot use “{}”: its name is not UTF-8",
            path.display()
        )
    })
}

fn picked(paths: Vec<PathBuf>) -> Picked {
    match paths.iter().find_map(|path| path_refusal(path)) {
        Some(refusal) => Picked::Unusable(refusal),
        None if paths.is_empty() => Picked::Nothing,
        None => Picked::Paths(paths),
    }
}

/// Asks the system's file chooser for files or a folder.
pub fn choose_paths(
    cx: &App,
    options: PathPromptOptions,
) -> impl std::future::Future<Output = Picked> + 'static + use<> {
    let asked = cx.prompt_for_paths(options);
    async move {
        match asked.await {
            Ok(Ok(Some(paths))) => picked(paths),
            Ok(Err(error)) => Picked::Failed(error.to_string()),
            _ => Picked::Nothing,
        }
    }
}

pub enum LauncherEvent {
    /// Open `project`; `starts` when the folder was no project yet, so its
    /// media comes in with it. `warnings` are shown once open.
    Open {
        project: PathBuf,
        starts: bool,
        warnings: Vec<String>,
    },
    /// Given up (Cancel or Esc with no form open) when opened over an editor.
    Cancel,
}

/// The format a new project was last given, else the standard one.
fn kept_format(prefs: &Prefs) -> Format {
    Format::ALL
        .into_iter()
        .find(|format| format.wire() == prefs.launcher_format)
        .unwrap_or(Format::Standard)
}

/// The frame rate a new project was last given, else 30.
fn kept_rate(prefs: &Prefs) -> &'static str {
    RATES
        .iter()
        .map(|(rate, _)| *rate)
        .find(|rate| *rate == prefs.launcher_rate)
        .unwrap_or("30")
}

/// The project the editor makes to start on where a new chat's place
/// cannot be kept beside the settings ([`chat_plan`]), so that it still
/// starts on a conversation and not on a question: the first free Untitled
/// where new projects go, in the format and rate last chosen.
pub fn untitled_plan(prefs: &Prefs, kerfd: Option<PathBuf>) -> Plan {
    let location = default_location(prefs);
    Plan {
        name: untitled(&location),
        location,
        template: kept_format(prefs).wire().to_owned(),
        rate: kept_rate(prefs).to_owned(),
        kerfd,
    }
}

/// The project a new chat works in until it has made something: called
/// Untitled, in the chat's `entry` (`editor_state::folders`), in the format
/// and rate last chosen. Nothing is made among the person's projects.
pub fn chat_plan(prefs: &Prefs, entry: PathBuf, kerfd: Option<PathBuf>) -> Plan {
    Plan {
        name: editor_state::folders::UNTITLED.to_owned(),
        location: entry,
        template: kept_format(prefs).wire().to_owned(),
        rate: kept_rate(prefs).to_owned(),
        kerfd,
    }
}

/// The launcher's column, and the air above it.
const COLUMN: f32 = 640.0;
const TOP: f32 = 88.0;

/// What is being begun below the ways to begin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    New,
}

impl Mode {
    /// As the launcher's way is kept in the editor's settings.
    pub fn wire(self) -> &'static str {
        match self {
            Mode::New => "new",
        }
    }

    pub fn from_wire(wire: &str) -> Option<Mode> {
        (wire == "new").then_some(Mode::New)
    }
}

pub struct LauncherView {
    prefs: Prefs,
    kerfd: Option<PathBuf>,
    focus_handle: FocusHandle,
    mode: Option<Mode>,
    name: Entity<TextInput>,
    location: Entity<TextInput>,
    format: Format,
    rate: &'static str,
    /// Frame rate disclosure is open.
    details: bool,
    recent: Vec<Recent>,
    /// The recent project Up and Down are on.
    recent_chosen: usize,
    /// What a running task says it is doing.
    busy: Option<SharedString>,
    /// Why the last thing asked could not be done.
    problem: Option<SharedString>,
    /// Settings while open over the launcher, and open count for animation id.
    settings: Option<(Entity<SettingsView>, u64)>,
    settings_opened: u64,
    /// Project-less session used by Settings over the launcher.
    session: Option<Entity<Session>>,
    /// Opened from an editor (New Project…): Cancel and Esc return to it.
    over_editor: bool,
    stops: HashMap<Stop, FocusHandle>,
    order: Vec<(Stop, FocusHandle)>,
    _task: Option<Task<()>>,
    _subscriptions: Vec<Subscription>,
}

impl EventEmitter<LauncherEvent> for LauncherView {}

impl LauncherView {
    pub fn new(prefs: Prefs, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let kerfd = editor_session::session::started_kerfd(cx);
        bind_keys(cx);
        let location = default_location(&prefs);
        let untitled = untitled(&location);
        let name = cx.new(|cx| {
            let mut input = TextInput::new(cx, "Untitled");
            input.set_text(untitled, cx);
            input
        });
        let location_input = cx.new(|cx| {
            let mut input = TextInput::new(cx, "~/Videos/Kerf");
            input.set_text(home_relative(&location), cx);
            input
        });
        let mut subscriptions = Vec::new();
        for input in [&name, &location_input] {
            subscriptions.push(cx.subscribe_in(input, window, Self::input_event));
            let handle = input.read(cx).focus_handle(cx);
            subscriptions.push(cx.on_focus(&handle, window, |_, _, cx| cx.notify()));
            subscriptions.push(cx.on_blur(&handle, window, |_, _, cx| cx.notify()));
        }
        subscriptions
            .push(cx.observe_global::<editor_session::session::UpdateGlobal>(|_, cx| cx.notify()));

        // Recent projects show immediately by folder name; document titles load off-thread.
        let recent = prefs
            .recent
            .iter()
            .map(|path| Recent::quick(path))
            .collect();
        let paths = prefs.recent.clone();
        let inspecting = cx.background_executor().spawn(async move {
            paths
                .iter()
                .map(|path| Recent::inspected(path))
                .collect::<Vec<_>>()
        });
        cx.spawn_in(window, async move |this, cx| {
            let inspected = inspecting.await;
            let _ = this.update(cx, |this, cx| {
                this.recent = inspected
                    .into_iter()
                    .filter(|recent| this.prefs.recent.contains(&recent.path))
                    .collect();
                this.recent_chosen = this.recent_chosen.min(this.recent.len().saturating_sub(1));
                cx.notify();
            });
        })
        .detach();

        let mode = Mode::from_wire(&prefs.launcher_way);
        let format = kept_format(&prefs);
        let rate = kept_rate(&prefs);
        let details = prefs.launcher_details;
        let focus_handle = cx.focus_handle();
        let stops = Stop::FIXED
            .into_iter()
            .map(|stop| (stop, cx.focus_handle()))
            .collect();
        match mode {
            Some(Mode::New) => {
                let name_focus = name.focus_handle(cx);
                window.focus(&name_focus, cx);
            }
            None => window.focus(&focus_handle, cx),
        }
        Self {
            prefs,
            kerfd,
            focus_handle,
            mode,
            name,
            location: location_input,
            format,
            rate,
            details,
            recent,
            recent_chosen: 0,
            busy: None,
            problem: None,
            settings: None,
            settings_opened: 0,
            session: None,
            over_editor: false,
            stops,
            order: Vec::new(),
            _task: None,
            _subscriptions: subscriptions,
        }
    }

    pub fn with_kerfd(mut self, kerfd: Option<PathBuf>) -> Self {
        if kerfd.is_some() {
            self.kerfd = kerfd;
        }
        self
    }

    pub fn over_editor(mut self) -> Self {
        self.over_editor = true;
        self
    }

    fn cancel(&mut self, cx: &mut Context<Self>) {
        if self.over_editor {
            cx.emit(LauncherEvent::Cancel);
        }
    }

    pub fn kerfd(&self) -> Option<&Path> {
        self.kerfd.as_deref()
    }

    pub fn say(&mut self, problem: impl Into<SharedString>, cx: &mut Context<Self>) {
        self.problem = Some(problem.into());
        cx.notify();
    }

    pub fn show_settings(&mut self, page: Page, window: &mut Window, cx: &mut Context<Self>) {
        if let Some((settings, _)) = &self.settings {
            settings.update(cx, |settings, cx| settings.show_page(page, cx));
            return;
        }
        let session = match &self.session {
            Some(session) => session.clone(),
            None => {
                let session =
                    Session::open(None, self.kerfd.clone(), self.prefs.clone(), window, cx);
                self.session = Some(session.clone());
                session
            }
        };
        let settings = cx.new(|cx| SettingsView::new_at(session, page, window, cx));
        cx.subscribe_in(
            &settings,
            window,
            |this, _, event: &SettingsEvent, window, cx| match event {
                SettingsEvent::Dismiss => this.close_settings(window, cx),
            },
        )
        .detach();
        let settings_focus = settings.focus_handle(cx);
        window.focus(&settings_focus, cx);
        self.settings_opened += 1;
        self.settings = Some((settings, self.settings_opened));
        cx.notify();
    }

    fn close_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.settings = None;
        self.prefs.refresh();
        bind_keys(cx);
        window.focus(&self.focus_handle, cx);
        cx.notify();
    }

    fn command(&mut self, action: &RunCommand, window: &mut Window, cx: &mut Context<Self>) {
        match action.id.as_ref() {
            "app.preferences" if self.settings.is_some() => self.close_settings(window, cx),
            "app.preferences" => self.show_settings(Page::Chat, window, cx),
            "help.about" => self.show_settings(Page::About, window, cx),
            "app.quit" => cx.quit(),
            "file.openProject" => self.open_folder(window, cx),
            "file.newProject" if self.mode != Some(Mode::New) => {
                self.choose_mode(Mode::New, window, cx)
            }
            _ => {}
        }
    }

    fn settings_over(&self, window: &Window) -> Option<gpui::AnyElement> {
        let (settings, opened) = self.settings.as_ref()?;
        let (width, height) = crate::settings::MOST;
        let placed = ui::modal_bounds(gpui::size(px(width), px(height)), window.viewport_size());
        Some(
            div()
                .id("launcher-scrim")
                .absolute()
                .inset_0()
                .bg(theme::with_alpha(theme::scrim(), theme::motion::SCRIM))
                .occlude()
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .child(
                    div()
                        .absolute()
                        .left(placed.origin.x)
                        .top(placed.origin.y)
                        .w(placed.size.width)
                        .h(placed.size.height)
                        .child(
                            div()
                                .relative()
                                .size_full()
                                .rounded(px(radius::PANEL))
                                .overflow_hidden()
                                .border_1()
                                .border_color(theme::line2())
                                .shadow_2xl()
                                .child(settings.clone())
                                .with_animation(
                                    ("launcher-settings-rise", *opened),
                                    motion::animation(theme::motion::PAGE),
                                    |body, t| {
                                        body.top(px(theme::motion::PAGE_RISE * (1.0 - t)))
                                            .opacity(0.2 + 0.8 * t)
                                    },
                                ),
                        ),
                )
                .into_any_element(),
        )
    }

    fn input_event(
        &mut self,
        _: &Entity<TextInput>,
        event: &InputEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match event {
            InputEvent::Changed => {
                self.problem = None;
                cx.notify();
            }
            InputEvent::Submit => self.choose(window, cx),
            InputEvent::Cancel => self.back(window, cx),
        }
    }

    fn back(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match launcher_escape(self.mode.is_some(), self.busy.is_some(), self.over_editor) {
            LauncherEscape::PutFormAway => {
                self.mode = None;
                self.problem = None;
            }
            LauncherEscape::GiveBack => return self.cancel(cx),
            LauncherEscape::Nothing => {}
        }
        window.focus(&self.focus_handle, cx);
        cx.notify();
    }

    fn remember(&mut self, way: Option<Mode>) {
        self.prefs.refresh();
        self.prefs.launcher_way = way.map(Mode::wire).unwrap_or_default().to_owned();
        self.prefs.launcher_format = self.format.wire().to_owned();
        self.prefs.launcher_rate = self.rate.to_owned();
        self.prefs.launcher_details = self.details;
        self.prefs.save();
    }

    fn open(
        &mut self,
        project: PathBuf,
        starts: Option<bool>,
        warnings: Vec<String>,
        cx: &mut Context<Self>,
    ) {
        let starts = starts.unwrap_or_else(|| editor_state::folders::needs_start(&project));
        cx.emit(LauncherEvent::Open {
            project,
            starts,
            warnings,
        });
    }

    fn open_folder(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.busy.is_some() {
            return;
        }
        let chosen = choose_paths(
            cx,
            PathPromptOptions {
                files: false,
                directories: true,
                multiple: false,
                prompt: Some("Open".into()),
            },
        );
        cx.spawn_in(window, async move |this, cx| {
            let folder = match chosen.await {
                Picked::Paths(paths) => paths.into_iter().next(),
                Picked::Failed(error) => {
                    let _ = this.update(cx, |this, cx| {
                        this.say(format!("No folder chooser could open: {error}"), cx)
                    });
                    None
                }
                Picked::Unusable(words) => {
                    let _ = this.update(cx, |this, cx| this.say(words, cx));
                    None
                }
                Picked::Nothing => None,
            };
            let Some(folder) = folder else {
                return;
            };
            let Ok(asked) = this.update_in(cx, |this, window, cx| {
                this.ask_to_start(folder.clone(), window, cx)
            }) else {
                return;
            };
            let starts = match asked {
                None => false,
                Some(answer) => match answer.await {
                    Ok(0) => true,
                    _ => return,
                },
            };
            let _ = this.update(cx, |this, cx| {
                this.open(folder, Some(starts), Vec::new(), cx)
            });
        })
        .detach();
    }

    fn ask_to_start(
        &mut self,
        folder: PathBuf,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<impl std::future::Future<Output = Result<usize, impl Sized + use<>>> + use<>> {
        if !editor_state::folders::needs_start(&folder) {
            return None;
        }
        Some(window.prompt(
            PromptLevel::Info,
            &format!("“{}” is not a project yet.", folder_of(&folder)),
            Some("Start one here, with its media?"),
            &[PromptButton::ok("Start"), PromptButton::cancel("Cancel")],
            cx,
        ))
    }

    fn head(&self, window: &Window, cx: &Context<Self>) -> impl IntoElement + use<> {
        div()
            .flex()
            .items_start()
            .child(img(app_icon()).size(px(56.0)).flex_none())
            .child(div().flex_1())
            .child(
                self.ring(
                    Stop::Settings,
                    window,
                    ui::button("launcher-settings", "Settings…")
                        .ghost()
                        .icon(Icon::Gear)
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.show_settings(Page::Chat, window, cx)
                        })),
                ),
            )
            .when(self.over_editor, |head| {
                head.child(
                    self.ring(
                        Stop::Cancel,
                        window,
                        ui::button("launcher-cancel", "Cancel")
                            .tooltip("Back to the project")
                            .key("Esc")
                            .on_click(cx.listener(|this, _, _, cx| this.cancel(cx))),
                    ),
                )
            })
    }
}

impl Render for LauncherView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.arrange(cx);
        let mode = self.mode;
        let settings = self.settings_over(window);
        let form = mode.map(|mode| self.form(mode, window, cx));
        let update = crate::settings::update_button("launcher-update", None, cx);
        let bottom_pad = if update.is_some() { 96.0 } else { 48.0 };
        let column = div()
            .id("launcher")
            .size_full()
            .overflow_y_scroll()
            .bg(theme::surround())
            .font(theme::ui_font(FontWeight::NORMAL))
            .text_color(theme::ink())
            .flex()
            .flex_col()
            .items_center()
            .child(
                div()
                    .w_full()
                    .max_w(px(COLUMN + 2.0 * theme::space::S16))
                    .px(px(theme::space::S16))
                    .pt(px(TOP))
                    .pb(px(bottom_pad))
                    .flex()
                    .flex_col()
                    .child(self.head(window, cx))
                    .child(ui::label("What are we making?", text::DISPLAY, theme::ink()).mt(px(20.0)))
                    .child(
                        ui::label(
                            "A project is a folder with its project.kerf and media. Kerf keeps it as you work.",
                            text::BODY,
                            theme::ink3(),
                        )
                        .mt(px(theme::space::S4)),
                    )
                    .child(self.ways(window, cx))
                    .children(form)
                    .children(self.status())
                    .child(self.recent_list(window, cx))
                    .with_animation("launcher-rise", motion::animation(theme::motion::RISE), |column, t| {
                        column.opacity(t).relative().top(px(theme::motion::PAGE_RISE * (1.0 - t)))
                    }),
            );
        div()
            .key_context(WORKSPACE)
            .on_action(cx.listener(Self::command))
            .relative()
            .size_full()
            .child(self.with_keys(column, cx))
            .when_some(update, |root, button| {
                root.child(
                    div()
                        .absolute()
                        .bottom(px(theme::space::S16))
                        .left(px(theme::space::S16))
                        .w(px(248.0))
                        .child(button),
                )
            })
            .children(settings)
    }
}

/// A row of a list coming in `index` places after the first.
fn staggered(index: usize) -> gpui::Animation {
    let delay = theme::motion::POP_STAGGER * index.min(12) as u32;
    let whole = delay + theme::motion::POP;
    let start = delay.as_secs_f32() / whole.as_secs_f32();
    gpui::Animation::new(motion::duration(whole).max(Duration::from_millis(1))).with_easing(
        move |t| {
            if motion::reduced() || t >= 1.0 {
                1.0
            } else if t <= start {
                0.0
            } else {
                motion::ease((t - start) / (1.0 - start))
            }
        },
    )
}

/// Kerf's icon, in colour.
pub(crate) fn app_icon() -> Arc<gpui::Image> {
    static ICON: OnceLock<Arc<gpui::Image>> = OnceLock::new();
    ICON.get_or_init(|| {
        Arc::new(gpui::Image::from_bytes(
            gpui::ImageFormat::Png,
            include_bytes!("../../../assets/icon/industrial-kerf-128.png").to_vec(),
        ))
    })
    .clone()
}
