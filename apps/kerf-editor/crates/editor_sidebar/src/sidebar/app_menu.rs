//! The app's menu, opened from the account at the sidebar's foot (or the
//! toolbar's ⋯ while the sidebar is away), built as rows of data first:
//! Settings…, Account…; Import…; View ▸ (Sidebar, Preview, Safe Zones,
//! Viewer Zoom ▸, Keyboard ▸); the registry's menus where there is no menu
//! bar; Sign Out while signed in. And the actions its rows dispatch that
//! the window carries out.

use editor_session::commands::{OpenRecent, RunCommand};
use editor_state::prefs::Keymap;
use editor_ui::icons::Icon;
use editor_ui::ui;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Choose the keymap the editor answers to (the app's menu, View ▸ Keyboard).
#[derive(Clone, Debug, PartialEq, gpui::Action)]
#[action(namespace = kerf, no_json)]
pub struct ChooseKeymap {
    pub keymap: Keymap,
}

/// What a row of the app's menu does, chosen.
#[derive(Clone, Debug, PartialEq)]
pub enum AppDoes {
    /// Nothing: words that say how something stands.
    Nothing,
    /// The registry's command (or one the window carries out) by its id.
    Command(String),
    /// The viewer's render pass (all 8 `Pass::ALL` modes).
    ViewerPass(kerf_bridge::Pass),
    /// The viewer's zoom, a percent of the frame's own pixels; 0 fits it.
    Zoom(u32),
    Keymap(Keymap),
    /// A recent project, in place of this one.
    Recent(PathBuf),
    ClearRecent,
}

impl AppDoes {
    /// The action it dispatches from where the keys are (the window).
    pub fn action(&self) -> Option<Box<dyn gpui::Action>> {
        Some(match self {
            AppDoes::Nothing => return None,
            AppDoes::Command(id) => Box::new(RunCommand {
                id: id.clone().into(),
            }),
            AppDoes::ViewerPass(pass) => {
                Box::new(editor_stage::stage::SetViewerPass { pass: *pass })
            }
            AppDoes::Zoom(percent) => Box::new(editor_stage::stage::SetZoom { percent: *percent }),
            AppDoes::Keymap(keymap) => Box::new(ChooseKeymap { keymap: *keymap }),
            AppDoes::Recent(path) => Box::new(OpenRecent {
                path: path.to_string_lossy().into_owned().into(),
            }),
            AppDoes::ClearRecent => Box::new(editor_session::commands::ClearRecent),
        })
    }
}

/// A row of the app's menu, as it shows: its words, icon and key, whether
/// it is ticked or greyed (with why in its tip), and the rows it opens.
#[derive(Clone, Debug, PartialEq)]
pub struct AppRow {
    pub words: String,
    pub icon: Option<Icon>,
    pub key: Option<String>,
    pub checked: bool,
    pub disabled: bool,
    pub tip: Option<String>,
    /// A line goes before it.
    pub separated: bool,
    pub does: AppDoes,
    /// A submenu's rows.
    pub rows: Vec<AppRow>,
}

impl AppRow {
    fn new(words: impl Into<String>, does: AppDoes) -> Self {
        Self {
            words: words.into(),
            icon: None,
            key: None,
            checked: false,
            disabled: false,
            tip: None,
            separated: false,
            does,
            rows: Vec::new(),
        }
    }

    fn icon(mut self, icon: Icon) -> Self {
        self.icon = Some(icon);
        self
    }

    fn separated(mut self) -> Self {
        self.separated = true;
        self
    }

    fn submenu(words: impl Into<String>, rows: Vec<AppRow>) -> Self {
        Self {
            rows,
            ..Self::new(words, AppDoes::Nothing)
        }
    }

    /// Words that say how something stands: greyed, chosen by nothing.
    fn note(words: impl Into<String>) -> Self {
        Self {
            disabled: true,
            ..Self::new(words, AppDoes::Nothing)
        }
    }
}

/// What the app's menu is built from: how the window and its commands
/// stand ([`app_rows`]).
pub struct AppMenuInput<'a> {
    pub keymap: Keymap,
    /// The registry's commands in the keymap in use ([`editor_session::commands::catalog`]),
    /// and its menus in order.
    pub commands: &'a [editor_session::commands::Command],
    pub menus: &'a [String],
    /// Why each command cannot run now (`kerf_bridge::commands_states`).
    pub states: &'a Value,
    /// The checkable commands that are on.
    pub checked: &'a std::collections::BTreeSet<String>,
    /// The active viewer render pass (`Pass::Picture` by default).
    pub viewer_pass: kerf_bridge::Pass,
    /// The viewer's zoom (0 fits).
    pub zoom: f32,
    /// The system draws the registry's menus in a menu bar (macOS):
    /// they are not repeated here.
    pub menu_bar: bool,
    pub recent: &'a [PathBuf],
    pub current: Option<&'a Path>,
}

/// The row for the registry's command `id`, in `words` (its own label
/// when None): its key, ticked while on, greyed with why while it cannot
/// run.
fn command_row(input: &AppMenuInput, id: &str, words: Option<&str>) -> AppRow {
    let command = input.commands.iter().find(|command| command.id == id);
    let reason = editor_session::palette::unavailable(input.states, id).map(str::to_owned);
    AppRow {
        key: command
            .and_then(|command| command.keys.first())
            .map(|key| editor_state::shortcuts::shown_keys(key)),
        checked: command.is_some_and(|command| command.checkable) && input.checked.contains(id),
        disabled: reason.is_some(),
        tip: reason,
        ..AppRow::new(
            words
                .map(str::to_owned)
                .or_else(|| command.map(|command| command.label.clone()))
                .unwrap_or_else(|| id.to_owned()),
            AppDoes::Command(id.to_owned()),
        )
    }
}

/// The app's menu: Settings…; Import…; View ▸ (Sidebar, Preview, Safe
/// Zones, Viewer Pass ▸, Viewer Zoom ▸, Keyboard ▸); where there is no menu bar, the
/// registry's menus (File ▸ … Help ▸).
pub fn app_rows(input: &AppMenuInput) -> Vec<AppRow> {
    let mut rows = vec![
        command_row(input, "app.preferences", Some("Settings…")).icon(Icon::Gear),
        command_row(input, "file.import", Some("Import…"))
            .icon(Icon::Import)
            .separated(),
        AppRow::submenu("View", view_rows(input)).icon(Icon::Eye),
    ];
    if !input.menu_bar {
        let mut first = true;
        for menu in input.menus {
            let menu_rows = registry_rows(input, menu);
            if menu_rows.is_empty() {
                continue;
            }
            let mut row = AppRow::submenu(menu.clone(), menu_rows);
            row.separated = std::mem::take(&mut first);
            rows.push(row);
        }
    }
    rows
}

/// View ▸: Sidebar, Preview, Safe Zones, Cue Pass, Interactions, Viewer Pass, Viewer Zoom, and Keyboard.
fn view_rows(input: &AppMenuInput) -> Vec<AppRow> {
    let mut rows = vec![
        command_row(input, "view.sidebar", Some("Sidebar")),
        command_row(input, "view.picture", Some("Preview")),
    ];
    rows.push(command_row(input, "view.safeZones", Some("Safe Zones")).separated());
    rows.push(command_row(input, "view.cuePass", Some("Cue Pass")));
    rows.push(command_row(
        input,
        "view.interactions",
        Some("Interactions"),
    ));
    rows.push(command_row(input, "view.inspector", Some("Inspector")));
    let passes = kerf_bridge::Pass::ALL
        .into_iter()
        .map(|pass| AppRow {
            checked: pass == input.viewer_pass,
            ..AppRow::new(pass.title(), AppDoes::ViewerPass(pass))
        })
        .collect();
    rows.push(AppRow::submenu("Viewer Pass", passes));
    let zooms = editor_stage::stage::ZOOMS
        .into_iter()
        .map(|zoom| AppRow {
            checked: (zoom - input.zoom).abs() < 1e-3,
            ..AppRow::new(
                editor_stage::stage::zoom_words(zoom),
                AppDoes::Zoom((zoom * 100.0).round() as u32),
            )
        })
        .collect();
    rows.push(AppRow::submenu("Viewer Zoom", zooms));
    let keymaps = Keymap::ALL
        .into_iter()
        .map(|keymap| AppRow {
            checked: keymap == input.keymap,
            ..AppRow::new(keymap.label(), AppDoes::Keymap(keymap))
        })
        .collect();
    rows.push(AppRow::submenu("Keyboard", keymaps).separated());
    rows
}

/// The registry's menu `menu` as rows, a line between its groups; File ▸
/// Open Recent after Open Project, as the menu bar has it.
fn registry_rows(input: &AppMenuInput, menu: &str) -> Vec<AppRow> {
    let mut rows = Vec::new();
    let mut group = None;
    for command in input.commands.iter().filter(|command| command.menu == menu) {
        let mut row = command_row(input, &command.id, None);
        row.separated = group.is_some_and(|group| group != command.group);
        group = Some(command.group);
        rows.push(row);
        if command.id == "file.openProject" {
            rows.push(AppRow::submenu("Open Recent", recent_rows(input)));
        }
    }
    rows
}

/// File ▸ Open Recent: each recent project (the one open here ticked, one
/// whose folder is gone greyed), "No Recent Projects" when there are none,
/// then Clear Menu.
fn recent_rows(input: &AppMenuInput) -> Vec<AppRow> {
    let recent = editor_session::commands::recent_rows(input.recent, input.current);
    let mut rows: Vec<AppRow> = recent
        .iter()
        .map(|row| AppRow {
            checked: row.current,
            disabled: row.missing,
            tip: Some(if row.missing {
                editor_session::palette::RECENT_GONE.to_owned()
            } else {
                row.path.display().to_string()
            }),
            ..AppRow::new(row.name.clone(), AppDoes::Recent(row.path.clone()))
        })
        .collect();
    if rows.is_empty() {
        rows.push(AppRow::note("No Recent Projects"));
    }
    rows.push(AppRow {
        disabled: recent.is_empty(),
        ..AppRow::new("Clear Menu", AppDoes::ClearRecent).separated()
    });
    rows
}

/// `rows` as the kit's menu rows: each, chosen, dispatches what it does
/// from where the keys go back to once the menu has gone.
pub fn app_menu_items(rows: &[AppRow]) -> Vec<ui::MenuItem> {
    rows.iter()
        .map(|row| {
            let mut item = ui::MenuItem::new(row.words.clone())
                .checked(row.checked)
                .disabled(row.disabled);
            if let Some(icon) = row.icon {
                item = item.icon(icon);
            }
            if let Some(key) = &row.key {
                item = item.key(key.clone());
            }
            if let Some(tip) = &row.tip {
                item = item.tip(tip.clone());
            }
            if row.separated {
                item = item.separated();
            }
            if !row.rows.is_empty() {
                item = item.submenu(app_menu_items(&row.rows));
            }
            let does = row.does.clone();
            item.on_choose(move |window, cx| {
                if let Some(action) = does.action() {
                    window.dispatch_action(action, cx);
                }
            })
        })
        .collect()
}
