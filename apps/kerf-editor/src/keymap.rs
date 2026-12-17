//! The assembly: binding a keymap (the registry's shortcuts, the kit's
//! keys and each view's own) and building the menu bar from the registry.
//! Both name the views whose actions they reach; the views reach them
//! through [`Assembly`].

use editor_session::commands::{
    catalog, recent_rows, Assembly, ClearRecent, Command, Escape, HideApp, HideOtherApps,
    MenuStates, NoRecent, OpenRecent, RecentMissing, RunCommand, ShowAllApps, Unavailable,
    WORKSPACE,
};
use gpui::{Action, App, KeyBinding, KeyBindingContextPredicate, NoAction, SharedString};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// The application menu (macOS): About Kerf; Settings…; Services ▸; Hide
/// Industrial Kerf, Hide Others and Show All; Quit: the items and order a
/// Mac application's own menu has, so they are where people look for them.
pub fn app_menu() -> gpui::Menu {
    gpui::Menu {
        name: "Industrial Kerf".into(),
        items: vec![
            gpui::MenuItem::action("About Kerf", RunCommand::new("help.about")),
            gpui::MenuItem::separator(),
            gpui::MenuItem::action("Settings…", RunCommand::new("app.preferences")),
            gpui::MenuItem::separator(),
            gpui::MenuItem::os_submenu("Services", gpui::SystemMenuType::Services),
            gpui::MenuItem::separator(),
            gpui::MenuItem::action("Hide Industrial Kerf", HideApp),
            gpui::MenuItem::action("Hide Others", HideOtherApps),
            gpui::MenuItem::action("Show All", ShowAllApps),
            gpui::MenuItem::separator(),
            gpui::MenuItem::action("Quit Industrial Kerf", RunCommand::new("app.quit")),
        ],
        disabled: false,
    }
}

/// The keys of the application menu's own rows on macOS, whatever the
/// keymap says: ⌘H hides the editor, ⌥⌘H the other applications. Elsewhere
/// the system has no such rows, and none are bound.
pub fn app_menu_bindings() -> Vec<KeyBinding> {
    if !cfg!(target_os = "macos") {
        return Vec::new();
    }
    vec![
        KeyBinding::new("cmd-h", HideApp, None),
        KeyBinding::new("alt-cmd-h", HideOtherApps, None),
    ]
}

/// Whether the application menu's own rows are answered already.
struct AppMenuAnswered;

impl gpui::Global for AppMenuAnswered {}

/// Answers the application menu's own rows, in every window and with none
/// open: Hide, Hide Others and Show All, by the system. Once is enough.
pub fn answer_app_menu(cx: &mut App) {
    if cx.has_global::<AppMenuAnswered>() {
        return;
    }
    cx.set_global(AppMenuAnswered);
    cx.on_action(|_: &HideApp, cx| cx.hide());
    cx.on_action(|_: &HideOtherApps, cx| cx.hide_other_apps());
    cx.on_action(|_: &ShowAllApps, cx| cx.unhide_other_apps());
}

/// Edit ▸ Keyboard Shortcuts in the menu bar: one row for each
/// keymap, by the name Settings gives it, the one in use (`keymap`,
/// as the registry names it) ticked ("✓ ", since a menu bar's rows here
/// carry no tick of their own). Choosing one saves it, as Settings does
/// (`sidebar::ChooseKeymap`, which the window carries out), and the menus
/// are set again with it.
pub fn keymap_menu(keymap: &str) -> gpui::Menu {
    let items = editor_state::prefs::Keymap::ALL
        .into_iter()
        .map(|choice| {
            let name = if choice.wire() == keymap {
                format!("✓ {}", choice.label())
            } else {
                choice.label().to_owned()
            };
            gpui::MenuItem::action(
                name,
                editor_sidebar::sidebar::ChooseKeymap { keymap: choice },
            )
        })
        .collect();
    gpui::Menu {
        name: "Keyboard Shortcuts".into(),
        items,
        disabled: false,
    }
}

/// What a menu row of a command says: its label, ticked ("✓ ") while it
/// is on, since a menu bar's rows here carry no tick of their own.
pub fn menu_label(command: &Command, checked: bool) -> String {
    if command.checkable && checked {
        format!("✓ {}", command.label)
    } else {
        command.label.clone()
    }
}

/// File ▸ Open Recent, as a menu: the rows of [`recent_rows`] ("✓" before
/// the one open here, since a menu bar's rows here carry no check of their
/// own), "No Recent Projects" when there are none, then Clear Menu.
pub fn recent_menu(recent: &[PathBuf], current: Option<&Path>) -> gpui::Menu {
    let rows = recent_rows(recent, current);
    let mut items: Vec<gpui::MenuItem> = rows
        .iter()
        .map(|row| {
            let name = if row.current {
                format!("✓ {}", row.name)
            } else {
                row.name.clone()
            };
            if row.missing {
                gpui::MenuItem::action(name, RecentMissing)
            } else {
                gpui::MenuItem::action(
                    name,
                    OpenRecent {
                        path: row.path.to_string_lossy().into_owned().into(),
                    },
                )
            }
        })
        .collect();
    if items.is_empty() {
        items.push(gpui::MenuItem::action("No Recent Projects", NoRecent));
    }
    items.push(gpui::MenuItem::separator());
    // With nothing to clear, Clear Menu is greyed as the empty row is.
    items.push(if rows.is_empty() {
        gpui::MenuItem::action("Clear Menu", NoRecent)
    } else {
        gpui::MenuItem::action("Clear Menu", ClearRecent)
    });
    gpui::Menu {
        name: "Open Recent".into(),
        items,
        disabled: false,
    }
}

/// Whether a keystroke has no modifier but Shift: typing it in a field
/// types it, so it is unbound there.
fn plain(keystroke: &str) -> bool {
    let first = keystroke.split(' ').next().unwrap_or(keystroke);
    !["secondary-", "ctrl-", "alt-", "super-", "cmd-"]
        .iter()
        .any(|modifier| first.contains(modifier))
}

/// Loads a dynamic or `secondary-`-bearing keybinding using the host OS.
fn load_binding<A: Action>(
    keystrokes: &str,
    action: A,
    predicate: Option<Rc<KeyBindingContextPredicate>>,
    cx: &App,
) -> Option<KeyBinding> {
    KeyBinding::load(keystrokes, Box::new(action), predicate, false, None, cx).ok()
}

/// Binds every command's shortcuts in `keymap`. The first time, it
/// sets itself and [`menus_with_states`] as the [`Assembly`].
pub fn bind(keymap: &str, cx: &mut App) {
    if !cx.has_global::<Assembly>() {
        cx.set_global(Assembly {
            bind,
            menus: menus_with_states,
        });
    }
    answer_app_menu(cx);
    cx.clear_key_bindings();
    cx.bind_keys(editor_ui::input::key_bindings());
    cx.bind_keys(editor_chat::chat::key_bindings());
    cx.bind_keys(editor_ui::ui::key_bindings());
    editor_ui::ui::follow_tab(WORKSPACE, cx);
    let workspace_ctx = KeyBindingContextPredicate::parse(WORKSPACE)
        .ok()
        .map(Rc::new);
    let input_ctx = KeyBindingContextPredicate::parse(editor_ui::input::CONTEXT)
        .ok()
        .map(Rc::new);
    let mut bindings = Vec::new();
    for command in catalog(keymap) {
        let id: SharedString = command.id.clone().into();
        for shortcut in &command.keys {
            let Some(keystroke) = editor_state::shortcuts::keystroke(shortcut) else {
                continue;
            };
            // Plain Escape is reserved for dismissing menus, popovers, and
            // preview renders; rejecting a proposal uses the card, menu, or palette.
            if command.id == "proposal.reject" && keystroke == "escape" {
                continue;
            }
            let Some(binding) = load_binding(
                &keystroke,
                RunCommand { id: id.clone() },
                workspace_ctx.clone(),
                cx,
            ) else {
                continue;
            };
            bindings.push(binding);
            if plain(&keystroke)
                && let Some(unbind) = load_binding(&keystroke, NoAction, input_ctx.clone(), cx)
            {
                bindings.push(unbind);
            }
        }
    }
    // What the window answers to whatever the keymap says.
    bindings.extend(load_binding(
        "secondary-,",
        RunCommand::new("app.preferences"),
        workspace_ctx.clone(),
        cx,
    ));
    bindings.extend(load_binding(
        "secondary-q",
        RunCommand::new("app.quit"),
        None,
        cx,
    ));
    bindings.extend(load_binding(
        "secondary-shift-p",
        editor_session::palette::OpenPalette,
        workspace_ctx,
        cx,
    ));
    bindings.push(KeyBinding::new("escape", Escape, Some(WORKSPACE)));
    // The application menu's Hide and Hide Others (macOS).
    bindings.extend(app_menu_bindings());
    bindings.push(KeyBinding::new(
        "up",
        editor_session::palette::Previous,
        Some(editor_session::palette::CONTEXT),
    ));
    bindings.push(KeyBinding::new(
        "down",
        editor_session::palette::Next,
        Some(editor_session::palette::CONTEXT),
    ));
    cx.bind_keys(bindings);
    // What the views bind of their own, which binding a keymap cleared.
    editor_stage::stage::bind_keys(cx);
    editor_sidebar::sidebar::bind_keys(cx);
    // Esc puts away what is open over the window before the window's own Esc.
    editor_launcher::settings::bind_close(cx);
    let recent = editor_state::prefs::Prefs::load().recent;
    cx.set_menus(menus_with(keymap, &recent, None));
}

/// The registry's menus, for a menu bar (macOS draws it; elsewhere the
/// command palette and the shortcuts reach the same commands), with no
/// recent project in File ▸ Open Recent.
pub fn menus(keymap: &str) -> Vec<gpui::Menu> {
    menus_with(keymap, &[], None)
}

/// [`menus`], File ▸ Open Recent following Open Project with `recent`
/// ([`recent_menu`], `current` checked).
pub fn menus_with(keymap: &str, recent: &[PathBuf], current: Option<&Path>) -> Vec<gpui::Menu> {
    menus_with_states(keymap, recent, current, &MenuStates::default())
}

/// [`menus_with`], each row of the registry's greyed while it cannot run
/// and ticked while it is on, as `states` says ([`menu_label`]).
pub fn menus_with_states(
    keymap: &str,
    recent: &[PathBuf],
    current: Option<&Path>,
    states: &MenuStates,
) -> Vec<gpui::Menu> {
    let commands = catalog(keymap);
    let order: Vec<String> = kerf_bridge::commands_catalog(keymap)["menus"]
        .as_array()
        .map(|menus| {
            menus
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let mut menus = vec![app_menu()];
    for menu in order {
        let mut items = Vec::new();
        let mut group = None;
        for command in commands.iter().filter(|command| command.menu == menu) {
            if matches!(
                command.id.as_str(),
                "app.quit" | "app.preferences" | "help.about"
            ) {
                continue;
            }
            if group.is_some_and(|group| group != command.group) {
                items.push(gpui::MenuItem::separator());
            }
            group = Some(command.group);
            let label = menu_label(command, states.checked.contains(&command.id));
            items.push(if states.unavailable.contains(&command.id) {
                gpui::MenuItem::action(label, Unavailable)
            } else {
                gpui::MenuItem::action(
                    label,
                    RunCommand {
                        id: command.id.clone().into(),
                    },
                )
            });
            if command.id == "file.openProject" {
                items.push(gpui::MenuItem::submenu(recent_menu(recent, current)));
            }
        }
        // The keymaps to choose from, at Edit's foot.
        if menu == "Edit" && !items.is_empty() {
            items.push(gpui::MenuItem::separator());
            items.push(gpui::MenuItem::submenu(keymap_menu(keymap)));
        }
        if !items.is_empty() {
            menus.push(gpui::Menu {
                name: menu.into(),
                items,
                disabled: false,
            });
        }
    }
    menus
}
