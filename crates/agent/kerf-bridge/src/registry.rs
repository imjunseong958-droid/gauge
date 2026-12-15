//! The editor's command registry. Every editor action is a command with a
//! stable id, a label, its place in the menus, shortcuts in each keymap, and
//! an enabled predicate that says why it is unavailable. Frontends build
//! their menus, shortcuts, and toolbars from the registry.
//!
//! Engine commands resolve to the bridge request that carries them out, so a
//! menu item, a shortcut, a timeline gesture, and later an agent all run the
//! same command. Frontend commands (dialogs, playback, view settings) are
//! carried out by the frontend; the registry still owns their metadata and
//! enabled state.

use kerf_protocol::{ProjectionStatus, RenderQuality};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// Where a command is carried out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Resolves to a bridge request with [`run`].
    Engine,
    /// Carried out by the frontend.
    Frontend,
}

/// Where a command's shortcuts apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    /// Anywhere in the editor window.
    Window,
    /// Only while the timeline has focus, so typing elsewhere is unaffected.
    Timeline,
}

/// The menus, in menu-bar order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Menu {
    File,
    Edit,
    Clip,
    Sequence,
    Markers,
    Playback,
    View,
    Window,
    Help,
}

pub const MENUS: &[Menu] = &[
    Menu::File,
    Menu::Edit,
    Menu::Clip,
    Menu::Sequence,
    Menu::Markers,
    Menu::Playback,
    Menu::View,
    Menu::Window,
    Menu::Help,
];

/// The state of the editor a command reads: what the frontend shows.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Context {
    pub connected: bool,
    pub revision: u64,
    pub can_undo: bool,
    pub can_redo: bool,
    /// Native playback cannot show the sequence; a rendered preview is needed.
    pub preview_required: bool,
    /// A preview render can be started now.
    pub preview_renderable: bool,
    /// The agent's pending proposal.
    pub proposal: Option<ProposalState>,
    /// The agent is working on a request.
    pub agent_busy: bool,
    /// Why the agent's connection cannot take requests: `noKey` for one's own
    /// key, or a Kerf Cloud access state such as `signedOut`. Absent when it
    /// can.
    pub ai_access: Option<String>,
    /// Diverged when project.kerf changed outside Kerf since the editor
    /// last wrote it.
    pub projection_status: Option<ProjectionStatus>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ProposalState {
    pub id: String,
    /// Why it cannot be accepted as it is, such as being out of date.
    pub blocked: Option<String>,
}

type Check = fn(&Context) -> Result<(), &'static str>;

pub struct Command {
    pub id: &'static str,
    pub label: &'static str,
    /// The menu it appears in; `None` for gestures and toolbar controls.
    pub menu: Option<Menu>,
    /// Commands of one menu and group sit together, with a separator
    /// before the next group.
    pub group: u8,
    pub kind: Kind,
    pub scope: Scope,
    pub checkable: bool,
    /// Its parameters, for frontends and agents. Omitted parameters come
    /// from the context.
    pub params: &'static str,
    /// Shortcuts in the Kerf keymap, written like `Ctrl+Shift+Z`: `Ctrl` is
    /// ⌘ on macOS and `Meta` is ⌃. Each frontend turns them into its own
    /// key bindings.
    pub keys: &'static [&'static str],
    enabled: Check,
}

impl Command {
    /// Ok when the command can run in this context without parameters;
    /// otherwise why not.
    pub fn enabled(&self, context: &Context) -> Result<(), &'static str> {
        (self.enabled)(context)
    }
}

const OFFLINE: &str = "Waiting for the project connection";

fn always(_: &Context) -> Result<(), &'static str> {
    Ok(())
}

fn connected(context: &Context) -> Result<(), &'static str> {
    if context.connected {
        Ok(())
    } else {
        Err(OFFLINE)
    }
}

fn can_undo(context: &Context) -> Result<(), &'static str> {
    connected(context)?;
    if context.can_undo {
        Ok(())
    } else {
        Err("Nothing to undo")
    }
}

fn can_redo(context: &Context) -> Result<(), &'static str> {
    connected(context)?;
    if context.can_redo {
        Ok(())
    } else {
        Err("Nothing to redo")
    }
}

fn can_render_preview(context: &Context) -> Result<(), &'static str> {
    connected(context)?;
    if context.preview_renderable {
        Ok(())
    } else if context.preview_required {
        Err("A preview cannot be rendered right now")
    } else {
        Err("The timeline plays without a rendered preview")
    }
}

fn can_accept(context: &Context) -> Result<(), &'static str> {
    connected(context)?;
    match &context.proposal {
        None => Err("There is no proposal to review"),
        Some(ProposalState {
            blocked: Some(why), ..
        }) if why == STALE => Err(
            "The edit changed under this proposal: bring it forward (Clip menu), or ask Kerf to prepare it again",
        ),
        Some(ProposalState {
            blocked: Some(_), ..
        }) => Err("Ask Kerf to prepare this proposal again"),
        Some(_) => Ok(()),
    }
}

/// How a proposal is blocked when the edit has changed under it.
const STALE: &str = "stale";

/// A proposal the edit changed under can be brought onto the edit as it is.
fn can_forward(context: &Context) -> Result<(), &'static str> {
    connected(context)?;
    match &context.proposal {
        None => Err("There is no proposal to review"),
        Some(ProposalState {
            blocked: Some(why), ..
        }) if why == STALE => Ok(()),
        Some(_) => Err("This proposal is already on the edit as it is"),
    }
}

fn has_proposal(context: &Context) -> Result<(), &'static str> {
    connected(context)?;
    context
        .proposal
        .as_ref()
        .map(|_| ())
        .ok_or("There is no proposal to review")
}

fn can_ask(context: &Context) -> Result<(), &'static str> {
    connected(context)?;
    if context.agent_busy {
        return Err("Kerf is working on a request");
    }
    match context.ai_access.as_deref() {
        None | Some("ready") => Ok(()),
        Some(_) => Err("Add your API key in Settings → Chat"),
    }
}

fn agent_busy(context: &Context) -> Result<(), &'static str> {
    if context.agent_busy {
        Ok(())
    } else {
        Err("Kerf is not working on a request")
    }
}

fn can_play(context: &Context) -> Result<(), &'static str> {
    connected(context)?;
    if context.preview_required {
        Err("Render a preview to play this timeline")
    } else {
        Ok(())
    }
}

fn diverged(context: &Context) -> bool {
    context.projection_status == Some(ProjectionStatus::Diverged)
}

fn is_diverged(context: &Context) -> Result<(), &'static str> {
    connected(context)?;
    if diverged(context) {
        Ok(())
    } else {
        Err("project.kerf matches the editor")
    }
}

const fn command(id: &'static str, label: &'static str, enabled: Check) -> Command {
    Command {
        id,
        label,
        menu: None,
        group: 0,
        kind: Kind::Engine,
        scope: Scope::Window,
        checkable: false,
        params: "",
        keys: &[],
        enabled,
    }
}

const fn menu(mut command: Command, menu: Menu, group: u8) -> Command {
    command.menu = Some(menu);
    command.group = group;
    command
}

const fn frontend(mut command: Command) -> Command {
    command.kind = Kind::Frontend;
    command
}

const fn timeline(mut command: Command) -> Command {
    command.scope = Scope::Timeline;
    command
}

const fn keys(mut command: Command, keys: &'static [&'static str]) -> Command {
    command.keys = keys;
    command
}

const fn params(mut command: Command, params: &'static str) -> Command {
    command.params = params;
    command
}

const fn checkable(mut command: Command) -> Command {
    command.checkable = true;
    command
}

/// Every command, in menu order.
pub static COMMANDS: &[Command] = &[
    // The project launcher; File ▸ Open Recent follows Open Project.
    keys(
        frontend(menu(
            command("file.newProject", "New Project…", always),
            Menu::File,
            0,
        )),
        &["Ctrl+N"],
    ),
    keys(
        frontend(menu(
            command("file.openProject", "Open Project…", always),
            Menu::File,
            0,
        )),
        &["Ctrl+Shift+O"],
    ),
    keys(
        params(
            menu(
                command("file.import", "Import Media…", connected),
                Menu::File,
                1,
            ),
            r#"{"path": string}"#,
        ),
        &["Ctrl+O"],
    ),
    // The toolbar's Export with the quality chosen in its menu; ⌘E is
    // Export Master.
    params(
        menu(command("file.export", "Export…", connected), Menu::File, 1),
        r#"{"quality": "preview" | "full"}"#,
    ),
    // The finished file: the `master` quality, which the runtime renders as
    // ProRes 422 HQ.
    keys(
        menu(
            command("export.master", "Export Master", connected),
            Menu::File,
            1,
        ),
        &["Ctrl+E"],
    ),
    menu(
        command("file.refresh", "Refresh Project", connected),
        Menu::File,
        2,
    ),
    keys(
        frontend(menu(command("app.quit", "Quit", always), Menu::File, 3)),
        &["Ctrl+Q"],
    ),
    keys(
        menu(command("edit.undo", "Undo", can_undo), Menu::Edit, 0),
        &["Ctrl+Z"],
    ),
    keys(
        menu(command("edit.redo", "Redo", can_redo), Menu::Edit, 0),
        &["Ctrl+Shift+Z", "Ctrl+Y"],
    ),
    keys(
        frontend(menu(
            command("app.preferences", "Settings…", always),
            Menu::Edit,
            3,
        )),
        &["Ctrl+,"],
    ),
    keys(
        frontend(menu(command("ai.ask", "Ask Kerf…", can_ask), Menu::Clip, 1)),
        &["Ctrl+J"],
    ),
    // The open proposal, or the one `proposal` names (its card in the
    // conversation): ⌘↩ and Esc.
    keys(
        params(
            menu(
                command("proposal.accept", "Accept Proposal", can_accept),
                Menu::Clip,
                1,
            ),
            r#"{"proposal"?: string}"#,
        ),
        &["Ctrl+Return"],
    ),
    keys(
        timeline(params(
            menu(
                command("proposal.reject", "Reject Proposal", has_proposal),
                Menu::Clip,
                1,
            ),
            r#"{"proposal"?: string}"#,
        )),
        &["Escape"],
    ),
    // A proposal the edit changed under: its operations run again on the
    // edit as it is, as its next version, to be reviewed again.
    params(
        menu(
            command("proposal.forward", "Bring Proposal Forward", can_forward),
            Menu::Clip,
            1,
        ),
        r#"{"proposal"?: string}"#,
    ),
    menu(command("ai.stop", "Stop Kerf", agent_busy), Menu::Clip, 1),
    menu(
        command(
            "sequence.renderPreview",
            "Render Preview",
            can_render_preview,
        ),
        Menu::Sequence,
        0,
    ),
    command("projection.import", "Load from Disk", is_diverged),
    command("projection.repair", "Keep Editor Version", is_diverged),
    keys(
        timeline(frontend(menu(
            command("playback.toggle", "Play / Pause", can_play),
            Menu::Playback,
            0,
        ))),
        &["Space"],
    ),
    keys(
        timeline(frontend(menu(
            command("playback.goToStart", "Go to Start", connected),
            Menu::Playback,
            1,
        ))),
        &["Home"],
    ),
    keys(
        timeline(frontend(menu(
            command("playback.previousFrame", "Previous Frame", connected),
            Menu::Playback,
            1,
        ))),
        &["Left"],
    ),
    keys(
        timeline(frontend(menu(
            command("playback.nextFrame", "Next Frame", connected),
            Menu::Playback,
            1,
        ))),
        &["Right"],
    ),
    keys(
        timeline(frontend(menu(
            command("playback.goToEnd", "Go to End", connected),
            Menu::Playback,
            1,
        ))),
        &["End"],
    ),
    checkable(keys(
        frontend(menu(
            command("playback.loop", "Loop Playback", connected),
            Menu::Playback,
            2,
        )),
        &["Ctrl+L"],
    )),
    // The program's in and out marks.
    keys(
        timeline(frontend(menu(
            command("mark.in", "Mark In", connected),
            Menu::Markers,
            2,
        ))),
        &["I"],
    ),
    keys(
        timeline(frontend(menu(
            command("mark.out", "Mark Out", connected),
            Menu::Markers,
            2,
        ))),
        &["O"],
    ),
    keys(
        timeline(frontend(menu(
            command("mark.clear", "Clear Marks", connected),
            Menu::Markers,
            2,
        ))),
        &["Ctrl+Shift+X"],
    ),
    // The window's panes: the folders, and the panel beside the conversation.
    checkable(keys(
        frontend(menu(
            command("view.sidebar", "Sidebar", always),
            Menu::View,
            0,
        )),
        &["Ctrl+Alt+S"],
    )),
    checkable(keys(
        frontend(menu(
            command("view.picture", "Picture", always),
            Menu::View,
            0,
        )),
        &["Ctrl+Alt+P"],
    )),
    // The program viewer's switches.
    checkable(keys(
        frontend(menu(
            command("view.safeZones", "Safe Zones", always),
            Menu::View,
            0,
        )),
        &["'"],
    )),
    checkable(frontend(menu(
        command("view.cuePass", "Cue Pass", always),
        Menu::View,
        0,
    ))),
    checkable(frontend(menu(
        command("view.interactions", "Interactions", always),
        Menu::View,
        0,
    ))),
    checkable(keys(
        frontend(menu(
            command("view.inspector", "Inspector", always),
            Menu::View,
            0,
        )),
        &["Ctrl+Alt+I"],
    )),
    keys(
        frontend(menu(
            command("viewer.zoom", "Viewer Zoom…", always),
            Menu::View,
            0,
        )),
        &["Shift+Z"],
    ),
    // Kerf's conversation is always open: this puts the keys in its composer.
    // Ask Kerf is Ctrl+J.
    keys(
        frontend(menu(
            command("window.assistant", "Kerf Assistant", always),
            Menu::Window,
            1,
        )),
        &["Ctrl+Shift+J"],
    ),
    // The folder a crash leaves its report in.
    frontend(menu(
        command("help.crashReports", "Show Crash Reports", always),
        Menu::Help,
        0,
    )),
    frontend(menu(
        command("help.about", "About Kerf", always),
        Menu::Help,
        1,
    )),
];

/// A keyboard layout: the Kerf keys, with the commands it binds differently.
pub struct Keymap {
    pub id: &'static str,
    pub label: &'static str,
    overrides: &'static [(&'static str, &'static [&'static str])],
}

pub static KEYMAPS: &[Keymap] = &[
    Keymap {
        id: "kerf",
        label: "Kerf",
        overrides: &[],
    },
    Keymap {
        id: "premiere",
        label: "Premiere Pro",
        overrides: &[
            ("file.import", &["Ctrl+I"]),
            ("export.master", &["Ctrl+M"]),
            ("sequence.renderPreview", &["Return"]),
        ],
    },
    Keymap {
        id: "fcp",
        label: "Final Cut Pro",
        overrides: &[
            ("file.import", &["Ctrl+I"]),
            ("sequence.renderPreview", &["Meta+R"]),
        ],
    },
];

impl Keymap {
    /// The keymap called `id`, or the Kerf keymap.
    pub fn find(id: &str) -> &'static Keymap {
        KEYMAPS
            .iter()
            .find(|keymap| keymap.id == id)
            .unwrap_or(&KEYMAPS[0])
    }

    pub fn keys(&self, command: &Command) -> &'static [&'static str] {
        self.overrides
            .iter()
            .find(|(id, _)| *id == command.id)
            .map_or(command.keys, |(_, keys)| keys)
    }
}

pub fn find(id: &str) -> Option<&'static Command> {
    COMMANDS.iter().find(|command| command.id == id)
}

/// The registry for a frontend: the menus, the keymaps, and every command
/// with its shortcuts in `keymap`.
pub fn catalog(keymap: &str) -> Value {
    let keymap = Keymap::find(keymap);
    json!({
        "keymap": keymap.id,
        "keymaps": KEYMAPS.iter().map(|k| json!({"id": k.id, "label": k.label})).collect::<Vec<_>>(),
        "menus": MENUS,
        "commands": COMMANDS.iter().map(|command| json!({
            "id": command.id,
            "label": command.label,
            "menu": command.menu,
            "group": command.group,
            "kind": command.kind,
            "scope": command.scope,
            "checkable": command.checkable,
            "params": command.params,
            "keys": keymap.keys(command),
        })).collect::<Vec<_>>(),
    })
}

/// Each command's id with why it is unavailable in `context`, or `None` when it is available.
pub fn states_typed(
    context: &Context,
) -> std::collections::BTreeMap<&'static str, Option<&'static str>> {
    COMMANDS
        .iter()
        .map(|command| (command.id, command.enabled(context).err()))
        .collect()
}

/// Each command's id with why it is unavailable in `context`, or `null`
/// when it is available.
pub fn states(context: &Context) -> Value {
    let states: Map<String, Value> = COMMANDS
        .iter()
        .map(|command| {
            let state = command
                .enabled(context)
                .err()
                .map_or(Value::Null, Value::from);
            (command.id.to_string(), state)
        })
        .collect();
    Value::Object(states)
}

/// The bridge command an engine action resolves to. Parameters that are
/// given take the place of the context: `proposal.accept {"proposal": "p3"}`
/// needs no open proposal.
pub fn run(id: &str, context: &Context, params: &Value) -> Result<crate::Command, String> {
    use crate::Command as BridgeCommand;
    let command = find(id).ok_or_else(|| format!("unknown command `{id}`"))?;
    if command.kind == Kind::Frontend {
        return Err(format!("`{id}` is carried out by the editor"));
    }
    let params = Params::new(params)?;
    if params.is_empty() {
        command.enabled(context)?;
    } else {
        connected(context)?;
    }
    let revision = context.revision;
    Ok(match id {
        "file.import" => BridgeCommand::Import {
            path: params.require_string("path")?,
            media_only: false,
        },
        "file.export" => BridgeCommand::Export(crate::queue::ExportRequest {
            quality: match params.string("quality").as_deref() {
                None | Some("preview") => RenderQuality::Preview,
                Some("full") => RenderQuality::Full,
                Some(other) => return Err(format!("unknown export quality `{other}`")),
            },
            ..crate::queue::ExportRequest::default()
        }),
        "file.refresh" => BridgeCommand::Refresh,
        "edit.undo" => BridgeCommand::Undo { revision },
        "edit.redo" => BridgeCommand::Redo { revision },
        "sequence.renderPreview" => BridgeCommand::Preview {
            proposal_id: None,
            start: None,
            duration: None,
        },
        "export.master" => BridgeCommand::Export(crate::queue::ExportRequest {
            quality: RenderQuality::Master,
            ..crate::queue::ExportRequest::default()
        }),
        "proposal.accept" | "proposal.reject" | "proposal.forward" => {
            let proposal_id = match params.string("proposal") {
                Some(id) => id,
                None => context.proposal.clone().unwrap_or_default().id,
            };
            match id {
                "proposal.accept" => BridgeCommand::Accept {
                    proposal_id,
                    revision,
                },
                "proposal.reject" => BridgeCommand::Reject {
                    proposal_id,
                    revision,
                },
                _ => BridgeCommand::Forward {
                    proposal_id,
                    revision,
                },
            }
        }
        "ai.stop" => BridgeCommand::Abort,
        "projection.import" => BridgeCommand::ProjectionImport,
        "projection.repair" => BridgeCommand::ProjectionRepair,
        _ => return Err(format!("`{id}` has no engine request")),
    })
}

/// A command's parameters: a JSON object, or null for none.
struct Params<'a>(Option<&'a Map<String, Value>>);

impl<'a> Params<'a> {
    fn new(value: &'a Value) -> Result<Self, String> {
        match value {
            Value::Null => Ok(Self(None)),
            Value::Object(map) => Ok(Self(Some(map))),
            _ => Err("command parameters must be an object".into()),
        }
    }

    fn is_empty(&self) -> bool {
        self.0.is_none_or(Map::is_empty)
    }

    fn get(&self, name: &str) -> Option<&'a Value> {
        self.0
            .and_then(|map| map.get(name))
            .filter(|value| !value.is_null())
    }

    fn string(&self, name: &str) -> Option<String> {
        self.get(name).and_then(Value::as_str).map(String::from)
    }

    fn require_string(&self, name: &str) -> Result<String, String> {
        self.string(name)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| format!("missing string parameter `{name}`"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn ids_are_unique_and_keymaps_name_known_commands() {
        let mut ids = HashSet::new();
        for command in COMMANDS {
            assert!(ids.insert(command.id), "duplicate command {}", command.id);
        }
        for keymap in KEYMAPS {
            for (id, _) in keymap.overrides {
                assert!(find(id).is_some(), "{} binds unknown {id}", keymap.id);
            }
        }
    }

    #[test]
    fn no_keymap_binds_one_key_to_two_commands() {
        // A key may mean different things in different focused panels, but
        // never collide with a window-wide key or within one panel.
        let overlap = |a: Scope, b: Scope| a == b || a == Scope::Window || b == Scope::Window;
        for keymap in KEYMAPS {
            let bound: Vec<(&str, Scope, &str)> = COMMANDS
                .iter()
                .flat_map(|command| {
                    keymap
                        .keys(command)
                        .iter()
                        .map(move |key| (*key, command.scope, command.id))
                })
                .collect();
            for (index, (key, scope, id)) in bound.iter().enumerate() {
                for (other_key, other_scope, other_id) in &bound[index + 1..] {
                    assert!(
                        key != other_key || !overlap(*scope, *other_scope),
                        "{} binds {key} to {id} and {other_id}",
                        keymap.id
                    );
                }
            }
        }
    }
}
