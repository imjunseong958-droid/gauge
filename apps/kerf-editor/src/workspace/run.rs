//! The commands the window carries out: by the registry's id
//! ([`Workspace::run_command`]), what it answers on its root (Export's
//! choice, Esc, the app menu's choices, Open Recent, the palette, F2,
//! files dropped on it), and how each command stands here for the menus
//! and the palette: greyed with why, or ticked.

use super::Workspace;
use editor_launcher::export::ExportChosen;
use editor_launcher::settings::Page;
use editor_session::commands::{ClearRecent, OpenRecent, RunCommand};
use editor_sidebar::sidebar;
use editor_state::delivery::Quality;
use gpui::{prelude::*, App, Context, Div, KeyDownEvent, MouseDownEvent, Window};
use kerf_bridge::Command;
use std::collections::BTreeSet;
use std::path::PathBuf;

impl Workspace {
    /// What the window answers on its root, `root`: the registry's commands
    /// by id, Export's choice, Esc, the picture brought in, the app menu's
    /// choices, Open Recent, the palette; a press on what takes no keys; F2;
    /// files dropped on it.
    pub(super) fn actions(root: Div, cx: &Context<Self>) -> Div {
        let root = Self::command_actions(root, cx);
        let root = Self::menu_actions(root, cx);
        let root = Self::over_window_actions(root, cx);
        Self::pointer_actions(root, cx)
    }

    /// The registry's commands by id, Export's choice, Esc, and the picture
    /// brought in.
    fn command_actions(root: Div, cx: &Context<Self>) -> Div {
        root.on_action(cx.listener(Self::run_command))
            .on_action(cx.listener(|this, _: &ExportChosen, _, cx| this.export_chosen(cx)))
            .on_action(
                cx.listener(|this, _: &editor_session::commands::Escape, window, cx| {
                    this.escape(window, cx)
                }),
            )
            .on_action(
                cx.listener(|this, _: &editor_session::commands::RevealPicture, _, cx| {
                    this.reveal_picture(cx)
                }),
            )
    }

    /// What the app's menu chooses (a keymap, the viewer's zoom),
    /// and File ▸ Open Recent.
    fn menu_actions(root: Div, cx: &Context<Self>) -> Div {
        root.on_action(cx.listener(|this, action: &sidebar::ChooseKeymap, _, cx| {
            this.choose_keymap(action.keymap, cx)
        }))
        .on_action(
            cx.listener(|this, action: &editor_stage::stage::SetViewerPass, _, cx| {
                this.reveal_picture(cx);
                this.session.update(cx, |session, cx| {
                    session.set_viewer_pass(action.pass);
                    cx.notify();
                });
            }),
        )
        .on_action(
            cx.listener(|this, action: &editor_stage::stage::SetZoom, _, cx| {
                this.reveal_picture(cx);
                let zoom = action.percent as f32 / 100.0;
                this.stage.update(cx, |stage, cx| stage.set_zoom(zoom, cx));
            }),
        )
        .on_action(cx.listener(|this, action: &OpenRecent, window, cx| {
            this.open_chosen(PathBuf::from(action.path.as_ref()), window, cx)
        }))
        .on_action(cx.listener(|this, _: &ClearRecent, _, cx| {
            this.session.update(cx, |session, _| {
                session.prefs.recent.clear();
                session.save_prefs();
            });
            let project = this.session.read(cx).project.clone();
            editor_session::commands::refresh_menus(project.as_deref(), cx);
        }))
    }

    /// What opens over the window: the command palette.
    fn over_window_actions(root: Div, cx: &Context<Self>) -> Div {
        root.on_action(cx.listener(
            |this, _: &editor_session::palette::OpenPalette, window, cx| {
                if this.modal.is_none() {
                    // What the palette says of a proposal is of the pinned one.
                    this.pin_proposal(cx);
                    let checked = this.checked_commands(cx);
                    let palette = cx.new(|cx| {
                        editor_session::palette::CommandPalette::new(
                            this.session.clone(),
                            window,
                            cx,
                        )
                        .with_checked(checked)
                    });
                    this.open_modal(palette, window, cx);
                }
            },
        ))
    }

    /// A press on what takes no keys, F2, and files dropped on the window.
    fn pointer_actions(root: Div, cx: &Context<Self>) -> Div {
        root.on_any_mouse_down(cx.listener(|_, _: &MouseDownEvent, window, cx| {
            cx.defer_in(window, |this, window, cx| this.settle_focus(window, cx))
        }))
        // F2 renames the open conversation where it is named.
        .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
            if event.keystroke.key == "f2"
                && !event.keystroke.modifiers.modified()
                && this.modal.is_none()
            {
                cx.stop_propagation();
                this.rename_open(window, cx);
            }
        }))
        // Files dropped on the window come into the project's media.
        .on_drop(cx.listener(|this, paths: &gpui::ExternalPaths, _, cx| {
            this.session.update(cx, |session, cx| {
                for path in paths.paths() {
                    session.import(path, true);
                }
                cx.notify();
            });
        }))
    }

    /// The registry's checkable commands that are on in this window: the
    /// panes shown and the switches on. Their rows in the menus and the
    /// palette are ticked.
    pub fn checked_commands(&self, cx: &App) -> BTreeSet<String> {
        let session = self.session.read(cx);
        let (_, _, looping) = session.marks();
        [
            ("view.sidebar", self.sidebar_open),
            ("view.picture", self.panel_open),
            ("view.safeZones", session.prefs.safe_zones),
            (
                "view.cuePass",
                session.viewer_pass() == kerf_bridge::Pass::Cue,
            ),
            ("view.interactions", session.prefs.interactions_overlay),
            ("view.inspector", self.inspector_open()),
            ("playback.loop", looping),
        ]
        .into_iter()
        .filter(|(_, on)| *on)
        .map(|(id, _)| id.to_owned())
        .collect()
    }

    /// How the registry's commands stand here, for the menu bar (greyed,
    /// ticked). Only macOS draws one.
    pub(super) fn menu_states(&self, cx: &App) -> editor_session::commands::MenuStates {
        let states = self.command_states(cx);
        let unavailable = states
            .as_object()
            .map(|states| {
                states
                    .iter()
                    .filter(|(_, reason)| reason.is_string())
                    .map(|(id, _)| id.clone())
                    .collect()
            })
            .unwrap_or_default();
        editor_session::commands::MenuStates {
            unavailable,
            checked: self.checked_commands(cx),
        }
    }

    /// Why each of the registry's commands cannot run now (null: it can),
    /// as every menu that lists them greys them: Ask Kerf… with Kerf's
    /// access too (no key).
    pub(super) fn command_states(&self, cx: &App) -> serde_json::Value {
        self.session.read(cx).command_states()
    }

    /// The pinned proposal (the card the conversation pins) is what the
    /// registry's proposal commands act on and are said to be available for.
    fn pin_proposal(&mut self, cx: &mut Context<Self>) {
        let pinned = self.chat.read(cx).proposal_target("proposal.reject", cx);
        self.session
            .update(cx, |session, _| session.pinned_proposal = pinned);
    }

    /// Why command `id` cannot run now, as the registry says; None when it
    /// can. Only Ask's reason asks after the connection's key (the keychain).
    fn unavailable(&mut self, id: &str, cx: &mut Context<Self>) -> Option<String> {
        self.pin_proposal(cx);
        let session = self.session.read(cx);
        let states = if id == "ai.ask" {
            session.command_states_typed()
        } else {
            session.commands_states_typed()
        };
        editor_session::palette::unavailable_typed(&states, id).map(str::to_owned)
    }

    /// Carries out a command by its id: what the window does itself, else
    /// the request the registry resolves it to. One that cannot run now
    /// says why, and its key goes on to whatever else it means there.
    fn run_command(&mut self, action: &RunCommand, window: &mut Window, cx: &mut Context<Self>) {
        let id = action.id.as_ref();
        self.refresh_keys(cx);
        if let Some(reason) = self.unavailable(id, cx) {
            // Esc puts things away everywhere: saying on each press that
            // there is no proposal to reject would be noise.
            if !self.bound_to_escape(id) {
                self.session.update(cx, |session, cx| {
                    session.state.notify(&reason, true);
                    cx.notify();
                });
            }
            cx.propagate();
            return;
        }
        // As the pinned card's own buttons: Accept takes the version it
        // shows, Reject and Bring Forward the proposal.
        if matches!(
            id,
            "proposal.accept" | "proposal.reject" | "proposal.forward"
        ) {
            let Some(proposal) = self.chat.read(cx).proposal_target(id, cx) else {
                return;
            };
            self.session.update(cx, |session, _| match id {
                "proposal.accept" => session.accept(&proposal),
                "proposal.reject" => session.reject(&proposal),
                _ => session.forward(&proposal),
            });
            cx.notify();
            return;
        }
        let ran = self.run_in_window(id, window, cx)
            || self.run_on_session(id, cx)
            || self.run_in_views(id, window, cx);
        if !ran {
            self.session.update(cx, |session, _| {
                session.run_command(id, serde_json::json!({}));
            });
        }
        cx.notify();
    }

    /// What the window does itself of command `id`: its regions, what
    /// opens over it, another project, a file to import. False when `id`
    /// is not one of these.
    fn run_in_window(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let session = self.session.clone();
        match id {
            "app.quit" => cx.quit(),
            "app.preferences" => self.show_settings(None, window, cx),
            "view.sidebar" => self.set_sidebar(!self.sidebar_open, cx),
            "view.picture" => self.set_panel(!self.panel_open, cx),
            "window.assistant" | "ai.ask" => self
                .chat
                .update(cx, |chat, cx| chat.focus_composer(window, cx)),
            "file.import" => self.import(window, cx),
            "file.openProject" => self.open_project(window, cx),
            // The launcher, in a window of its own; what it opens takes this one's place.
            "file.newProject" => self.new_project(window, cx),
            "help.about" => self.show_settings(Some(Page::About), window, cx),
            // Where crash reports are kept, in the system's file manager.
            "help.crashReports" => match kerf_bridge::crash_reports().folder {
                Some(folder) => {
                    if let Err(error) = std::fs::create_dir_all(&folder) {
                        log::warn!(
                            "{}: the crash folder could not be made: {error}",
                            folder.display()
                        );
                    }
                    cx.reveal_path(&folder);
                }
                None => session.update(cx, |session, _| {
                    session.state.notify(
                        "There is nowhere to keep crash reports on this computer",
                        true,
                    )
                }),
            },
            _ => return false,
        }
        true
    }

    /// What the session does of command `id`: export, refresh, undo and
    /// redo, playback and its marks, the switches it keeps, Kerf's Stop.
    /// False when `id` is not one of these.
    fn run_on_session(&mut self, id: &str, cx: &mut Context<Self>) -> bool {
        let session = self.session.clone();
        match id {
            // The quality chosen in Export's menu, full size or a preview,
            // where kerfd puts it; the toolbar's Export renders it into
            // deliveries/ (`ExportChosen`).
            "file.export" => session.update(cx, |session, _| session.export_file()),
            "export.master" => session.update(cx, |session, _| {
                session.deliver(Quality::Master.wire());
            }),
            "file.refresh" => session.update(cx, |session, _| {
                session.send(Command::Refresh);
            }),
            "edit.undo" => session.update(cx, |session, _| session.undo()),
            "edit.redo" => session.update(cx, |session, _| session.redo()),
            "playback.toggle" => {
                // A skim ends first, so kerfd is back at the playhead before it plays.
                self.stage.update(cx, |stage, cx| stage.end_skim(cx));
                session.update(cx, |session, _| session.toggle_playback());
            }
            "playback.goToStart" => session.update(cx, |session, _| session.seek(0.0, false)),
            "playback.goToEnd" => session.update(cx, |session, _| {
                let end = session.state.program_length();
                session.seek(end, false);
            }),
            "playback.previousFrame" | "playback.nextFrame" => session.update(cx, |session, _| {
                let frames = if id == "playback.nextFrame" { 1 } else { -1 };
                let at = frame_step(session.state.position, session.timeline().rate(), frames);
                session.seek(at, false);
            }),
            // As the conversation's Stop: its work row says "Stopping…" at once.
            "ai.stop" => self.chat.update(cx, |chat, cx| chat.stop(cx)),
            "mark.in" => session.update(cx, |session, _| {
                let at = session.state.position;
                session.set_mark_in(Some(at));
            }),
            "mark.out" => session.update(cx, |session, _| {
                let at = session.state.position;
                session.set_mark_out(Some(at));
            }),
            "mark.clear" => session.update(cx, |session, _| {
                session.set_mark_in(None);
                session.set_mark_out(None);
            }),
            "view.safeZones" => session.update(cx, |session, _| {
                session.prefs.safe_zones = !session.prefs.safe_zones;
                session.save_prefs();
            }),
            "view.cuePass" => session.update(cx, |session, cx| {
                let next = session.viewer_pass() != kerf_bridge::Pass::Cue;
                session.set_cue_pass(next);
                cx.notify();
            }),
            "view.interactions" => session.update(cx, |session, _| {
                let next = !session.prefs.interactions_overlay;
                session.set_interactions_overlay(next);
            }),
            "playback.loop" => session.update(cx, |session, _| session.toggle_loop()),
            _ => return false,
        }
        true
    }

    /// What the views do of command `id`: the picture's zoom.
    /// False when `id` is not one of these.
    fn run_in_views(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) -> bool {
        match id {
            // The zoom's menu over the transport (⇧Z, View ▸ Viewer Zoom…).
            "viewer.zoom" => {
                self.reveal_picture(cx);
                self.stage
                    .update(cx, |stage, cx| stage.toggle_zoom_menu(window, cx));
                true
            }
            "view.inspector" => {
                self.toggle_inspector(window, cx);
                true
            }
            _ => false,
        }
    }

    /// The toolbar's Export (its main part): renders the quality chosen in
    /// its menu into deliveries/. While Kerf cannot export it says why, as
    /// Export Master would.
    fn export_chosen(&mut self, cx: &mut Context<Self>) {
        if let Some(reason) = self.unavailable("export.master", cx) {
            self.session.update(cx, |session, cx| {
                session.state.notify(&reason, true);
                cx.notify();
            });
            return;
        }
        self.session.update(cx, |session, cx| {
            let quality = session.export_quality;
            session.export(quality.wire());
            cx.notify();
        });
    }
}

/// One frame on from `position`, or `frames` back, on the frame grid at
/// `rate` frames a second: the playhead rounded to its frame first (after a
/// skim or the clock it can sit between frames), never before the start.
pub fn frame_step(position: f64, rate: f64, frames: i64) -> f64 {
    let rate = if rate.is_finite() && rate > 0.0 {
        rate
    } else {
        30.0
    };
    (((position * rate).round() + frames as f64) / rate).max(0.0)
}
