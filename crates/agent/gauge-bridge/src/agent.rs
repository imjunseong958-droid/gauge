//! The agent behind the chat, run a turn at a time on the session kept for its conversation,
//! and what its events tell the editor.
//!
//! Which agent it is, is [`backend`]'s to say: Gauge's own loop on a model API ([`native`]),
//! or a program of the person's own run headless beside the bridge (`gauge-providers`' Claude
//! Code and Codex). Each answers [`Backend`]. Gauge's own calls the tools of `gauge-mcp` in
//! this process; a program is handed `gauge-mcp` as its MCP server and reaches Gauge through
//! that alone.

mod backend;
mod native;

use crate::event::{AgentState, AgentUpdate, ErrorEvent, NextStep, ToolState};
use crate::wake::Outbox;
use crate::CommandName;
use crate::{
    conversations, emit, error, sessions, steps, AgentRequest, AgentSettings, Command, Event,
    Shared,
};
use gauge_protocol::permissions::{Mode, Permissions};
pub(crate) use gauge_providers::ProviderRef;
use gauge_providers::{Abort, AgentEvent, Backend, BackendError, Steer};
use gauge_runtime::RuntimeClient;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};

/// The agent behind a chat, whichever it is: what it is to the bridge is [`Backend`].
pub(crate) type Agent = Box<dyn Backend>;

/// The person's permissions with the mode they chose in the editor in place
/// of their file's: how many makings run on their own stays the file's say.
fn chosen_permissions(mode: Mode) -> Permissions {
    Permissions::load().unwrap_or_default().with_mode(mode)
}

/// Where a tool call is working, for the timeline and picture to follow.
fn focus_event(name: &str, targets: &gauge_providers::AgentTargetSummary) -> Option<Event> {
    (!targets.times.is_empty() || !targets.clips.is_empty()).then(|| Event::AgentFocus {
        tool: name.to_owned(),
        times: targets.times.clone(),
        clips: targets.clips.clone(),
    })
}

/// Whether a finished tool call changed what the timeline shows.
fn staged_proposal(summary: &gauge_providers::ToolResultSummary) -> bool {
    summary.proposal.is_some() || summary.awaiting_review()
}

pub(crate) fn agent_worker(
    directory: PathBuf,
    binary: PathBuf,
    rx: Receiver<AgentRequest>,
    commands: SyncSender<Command>,
    tx: Outbox,
    shared: Arc<Shared>,
) {
    // A session for each conversation, kept beside it as each turn ends, so
    // going back to one goes on with what its agent knew (sessions.rs).
    let mut sessions = sessions::Sessions::of(&directory);
    // A turn whose request could not be kept still has a session of its own.
    let mut loose: Option<(AgentSettings, Agent)> = None;
    let store = conversations::Store::of(&directory);
    let mut followup: Option<AgentRequest> = None;
    loop {
        let request = match followup.take() {
            Some(next) => next,
            None => match rx.recv() {
                Ok(request) => request,
                Err(_) => break,
            },
        };
        if shared.closed.load(Ordering::Relaxed) {
            break;
        }
        emit(&tx, Event::AgentBusy { busy: true });
        emit(
            &tx,
            Event::AgentState {
                state: AgentState::Running,
                message: None,
            },
        );
        shared.agent.begin_turn();
        // The turn in its conversation: the person's request first, and the
        // proposals there are, to find the one this turn makes.
        let mut kept = request
            .turn
            .as_ref()
            .and_then(|(prompt, conversation, at)| {
                let client = RuntimeClient::new(&directory).ok()?;
                let before = client
                    .get_state()
                    .map(|state| conversations::known_proposals(&state))
                    .unwrap_or_default();
                match conversations::Turn::begin(&store, conversation.as_deref(), prompt, *at, &tx)
                {
                    Ok(turn) => Some((client, turn, before)),
                    Err(err) => {
                        error(&tx, format!("The request was not kept: {err}"));
                        None
                    }
                }
            });
        let conversation = kept.as_ref().map(|(_, turn, _)| turn.id().to_owned());
        let earlier = kept.as_ref().and_then(|(_, turn, _)| turn.earlier());
        let mut turn_events = TurnEvents {
            tx: &tx,
            commands: &commands,
            directory: &directory,
            shared: &shared,
            conversation: conversation.clone(),
            turn: kept.as_mut().map(|(_, turn, _)| turn),
            running: std::collections::HashMap::new(),
            heard: false,
            aborted: false,
            scripts_asked: Vec::new(),
        };
        let open = || backend::open(&shared, &directory, &binary, &request.settings, &tx);
        let mut result: Result<(), BackendError> = (|| {
            let (current, opened) = match &conversation {
                Some(id) => sessions
                    .get(id, &request.settings, open)
                    .map_err(BackendError::TurnFailed)?,
                None => {
                    let fresh = loose
                        .as_ref()
                        .is_none_or(|(settings, _)| settings != &request.settings);
                    if fresh {
                        loose = Some((
                            request.settings.clone(),
                            open().map_err(BackendError::TurnFailed)?,
                        ));
                    }
                    let (_, agent) = loose.as_mut().ok_or_else(|| {
                        BackendError::TurnFailed("Agent session unavailable".into())
                    })?;
                    let opened = if fresh {
                        sessions::Opened::New
                    } else {
                        sessions::Opened::Continued
                    };
                    (agent, opened)
                }
            };
            run_turn(
                current,
                opened,
                &request,
                earlier.as_deref(),
                &shared,
                &mut turn_events,
            )
            .map_err(|err| match err {
                BackendError::TurnFailed(msg) if opened == sessions::Opened::Restored => {
                    BackendError::RestoredSessionLost(msg)
                }
                other => other,
            })
        })();
        // A kept session that no longer goes on (the backend forgot it, or its
        // transcript would not run): the conversation starts its agent afresh,
        // hearing what was said, once, if nothing of the turn was heard yet.
        if let (Err(BackendError::RestoredSessionLost(_)), Some(id)) = (&result, &conversation)
            && !turn_events.heard
        {
            sessions.forget(id);
            result = sessions
                .get(id, &request.settings, open)
                .map_err(BackendError::TurnFailed)
                .and_then(|(current, opened)| {
                    run_turn(
                        current,
                        opened,
                        &request,
                        earlier.as_deref(),
                        &shared,
                        &mut turn_events,
                    )
                });
        }
        let result: Result<(), String> = result.map_err(|err| err.to_string());
        let aborted = turn_events.aborted;
        drop(turn_events);
        let failed = result.is_err();
        let (live_steers, next_steer) = shared
            .agent
            .finish_turn(aborted, failed || shared.closed.load(Ordering::Relaxed));
        let outcome = match &result {
            Ok(()) => conversations::Outcome::Done(String::new()),
            Err(err) => conversations::Outcome::Failed(err.clone()),
        };
        if let Err(err) = result {
            emit(
                &tx,
                Event::AgentState {
                    state: AgentState::Failed,
                    message: Some(err.clone()),
                },
            );
            // Named as the turn's, so the editor clears it when the next turn starts.
            emit(
                &tx,
                Event::Error(ErrorEvent {
                    message: err,
                    command: Some(CommandName::Agent),
                    ..ErrorEvent::default()
                }),
            );
        }
        // What the session knows, kept for the next launch.
        let provider_session = conversation.as_deref().and_then(|id| sessions.kept(id));
        if let Some((client, mut turn, before)) = kept {
            for (prompt, at) in live_steers {
                turn.steered(&prompt, at);
            }
            let proposal = client
                .get_state()
                .ok()
                .and_then(|state| conversations::made_proposal(&before, &state.proposals));
            if let Err(err) = turn.finish(&store, outcome, proposal, provider_session, &tx) {
                error(&tx, format!("Gauge's reply was not kept: {err}"));
            }
        }
        if let Some(pending) = next_steer {
            followup = Some(AgentRequest {
                text: pending.text,
                settings: request.settings.clone(),
                turn: Some((pending.prompt, conversation, pending.at)),
                permissions: request.permissions,
            });
            // Keep AgentBusy true seamlessly while running the follow-up.
            let _ = commands.send(Command::Refresh);
            continue;
        }
        shared.agent.end();
        emit(&tx, Event::AgentBusy { busy: false });
        // The runtime worker is gone only as the bridge closes, with nothing to refresh.
        let _ = commands.send(Command::Refresh);
    }
}

/// A follow-up message sent while a turn was running.
#[derive(Clone, Debug)]
pub(crate) struct PendingSteer {
    pub(crate) prompt: String,
    pub(crate) text: String,
    pub(crate) at: Option<f64>,
}

/// Outcome of trying to steer the running turn from `Bridge::send`.
pub(crate) enum SteerOutcome {
    Refused,
    /// Live Claude Code steer whose `AgentUpdate::Steered` event was already enqueued under the
    /// steering lock before `finish_turn` could emit turn completion.
    EmittedLive,
    /// Live Claude Code steer whose immediate `try_send` hit a full event outbox and must be
    /// delivered asynchronously by a helper thread so `Bridge::send` never blocks.
    SentLive {
        prompt: String,
        at: Option<f64>,
    },
    Queued,
}

#[derive(Default)]
struct TurnSteering {
    /// True while a turn is active.
    accepting: bool,
    /// Live steer handle for the running agent, once started.
    live: Option<Steer>,
    /// Steers sent while `accepting == true` before `live` attached.
    early: VecDeque<PendingSteer>,
    /// User prompt + timecode metadata for steers handed to the active turn.
    in_turn: VecDeque<PendingSteer>,
    /// Fallback follow-ups if steering arrived right as the turn finished.
    followups: VecDeque<PendingSteer>,
}

/// Gauge's agent, as its thread and the bridge's callers share it: whether a turn has it,
/// what stops it, and how mid-turn steers reach it.
#[derive(Default)]
pub(crate) struct Turns {
    busy: AtomicBool,
    /// What stops the turn running.
    abort: Mutex<Option<Abort>>,
    /// Mid-turn steering state for the active single-agent turn.
    steering: Mutex<TurnSteering>,
    /// What stops the script the person is running with `/run`, before the turn's agent.
    script: Mutex<Option<gauge_mcp::script::CancellationToken>>,
}

impl Turns {
    /// Take the agent for a request. False when one has it already.
    pub(crate) fn begin(&self) -> bool {
        !self.busy.swap(true, Ordering::SeqCst)
    }

    /// The request is over, or never reached the agent's thread.
    pub(crate) fn end(&self) {
        self.busy.store(false, Ordering::SeqCst);
    }

    /// A single-agent turn is starting and can accept mid-turn steers.
    fn begin_turn(&self) {
        let mut steering = self.steering.lock().unwrap_or_else(PoisonError::into_inner);
        steering.accepting = true;
        steering.live = None;
        steering.early.clear();
        steering.in_turn.clear();
    }

    /// Steer the active turn with a follow-up message.
    ///
    /// Invariant: for a live Claude Code steer, enqueue `AgentUpdate::Steered` on `events` via
    /// non-blocking `try_send` *while still holding `self.steering`*, establishing happens-before
    /// ordering ahead of `finish_turn` (which acquires `self.steering` before emitting
    /// `Event::Conversation`).
    pub(crate) fn steer(
        &self,
        prompt: String,
        text: String,
        at: Option<f64>,
        events: &Outbox,
    ) -> SteerOutcome {
        if prompt.trim().is_empty() || !self.busy.load(Ordering::SeqCst) {
            return SteerOutcome::Refused;
        }
        let mut steering = self.steering.lock().unwrap_or_else(PoisonError::into_inner);
        if !steering.accepting {
            return SteerOutcome::Refused;
        }
        let entry = PendingSteer {
            prompt: prompt.clone(),
            text: text.clone(),
            at,
        };
        if let Some(live) = &steering.live {
            if live.send(&text) {
                let said_by_bridge = live.said_by_bridge();
                steering.in_turn.push_back(entry);
                if said_by_bridge {
                    if events
                        .try_send(Event::Agent(AgentUpdate::Steered {
                            text: prompt.clone(),
                            at,
                        }))
                        .is_ok()
                    {
                        SteerOutcome::EmittedLive
                    } else {
                        SteerOutcome::SentLive { prompt, at }
                    }
                } else {
                    SteerOutcome::Queued
                }
            } else {
                steering.followups.push_back(entry);
                SteerOutcome::Queued
            }
        } else {
            steering.early.push_back(entry);
            SteerOutcome::Queued
        }
    }

    /// The turn's agent has started: `abort` stops it and `steer` steers it.
    /// Returns any early steers immediately written to Claude Code's live stdin.
    fn turn_runs(&self, abort: Abort, steer: Steer) -> Vec<(String, Option<f64>)> {
        if let Ok(mut running) = self.abort.lock() {
            *running = Some(abort);
        }
        let mut steering = self.steering.lock().unwrap_or_else(PoisonError::into_inner);
        let mut sent_live = Vec::new();
        let early: Vec<PendingSteer> = steering.early.drain(..).collect();
        for entry in early {
            if steer.send(&entry.text) {
                if steer.said_by_bridge() {
                    sent_live.push((entry.prompt.clone(), entry.at));
                }
                steering.in_turn.push_back(entry);
            } else {
                steering.followups.push_back(entry);
            }
        }
        steering.live = Some(steer);
        sent_live
    }

    /// Pop the original prompt + timecode for a steer absorbed by the native agent.
    fn take_native_steer_meta(&self, fallback: &str) -> (String, Option<f64>) {
        let mut steering = self.steering.lock().unwrap_or_else(PoisonError::into_inner);
        steering
            .in_turn
            .pop_front()
            .map(|entry| (entry.prompt, entry.at))
            .unwrap_or_else(|| (fallback.to_owned(), None))
    }

    /// Close the active turn, returning any Claude Code in-turn steers to record in
    /// the conversation plus a follow-up request if a steer arrived at the turn
    /// boundary without being consumed.
    fn finish_turn(
        &self,
        aborted: bool,
        stop_followups: bool,
    ) -> (Vec<(String, Option<f64>)>, Option<PendingSteer>) {
        if let Ok(mut running) = self.abort.lock() {
            *running = None;
        }
        let mut steering = self.steering.lock().unwrap_or_else(PoisonError::into_inner);
        steering.accepting = false;
        let live = steering.live.take();
        if let Some(live) = &live {
            live.close();
        }
        if aborted {
            if let Some(live) = &live {
                let _ = live.drain_unconsumed();
            }
            steering.early.clear();
            steering.in_turn.clear();
            steering.followups.clear();
            return (Vec::new(), None);
        }
        let mut live_steers = Vec::new();
        if let Some(live) = &live {
            if live.said_by_bridge() {
                for entry in steering.in_turn.drain(..) {
                    live_steers.push((entry.prompt, entry.at));
                }
            } else {
                let unconsumed = live.drain_unconsumed().len();
                let keep_from = steering.in_turn.len().saturating_sub(unconsumed);
                let mut unconsumed_entries: VecDeque<PendingSteer> =
                    steering.in_turn.drain(keep_from..).collect();
                steering.in_turn.clear();
                while let Some(entry) = unconsumed_entries.pop_back() {
                    steering.followups.push_front(entry);
                }
            }
        }
        let early: Vec<PendingSteer> = steering.early.drain(..).collect();
        for entry in early {
            steering.followups.push_back(entry);
        }
        if stop_followups {
            steering.followups.clear();
            return (live_steers, None);
        }
        let next = combine_followups(&mut steering.followups);
        (live_steers, next)
    }

    /// Stop what is running, for the person who asked: without waiting for the turn's
    /// handle, and false when it could not be had this moment, so they may ask again.
    pub(crate) fn try_stop(&self) -> bool {
        self.clear_steering();
        self.stop_script();
        match self.abort.try_lock() {
            Ok(abort) => {
                if let Some(abort) = &*abort {
                    abort.abort();
                }
                true
            }
            _ => false,
        }
    }

    /// Stop what is running, as the bridge is let go.
    pub(crate) fn stop(&self) {
        self.clear_steering();
        if let Ok(abort) = self.abort.lock()
            && let Some(abort) = &*abort
        {
            abort.abort();
        }
        self.stop_script();
    }

    /// Stop the script the person is running, if one is.
    fn stop_script(&self) {
        if let Some(script) = &*self.script.lock().unwrap_or_else(PoisonError::into_inner) {
            script.cancel();
        }
    }

    /// The person's script runs, or is over with `None`: what stops it.
    fn script_runs(&self, script: Option<gauge_mcp::script::CancellationToken>) {
        *self.script.lock().unwrap_or_else(PoisonError::into_inner) = script;
    }

    fn clear_steering(&self) {
        let mut steering = self.steering.lock().unwrap_or_else(PoisonError::into_inner);
        steering.early.clear();
        steering.followups.clear();
        if let Some(live) = &steering.live {
            live.close();
        }
    }
}

fn combine_followups(queue: &mut VecDeque<PendingSteer>) -> Option<PendingSteer> {
    let first = queue.pop_front()?;
    if queue.is_empty() {
        return Some(first);
    }
    let mut prompts = vec![first.prompt];
    let mut texts = vec![first.text];
    let mut at = first.at;
    while let Some(item) = queue.pop_front() {
        prompts.push(item.prompt);
        texts.push(item.text);
        if item.at.is_some() {
            at = item.at;
        }
    }
    Some(PendingSteer {
        prompt: prompts.join("\n\n"),
        text: texts.join("\n\n"),
        at,
    })
}

/// What a turn's events go to: the editor, the conversation that keeps the
/// turn, and the tool calls under way, by id.
struct TurnEvents<'a> {
    tx: &'a Outbox,
    commands: &'a SyncSender<Command>,
    /// The project folder, where gauge-mcp keeps what it asks the person to make.
    directory: &'a std::path::Path,
    shared: &'a Shared,
    conversation: Option<String>,
    turn: Option<&'a mut conversations::Turn>,
    running: std::collections::HashMap<String, gauge_providers::AgentTargetSummary>,
    /// Whether anything of the turn has been heard yet.
    heard: bool,
    /// Whether the turn was stopped by the user.
    aborted: bool,
    /// The scripts `run` kept this turn and asked the person to run.
    scripts_asked: Vec<String>,
}

impl TurnEvents<'_> {
    fn hear(&mut self, event: AgentEvent, unit: &str) {
        let tx = self.tx;
        if !matches!(event, AgentEvent::Context { .. }) {
            self.heard = true;
        }
        match event {
            // How full Gauge's context is, for the composer's meter.
            AgentEvent::Context { used, limit } => emit(
                tx,
                Event::AgentContext {
                    used,
                    limit,
                    unit: unit.to_owned(),
                    conversation: self.conversation.clone(),
                },
            ),
            AgentEvent::ThinkingDelta(text) => {
                if let Some(turn) = self.turn.as_deref_mut() {
                    turn.thinking(&text);
                }
                emit(tx, Event::Agent(AgentUpdate::Thinking { text }));
            }
            AgentEvent::TextDelta(text) => {
                if let Some(turn) = self.turn.as_deref_mut() {
                    turn.end_thinking();
                }
                emit(tx, Event::Agent(AgentUpdate::Delta { text }));
            }
            AgentEvent::Steered { text } => {
                if let Some(turn) = self.turn.as_deref_mut() {
                    turn.end_thinking();
                }
                let (prompt, at) = self.shared.agent.take_native_steer_meta(&text);
                if let Some(turn) = self.turn.as_deref_mut() {
                    turn.steered(&prompt, at);
                }
                emit(tx, Event::Agent(AgentUpdate::Steered { text: prompt, at }));
            }
            AgentEvent::TurnStarted { .. } => emit(
                tx,
                Event::Agent(AgentUpdate::Status {
                    text: "Planning next step…".to_owned(),
                }),
            ),
            // A tool call is one row of the work log: said as it starts, and
            // again in its place once it ends.
            AgentEvent::ToolCallStarted { id, name, targets } => {
                if let Some(turn) = self.turn.as_deref_mut() {
                    turn.end_thinking();
                }
                if let Some(focus) = focus_event(&name, &targets) {
                    emit(tx, focus);
                }
                let text = steps::running(&name, &targets);
                self.running.insert(id.clone(), targets);
                emit(
                    tx,
                    Event::Agent(AgentUpdate::Tool {
                        id,
                        state: ToolState::Running,
                        text,
                        rendered: None,
                    }),
                );
            }
            AgentEvent::ToolCallFinished {
                id,
                name,
                ok,
                summary,
            } => {
                if summary.awaiting_review() {
                    emit(
                        tx,
                        Event::AgentState {
                            state: AgentState::AwaitingReview,
                            message: None,
                        },
                    );
                }
                // The proposal shows on the timeline as it grows.
                if staged_proposal(&summary) {
                    // A full queue refreshes anyway: the runtime worker republishes a changed
                    // state on its own soon.
                    let _ = self.commands.try_send(Command::Refresh);
                }
                let targets = self.running.remove(&id).unwrap_or_default();
                let text = steps::finished(&name, &targets, ok, &summary);
                // The cut itself was rendered: what Gauge was asked to make is made.
                let rendered =
                    ok && steps::kind(&name, Some(&summary)) == "render" && summary.deliverable;
                emit(
                    tx,
                    Event::Agent(AgentUpdate::Tool {
                        id,
                        state: if ok {
                            ToolState::Done
                        } else {
                            ToolState::Failed
                        },
                        text: text.clone(),
                        rendered: Some(rendered),
                    }),
                );
                if let Some(turn) = self.turn.as_deref_mut() {
                    turn.step_with_ok(&text, ok);
                    // What it made for the person to take is kept with the answer.
                    if let Some(file) = steps::made_file(&name, ok, &summary) {
                        turn.file(self.directory, file);
                    }
                }
                // A script the person is asked to run: a button for it once the turn ends.
                if ok
                    && steps::kind(&name, Some(&summary)) == "run"
                    && summary.asked()
                    && let Some(script) = summary.script.clone()
                    && !self.scripts_asked.contains(&script)
                {
                    self.scripts_asked.push(script);
                }
                // A making the person is asked to run: a card with Make. What the card shows
                // is the ask's parts as gauge-mcp kept them, for the ask the agent was answered
                // with; the agent's words are not read back for them.
                if let (true, Some(media), Some(said)) =
                    (summary.asked(), &summary.media, &summary.ask)
                {
                    let parts = gauge_mcp::kept_ask(self.directory, media, said);
                    if parts.is_none() {
                        log::warn!(
                            "no parts are kept for the ask to make {media}: its card shows the plan alone"
                        );
                    }
                    let ask = conversations::Ask {
                        media: media.clone(),
                        rolls: summary.rolls.filter(|rolls| *rolls > 1),
                        take: summary.take,
                        text: said.clone(),
                        ..conversations::Ask::default()
                    }
                    .with_parts(parts.unwrap_or_default());
                    if let Some(turn) = self.turn.as_deref_mut() {
                        turn.ask(ask);
                    }
                }
            }
            AgentEvent::Done { text } => {
                if let Some(turn) = self.turn.as_deref_mut() {
                    turn.end_thinking();
                    turn.done(&text);
                }
                emit(tx, Event::Agent(AgentUpdate::Done { text }));
            }
            AgentEvent::Aborted => {
                self.aborted = true;
                if let Some(turn) = self.turn.as_deref_mut() {
                    turn.end_thinking();
                    turn.stopped();
                }
                emit(
                    tx,
                    Event::AgentState {
                        state: AgentState::Aborted,
                        message: None,
                    },
                );
                emit(
                    tx,
                    Event::Agent(AgentUpdate::Status {
                        text: "Stopped".to_owned(),
                    }),
                );
            }
        }
    }
}

/// One turn on `agent`. A session that has nothing of the conversation hears
/// what was said in it first.
/// As many scripts as a turn offers a button for.
const MAX_SCRIPT_BUTTONS: usize = 3;

/// Run the project's script `file` for the person who asked with `/run`, shown in the chat
/// as a step of the turn, and what the agent is told of it. A file that is no script of the
/// project is an error for the person, and the agent is not asked.
fn person_ran(
    asked: gauge_mcp::script::PersonRun<'_>,
    events: &mut TurnEvents<'_>,
    unit: &str,
) -> Result<String, String> {
    let file = asked.file;
    let id = "person-run".to_owned();
    events.hear(
        AgentEvent::ToolCallStarted {
            id: id.clone(),
            name: "python".to_owned(),
            targets: Default::default(),
        },
        unit,
    );
    let stop = gauge_mcp::script::CancellationToken::new();
    events.shared.agent.script_runs(Some(stop.clone()));
    let ran = gauge_mcp::script::run_for_person(events.directory, asked, &stop);
    events.shared.agent.script_runs(None);
    // Stopped by the person: the turn they stopped does not go on to the agent.
    if stop.is_cancelled() {
        events.aborted = true;
    }
    let (answer, ok) = match &ran {
        Ok(answer) => (answer.clone(), true),
        Err(error) => (serde_json::json!({"error": error}), false),
    };
    events.hear(
        AgentEvent::ToolCallFinished {
            id,
            name: "python".to_owned(),
            ok,
            summary: Box::new(gauge_providers::summarize_tool_result(&answer)),
        },
        unit,
    );
    let answer = ran?;
    if events.aborted {
        return Err(format!("{file} was stopped."));
    }
    Ok(format!(
        "I ran `{file}` myself with `{} {file}`. This is what it did:\n{answer}\nGo on from \
         there: look at what it made, and mend the script if it failed.",
        gauge_mcp::script::PERSON_RUNS
    ))
}

fn run_turn(
    agent: &mut Agent,
    opened: sessions::Opened,
    request: &AgentRequest,
    earlier: Option<&str>,
    shared: &Shared,
    events: &mut TurnEvents<'_>,
) -> Result<(), BackendError> {
    agent.set_permissions(request.permissions);
    let unit = agent.capabilities().context_unit;
    // `/run <script>` is the person starting a script themself: it runs here, as them, and
    // the agent is told what it did in place of the words.
    // The person's own words are read for it: what they focus on is added to them only
    // for the agent.
    let said = request
        .turn
        .as_ref()
        .map_or(request.text.as_str(), |(prompt, ..)| prompt.as_str());
    let asked = match gauge_tools::script::asked_by_person(said) {
        Some(asked) => person_ran(asked, events, unit).map_err(BackendError::TurnFailed)?,
        None => request.text.clone(),
    };
    let text = match (opened, earlier) {
        (sessions::Opened::New, Some(earlier)) => format!("{earlier}\nNow: {asked}"),
        _ => asked,
    };
    let sent_live = shared
        .agent
        .turn_runs(agent.abort_handle(), agent.steer_handle());
    for (prompt, at) in sent_live {
        emit(
            events.tx,
            Event::Agent(AgentUpdate::Steered { text: prompt, at }),
        );
    }
    agent.run_with_events(&text, &mut |event| events.hear(event, unit))?;
    // What `run` kept for the person to start: a button each, which sends what they would.
    // Each runs the script as it is now: one changed after this does not run by its button.
    let steps: Vec<NextStep> = events
        .scripts_asked
        .iter()
        .filter_map(|script| {
            Some(NextStep {
                label: format!("Run {script}"),
                request: gauge_mcp::script::person_request(events.directory, script)?,
            })
        })
        .take(MAX_SCRIPT_BUTTONS)
        .collect();
    if !steps.is_empty() && !events.aborted {
        emit(events.tx, Event::AgentNext { steps });
    }
    emit(
        events.tx,
        Event::AgentState {
            state: AgentState::Completed,
            message: None,
        },
    );
    Ok(())
}
