//! `make`: an agent asks for a media to be made from its steps, which the document holds
//! under the media's line or a recipe's file the line names.
//!
//! What it gets depends on the person's own permissions
//! ([`crate::permissions`]). Asking, the default, it is shown what the
//! making would run, as a person is, and the person is asked in the
//! conversation (the editor shows the plan as a card with Make), or makes it
//! with `gauge make` or the editor's Make…, which show the same plan and ask. Where the person lets an agent make on its own, the
//! making runs here, on a thread of this process, as a job the agent reads
//! and can stop, and the media becomes the new take once it is made: an
//! edit undo takes back, and a take kept beside the ones before it.
//!
//! With `preview` it instead asks a model for a quick look at a
//! sequence or a waiting proposal and answers in the same call. That calls the
//! person's model, so it too runs only where they let an agent make on its own.

use super::{Begins, GaugeMcpRouter, McpCode, McpError};
use crate::harness::operation_key;
use gauge_engine::recipe;
use gauge_engine::{CancellationToken, EngineError};
use gauge_generate::Generator;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// How a making's asking starts.
const ASKS: &str = "Asks to make ";
/// Where the latest ask of each media is kept in a project ([`kept_ask`]). Like the rest of
/// `.gauge/cache` it is nobody's to keep: each ask of a media writes over the one before.
const KEPT_ASKS: &str = ".gauge/cache/asks";

/// A making the person is asked to run, in its parts. `make` answers the agent with the
/// words written from them ([`MakingAsk::text`]) and keeps them in the project, so that
/// whoever shows the ask, an editor's card, shows the parts themselves ([`kept_ask`]) and
/// never reads them back out of words that are worded for the agent.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct MakingAsk {
    pub media: String,
    /// The first take it writes.
    pub take: u32,
    /// How many takes it makes, one after another.
    pub rolls: u32,
    /// What the making is for, as the agent said it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
    /// Each step as it would run, in order.
    pub steps: Vec<String>,
    /// What its model has said it does not take.
    pub notes: Vec<String>,
}

impl MakingAsk {
    /// The ask as the agent is answered with it, to say to the person: what it makes, why,
    /// the steps numbered, the notes, and where else the person makes it.
    pub fn text(&self) -> String {
        let (media, take, rolls) = (&self.media, self.take, self.rolls);
        let takes = if rolls > 1 {
            format!("takes {take} to {}", take + rolls - 1)
        } else {
            format!("take {take}")
        };
        let mut text =
            format!("{ASKS}{media}, as {takes}, from the steps under its line in the document:");
        if let Some(why) = &self.why {
            text.push_str(&format!("\n{why}"));
        }
        for (number, step) in self.steps.iter().enumerate() {
            text.push_str(&format!("\n{}. {step}", number + 1));
        }
        for note in &self.notes {
            text.push_str(&format!("\nNote: {note}"));
        }
        text.push_str(&if rolls > 1 {
            format!(
                "\nEach take after the first runs the same steps with every seed one on from the last.\nMake them with `gauge make {media} --rolls {rolls}`, or Make Several in the editor's bin."
            )
        } else {
            format!("\nMake it with `gauge make {media}`, or Make… in the editor's bin.")
        });
        text
    }
}

/// An ask as a project keeps it: its parts, and the words `make` answered with.
#[derive(Serialize, Deserialize)]
struct Kept {
    text: String,
    ask: MakingAsk,
}

/// The file the latest ask of `media` is kept in. Ids are letters, digits, `_` and `-`;
/// anything else a document got past that is not let near a path.
fn kept_file(directory: &Path, media: &str) -> PathBuf {
    let named: String = media
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    directory.join(KEPT_ASKS).join(format!("{named}.json"))
}

/// Keep `ask`, answered with `text`, whole or not at all. The agent's answer is the same
/// either way; an ask that is not kept shows without its parts.
fn keep_ask(directory: &Path, ask: &MakingAsk, text: &str) {
    let file = kept_file(directory, &ask.media);
    let kept = Kept {
        text: text.to_owned(),
        ask: ask.clone(),
    };
    let partial = file.with_extension(format!("{}.partial", std::process::id()));
    let written = file
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| serde_json::to_vec(&kept).map_err(std::io::Error::other))
        .and_then(|bytes| std::fs::write(&partial, bytes))
        .and_then(|()| std::fs::rename(&partial, &file));
    if let Err(error) = written {
        // There may be no partial to take away; nothing reads one that stays.
        let _ = std::fs::remove_file(&partial);
        log::warn!(
            "the ask to make {} was not kept in {}: {error}",
            ask.media,
            file.display()
        );
    }
}

/// The parts of the ask `make` answered with `said` for `media`, in the project in
/// `directory`: `said` is that answer's `ask`, whole or cut short and ended with `…`, as a
/// summary of the answer keeps a long one. None when no ask of the media is kept, or the one
/// kept is another.
pub fn kept_ask(directory: &Path, media: &str, said: &str) -> Option<MakingAsk> {
    let bytes = std::fs::read(kept_file(directory, media)).ok()?;
    let kept: Kept = serde_json::from_slice(&bytes).ok()?;
    let answered = kept.text == said
        || said
            .strip_suffix('…')
            .is_some_and(|cut| !cut.is_empty() && kept.text.starts_with(cut));
    (answered && kept.ask.media == media).then_some(kept.ask)
}

/// The lines a job keeps of what its steps say: the latest.
const KEPT_LINES: usize = 20;
/// How long `wait` waits before it answers that the making goes on.
const MOST_WAIT: Duration = Duration::from_secs(20 * 60);
const WAIT_PAUSE: Duration = Duration::from_millis(200);

/// What a making this session started on its own is doing, for whoever shows makings: an
/// editor says in its toolbar what is being made, as it does of one its person started, and
/// can stop it.
#[derive(Clone, Debug)]
pub enum MakingEvent {
    /// It began: the take it is making, and what stops it.
    Began {
        media: String,
        take: u32,
        stop: CancellationToken,
    },
    /// A line one of its steps said.
    Said {
        media: String,
        take: u32,
        line: String,
    },
    /// Its take is made, and the document has it.
    Made { media: String, take: u32 },
    /// It was stopped, and the media is as it was.
    Stopped { media: String },
    /// It made no take, and why.
    Failed { media: String, why: String },
}

/// Who is told of this session's makings: see [`GaugeMcpRouter::watch_makings`].
pub type MakingWatcher = Arc<dyn Fn(MakingEvent) + Send + Sync>;

/// The makings this session started, shared by every copy of the router.
#[derive(Default)]
pub(crate) struct Makings {
    /// How many full makings it ran without asking, which `permissions.makes` counts.
    started: u32,
    /// How many low-latency neural previews it ran without asking, which `permissions.previews` counts.
    previews: u32,
    jobs: Vec<Job>,
    /// Who is told what they do.
    watcher: Option<MakingWatcher>,
}

struct Job {
    id: String,
    media: String,
    take: u32,
    token: CancellationToken,
    state: Arc<Mutex<JobState>>,
    thread: Option<thread::JoinHandle<()>>,
}

#[derive(Clone)]
enum Status {
    Making,
    Made {
        revision: u64,
        path: String,
        /// The takes it made, the last of which the media is.
        takes: Vec<u32>,
    },
    Failed(String),
    Stopped,
}

struct JobState {
    status: Status,
    said: VecDeque<String>,
}

impl JobState {
    fn json(&self, id: &str, media: &str, take: u32) -> Value {
        let mut value = json!({
            "job": id,
            "media": media,
            "take": take,
            "said": self.said.iter().collect::<Vec<_>>(),
        });
        match &self.status {
            Status::Making => value["status"] = json!("making"),
            Status::Made {
                revision,
                path,
                takes,
            } => {
                let take = takes.last().copied().unwrap_or(take);
                value["status"] = json!("made");
                value["revision"] = json!(revision);
                value["path"] = json!(path);
                value["take"] = json!(take);
                value["next"] = json!(if takes.len() > 1 {
                    value["takes"] = json!(takes);
                    format!(
                        "{media} is take {take} now, the last of takes {}: look at each with \
                         `observe` `frame` `media` and `sheet`, say which kept the most, and have the media \
                         be it with its `use` line",
                        takes
                            .iter()
                            .map(u32::to_string)
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                } else {
                    format!(
                        "{media} is take {take} now: look at it with `observe` `frame` `media` and `sheet`, \
                         and say what the model kept and what it lost"
                    )
                });
            }
            Status::Failed(why) => {
                value["status"] = json!("failed");
                value["error"] = json!(why);
            }
            Status::Stopped => {
                value["status"] = json!("stopped");
                value["error"] = json!(format!(
                    "stopped: no take was made, and {media} is as it was"
                ));
            }
        }
        value
    }
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct MakeInput {
    /// Media id whose steps to run.
    media: Option<String>,
    /// Short note for the user explaining what changed and what to check.
    why: Option<String>,
    /// Running making job id to poll or cancel.
    job: Option<String>,
    /// Block until the making job finishes (up to 20 min).
    #[serde(default)]
    wait: bool,
    /// With `job`: stop the running job.
    #[serde(default)]
    cancel: bool,
    /// With `media`: sequential takes (1–8, incrementing seeds). Only when asked for options.
    #[schemars(range(min = 1, max = 8))]
    rolls: Option<u32>,
    /// Fast synchronous neural lookdev preview (`still` or clip, `auto` permissions).
    preview: Option<super::harness::PreviewInput>,
    /// With `preview`: sequence id (default: first sequence).
    sequence: Option<String>,
    /// With `preview`: pending proposal id to preview.
    proposal: Option<String>,
}

pub(super) fn metadata() -> (&'static str, Value, super::ToolAnnotations) {
    (
        "Run a media's generation steps (or poll/cancel a `job`), or run a synchronous neural lookdev `preview` (`auto` mode). In `ask` mode asks the user (`asked`); in `auto` mode runs (`making`). Fix `observe` `state` `toMake`'s `cannot` first; see `observe` `catalog` `help: \"steps\"`.",
        super::harness::input_schema::<MakeInput>(),
        super::ToolAnnotations {
            read_only_hint: Some(false),
            destructive_hint: Some(false),
            idempotent_hint: Some(false),
        },
    )
}

impl GaugeMcpRouter {
    pub(super) fn make(&self, arguments: Value) -> Result<Value, McpError> {
        let input: MakeInput = super::harness::input(arguments)?;
        if let Some(ref pv) = input.preview {
            if input.media.is_some()
                || input.job.is_some()
                || input.why.is_some()
                || input.rolls.is_some()
                || input.wait
                || input.cancel
            {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`preview` runs a synchronous neural lookdev preview; use alone or with `sequence`/`proposal`",
                ));
            }
            return self.make_preview(input.sequence.as_deref(), input.proposal.as_deref(), pv);
        }
        if input.sequence.is_some() || input.proposal.is_some() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`sequence` and `proposal` go with `preview`",
            ));
        }
        match (&input.media, &input.job) {
            (None, Some(job)) => {
                if input.why.is_some() || input.rolls.is_some() {
                    return Err(McpError::new(
                        McpCode::InvalidArguments,
                        "`why` and `rolls` go with a `media` to make",
                    ));
                }
                self.making_job(job, input.cancel, input.wait)
            }
            (Some(media), None) => {
                if input.cancel {
                    return Err(McpError::new(
                        McpCode::InvalidArguments,
                        "`cancel` stops a `job`; pass the job a making answered with",
                    ));
                }
                let rolls = input.rolls.unwrap_or(1);
                if !(1..=8).contains(&rolls) {
                    return Err(McpError::new(
                        McpCode::InvalidArguments,
                        "`rolls` is how many takes to make, 1 to 8",
                    ));
                }
                self.make_media(media, input.why.as_deref(), input.wait, rolls)
            }
            _ => Err(McpError::new(
                McpCode::InvalidArguments,
                "pass `media` to make one, or `job` to read a making",
            )),
        }
    }

    fn make_media(
        &self,
        media: &str,
        why: Option<&str>,
        wait: bool,
        rolls: u32,
    ) -> Result<Value, McpError> {
        let (_, project) = self.project_at(None)?;
        // A media an edit has just added is in its proposal, not in the project, until the
        // person accepts it: a making is of the project, and is not asked of a proposal.
        if project.media(media).is_none() {
            // Its script names it, and what it would make of the project has it.
            let adds = |proposal: &String| {
                self.project_at(Some(proposal))
                    .is_ok_and(|(_, proposed)| proposed.media(media).is_some())
            };
            if let Some(proposal) = self.pending_with(media).filter(adds) {
                return Err(McpError::new(
                    McpCode::CannotMake,
                    format!(
                        "no media `{media}` in this project yet: it is in proposal {proposal}, which waits for the person; ask for the making once it is accepted"
                    ),
                ));
            }
        }
        let models = Generator::load()
            .map_err(|error| McpError::new(McpCode::CannotMake, error.to_string()))?;
        let cannot = |error: EngineError| {
            McpError::new(
                McpCode::CannotMake,
                super::harness::cannot_said(error, Some(&models)),
            )
        };
        // One making is the recipe as it is written. Several are rolls of it, each with its
        // seeds one on from the last, from the first roll no take of it has had.
        let first = if rolls > 1 {
            recipe::next_roll(&project, &self.dir, media).map_err(cannot)?
        } else {
            0
        };
        let plan =
            recipe::plan_rolled(&project, &self.dir, media, &models, first).map_err(cannot)?;
        let permissions = self.permissions().map_err(|error| {
            McpError::new(
                McpCode::Permissions,
                format!("{error}; the person mends their own permissions file"),
            )
        })?;
        let mut makings = self.makings.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(running) = makings.jobs.iter().find(|job| {
            job.media == media
                && matches!(
                    job.state
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .status,
                    Status::Making
                )
        }) {
            return Err(McpError::new(
                McpCode::Making,
                format!("{media} is being made already: job {}", running.id),
            ));
        }
        let mut answer = json!({
            "media": media,
            "take": plan.take,
            "steps": plan.steps,
            "permissions": permissions.mode.name(),
        });
        if !plan.notes.is_empty() {
            answer["notes"] = json!(plan.notes);
        }
        if rolls > 1 {
            answer["rolls"] = json!(rolls);
            answer["takes"] = json!((plan.take..plan.take + rolls).collect::<Vec<_>>());
        }
        // Every roll is a making the person's limit counts: all of them are let through, or
        // the person is asked for them all.
        if !permissions.runs_makings(makings.started + rolls - 1) {
            drop(makings);
            let ask = MakingAsk {
                media: media.to_owned(),
                take: plan.take,
                rolls,
                why: why
                    .map(str::trim)
                    .filter(|why| !why.is_empty())
                    .map(str::to_owned),
                steps: plan.steps.clone(),
                notes: plan.notes.clone(),
            };
            // What the person is asked, for the agent to say in the conversation; its parts
            // are kept for an editor to show.
            let text = ask.text();
            keep_ask(&self.dir, &ask, &text);
            answer["status"] = json!(gauge_providers::status::ASKED);
            answer["ask"] = json!(text);
            answer["make"] = json!(if rolls > 1 {
                format!(
                    "say `ask` to the person, who makes them with `gauge make {media} --rolls \
                     {rolls}` or Make Several; `observe` `measure` `media` lists the takes once they are made"
                )
            } else {
                format!(
                    "say `ask` to the person, who makes it with `gauge make {media}` or Make…; \
                     `observe` `measure` `media` lists the take once it is made"
                )
            });
            if permissions.mode == crate::permissions::Mode::Auto {
                answer["why"] = json!(format!(
                    "this session has made the {} its person lets an agent make on its own",
                    permissions.makes
                ));
            }
            return Ok(answer);
        }
        // The host this runs in lets the making begin, or none is.
        let drawing = self.begin_drawing(Begins::Making(media))?;
        makings.started += rolls;
        let take = plan.take;
        let id = format!("make-{}", operation_key("job"));
        let token = CancellationToken::new();
        let state = Arc::new(Mutex::new(JobState {
            status: Status::Making,
            said: VecDeque::new(),
        }));
        // Whoever shows makings is told of this one as it goes, from its start.
        let tell = {
            let watcher = makings.watcher.clone();
            move |event: MakingEvent| {
                if let Some(watcher) = &watcher {
                    watcher(event);
                }
            }
        };
        tell(MakingEvent::Began {
            media: media.to_owned(),
            take,
            stop: token.clone(),
        });
        let thread = {
            let (router, token, state) = (self.clone(), token.clone(), state.clone());
            let media = media.to_owned();
            thread::spawn(move || {
                // Held until the making is over.
                let _drawing = drawing;
                // The takes made, in order, and why the making after the last was not.
                let mut all: Vec<recipe::Made> = Vec::new();
                let mut ended = Ok(());
                for roll in 0..rolls {
                    let plan = match roll {
                        0 => Ok(plan.clone()),
                        roll => recipe::plan_rolled(
                            &project,
                            &router.dir,
                            &media,
                            &models,
                            first + roll,
                        ),
                    };
                    let made = plan.and_then(|plan| {
                        let take = plan.take;
                        if roll > 0 {
                            tell(MakingEvent::Began {
                                media: media.clone(),
                                take,
                                stop: token.clone(),
                            });
                        }
                        let mut last = String::new();
                        recipe::make(&project, &router.dir, &plan, &models, &token, |line| {
                            let line = line.trim();
                            if line.is_empty() || line == last {
                                return;
                            }
                            last = line.to_owned();
                            tell(MakingEvent::Said {
                                media: media.clone(),
                                take,
                                line: line.to_owned(),
                            });
                            let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
                            // How far a step has come is one line, said again as it goes on.
                            let further = |said: &str| {
                                let named = |line: &str| {
                                    line.rsplit_once(": ").map(|(named, _)| named.to_owned())
                                };
                                line.ends_with('%')
                                    && said.ends_with('%')
                                    && named(line) == named(said)
                            };
                            if state.said.back().is_some_and(|said| further(said)) {
                                state.said.pop_back();
                            } else if state.said.len() == KEPT_LINES {
                                state.said.pop_front();
                            }
                            state.said.push_back(line.to_owned());
                        })
                    });
                    match made {
                        Ok(made) => all.push(made),
                        Err(error) => {
                            ended = Err(error);
                            break;
                        }
                    }
                }
                // What was made is kept, whatever the making after it came to: the media
                // becomes the last take there is, and the job says why it has no more.
                let takes: Vec<u32> = all.iter().map(|made| made.take).collect();
                let made = match (all.pop(), ended) {
                    (Some(made), ended) => {
                        if let Err(error) = ended {
                            state
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .said
                                .push_back(format!(
                                    "made {} of the {rolls} takes, and the next was not: {error}",
                                    takes.len()
                                ));
                        }
                        Ok(made)
                    }
                    (None, Err(error)) => Err(error),
                    (None, Ok(())) => unreachable!("a making is of one take at least"),
                };
                let status = match made {
                    Ok(made) => match router.place_take(&media, &made.stored) {
                        Ok(revision) => Status::Made {
                            revision,
                            path: made.stored,
                            takes,
                        },
                        Err(error) => Status::Failed(format!(
                            "take {} was made, and the document could not take it: {}; its `use` \
                             line in `observe` `measure` `media` has the media be it",
                            made.take, error.message
                        )),
                    },
                    Err(EngineError::Cancelled) => Status::Stopped,
                    Err(error) => Status::Failed(error.to_string()),
                };
                tell(match &status {
                    Status::Made { takes, .. } => MakingEvent::Made {
                        media: media.clone(),
                        take: takes.last().copied().unwrap_or(take),
                    },
                    Status::Stopped => MakingEvent::Stopped {
                        media: media.clone(),
                    },
                    Status::Failed(why) => MakingEvent::Failed {
                        media: media.clone(),
                        why: why.clone(),
                    },
                    Status::Making => unreachable!("a making that ended is not under way"),
                });
                state.lock().unwrap_or_else(PoisonError::into_inner).status = status;
            })
        };
        makings
            .jobs
            .retain(|job| job.thread.as_ref().is_some_and(|t| !t.is_finished()));
        makings.jobs.push(Job {
            id: id.clone(),
            media: media.to_owned(),
            take,
            token,
            state,
            thread: Some(thread),
        });
        drop(makings);
        if wait {
            return self.making_job(&id, false, true).map(|mut job| {
                job["steps"] = answer["steps"].take();
                job["permissions"] = answer["permissions"].take();
                job
            });
        }
        answer["status"] = json!("making");
        answer["job"] = json!(id);
        Ok(answer)
    }

    /// What a making this session started has said and how it ended: once it has, with `wait`.
    fn making_job(&self, id: &str, cancel: bool, wait: bool) -> Result<Value, McpError> {
        let found = {
            let makings = self.makings.lock().unwrap_or_else(PoisonError::into_inner);
            makings.jobs.iter().find(|job| job.id == id).map(|job| {
                (
                    job.media.clone(),
                    job.take,
                    job.token.clone(),
                    job.state.clone(),
                )
            })
        };
        let (media, take, token, state) = found.ok_or_else(|| {
            McpError::new(
                McpCode::UnknownJob,
                format!("no making `{id}` in this session: a job lasts as long as the session that started it"),
            )
        })?;
        if cancel {
            token.cancel();
        }
        let started = Instant::now();
        loop {
            {
                let state = state.lock().unwrap_or_else(PoisonError::into_inner);
                let ended = !matches!(state.status, Status::Making);
                if ended || !(wait || cancel) || started.elapsed() >= MOST_WAIT {
                    let mut value = state.json(id, &media, take);
                    if !ended && wait {
                        value["still"] = json!("it goes on; pass `job` to read it again");
                    }
                    return Ok(value);
                }
            }
            thread::sleep(WAIT_PAUSE);
        }
    }

    /// Have media `media` be the take at `stored`, as `gauge make` does once it is made: the
    /// revision that is.
    fn place_take(&self, media: &str, stored: &str) -> Result<u64, McpError> {
        let revision = self.runtime.get_state()?.revision;
        let author = self.author();
        let actor = if author.kind == gauge_runtime::AuthorKind::Mcp {
            "mcp"
        } else {
            "agent"
        };
        let state = self.runtime.replace_media_request(
            actor,
            &operation_key("agent-make"),
            media,
            stored,
            revision,
        )?;
        Ok(state.revision)
    }

    /// Wait for the makings this session started, stopping them first when `cancel`. They run on
    /// this process's threads, so a process that ends with one running leaves its model's job
    /// on a server: call this before exiting.
    pub fn finish_makings(&self, cancel: bool) {
        let jobs = std::mem::take(
            &mut self
                .makings
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .jobs,
        );
        if cancel {
            for job in &jobs {
                job.token.cancel();
            }
        }
        for mut job in jobs {
            if let Some(thread) = job.thread.take() {
                // A making thread that panicked has said so already; it is only waited for here.
                let _ = thread.join();
            }
        }
    }

    /// Have `watcher` told what the makings this session starts on its own do, from each
    /// one's start to its end: through this router and every copy of it. An editor shows
    /// them where it shows the makings its person starts.
    pub fn watch_makings(&self, watcher: MakingWatcher) {
        self.makings
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .watcher = Some(watcher);
    }

    /// Check whether this session's permissions allow running a neural preview without asking.
    /// When `reserve` is true, consumes one slot of the session's `previews` allowance (kept
    /// independent of full `makes`).
    pub(crate) fn authorize_preview(&self, reserve: bool) -> Result<(), McpError> {
        let permissions = self.permissions().map_err(|error| {
            McpError::new(
                McpCode::Permissions,
                format!("{error}; the person mends their own permissions file"),
            )
        })?;
        let mut makings = self.makings.lock().unwrap_or_else(PoisonError::into_inner);
        if !permissions.runs_previews(makings.previews) {
            let message = if permissions.mode == crate::permissions::Mode::Auto {
                format!(
                    "this session has already run the {} previews its person lets an agent run on its own",
                    permissions.previews
                )
            } else {
                "neural preview invokes the configured generation model and requires `auto` \
                 permissions (switch to Auto beside the composer, or toggle Live Neural Preview \
                 in the editor toolbar)"
                    .to_owned()
            };
            return Err(McpError::new(McpCode::Permissions, message));
        }
        if reserve {
            makings.previews += 1;
        }
        Ok(())
    }

    /// How many makings this session is running.
    pub fn running_makings(&self) -> usize {
        self.makings
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .jobs
            .iter()
            .filter(|job| {
                job.thread
                    .as_ref()
                    .is_some_and(|thread| !thread.is_finished())
            })
            .count()
    }
}
