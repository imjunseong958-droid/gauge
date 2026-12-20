//! While Kerf works, under your request ([`ChatView::working`]): one line
//! that says what it is at now ("Thinking", the step it is on, "Writing")
//! and for how long, with what it is writing under it, the cut card being
//! built and the footage gathered. The line unfolds the turn so far: its
//! reasoning, its steps, what it said between them and your follow-ups, in
//! the order they came.

use super::picture::{cut_frames, poster_layer, PictureState, CARD_CROSSFADE, CARD_DONE};
use super::script::script_summary;
use super::turns::work_length;
use super::ChatView;
use editor_state::model::TimelineShow;
use editor_state::store::{Step, StepState, WorkEntry};
use editor_ui::icons::Icon;
use editor_ui::motion;
use editor_ui::selectable;
use editor_ui::theme::{self, motion as scene, text};
use editor_ui::ui;
use gpui::{
    div, prelude::*, px, AnimationExt, AnyElement, App, Context, ElementId, HighlightStyle, Rgba,
    StyledText, Window,
};
use std::time::{Duration, Instant};

/// A footage tile's size (`theme::layout`).
pub use editor_ui::theme::layout::FOOTAGE_TILE;
/// The most footage tiles that gather.
pub const FOOTAGE_MOST: usize = 8;

/// How many steps a live tool group shows before collapsing earlier completed ones.
const LIVE_TOOLS_FOLD_AFTER: usize = 5;
const LIVE_TOOLS_TAIL: usize = 4;
/// How many tail lines of live reasoning show before the user expands the block.
const THINKING_PREVIEW_LINES: usize = 3;
/// The fold of the turn under way: what the working line unfolds.
const LIVE_FOLD: &str = "live-work";
/// What every fold of the turn under way begins with: they go when the turn
/// ends ([`ChatView::turn_ended`]).
pub(super) const LIVE_FOLD_OF: &str = "live-";

/// The clock beside live work: minutes and seconds so far, "0:07", "12:40".
pub fn work_clock(seconds: f64) -> String {
    let whole = if seconds.is_finite() {
        seconds.max(0.0).floor() as u64
    } else {
        0
    };
    format!("{}:{:02}", whole / 60, whole % 60)
}

/// Semantic icon for a finished tool step line, shared by the live work log
/// and completed turn folds.
pub(super) fn step_icon(line: &str) -> Icon {
    let trimmed = line.trim();
    if trimmed.starts_with("Looked") || trimmed.starts_with("Looking") {
        Icon::Eye
    } else if trimmed.starts_with("Proposed")
        || trimmed.starts_with("Changed")
        || trimmed.starts_with("Edited")
        || trimmed.starts_with("Editing")
    {
        Icon::Scissors
    } else if trimmed.starts_with("Rendered")
        || trimmed.starts_with("Rendering")
        || trimmed.starts_with("Started a render")
    {
        Icon::Film
    } else if trimmed.starts_with("Made")
        || trimmed.starts_with("Making")
        || trimmed.starts_with("Asked to make")
        || trimmed.starts_with("Preparing a making")
        || trimmed.starts_with("Checked the making")
        || trimmed.starts_with("Stopped making")
        || trimmed.starts_with("Suggested")
        || trimmed.starts_with("Suggesting")
    {
        Icon::Sparkle
    } else if trimmed.starts_with("Read earlier") || trimmed.starts_with("Reading earlier") {
        Icon::Search
    } else {
        Icon::Check
    }
}

/// Headline for a finished thinking block ("Thought for 4s", or "Thought").
pub(super) fn thought_headline(seconds: Option<f64>) -> String {
    match seconds.filter(|seconds| seconds.is_finite() && *seconds >= 0.5) {
        Some(seconds) => format!("Thought for {}", work_length(seconds)),
        None => "Thought".to_owned(),
    }
}

/// Tail preview of live thinking text: the latest `max_lines` non-empty lines.
fn thinking_preview(text: &str, max_lines: usize) -> String {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if lines.len() <= max_lines {
        lines.join("\n")
    } else {
        format!("…\n{}", lines[lines.len() - max_lines..].join("\n"))
    }
}

/// Chronological groups built from `Work::activity` for rendering.
enum LiveChunk {
    Thinking {
        index: usize,
        text: String,
        started: Instant,
        ended: Option<Instant>,
    },
    Tools {
        index: usize,
        steps: Vec<Step>,
    },
    Prose {
        index: usize,
        text: String,
    },
    Steer {
        index: usize,
        text: String,
        at: Option<f64>,
        absorbed: bool,
    },
}

fn group_activity(activity: &[WorkEntry]) -> Vec<LiveChunk> {
    let mut chunks = Vec::new();
    for (index, entry) in activity.iter().enumerate() {
        match entry {
            WorkEntry::Thinking {
                text,
                started,
                ended,
            } => chunks.push(LiveChunk::Thinking {
                index,
                text: text.clone(),
                started: *started,
                ended: *ended,
            }),
            WorkEntry::Tool(step) => {
                if let Some(LiveChunk::Tools { steps, .. }) = chunks.last_mut() {
                    steps.push(step.clone());
                } else {
                    chunks.push(LiveChunk::Tools {
                        index,
                        steps: vec![step.clone()],
                    });
                }
            }
            WorkEntry::Prose(text) => chunks.push(LiveChunk::Prose {
                index,
                text: text.clone(),
            }),
            WorkEntry::Steer { text, at, absorbed } => chunks.push(LiveChunk::Steer {
                index,
                text: text.clone(),
                at: *at,
                absorbed: *absorbed,
            }),
        }
    }
    chunks
}

impl ChatView {
    /// Under Reduce Motion, the working clock's one timer: it draws the
    /// conversation again once each `CLOCK_FRAME` while Kerf works, and
    /// stops when it does not (or motion is on again: the row's own frames
    /// move the clock then). Asking again while it runs starts no other.
    fn keep_clock(&mut self, cx: &mut Context<Self>) {
        if self.clock.is_some() {
            return;
        }
        self.clock = Some(cx.spawn(async move |this, cx| loop {
            cx.background_executor().timer(scene::CLOCK_FRAME).await;
            let going = this
                .update(cx, |this, cx| {
                    let busy = this.session.read(cx).state.work.busy();
                    if busy && motion::reduced() {
                        cx.notify();
                    } else {
                        this.clock = None;
                    }
                    busy && motion::reduced()
                })
                .unwrap_or(false);
            if !going {
                break;
            }
        }));
    }

    /// As the conversation draws the working row under Reduce Motion, the
    /// clock's timer is kept ([`Self::keep_clock`]). Reduce Motion is read
    /// as it draws: Settings turns it on or off with only the window drawn
    /// again to say so.
    pub(super) fn follow_clock(&mut self, cx: &mut Context<Self>) {
        if motion::reduced() && self.working_shows(cx) {
            self.keep_clock(cx);
        }
    }

    /// Whether the working row shows: a turn under way that has started,
    /// in the conversation open (the list draws it there only).
    fn working_shows(&self, cx: &App) -> bool {
        let session = self.session.read(cx);
        let work = &session.state.work;
        work.busy() && work.started.is_some() && work.conversation == session.conversation
    }

    /// What Kerf is doing now, under your request: the line that says what it
    /// is at, which unfolds the turn so far; and under it your follow-ups,
    /// what it is writing, the cut card it is building and the footage
    /// gathered. Folded, the conversation holds only the line and the words.
    pub(super) fn working(
        &self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let started = self.session.read(cx).state.work.started?;
        if !motion::reduced() {
            window.request_animation_frame();
        }
        let (activity, steps, answer) = {
            let session = self.session.read(cx);
            let work = &session.state.work;
            (
                work.activity.clone(),
                work.steps.clone(),
                work.answer.clone(),
            )
        };
        let chunks = if !activity.is_empty() {
            group_activity(&activity)
        } else {
            let mut fallback = Vec::new();
            if !steps.is_empty() {
                fallback.push(LiveChunk::Tools { index: 0, steps });
            }
            if !answer.trim().is_empty() {
                fallback.push(LiveChunk::Prose {
                    index: 1,
                    text: answer,
                });
            }
            fallback
        };

        // What it is at: the step it is on, the words it is writing, or
        // thinking, which is also what it does between the two.
        let step = chunks.iter().rev().find_map(|chunk| match chunk {
            LiveChunk::Tools { steps, .. } => steps
                .iter()
                .rev()
                .find(|step| step.state == StepState::Running)
                .map(|step| step.text.trim().to_owned()),
            _ => None,
        });
        let writes = matches!(
            chunks.last(),
            Some(LiveChunk::Prose { text, .. }) if !text.trim().is_empty()
        );
        let at = if self.stopping {
            "Stopping…".to_owned()
        } else if let Some(step) = step.filter(|step| !step.is_empty()) {
            step
        } else if writes {
            "Writing".to_owned()
        } else {
            "Thinking".to_owned()
        };
        let open = self.is_open(LIVE_FOLD);
        let unfolds = chunks.iter().any(|chunk| match chunk {
            LiveChunk::Thinking { text, .. } => !text.trim().is_empty(),
            LiveChunk::Tools { .. } => true,
            // The words it is writing show under the line as they are.
            LiveChunk::Prose { index, .. } => {
                !matches!(chunks.last(), Some(LiveChunk::Prose { index: last, .. }) if last == index)
            }
            LiveChunk::Steer { .. } => false,
        });

        let mut column = div().flex().flex_col().gap(px(12.0));
        column = column.child(self.working_line(started, at, unfolds, window, cx));

        let last = chunks.len().saturating_sub(1);
        for (place, chunk) in chunks.into_iter().enumerate() {
            match chunk {
                LiveChunk::Thinking {
                    index,
                    text,
                    started: think_started,
                    ended,
                } => {
                    if open {
                        column = column.children(self.live_thinking(
                            index,
                            &text,
                            think_started,
                            ended,
                            window,
                            cx,
                        ));
                    }
                }
                LiveChunk::Tools { index, steps } => {
                    if open {
                        column = column.child(self.live_tools(index, steps, cx));
                    }
                }
                // Folded, only the words it is writing now: what it said
                // before a step is part of how it worked.
                LiveChunk::Prose { index, text } => {
                    if !text.trim().is_empty() && (open || place == last) {
                        column = column.child(self.prose(
                            &text,
                            &format!("live-prose-{index}"),
                            theme::ink(),
                            cx,
                        ));
                    }
                }
                LiveChunk::Steer {
                    index,
                    text,
                    at,
                    absorbed,
                } => {
                    let mut steer = self.you(&text, at, &format!("live-steer-{index}"), cx);
                    if !absorbed {
                        steer = steer.child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(theme::space::S4))
                                .child(
                                    div()
                                        .size(px(4.0))
                                        .rounded_full()
                                        .bg(theme::activity::kerf()),
                                )
                                .child(ui::label("Steering…", text::META, theme::ink3())),
                        );
                    }
                    column = column.child(steer.with_animation(
                        ElementId::Name(format!("live-steer-in-{index}").into()),
                        motion::animation(scene::APPEAR),
                        |item, t| item.opacity(t).mt(px(scene::APPEAR_RISE * (1.0 - t))),
                    ));
                }
            }
        }

        // The first cut it is making: its card, at work.
        if let Some(card) = self.building_card(window, cx) {
            column = column.child(card);
        }
        // The footage it will choose from.
        if let Some(tiles) = self.footage_sheet(cx) {
            column = column.child(tiles);
        }

        Some(column.into_any_element())
    }

    /// The working line: the mark, what Kerf is `at` (its letters brighten
    /// in a wave), the clock, and, where there is something of the turn to
    /// unfold, the chevron that unfolds it.
    fn working_line(
        &self,
        started: Instant,
        at: String,
        unfolds: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::Stateful<gpui::Div> {
        let clock = work_clock(started.elapsed().as_secs_f64());
        let word = if self.stopping {
            ui::line(at, text::BODY, theme::ink3()).min_w_0()
        } else {
            shimmer_word(at, started, theme::ink3())
        };
        let row = div()
            .id(LIVE_FOLD)
            .flex()
            .items_center()
            .gap(px(theme::space::S8))
            .min_w_0()
            .child(work_mark(started, self.stopping))
            .child(word)
            .child(ui::label(clock, text::MONO_SMALL, theme::ink3()).flex_none());
        if !unfolds && !self.is_open(LIVE_FOLD) {
            return row;
        }
        row.cursor_pointer()
            .child(self.chevron(LIVE_FOLD, theme::ink3(), window))
            .on_click(cx.listener(|this, _, _, cx| this.toggle_fold(LIVE_FOLD, cx)))
    }

    /// A block of reasoning in the turn unfolded: what it is thinking now, its
    /// latest lines; or what it thought, folded to "Thought for …".
    fn live_thinking(
        &self,
        index: usize,
        text: &str,
        started: Instant,
        ended: Option<Instant>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<gpui::Div> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        let key = format!("live-think-{index}");
        let expanded = self.is_open(&key);
        let active = ended.is_none();
        let body = |shown: String| {
            div()
                .pl(px(10.0))
                .py(px(2.0))
                .border_l_1()
                .border_color(if active {
                    theme::line2()
                } else {
                    theme::line()
                })
                .child(
                    theme::type_style(div(), text::CONTROL)
                        .text_color(theme::ink3())
                        .child(selectable::selectable(
                            &self.selections,
                            ElementId::Name(format!("live-think-body-{index}").into()),
                            format!("live-think-{index}"),
                            0,
                            shown,
                        )),
                )
        };
        // The working line already says it is thinking, and for how long.
        if active {
            return Some(body(thinking_preview(trimmed, THINKING_PREVIEW_LINES)));
        }
        let seconds = ended
            .map(|end| end.saturating_duration_since(started).as_secs_f64())
            .filter(|seconds| *seconds >= 0.5);
        let toggle = key.clone();
        let header = div()
            .id(ElementId::Name(key.clone().into()))
            .flex()
            .items_center()
            .gap(px(theme::space::S6))
            .cursor_pointer()
            .hover(|row| row.text_color(theme::ink2()))
            .child(Icon::Sparkle.view(11.0, theme::ink3()))
            .child(ui::label(
                thought_headline(seconds),
                text::META,
                theme::ink3(),
            ))
            .child(self.chevron(&key, theme::ink3(), window))
            .on_click(cx.listener(move |this, _, _, cx| this.toggle_fold(&toggle, cx)));
        let block = div()
            .flex()
            .flex_col()
            .gap(px(theme::space::S6))
            .child(header);
        Some(if expanded {
            block.child(body(trimmed.to_owned()))
        } else {
            block
        })
    }

    /// A grouped block of tool calls inside the live timeline, folding long
    /// earlier runs cleanly while keeping running/failed calls visible.
    fn live_tools(&self, index: usize, steps: Vec<Step>, cx: &mut Context<Self>) -> gpui::Div {
        let key = format!("live-tools-{index}");
        let expanded = self.is_open(&key);
        let total = steps.len();
        let latest = total.saturating_sub(1);
        let tail_start = total.saturating_sub(LIVE_TOOLS_TAIL);

        let mut hidden = 0usize;
        let mut visible: Vec<(usize, Step)> = Vec::with_capacity(total);
        for (i, step) in steps.into_iter().enumerate() {
            let keep = expanded
                || total <= LIVE_TOOLS_FOLD_AFTER
                || i >= tail_start
                || step.state != StepState::Done;
            if keep {
                visible.push((i, step));
            } else {
                hidden += 1;
            }
        }

        let mut list = div()
            .flex()
            .flex_col()
            .gap(px(theme::space::S4))
            .pl(px(10.0))
            .border_l_1()
            .border_color(theme::line());

        if hidden > 0 {
            let toggle = key.clone();
            let label = if hidden == 1 {
                "Show 1 earlier step".to_owned()
            } else {
                format!("Show {hidden} earlier steps")
            };
            list = list.child(
                div()
                    .id(ElementId::Name(key.into()))
                    .flex()
                    .items_center()
                    .gap(px(theme::space::S4))
                    .cursor_pointer()
                    .child(Icon::ChevronRight.view(11.0, theme::ink3()))
                    .child(ui::label(label, text::META, theme::ink3()))
                    .hover(|row| row.text_color(theme::ink2()))
                    .on_click(cx.listener(move |this, _, _, cx| this.toggle_fold(&toggle, cx))),
            );
        }

        list.children(visible.into_iter().map(|(i, step)| {
            let (icon, color) = match step.state {
                StepState::Running => (Icon::Dot, theme::activity::kerf()),
                StepState::Done => (step_icon(&step.text), theme::ink3()),
                StepState::Failed => (Icon::Close, theme::neg()),
            };
            let ink = match step.state {
                StepState::Failed => theme::neg(),
                StepState::Running => theme::ink(),
                StepState::Done if i == latest => theme::ink2(),
                StepState::Done => theme::ink3(),
            };
            div()
                .flex()
                .items_center()
                .gap(px(theme::space::S6))
                .child(icon.view(12.0, color))
                .child(ui::line(step.text, text::CONTROL, ink))
        }))
    }

    /// Follows the turn and the first cut it makes as the session changes,
    /// before the conversation is drawn again: footage is wanted as a turn
    /// starts on footage with no cut, gathers once its posters have come,
    /// and goes when it ends; the cut being made is followed (its newest
    /// clip as it draws, [`ChatView::follow_newest`]), and when it is done
    /// it says so.
    pub(super) fn follow_turn(&mut self, cx: &mut Context<Self>) {
        let session = self.session.read(cx);
        let started = session.state.work.started;
        if started != self.turn_seen {
            self.turn_seen = started;
            self.footage = None;
            self.taken.clear();
            let timeline = session.timeline();
            self.footage_wanted = started.is_some()
                && !motion::reduced()
                && session.picture_open != Some(true)
                && !timeline.has_clips()
                && !timeline.sources.is_empty();
        }
        if started.is_none() {
            self.footage = None;
            self.footage_wanted = false;
        }
        let cutting = session
            .cutting()
            .then(|| {
                session
                    .first_cut()
                    .map(|(proposal, _)| proposal.proposal_id.clone())
            })
            .flatten();
        match cutting {
            Some(id) => self.building = Some(id),
            None => {
                if let Some(was) = self.building.take() {
                    self.built = Some((was, Instant::now()));
                    self.newest = None;
                    self.turning = None;
                }
            }
        }
        if self
            .built
            .as_ref()
            .is_some_and(|(_, at)| at.elapsed() >= CARD_DONE)
        {
            self.built = None;
        }
        // The picture went back from the stage: the card has it again. (A
        // card just pressed, the picture not yet in, keeps it.)
        let open = session.picture_open;
        if self.picture_seen == Some(true) && open == Some(false) {
            self.stage_proposal = None;
        }
        self.picture_seen = open;
        self.gather_footage(cx);
    }

    /// The newest clip a building cut's picture shows, as its posters come
    /// while the working row shows it: a newer one turns in over the last
    /// (at once under Reduce Motion) until `CARD_CROSSFADE` has gone by, or
    /// the poster it turns from has.
    ///
    /// As the conversation draws, in the same frame as the picture that
    /// shows the newest poster come: a poster lands before the session says
    /// so, and the picture never shows it whole before it turns in.
    pub(super) fn follow_newest(&mut self, cx: &App) {
        if self.building.is_none() || !self.working_shows(cx) {
            return;
        }
        let session = self.session.read(cx);
        let Some((_, cut)) = session.first_cut() else {
            return;
        };
        let (frames, _) = cut_frames(cut);
        let newest = frames
            .iter()
            .rev()
            .find(|(_, source)| session.artwork.poster(source).is_some())
            .map(|(_, source)| source.clone());
        if newest != self.newest {
            if let (Some(old), false) = (self.newest.take(), motion::reduced()) {
                self.turning = Some((old, Instant::now()));
            }
            self.newest = newest;
        }
        if self.turning.as_ref().is_some_and(|(before, at)| {
            at.elapsed() >= CARD_CROSSFADE || session.artwork.poster(before).is_none()
        }) {
            self.turning = None;
        }
    }

    /// The footage a turn wants gathers while the working row shows, once
    /// its posters have come.
    fn gather_footage(&mut self, cx: &App) {
        if !self.footage_wanted || self.footage.is_some() || !self.working_shows(cx) {
            return;
        }
        let session = self.session.read(cx);
        let timeline = session.timeline();
        let posters: Vec<String> = timeline
            .sources
            .iter()
            .filter(|source| session.artwork.poster(&source.id).is_some())
            .take(FOOTAGE_MOST)
            .map(|source| source.id.clone())
            .collect();
        // A folder just brought in has its posters still to come.
        if !timeline.sources.is_empty() && posters.len() >= timeline.sources.len().min(FOOTAGE_MOST)
        {
            self.footage = Some((posters, Instant::now()));
            self.footage_wanted = false;
        }
    }

    /// The card of the first cut Kerf is making: its picture at work, its
    /// title, and nothing to do with it yet.
    fn building_card(&self, window: &mut Window, cx: &mut Context<Self>) -> Option<AnyElement> {
        let id = self.building.clone()?;
        let (title, cut) = {
            let session = self.session.read(cx);
            let (proposal, cut) = session.first_cut()?;
            (
                script_summary(&proposal.script, proposal.version),
                cut.clone(),
            )
        };
        let state = self.building_state(&id, cx);
        let picture = self.cut_picture(&id, &cut, state, window, cx);
        Some(
            div()
                .flex()
                .flex_col()
                .gap(px(theme::space::S8))
                .p(px(10.0))
                .rounded(px(theme::radius::CARD))
                .bg(theme::raised())
                .border_1()
                .border_color(theme::line())
                .child(picture)
                .child(div().px(px(theme::space::S4)).child(ui::line(
                    title,
                    text::BODY_NAME,
                    theme::ink(),
                )))
                .with_animation(
                    "building-card",
                    motion::animation(scene::APPEAR),
                    |card, t| card.opacity(t),
                )
                .into_any_element(),
        )
    }

    /// How a building cut's picture stands: at work, the newest clip placed
    /// turning in over the last ([`ChatView::follow_newest`]).
    fn building_state(&self, id: &str, cx: &App) -> PictureState {
        let mut state = PictureState {
            working: true,
            finished: None,
            ..self.picture_state(id, cx)
        };
        if let Some((before, at)) = &self.turning {
            let t = at.elapsed().as_secs_f32() / CARD_CROSSFADE.as_secs_f32();
            let session = self.session.read(cx);
            if let Some(poster) = session.artwork.poster(before).filter(|_| t < 1.0) {
                state.before = Some((poster, motion::ease(t)));
            }
        }
        state
    }

    /// The footage Kerf starts on, as named poster tiles popping in one
    /// after another; it goes when the turn ends.
    fn footage_sheet(&self, cx: &App) -> Option<AnyElement> {
        let (ids, _) = self.footage.as_ref()?;
        let session = self.session.read(cx);
        let timeline = session.timeline();
        let tiles = ids.iter().enumerate().filter_map(|(index, id)| {
            let poster = session.artwork.poster(id)?;
            let name = timeline.media_name(id);
            let delay = scene::POP_STAGGER.as_secs_f32() * index as f32;
            let pop = scene::POP.as_secs_f32();
            let whole = Duration::from_secs_f32(delay + pop);
            // Gone on from here to become a clip, its place stays.
            let taken = self.taken.contains(id);
            let (tiles, key) = (self.tiles.clone(), id.clone());
            Some(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(theme::space::S4))
                    .w(px(FOOTAGE_TILE.0))
                    .when(taken, |tile| tile.invisible())
                    .child(
                        div()
                            .relative()
                            .w(px(FOOTAGE_TILE.0))
                            .h(px(FOOTAGE_TILE.1))
                            .rounded(px(theme::radius::SMALL))
                            .overflow_hidden()
                            .bg(theme::well())
                            .child(poster_layer(poster, theme::radius::SMALL))
                            // Where it is, for what goes on from it.
                            .child(
                                gpui::canvas(
                                    move |bounds, _, _| {
                                        tiles.borrow_mut().insert(key.clone(), bounds);
                                    },
                                    |_, _, _, _| {},
                                )
                                .absolute()
                                .inset_0(),
                            ),
                    )
                    .child(ui::line(name, text::META, theme::ink2()))
                    .with_animation(
                        ElementId::Name(format!("footage-{id}").into()),
                        gpui::Animation::new(motion::duration(whole).max(Duration::from_millis(1))),
                        move |tile, t| {
                            let local = ((t * (delay + pop) - delay) / pop).clamp(0.0, 1.0);
                            let eased = motion::ease(local);
                            tile.opacity(eased)
                                .mt(px(scene::FOOTAGE_RISE * (1.0 - eased)))
                        },
                    ),
            )
        });
        Some(
            div()
                .flex()
                .flex_wrap()
                .gap(px(theme::space::S12))
                .children(tiles)
                .into_any_element(),
        )
    }

    /// Where media `source`'s footage tile shows in the window, as last
    /// laid out, while it is in sight and has not gone on.
    pub fn footage_tile_bounds(&self, source: &str) -> Option<gpui::Bounds<gpui::Pixels>> {
        if self.taken.contains(source) {
            return None;
        }
        let bounds = self.tiles.borrow().get(source).copied()?;
        self.in_sight(bounds).then_some(bounds)
    }

    /// Footage `source` has gone on from its tile (to become a clip): its
    /// place stays, empty, until the sheet goes.
    pub fn take_footage(&mut self, source: &str, cx: &mut Context<Self>) {
        if self.taken.insert(source.to_owned()) {
            cx.notify();
        }
    }
}

/// Words whose letters brighten in a soft travelling wave once each
/// `WORK_SHIMMER` (still under Reduce Motion), on one line.
fn shimmer_word(words: String, started: Instant, base: Rgba) -> gpui::Div {
    let still = |words: String, ink: Rgba| ui::line(words, text::BODY, ink).min_w_0();
    if motion::reduced() {
        return still(words, theme::ink2());
    }
    let phase = motion::phase(started, scene::WORK_SHIMMER);
    let Some(at) = motion::shimmer_at(phase, 1.0) else {
        return still(words, base);
    };
    let peak = theme::ink();
    let count = words.chars().count().max(1) as f32;
    let half_width = 0.32_f32;
    let runs: Vec<(std::ops::Range<usize>, HighlightStyle)> = words
        .char_indices()
        .enumerate()
        .filter_map(|(i, (byte, ch))| {
            let center = (i as f32 + 0.5) / count;
            let dist = (center - at).abs();
            if dist >= half_width {
                return None;
            }
            let t = 0.5 * (1.0 + (std::f32::consts::PI * dist / half_width).cos());
            let blended = Rgba {
                r: base.r + (peak.r - base.r) * t,
                g: base.g + (peak.g - base.g) * t,
                b: base.b + (peak.b - base.b) * t,
                a: base.a + (peak.a - base.a) * t,
            };
            Some((
                byte..byte + ch.len_utf8(),
                HighlightStyle {
                    color: Some(blended.into()),
                    ..Default::default()
                },
            ))
        })
        .collect();
    theme::type_style(div(), text::BODY)
        .text_color(base)
        .min_w_0()
        .whitespace_nowrap()
        .overflow_hidden()
        .child(StyledText::new(words).with_highlights(runs))
}

/// How far apart the working mark's four dots are, and how large each is.
const MARK_DOT: f32 = 3.0;
const MARK_GAP: f32 = 3.0;

/// How bright the working mark's dot at `place` of its round (0 to 1, by
/// quarters round the square) is at `phase` of the pulse: each brightens as
/// its turn comes and dims until the next.
pub fn mark_light(phase: f32, place: f32) -> f32 {
    let from = (phase - place).rem_euclid(1.0);
    let lit = 0.5 + 0.5 * (from * std::f32::consts::TAU).cos();
    0.25 + 0.75 * lit * lit
}

/// The mark beside what Kerf is at: four dots in a square, brightening one
/// after the other round it once each `WORK_PULSE` (alike and still under
/// Reduce Motion, and dim while it stops).
fn work_mark(started: Instant, stopping: bool) -> gpui::Div {
    let phase = motion::phase(started, scene::WORK_PULSE);
    let dot = |place: f32| {
        let light = if stopping {
            0.4
        } else if motion::reduced() {
            0.85
        } else {
            mark_light(phase, place)
        };
        div()
            .size(px(MARK_DOT))
            .rounded_full()
            .bg(if stopping {
                theme::ink3()
            } else {
                theme::activity::kerf()
            })
            .opacity(light)
    };
    let row = |left: f32, right: f32| {
        div()
            .flex()
            .gap(px(MARK_GAP))
            .child(dot(left))
            .child(dot(right))
    };
    div()
        .flex()
        .flex_col()
        .flex_none()
        .gap(px(MARK_GAP))
        .child(row(0.0, 0.25))
        .child(row(0.75, 0.5))
}
