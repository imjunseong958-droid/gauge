//! A proposal previewed live: what accepting it would make of the project, held in memory
//! beside the project as it is, and played by the viewer's own compositor in its place with no
//! render. The viewer shows one of the two (`committed` or `proposed`); showing the other is a
//! swap of the project the viewer slot holds, a pointer, and the frame after it costs what a
//! frame costs. Nothing is written to the project folder.
//!
//! What may be previewed is a version made on the revision the project is at, which accepting
//! would make as it is previewed. Previewing ends, and the project as it is shows again, when
//! the person leaves it (`preview_live` with none, `preview_exit`, `preview_stop`), when a
//! rendered preview is asked for, when the version can no longer be accepted as it
//! is (accepted, rejected, or made out of date by a change to the project), and when the
//! project no longer reads. Each says so with `preview {status: exited, proposalId}`; another
//! version previewed replaces it, and says so in the same way of the one it replaces. Each of
//! these is settled with the viewer slot held, so the viewer never plays one proposal's
//! project under another's name, nor a proposal's under none.
//!
//! A `preview_live` waits behind gauged's answers in the runtime worker's queue, while a leave
//! acts where it is sent: [`Asks`] orders them, so that a leave sent after a `preview_live`
//! keeps it from starting.

use super::preview::install_project;
use crate::event::{Preview, PreviewSide, PreviewStatus};
use crate::wake::Outbox;
use crate::{emit_unwaiting, Event, MediaProject, Shared};
use gauge_model::Project;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The order `preview_live`s and the leaves of them were sent in: each `preview_live` has a
/// turn, counted as it is sent, and a leave names the last turn sent before it.
#[derive(Default)]
pub(crate) struct Asks(Mutex<AskTurns>);

#[derive(Default)]
struct AskTurns {
    /// `preview_live`s sent; the turn of the last.
    sent: u64,
    /// Those the runtime worker took off its queue.
    taken: u64,
    /// Every one up to this turn was left before it could start.
    left: u64,
}

impl Asks {
    fn turns(&self) -> MutexGuard<'_, AskTurns> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Count a `preview_live` as sent when `queue` puts it on the runtime worker's queue.
    pub(crate) fn send(&self, queue: impl FnOnce() -> bool) -> bool {
        let mut turns = self.turns();
        let queued = queue();
        if queued {
            turns.sent += 1;
        }
        queued
    }

    /// The turn of the `preview_live` the runtime worker has just taken off its queue.
    pub(crate) fn take(&self) -> u64 {
        let mut turns = self.turns();
        turns.taken += 1;
        turns.taken
    }

    /// Every `preview_live` sent so far is left: none of them starts.
    pub(crate) fn leave(&self) {
        let mut turns = self.turns();
        turns.left = turns.sent;
    }

    fn left(&self, turn: u64) -> bool {
        self.turns().left >= turn
    }
}

/// The proposal previewed live, and the two projects the viewer swaps between.
pub(crate) struct Previewed {
    /// The version previewed.
    pub(crate) proposal: String,
    /// The revision of the project it was made on, which it is previewed on.
    pub(crate) revision: u64,
    /// The project as it is, and what accepting the version makes of it, their media paths
    /// resolved.
    committed: Arc<Project>,
    proposed: Arc<Project>,
    /// Which of the two the viewer shows.
    side: PreviewSide,
}

impl Previewed {
    /// What the viewer slot holds while it shows `self.side`.
    fn shown(&self) -> MediaProject {
        let project = match self.side {
            PreviewSide::Committed => &self.committed,
            _ => &self.proposed,
        };
        MediaProject::Live(Arc::clone(project), self.proposal.clone(), self.side)
    }
}

fn held<T>(lock: &std::sync::Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The version previewed live now, and the revision it was made on.
pub(crate) fn previewed(shared: &Shared) -> Option<(String, u64)> {
    held(&shared.viewer.live)
        .as_ref()
        .map(|previewed| (previewed.proposal.clone(), previewed.revision))
}

/// Preview the version `proposal` live, the `preview_live` of `turn`: `proposed`, what
/// accepting it makes of `committed` (the project at `revision`), is shown in its place.
/// Another version previewed before it goes, said so (`exited`). `false`, and nothing
/// changes, when the person left it before it could start.
pub(crate) fn select(
    shared: &Shared,
    tx: &Outbox,
    turn: u64,
    proposal: String,
    revision: u64,
    committed: Arc<Project>,
    proposed: Arc<Project>,
) -> bool {
    let replaced = {
        let mut slot = held(&shared.viewer.project);
        let mut live = held(&shared.viewer.live);
        if shared.viewer.asks.left(turn) {
            return false;
        }
        let previewed = Previewed {
            proposal,
            revision,
            committed,
            proposed,
            side: PreviewSide::Proposed,
        };
        shared.revision.fetch_add(1, Ordering::SeqCst);
        install_project(shared, &mut slot, previewed.shown());
        live.replace(previewed).filter(|was| {
            live.as_ref()
                .is_some_and(|now| now.proposal != was.proposal)
        })
    };
    if let Some(replaced) = replaced {
        exited(shared, tx, replaced.proposal);
    }
    true
}

/// `preview {status: exited, proposalId}`: `proposal` is no longer previewed live. Said
/// without waiting on the events queue, as a leave the editor sends ends it where it is sent.
fn exited(shared: &Shared, tx: &Outbox, proposal: String) {
    emit_unwaiting(
        shared,
        tx,
        Event::Preview(Preview {
            status: PreviewStatus::Exited,
            proposal_id: Some(proposal),
            ..Preview::default()
        }),
    );
}

/// Show `side` of the proposal previewed live: a swap of the project the viewer slot holds.
/// `false`, and nothing changes, when no proposal is previewed live.
pub(crate) fn show(shared: &Shared, side: PreviewSide) -> bool {
    let mut slot = held(&shared.viewer.project);
    let mut live = held(&shared.viewer.live);
    let Some(previewed) = live.as_mut() else {
        return false;
    };
    if previewed.side != side {
        previewed.side = side;
        shared.revision.fetch_add(1, Ordering::SeqCst);
        install_project(shared, &mut slot, previewed.shown());
    }
    true
}

/// End the live preview, with the viewer slot held (`slot`): the proposal it previewed, if one
/// was. Nothing is put in the slot; whoever ends it puts there what the viewer shows next.
pub(crate) fn end_held(shared: &Shared) -> Option<Previewed> {
    held(&shared.viewer.live).take()
}

/// End the live preview and show the project as it is again: `preview {status: exited,
/// proposalId}` says which proposal it was. Nothing when none was previewed live.
pub(crate) fn end(shared: &Shared, tx: &Outbox) {
    let ended = {
        let mut slot = held(&shared.viewer.project);
        let Some(ended) = end_held(shared) else {
            return;
        };
        shared.revision.fetch_add(1, Ordering::SeqCst);
        install_project(
            shared,
            &mut slot,
            MediaProject::Native(Project::clone(&ended.committed)),
        );
        ended
    };
    exited(shared, tx, ended.proposal);
}

/// The project is now `committed` (at `revision`, its media paths resolved): the viewer shows
/// it, or, while a version previewed live can still be accepted as it is (`proposed`, what it
/// makes of `committed`, with the version's id), that version's side as the viewer showed it.
/// A previewed version that cannot is ended, and said so (`preview {status: exited,
/// proposalId}`). `install` is whether the viewer must open the project again even where the
/// preview goes on as it was: the document or the sequence shown changed.
pub(crate) fn program(
    shared: &Shared,
    tx: &Outbox,
    committed: Arc<Project>,
    revision: u64,
    proposed: Option<(String, Arc<Project>)>,
    install: bool,
) {
    let ended = {
        let mut slot = held(&shared.viewer.project);
        let mut live = held(&shared.viewer.live);
        let kept = match (live.take(), proposed) {
            (Some(previewed), Some((proposal, proposed))) if previewed.proposal == proposal => {
                Ok((
                    previewed.revision,
                    Previewed {
                        proposal,
                        revision,
                        committed: Arc::clone(&committed),
                        proposed,
                        side: previewed.side,
                    },
                ))
            }
            (previewed, _) => Err(previewed),
        };
        match kept {
            Ok((was, previewed)) => {
                let moved = install || was != revision;
                if moved {
                    shared.revision.fetch_add(1, Ordering::SeqCst);
                    install_project(shared, &mut slot, previewed.shown());
                }
                *live = Some(previewed);
                None
            }
            Err(ended) => {
                if install || ended.is_some() {
                    shared.revision.fetch_add(1, Ordering::SeqCst);
                    install_project(
                        shared,
                        &mut slot,
                        MediaProject::Native(Project::clone(&committed)),
                    );
                }
                ended
            }
        }
    };
    if let Some(ended) = ended {
        exited(shared, tx, ended.proposal);
    }
}
