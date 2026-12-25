//! A shared project's media files in the editor: copies into `media/` made
//! off the runtime worker (named by what they hold; see
//! [`gauge_collab::media`]), and which media are offline, not downloaded, or
//! not carried by the project's repository.

use crate::error::BridgeError;
use crate::event::{ErrorEvent, Event};
use crate::wake::Outbox;
use crate::CommandName;
use crate::{emit, Command, Shared};
use gauge_collab::git::is_lfs_pointer;
use gauge_collab::media::{absolute, external};
pub(crate) use gauge_collab::media::{copy_into_media, needs_copy};
use gauge_model::Project;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex};

/// Copy the file at `path` into the project's `media/` folder on its own
/// thread, then hand the runtime worker `then(copy)`, which names the copy
/// by its project-relative path. A file `probe` refuses is reported and
/// never copied, so what is not media never lands in `media/`, where the
/// next sync would share it; so is a copy that fails.
pub(crate) fn copy_then(
    shared: &Arc<Shared>,
    path: &str,
    commands: &SyncSender<Command>,
    tx: &Outbox,
    probe: impl FnOnce(&Path) -> Result<(), BridgeError> + Send + 'static,
    then: impl FnOnce(String) -> Command + Send + 'static,
) {
    let source = absolute(&shared.directory, Path::new(path));
    let copying = Copying::start(shared);
    let (commands, tx) = (commands.clone(), tx.clone());
    shared.workers.spawn("bridge:copy", move || {
        if let Err(error) = probe(&source) {
            drop(copying);
            crate::error(&tx, format!("cannot import: {error}"));
            return;
        }
        let copied = copy_into_media(&copying.0.directory, &source);
        drop(copying);
        match copied {
            Ok(copy) => {
                // The runtime worker is gone only as the bridge closes; the copy then stays in
                // media/, not imported.
                let _ = commands.send(then(copy));
            }
            Err(error) => crate::error(
                &tx,
                format!("cannot copy {} into media/: {error}", source.display()),
            ),
        }
    });
}

/// The project's media files, as the bridge last saw them: the status last emitted, and
/// the copies into `media/` still running.
#[derive(Default)]
pub(crate) struct Files {
    pub(crate) status: Mutex<MediaStatus>,
    pub(crate) copies: AtomicUsize,
}

/// The makings under way: this bridge's, by the media each makes, with what cancels it;
/// and those another program runs on this project that are shown, by the media each
/// makes, with the take and the line last shown of it.
#[derive(Default)]
pub(crate) struct Makings {
    ours: Mutex<BTreeMap<String, gauge_engine::CancellationToken>>,
    others: Mutex<BTreeMap<String, (u32, String)>>,
}

/// Who shows the makings an agent's session runs on its own, where the person lets it: the
/// events a person's making sends, so the toolbar says what is being made. The session's router places the take itself, so nothing is replaced here.
pub(crate) fn agent_makings(shared: Arc<Shared>, tx: Outbox) -> gauge_mcp::MakingWatcher {
    use gauge_mcp::MakingEvent;
    let ended = |shared: &Shared, media: &str| {
        if let Ok(mut makings) = shared.makings.ours.lock() {
            makings.remove(media);
        }
    };
    Arc::new(move |event| match event {
        MakingEvent::Began { media, take, stop } => {
            if let Ok(mut makings) = shared.makings.ours.lock() {
                makings.entry(media.clone()).or_insert(stop.clone());
            }
            // Let begin just before the bridge closed, and told of only now: the makings were
            // stopped in between, without this one among them.
            if shared.closed.load(std::sync::atomic::Ordering::SeqCst) {
                stop.cancel();
            }
            crate::emit(&tx, making(&media, take, ""));
        }
        MakingEvent::Said { media, take, line } => crate::emit(&tx, making(&media, take, &line)),
        MakingEvent::Made { media, take } => {
            ended(&shared, &media);
            crate::emit(&tx, Event::MediaMade { media, take });
        }
        MakingEvent::Stopped { media } => {
            ended(&shared, &media);
            crate::emit(&tx, Event::MediaMakeCancelled { media });
        }
        MakingEvent::Failed { media, why } => {
            ended(&shared, &media);
            make_failed(&tx, &media, why);
        }
    })
}

/// A making of media `id` under way: the take it is making, and the line its steps last
/// said, empty when it has only begun.
fn making(id: &str, take: u32, line: &str) -> Event {
    Event::MediaMaking {
        media: id.to_owned(),
        take,
        line: line.to_owned(),
    }
}

/// A making of media `id` that did not end with a take: an `error` that names the media,
/// so that what shows it being made stops, said by its code where the refusal has one.
fn make_failed(tx: &Outbox, id: &str, why: impl Into<BridgeError>) {
    let why = why.into();
    crate::emit(
        tx,
        Event::Error(ErrorEvent {
            message: format!("cannot make {id}: {why}"),
            why: Some(why.to_string()),
            code: why.code(),
            command: Some(CommandName::MediaMake),
            media: Some(id.to_owned()),
            ..ErrorEvent::default()
        }),
    );
}

/// Show what other programs are making of this project, `gauge make` or an agent's own
/// gauge-mcp, as a making of the editor's own shows: `media_making` when one begins and for
/// each line it says, then `media_made`, `media_make_cancelled`, or an `error` that names
/// the media. Each says what it is doing in the project's folder
/// (`gauge_engine::recipe::told`); the ones `this_program` runs show by themselves. One that
/// ended before it was ever shown is not news.
pub(crate) fn follow_others_makings(shared: &Shared, this_program: u32, tx: &Outbox) {
    use gauge_engine::recipe::Going;
    let told: Vec<gauge_engine::recipe::Told> = gauge_engine::recipe::told(&shared.directory)
        .into_iter()
        .filter(|told| told.pid != this_program)
        .collect();
    let Ok(mut shown) = shared.makings.others.lock() else {
        return;
    };
    for told in &told {
        let media = told.media.as_str();
        match told.going {
            Going::Making if !told.gone() => {
                let now = (told.take, told.line.clone());
                if shown.get(media) != Some(&now) {
                    crate::emit(tx, making(media, told.take, &told.line));
                    shown.insert(media.to_owned(), now);
                }
            }
            _ if shown.remove(media).is_none() => {}
            Going::Making => make_failed(tx, media, "the program making it has gone"),
            Going::Made => crate::emit(
                tx,
                Event::MediaMade {
                    media: media.to_owned(),
                    take: told.take,
                },
            ),
            Going::Stopped => {
                crate::emit(
                    tx,
                    Event::MediaMakeCancelled {
                        media: media.to_owned(),
                    },
                );
            }
            Going::Failed => make_failed(
                tx,
                media,
                told.why.as_deref().unwrap_or("its program did not say why"),
            ),
        }
    }
    // One whose file went while it was shown: nothing says how it ended.
    let lost: Vec<String> = shown
        .keys()
        .filter(|media| !told.iter().any(|told| &told.media == *media))
        .cloned()
        .collect();
    for media in lost {
        shown.remove(&media);
        make_failed(tx, &media, "the program making it has gone");
    }
}

/// Stop every making that is running, as closing the bridge does.
pub(crate) fn cancel_makings(shared: &Shared) {
    if let Ok(makings) = shared.makings.ours.lock() {
        for cancellation in makings.values() {
            cancellation.cancel();
        }
    }
}

/// Whether `file` reads as media, as an import reads it.
pub(crate) fn probe(file: &Path) -> Result<(), BridgeError> {
    crate::tasks::probe(file)
        .map(drop)
        .map_err(BridgeError::from)
}

/// A copy into `media/` that is running, counted in [`Files::copies`] until
/// it is dropped.
struct Copying(Arc<Shared>);

impl Copying {
    fn start(shared: &Arc<Shared>) -> Self {
        shared.media.copies.fetch_add(1, Ordering::SeqCst);
        Self(shared.clone())
    }
}

impl Drop for Copying {
    fn drop(&mut self) {
        self.0.media.copies.fetch_sub(1, Ordering::SeqCst);
    }
}

pub(crate) use crate::event::MediaStatus;

impl MediaStatus {
    pub fn event(&self) -> Event {
        Event::MediaStatus(self.clone())
    }
}

/// Where each of `project`'s media stands; relative paths are read against
/// `directory`.
pub(crate) fn status(project: &Project, directory: &Path) -> MediaStatus {
    let mut status = MediaStatus::default();
    let mut present = Vec::new();
    for media in &project.media {
        let file = absolute(directory, Path::new(&media.path));
        let id = media.id.to_string();
        if !file.is_file() {
            status.missing.push(id);
        } else if is_lfs_pointer(&file) {
            status.pointers.push(id);
        } else {
            present.push((id, file));
        }
    }
    let files: Vec<PathBuf> = present.iter().map(|(_, file)| file.clone()).collect();
    for ((id, _), external) in present.into_iter().zip(external(directory, &files)) {
        if external {
            status.external.push(id);
        }
    }
    status
}

/// Emit `media_status` for `project` when it differs from the last one the
/// bridge emitted.
pub(crate) fn publish_status(shared: &Shared, tx: &Outbox, project: &Project) {
    let status = status(project, &shared.directory);
    let Ok(mut last) = shared.media.status.lock() else {
        return;
    };
    if *last != status {
        emit(tx, status.event());
        *last = status;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::shared;
    use std::fs;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn a_making_an_agent_began_as_the_bridge_closed_is_stopped() {
        use gauge_mcp::MakingEvent;
        let folder = tempfile::tempdir().unwrap();
        let shared = Arc::new(shared(folder.path()));
        let (tx, _rx) = crate::wake::outbox(8);
        let told = agent_makings(shared.clone(), tx);
        let began = |media: &str| {
            let stop = gauge_engine::CancellationToken::new();
            told(MakingEvent::Began {
                media: media.to_owned(),
                take: 1,
                stop: stop.clone(),
            });
            stop
        };
        // Open, a making an agent began goes on, and the bridge has what stops it.
        let going = began("m1");
        assert!(!going.is_cancelled());
        // The bridge is let go, as `Drop for Bridge` does it: the makings it has are stopped.
        shared
            .closed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        cancel_makings(&shared);
        assert!(going.is_cancelled());
        // One let begin just before, and told of only now, was not among them: it is
        // stopped as it is told of.
        assert!(began("m2").is_cancelled());
    }

    #[test]
    fn a_file_that_is_not_media_is_never_copied_into_media() {
        let root = tempfile::tempdir().unwrap();
        let project = root.path().join("Film");
        fs::create_dir_all(project.join("media")).unwrap();
        let shared = Arc::new(shared(&project));
        let source = root.path().join("notes.txt");
        fs::write(&source, b"my secret notes").unwrap();
        let (commands, imports) = mpsc::sync_channel(1);
        let (tx, events) = crate::wake::outbox(4);
        copy_then(
            &shared,
            &source.to_string_lossy(),
            &commands,
            &tx,
            |file| Err(format!("{} is text, not media", file.display()).into()),
            |path| Command::Import {
                path,
                media_only: false,
            },
        );
        let event =
            serde_json::to_value(events.recv_timeout(Duration::from_secs(10)).unwrap()).unwrap();
        assert_eq!(event["type"], "error", "{event}");
        assert!(imports.try_recv().is_err());
        assert_eq!(fs::read_dir(project.join("media")).unwrap().count(), 0);
        assert_eq!(shared.media.copies.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn text_that_ffprobe_draws_as_a_picture_is_not_media() {
        let root = tempfile::tempdir().unwrap();
        for (name, text) in [
            ("secret-key.asc", "-----BEGIN PGP PRIVATE KEY BLOCK-----\n"),
            ("passwords.txt", "my secret notes\n"),
        ] {
            let path = root.path().join(name);
            fs::write(&path, text.repeat(64)).unwrap();
            let Ok(info) = gauge_engine::info(&path.to_string_lossy()) else {
                // Without ffprobe nothing reads as media anyway.
                continue;
            };
            assert!(
                crate::tasks::probed_media(&path, &info).is_err(),
                "{name} read as media: {info:?}"
            );
        }
    }
}
