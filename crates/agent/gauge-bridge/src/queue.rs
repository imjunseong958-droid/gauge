//! The render queue: `export {quality, codec?, sequence?, output?, name?}`,
//! `export_cancel {jobId}` and `render_queue {}`.
//!
//! An export is queued with gauged at once, so it has its job id, its name
//! and the file it will write before anything renders (`export {status:
//! queued}`); a queued job holds its file, so a second export of the same
//! name takes the next free one. The queue's own thread then renders the
//! jobs one at a time, oldest first, from the document as it stood when
//! each was queued. Cancelling a queued job takes it out of the queue;
//! cancelling the running one stops its FFmpeg.
//!
//! A render draws its frames in this process, so it begins on the bridge's
//! drawers (`Shared::drawers`) and holds them until it is over, what it tells
//! gauged and what FFmpeg encodes included: closing the bridge cancels it, and
//! whoever is about to exit waits the moment that takes rather than leave
//! under the frames it was drawing.
//!
//! The `render_queue` event is gauged's list of render jobs (the queued, the
//! running and the newest finished, oldest first) with the running job's
//! progress as this bridge sees it. The viewer's own preview renders are
//! not outputs and are left out. It is sent again on every change of
//! status; progress in between comes on `export {status: running}`.

use crate::event::{ErrorEvent, Event, Export, ExportStatus, QueuedRender, RenderExport};
use crate::wake::Outbox;
use crate::CommandName;
use crate::{emit, Shared};
use gauge_engine::render::RenderPreset;
use gauge_playback::OnFrame;
use gauge_runtime::{
    ErrorCode, RenderCodec, RenderJob, RenderQuality, RenderStatus, RuntimeClient, RuntimeError,
    StartRenderOptions,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

/// `export {quality: preview|full|review|master, codec?: h264|hevc|
/// hevc_hdr|prores_hq, sequence?, output?, name?}`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ExportRequest {
    /// `preview` (a draft from proxies), `full`, `review` (full-size H.264 at 12 Mb/s) or
    /// `master` (ProRes 422 HQ in QuickTime with 24-bit PCM unless `codec` says otherwise).
    pub quality: RenderQuality,
    /// `h264`, `hevc`, `hevc_hdr` or `prores_hq`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codec: Option<RenderCodec>,
    /// The sequence to render; the first when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<String>,
    /// A folder (ending in `/`, or existing) or a file whose extension the codec takes:
    /// `.mov` for ProRes, else `.mp4`. Relative ones are read against the project and must
    /// stay inside it; an absolute folder must exist.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    /// The job's name in the queue, and the file's in a folder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ExportRequest {
    fn options(&self) -> StartRenderOptions {
        let text = |value: &Option<String>| {
            value
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        };
        StartRenderOptions {
            // The spaces around a name are no part of it, and a blank codec is none.
            quality: RenderQuality::from_name(self.quality.as_str().trim()),
            codec: self
                .codec
                .as_ref()
                .map(|codec| codec.as_str().trim())
                .filter(|codec| !codec.is_empty())
                .map(RenderCodec::from_name),
            sequence: text(&self.sequence),
            output: text(&self.output),
            name: text(&self.name),
            ..StartRenderOptions::default()
        }
    }
}

/// What queues, lists, cancels and renders jobs: gauged, or a fake in the
/// tests.
pub(crate) trait Renders: Send + Sync {
    fn start(
        &self,
        options: &StartRenderOptions,
    ) -> Result<(RenderJob, String, PathBuf), RuntimeError>;
    fn list(&self) -> Result<Vec<RenderJob>, RuntimeError>;
    fn cancel(&self, job_id: &str) -> Result<RenderJob, RuntimeError>;
    /// Render `job` to `output`, recording with gauged how it ended.
    fn render(
        &self,
        job: &RenderJob,
        document: &str,
        output: &Path,
        progress: &mut dyn FnMut(f64),
    ) -> Result<(), RuntimeError>;
}

impl Renders for RuntimeClient {
    fn start(
        &self,
        options: &StartRenderOptions,
    ) -> Result<(RenderJob, String, PathBuf), RuntimeError> {
        self.start_render_with(options)
    }

    fn list(&self) -> Result<Vec<RenderJob>, RuntimeError> {
        self.list_renders()
    }

    fn cancel(&self, job_id: &str) -> Result<RenderJob, RuntimeError> {
        self.cancel_render(job_id)
    }

    fn render(
        &self,
        job: &RenderJob,
        document: &str,
        output: &Path,
        progress: &mut dyn FnMut(f64),
    ) -> Result<(), RuntimeError> {
        // A preview-quality export is a draft from proxies, as it always was.
        let draft = job.quality == Some(RenderQuality::Preview);
        gauge_runtime::run_render_job(self, job, document, output, draft, progress)
    }
}

/// A job queued with gauged, waiting for its turn.
struct Queued {
    job: RenderJob,
    document: String,
    output: PathBuf,
    renders: Arc<dyn Renders>,
}

#[derive(Default)]
struct State {
    waiting: VecDeque<Queued>,
    /// The job rendering and how far it is.
    running: Option<(String, f64)>,
    /// Jobs the viewer's preview renders made: not outputs.
    viewer: HashSet<String>,
    /// Jobs cancelled here, whose `cancelled` event was already sent.
    cancelled: HashSet<String>,
    closed: bool,
}

/// The queue the bridge's render thread works through.
#[derive(Default)]
pub(crate) struct Queue {
    state: Mutex<State>,
    wake: Condvar,
}

impl Queue {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Leave the job a viewer preview render made out of the queue.
    pub(crate) fn mark_viewer(&self, job_id: &str) {
        self.lock().viewer.insert(job_id.to_owned());
    }

    /// The bridge closed: nothing more renders. The job rendering stops,
    /// and the render thread cancels what waits.
    pub(crate) fn close(&self, directory: &Path) {
        let running = {
            let mut state = self.lock();
            state.closed = true;
            state.running.as_ref().map(|(id, _)| id.clone())
        };
        self.wake.notify_all();
        if let Some(id) = running {
            // The render watches for this marker; nobody is left to see it.
            let marker = gauge_runtime::render_cancel_path(directory, &id);
            if let Err(error) = std::fs::write(&marker, b"") {
                log::warn!(
                    "render {id} goes on after the bridge closed: {}: {error}",
                    marker.display()
                );
            }
        }
    }

    /// How many jobs wait, not counting the one rendering.
    #[cfg(test)]
    pub(crate) fn waiting(&self) -> usize {
        self.lock().waiting.len()
    }
}

/// An `error` event naming the refused command.
pub(crate) fn refused(tx: &Outbox, command: CommandName, error: &RuntimeError) -> Event {
    let event = Event::Error(ErrorEvent {
        message: error.message.clone(),
        code: Some(error.code.clone()),
        command: Some(command),
        ..ErrorEvent::default()
    });
    emit(tx, event.clone());
    event
}

/// What a job is called in the queue: its name, else what it renders.
pub(crate) fn job_name(job: &RenderJob) -> String {
    if let Some(name) = job.name.as_deref().filter(|name| !name.trim().is_empty()) {
        return name.to_owned();
    }
    let quality = match &job.quality {
        Some(RenderQuality::Master) => "Master",
        Some(RenderQuality::Review) => "Review copy",
        Some(RenderQuality::Preview) => "Preview",
        _ => "Full render",
    };
    match job
        .codec
        .as_ref()
        .and_then(|codec| RenderPreset::parse(codec.as_str()))
    {
        Some(RenderPreset::ProRes422Hq) if job.quality != Some(RenderQuality::Master) => {
            format!("{quality} · ProRes 422 HQ")
        }
        Some(RenderPreset::HevcHdr) => format!("{quality} · HEVC 10-bit HDR"),
        _ => quality.to_owned(),
    }
}

/// An `export` event about `job`.
fn export_event(job: &RenderJob, status: ExportStatus, progress: f64) -> RenderExport {
    RenderExport {
        status,
        job_id: job.job_id.clone(),
        name: job_name(job),
        path: job.output_path.clone(),
        progress,
        quality: job.quality.clone(),
        codec: job.codec.clone(),
        sequence: job.sequence.clone(),
        message: None,
    }
}

/// `export`: queue the render with gauged and in the queue. A refusal
/// (`INVALID_RENDER_OUTPUT`, `RENDER_OUTPUT_EXISTS`, …) comes back as the
/// error; nothing is queued then.
pub(crate) fn submit(
    shared: &Shared,
    renders: Arc<dyn Renders>,
    request: &ExportRequest,
    tx: &Outbox,
) -> Result<(), RuntimeError> {
    let (job, document, output) = renders.start(&request.options())?;
    emit(
        tx,
        Event::Export(Export::Render(export_event(
            &job,
            ExportStatus::Queued,
            0.0,
        ))),
    );
    {
        let mut state = shared.renders.lock();
        state.waiting.push_back(Queued {
            job,
            document,
            output,
            renders: renders.clone(),
        });
    }
    shared.renders.wake.notify_all();
    publish(shared, renders.as_ref(), tx)
}

/// `export_cancel {jobId}`: a queued job leaves the queue, the running one
/// stops. Either way gauged records it cancelled, and `export {status:
/// cancelled}` and the queue follow. A job already finished stays as it is.
pub(crate) fn cancel(
    shared: &Shared,
    renders: &dyn Renders,
    job_id: &str,
    tx: &Outbox,
) -> Result<(), RuntimeError> {
    let job = renders.cancel(job_id)?;
    if job.status == RenderStatus::Cancelled {
        let mut state = shared.renders.lock();
        state.waiting.retain(|queued| queued.job.job_id != job_id);
        let first = state.cancelled.insert(job_id.to_owned());
        drop(state);
        if first {
            emit(
                tx,
                Event::Export(Export::Render(export_event(
                    &job,
                    ExportStatus::Cancelled,
                    job.progress,
                ))),
            );
        }
    }
    publish(shared, renders, tx)
}

/// Send `render_queue` with gauged's jobs as they stand.
pub(crate) fn publish(
    shared: &Shared,
    renders: &dyn Renders,
    tx: &Outbox,
) -> Result<(), RuntimeError> {
    let jobs = renders.list()?;
    emit(tx, queue_event(shared, &jobs));
    Ok(())
}

/// The `render_queue` event for gauged's `jobs`: the viewer's previews left
/// out (and earlier sessions' finished previews whose file is gone), the
/// running job's progress as the bridge has it.
pub(crate) fn queue_event(shared: &Shared, jobs: &[RenderJob]) -> Event {
    let state = shared.renders.lock();
    let jobs = jobs
        .iter()
        .filter(|job| !state.viewer.contains(&job.job_id))
        .filter(|job| {
            let finished = job.status.is_finished();
            let gone = job
                .output_path
                .as_deref()
                .is_none_or(|path| !Path::new(path).is_file());
            !(job.quality == Some(RenderQuality::Preview) && finished && gone)
        })
        .map(|job| {
            let rendering = state
                .running
                .as_ref()
                .filter(|(id, _)| *id == job.job_id && job.status.is_under_way());
            // The job this thread renders reads as running even before
            // gauged has heard so.
            let (status, progress) = match (rendering, &job.status) {
                (Some((_, progress)), _) => (RenderStatus::Running, *progress),
                (None, RenderStatus::Completed) => (RenderStatus::Completed, 1.0),
                (None, status) => (status.clone(), job.progress),
            };
            QueuedRender {
                job_id: job.job_id.clone(),
                name: job_name(job),
                quality: job.quality.clone(),
                codec: job.codec.clone(),
                sequence: job.sequence.clone(),
                status,
                progress,
                output_path: job.output_path.clone(),
                error: job.error.clone(),
            }
        })
        .collect();
    Event::RenderQueue { jobs }
}

/// The render thread: take the oldest queued job, render it, report it,
/// and wait for the next. Once the bridge closes, what still waits is
/// cancelled with gauged, so no job stays queued with nobody to render it.
pub(crate) fn worker(shared: Arc<Shared>, tx: Outbox) {
    loop {
        let next = {
            let mut state = shared.renders.lock();
            while state.waiting.is_empty() && !state.closed {
                state = shared
                    .renders
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            // A bridge being let go closes its drawers before its queue. A job taken in
            // between is left with the ones that wait: nothing would wait for its frames.
            let drawing = if state.closed {
                None
            } else {
                shared.drawers.begin()
            };
            let Some(drawing) = drawing else {
                let left: Vec<Queued> = state.waiting.drain(..).collect();
                drop(state);
                for queued in left {
                    if let Err(error) = queued.renders.cancel(&queued.job.job_id) {
                        log::warn!(
                            "render {} stays queued with gauged, with nobody to render it: {}",
                            queued.job.job_id,
                            error.message
                        );
                    }
                }
                return;
            };
            let next = state.waiting.pop_front();
            if let Some(queued) = &next {
                state.running = Some((queued.job.job_id.clone(), 0.0));
            }
            next.map(|queued| (queued, drawing))
        };
        if let Some((queued, drawing)) = next {
            render(&shared, &queued, &tx, drawing);
            shared.renders.lock().running = None;
            if let Err(error) = publish(&shared, queued.renders.as_ref(), &tx) {
                log::warn!("the render queue was not shown again: {}", error.message);
            }
        }
    }
}

/// Render one job: `export {status: running}` with its progress, then
/// `completed`, `failed` or `cancelled`. `drawing` is held for as long as its
/// frames are drawn.
fn render(shared: &Shared, queued: &Queued, tx: &Outbox, drawing: OnFrame) {
    let job = &queued.job;
    emit(
        tx,
        Event::Export(Export::Render(export_event(
            job,
            ExportStatus::Running,
            0.0,
        ))),
    );
    if let Err(error) = publish(shared, queued.renders.as_ref(), tx) {
        log::warn!("the render queue was not shown again: {}", error.message);
    }
    // Half-percent steps: enough for a bar, and never a flood.
    let mut step = 0_i64;
    let result = queued
        .renders
        .render(job, &queued.document, &queued.output, &mut |progress| {
            let progress = progress.clamp(0.0, 1.0);
            if let Some((_, running)) = shared.renders.lock().running.as_mut() {
                *running = progress;
            }
            let now = (progress * 200.0).floor() as i64;
            if now > step {
                step = now;
                // Replaceable; never stall the render behind a busy GUI.
                let _ = tx.try_send(Event::Export(Export::Render(export_event(
                    job,
                    ExportStatus::Running,
                    progress,
                ))));
            }
        });
    // Its drawing threads have ended with it; what follows only tells of it.
    drop(drawing);
    let mut done = job.clone();
    done.output_path = Some(queued.output.to_string_lossy().into_owned());
    match result {
        Ok(()) => emit(
            tx,
            Event::Export(Export::Render(export_event(
                &done,
                ExportStatus::Completed,
                1.0,
            ))),
        ),
        Err(error) if error.code == ErrorCode::Cancelled => {
            if shared.renders.lock().cancelled.insert(job.job_id.clone()) {
                emit(
                    tx,
                    Event::Export(Export::Render(export_event(
                        &done,
                        ExportStatus::Cancelled,
                        0.0,
                    ))),
                );
            }
        }
        Err(error) => {
            emit(
                tx,
                Event::Export(Export::Render(RenderExport {
                    message: Some(error.message.clone()),
                    ..export_event(&done, ExportStatus::Failed, 0.0)
                })),
            );
            emit(
                tx,
                Event::Error(ErrorEvent {
                    message: error.message,
                    code: Some(error.code),
                    command: Some(CommandName::Export),
                    job_id: Some(job.job_id.clone()),
                    ..ErrorEvent::default()
                }),
            );
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::sync::mpsc::{self, Receiver, SyncSender};
    use std::time::Duration;

    /// gauged's render jobs in memory: renders finish when the test lets
    /// them, or end cancelled once cancelled.
    #[derive(Default)]
    pub(crate) struct Fake {
        jobs: Mutex<Vec<RenderJob>>,
        /// Jobs in the order they started rendering.
        pub rendered: Mutex<Vec<String>>,
        /// One message lets one render finish.
        gate: Mutex<Option<Receiver<()>>>,
        next: Mutex<u32>,
    }

    impl Fake {
        pub(crate) fn gated() -> (Arc<Self>, SyncSender<()>) {
            let (open, gate) = mpsc::sync_channel(16);
            let fake = Self::default();
            *fake.gate.lock().unwrap() = Some(gate);
            (Arc::new(fake), open)
        }

        fn status(&self, id: &str) -> String {
            let jobs = self.jobs.lock().unwrap();
            jobs.iter()
                .find(|job| job.job_id == id)
                .map(|job| job.status.to_string())
                .unwrap_or_default()
        }

        fn set(&self, id: &str, status: &str) {
            for job in self.jobs.lock().unwrap().iter_mut() {
                if job.job_id == id && !job.status.is_finished() {
                    job.status = RenderStatus::from_name(status);
                }
            }
        }
    }

    impl Renders for Fake {
        fn start(
            &self,
            options: &StartRenderOptions,
        ) -> Result<(RenderJob, String, PathBuf), RuntimeError> {
            if options.quality.as_str() == "nope" {
                return Err(RuntimeError::new(
                    ErrorCode::InvalidRenderQuality,
                    "quality must be preview, full, review, or master",
                ));
            }
            let mut next = self.next.lock().unwrap();
            *next += 1;
            let id = format!("render-{next}");
            let extension = if options.codec == Some(RenderCodec::ProresHq)
                || (options.quality == RenderQuality::Master && options.codec.is_none())
            {
                "mov"
            } else {
                "mp4"
            };
            let output = PathBuf::from(format!(
                "/project/{}.{extension}",
                options.name.clone().unwrap_or_else(|| id.clone())
            ));
            let job = RenderJob {
                job_id: id,
                status: RenderStatus::Queued,
                output_url: None,
                output_path: Some(output.to_string_lossy().into_owned()),
                error: None,
                range: None,
                sequence: options.sequence.clone(),
                progress: 0.0,
                name: options.name.clone(),
                quality: Some(options.quality.clone()),
                codec: Some(options.codec.clone().unwrap_or(
                    if options.quality == RenderQuality::Master {
                        RenderCodec::ProresHq
                    } else {
                        RenderCodec::H264
                    },
                )),
            };
            self.jobs.lock().unwrap().push(job.clone());
            Ok((job, "gauge 1\n".into(), output))
        }

        fn list(&self) -> Result<Vec<RenderJob>, RuntimeError> {
            Ok(self.jobs.lock().unwrap().clone())
        }

        fn cancel(&self, job_id: &str) -> Result<RenderJob, RuntimeError> {
            self.set(job_id, "cancelled");
            let jobs = self.jobs.lock().unwrap();
            jobs.iter()
                .find(|job| job.job_id == job_id)
                .cloned()
                .ok_or_else(|| RuntimeError::new(ErrorCode::RenderNotFound, "render job not found"))
        }

        fn render(
            &self,
            job: &RenderJob,
            _document: &str,
            _output: &Path,
            progress: &mut dyn FnMut(f64),
        ) -> Result<(), RuntimeError> {
            self.rendered.lock().unwrap().push(job.job_id.clone());
            self.set(&job.job_id, "running");
            progress(0.5);
            loop {
                if self.status(&job.job_id) == "cancelled" {
                    return Err(RuntimeError::new(
                        ErrorCode::Cancelled,
                        "render job was cancelled",
                    ));
                }
                let gate = self.gate.lock().unwrap();
                let opened = gate
                    .as_ref()
                    .map_or(Ok(()), |gate| gate.recv_timeout(Duration::from_millis(10)));
                drop(gate);
                if opened.is_ok() {
                    break;
                }
            }
            self.set(&job.job_id, "completed");
            Ok(())
        }
    }

    fn shared() -> Arc<Shared> {
        Arc::new(crate::tests_support::shared(&std::env::temp_dir()))
    }

    fn request(quality: &str, name: Option<&str>) -> ExportRequest {
        ExportRequest {
            quality: RenderQuality::from_name(quality),
            name: name.map(str::to_owned),
            ..ExportRequest::default()
        }
    }

    fn wait_for(
        rx: &Receiver<Event>,
        seen: &mut Vec<Value>,
        check: impl Fn(&Value) -> bool,
    ) -> Value {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(found) = seen.iter().find(|event| check(event)) {
                return found.clone();
            }
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            match rx.recv_timeout(left) {
                Ok(event) => seen.push(serde_json::to_value(event).unwrap()),
                Err(_) => panic!("no such event in {seen:#?}"),
            }
        }
    }

    #[test]
    fn cancelling_takes_a_queued_job_out_and_stops_the_running_one() {
        let shared = shared();
        let (tx, rx) = crate::wake::outbox(256);
        let (fake, open) = Fake::gated();
        let worker = {
            let (shared, tx) = (shared.clone(), tx.clone());
            std::thread::spawn(move || worker(shared, tx))
        };
        let renders: Arc<dyn Renders> = fake.clone();
        for name in ["One", "Two", "Three"] {
            submit(&shared, renders.clone(), &request("full", Some(name)), &tx).unwrap();
        }
        let mut seen = Vec::new();
        wait_for(&rx, &mut seen, |e| {
            e["status"] == "running" && e["jobId"] == "render-1"
        });
        // The second never renders.
        cancel(&shared, fake.as_ref(), "render-2", &tx).unwrap();
        let cancelled = wait_for(&rx, &mut seen, |e| e["status"] == "cancelled");
        assert_eq!(cancelled["jobId"], "render-2");
        assert_eq!(cancelled["name"], "Two");
        // The running one stops.
        cancel(&shared, fake.as_ref(), "render-1", &tx).unwrap();
        wait_for(&rx, &mut seen, |e| {
            e["status"] == "cancelled" && e["jobId"] == "render-1"
        });
        wait_for(&rx, &mut seen, |e| {
            e["status"] == "running" && e["jobId"] == "render-3"
        });
        open.send(()).unwrap();
        wait_for(&rx, &mut seen, |e| {
            e["status"] == "completed" && e["jobId"] == "render-3"
        });
        assert_eq!(*fake.rendered.lock().unwrap(), ["render-1", "render-3"]);
        // Each cancel was told once.
        let told = seen
            .iter()
            .filter(|e| e["type"] == "export" && e["status"] == "cancelled")
            .count();
        assert_eq!(told, 2, "{seen:#?}");
        let queue = wait_for(&rx, &mut seen, |e| {
            e["type"] == "render_queue" && e["jobs"][2]["status"] == "completed"
        });
        let statuses: Vec<&Value> = queue["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|j| &j["status"])
            .collect();
        assert_eq!(
            statuses,
            [
                &json!("cancelled"),
                &json!("cancelled"),
                &json!("completed")
            ]
        );
        // A finished job stays as it is.
        cancel(&shared, fake.as_ref(), "render-3", &tx).unwrap();
        assert_eq!(fake.status("render-3"), "completed");
        shared.renders.close(&std::env::temp_dir());
        worker.join().unwrap();
    }

    #[test]
    fn closed_drawers_are_waited_for_while_a_job_renders_and_let_no_other_begin() {
        let shared = shared();
        let (tx, rx) = crate::wake::outbox(256);
        let (fake, open) = Fake::gated();
        let worker = {
            let (shared, tx) = (shared.clone(), tx.clone());
            std::thread::spawn(move || worker(shared, tx))
        };
        let renders: Arc<dyn Renders> = fake.clone();
        for name in ["One", "Two"] {
            submit(&shared, renders.clone(), &request("full", Some(name)), &tx).unwrap();
        }
        let mut seen = Vec::new();
        wait_for(&rx, &mut seen, |e| {
            e["status"] == "running" && e["jobId"] == "render-1"
        });
        // The bridge is let go: its drawers close before its queue does.
        shared.drawers.close();
        // What is about to exit is told a render is still drawing.
        assert!(!gauge_playback::drawing_settled(Duration::from_millis(50)));
        // Its render over, the wait is too, and the job that waited is cancelled with
        // gauged in place of rendered.
        open.send(()).unwrap();
        assert!(gauge_playback::drawing_settled(Duration::from_secs(30)));
        let ended = crate::tests_support::wait(Duration::from_secs(10), || {
            worker.is_finished().then_some(())
        });
        assert!(ended.is_some(), "the render thread went on to another job");
        assert_eq!(*fake.rendered.lock().unwrap(), ["render-1"]);
        assert_eq!(fake.status("render-2"), "cancelled");
        assert_eq!(shared.renders.waiting(), 0);
    }

    #[test]
    fn refused_exports_queue_nothing() {
        let shared = shared();
        let (tx, _rx) = crate::wake::outbox(16);
        let fake = Arc::new(Fake::default());
        let error = submit(&shared, fake.clone(), &request("nope", None), &tx).unwrap_err();
        assert_eq!(error.code.as_str(), "INVALID_RENDER_QUALITY");
        assert_eq!(shared.renders.waiting(), 0);
        let event = serde_json::to_value(refused(&tx, CommandName::Export, &error)).unwrap();
        assert_eq!(event["command"], "export");
        assert_eq!(event["code"], "INVALID_RENDER_QUALITY");
    }
}
