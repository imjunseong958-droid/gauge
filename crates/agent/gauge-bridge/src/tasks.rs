//! The project launcher, before any bridge exists: what a project folder
//! and a preset file hold, and tasks that make, clone, or check projects on
//! a worker thread while the GUI polls them.

use crate::collab::git_text;
use crate::event::{PresetMade, PresetSlot};
use crate::{key, media, presets};
use gauge_collab::git;
use gauge_collab::git::Tools as GitTools;
use gauge_collab::scaffold::{self, Created, NewProject, PRESETS_DIR};
use gauge_engine::ProbeInfo;
use gauge_lang::preset::{self, Binding, Preset};
use gauge_lang::Clock;
use gauge_model::{AudioInfo, Catalog, Id, Media, Rate, Time};
use gauge_runtime::RuntimeClient;
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// How long gauged may take to commit a new project's first edit.
const COMMIT_TIMEOUT: Duration = Duration::from_secs(60);

// ---- project folders -------------------------------------------------------------

/// What the launcher shows of a project folder: whether it is there and has a
/// `project.gauge`, its document's name (else the folder's), whether it is a Git repository
/// and on which branch, pushed where, when its document last changed (ISO 8601), and how
/// many presets its library holds.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ProjectInfo {
    pub path: PathBuf,
    pub exists: bool,
    pub project: bool,
    pub name: String,
    pub repository: bool,
    pub branch: Option<String>,
    pub remote: Option<String>,
    pub modified: Option<String>,
    pub presets: usize,
}

/// What the launcher shows of the folder at `directory`; nothing of an empty path, which
/// names no folder (and would otherwise read as the process's own).
pub(crate) fn inspect_project(directory: &Path) -> ProjectInfo {
    if directory.as_os_str().to_string_lossy().trim().is_empty() {
        return ProjectInfo {
            path: directory.to_path_buf(),
            ..ProjectInfo::default()
        };
    }
    let document = directory.join(git::PROJECT_FILE);
    let exists = directory.is_dir();
    let folder = directory
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| directory.to_string_lossy().into_owned());
    let name = fs::read_to_string(&document)
        .ok()
        .and_then(|text| document_name(&text))
        .unwrap_or(folder);
    let repository = exists && git::is_repository(directory);
    let (branch, remote) = if repository {
        let remote = git::remote_name(directory)
            .and_then(|name| git_text(directory, &["remote", "get-url", &name]));
        (git::branch(directory), remote)
    } else {
        (None, None)
    };
    let modified = fs::metadata(&document)
        .and_then(|metadata| metadata.modified())
        .ok()
        .map(iso8601);
    ProjectInfo {
        path: directory.to_path_buf(),
        exists,
        project: document.is_file(),
        name,
        repository,
        branch,
        remote,
        modified,
        presets: presets::library_files(directory).len(),
    }
}

/// The name a project document gives itself on its `project` line.
fn document_name(text: &str) -> Option<String> {
    let line = text
        .lines()
        .map(str::trim_start)
        .find(|line| line.starts_with("project "))?;
    let start = line.find(" name=\"")? + " name=\"".len();
    let mut name = String::new();
    let mut chars = line[start..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(name),
            '\\' => match chars.next()? {
                'n' => name.push('\n'),
                't' => name.push('\t'),
                other => name.push(other),
            },
            c => name.push(c),
        }
    }
    None
}

/// `time` as an ISO 8601 UTC timestamp, such as `2026-10-31T05:02:14Z`.
pub(crate) fn iso8601(time: SystemTime) -> String {
    let seconds = time
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs() as i64);
    let (days, rest) = (seconds.div_euclid(86_400), seconds.rem_euclid(86_400));
    // The civil date of a day count (Howard Hinnant's algorithm).
    let shifted = days + 719_468;
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

// ---- preset files ----------------------------------------------------------------

/// The preset file at `path`: its slots and texts, and for each of `files`
/// how an import would read it and which slots it can fill.
pub(crate) fn inspect_preset(path: &Path, files: &[PathBuf]) -> Result<PresetCheck, String> {
    let (_, preset) = presets::read(path)?;
    let (slots, texts) = presets::summary(&preset);
    let files = files
        .iter()
        .map(|file| match probe(file) {
            Ok(media) => CheckedFile {
                path: file.clone(),
                seconds: media.duration.seconds(),
                video: media.video.is_some(),
                audio: media.audio.is_some(),
                fits: fits(&preset, &media),
                error: None,
            },
            Err(error) => CheckedFile {
                path: file.clone(),
                error: Some(error),
                ..CheckedFile::default()
            },
        })
        .collect();
    Ok(PresetCheck {
        made: presets::made(&preset),
        name: preset.pattern.name,
        slots,
        texts,
        files,
    })
}

/// What [`preset_inspect`](crate::preset_inspect) read of a preset file: its name, its
/// media slots, its text slots (each clip's text, by clip id), the files it was asked about
/// in the order asked, and the media it makes from steps.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PresetCheck {
    pub name: String,
    pub slots: Vec<PresetSlot>,
    pub texts: BTreeMap<String, String>,
    pub files: Vec<CheckedFile>,
    pub made: Vec<PresetMade>,
}

/// A file [`preset_inspect`](crate::preset_inspect) was asked about: its length and streams
/// as an import would read them, and the slots it has the streams and length to fill; or,
/// for one that cannot be used, why (and no slots).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CheckedFile {
    pub path: PathBuf,
    pub seconds: f64,
    pub video: bool,
    pub audio: bool,
    pub fits: Vec<String>,
    pub error: Option<String>,
}

/// The slots of `preset` that `media` has the streams and length to fill.
pub(crate) fn fits(preset: &Preset, media: &Media) -> Vec<String> {
    preset::slots(&preset.pattern)
        .filter(|slot| preset::latest_start(slot, media).is_some())
        .map(|slot| slot.id.to_string())
        .collect()
}

/// A file as gauged would import it, or why it cannot be used.
pub(crate) fn probe(path: &Path) -> Result<Media, String> {
    if !path.is_file() {
        return Err(format!("{} is not a file", path.display()));
    }
    if git::is_lfs_pointer(path) {
        return Err(format!(
            "{} is a Git LFS pointer, not the media itself; download it (git lfs pull) first",
            path.display()
        ));
    }
    let info = gauge_engine::info(&path.to_string_lossy()).map_err(|error| error.to_string())?;
    probed_media(path, &info)
}

/// The codecs ffprobe gives text it draws as a picture.
const TEXT_PICTURE_CODECS: [&str; 4] = ["ansi", "bintext", "xbin", "idf"];

/// Media as a probe describes it, read the way gauged reads an import:
/// whole frames, stereo sound at 48 kHz, and no guesses at a length.
pub(crate) fn probed_media(path: &Path, info: &ProbeInfo) -> Result<Media, String> {
    let unreadable = |what: &str| format!("{} {what}", path.display());
    let rate = info
        .fps
        .and_then(|fps| Rate::from_fps(fps).ok())
        .unwrap_or(Rate::FPS_30);
    let seconds = info
        .duration
        .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
        .ok_or_else(|| unreadable("has no length that can be read"))?;
    let duration = Time::from_seconds(seconds)
        .filter(|time| time.in_range())
        .map(|time| rate.round(time).max(rate.frame_duration()))
        .ok_or_else(|| unreadable("is too long"))?;
    let video = info
        .width
        .zip(info.height)
        .filter(|(width, height)| *width > 0 && *height > 0)
        .map(|(width, height)| info.video_info(width, height));
    let audio = (info.has_audio == Some(true)).then_some(AudioInfo {
        channels: 2,
        sample_rate: 48_000,
    });
    if video.is_none() && audio.is_none() {
        return Err(unreadable("has neither picture nor sound"));
    }
    // ffprobe reads text files (notes, armoured keys) as ANSI art: a
    // picture with a length, which is not media.
    if info
        .video_codec
        .as_deref()
        .is_some_and(|codec| TEXT_PICTURE_CODECS.contains(&codec))
        && audio.is_none()
    {
        return Err(unreadable("is text, not media"));
    }
    Ok(Media {
        id: Id::new("file").expect("\"file\" is a valid id"),
        path: path.to_string_lossy().into_owned(),
        rate,
        drop_frame: false,
        start: Time::ZERO,
        duration,
        video,
        audio,
        reel: None,
        recipe: None,
        steps: Vec::new(),
        sync: None,
    })
}

// ---- tasks -----------------------------------------------------------------------

/// A project task running on its own thread; its status is polled.
pub struct Task {
    status: Arc<Mutex<TaskStatus>>,
}

/// How a project task stands.
#[derive(Clone, Debug)]
pub enum TaskStatus {
    /// Under way, and what it is doing where it says.
    Running { message: Option<String> },
    /// Finished, with what it made or found.
    Done(TaskDone),
    /// Stopped, and why.
    Failed { error: String },
}

/// What a finished project task came to.
#[derive(Clone, Debug)]
pub enum TaskDone {
    /// `create` and `clone`: the project's folder, the remote it was published to, and what
    /// to tell the person (a clone says neither), as a
    /// [`CreatedProject`](crate::CreatedProject).
    Project(Created),
    /// `tools`: what there is to share a project with.
    Tools(GitTools),
}

impl Task {
    /// Start the task `request` describes.
    pub fn start(request: Value) -> Self {
        let status = Arc::new(Mutex::new(TaskStatus::Running { message: None }));
        let shared = status.clone();
        thread::spawn(move || {
            let set = |value: TaskStatus| {
                if let Ok(mut status) = shared.lock() {
                    *status = value;
                }
            };
            let progress = |message: &str| {
                set(TaskStatus::Running {
                    message: Some(message.to_owned()),
                })
            };
            let result = panic::catch_unwind(AssertUnwindSafe(|| run(request, &progress)))
                .unwrap_or_else(|_| Err("the task stopped unexpectedly".into()));
            set(match result {
                Ok(done) => TaskStatus::Done(done),
                Err(error) => TaskStatus::Failed { error },
            });
        });
        Self { status }
    }

    /// How it stands now.
    pub fn status(&self) -> TaskStatus {
        self.status.lock().map_or_else(
            |_| TaskStatus::Failed {
                error: "the task stopped unexpectedly".into(),
            },
            |status| status.clone(),
        )
    }
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TaskRequest {
    Create(CreateRequest),
    Clone { url: String, location: PathBuf },
    Tools,
}

#[derive(Deserialize)]
struct CreateRequest {
    #[serde(flatten)]
    project: NewProject,
    /// The gauged that imports a preset's media.
    #[serde(default)]
    gauged: Option<PathBuf>,
    #[serde(default)]
    preset: Option<PresetRequest>,
}

/// A preset to start from, with a file for each slot.
#[derive(Deserialize)]
struct PresetRequest {
    path: PathBuf,
    #[serde(default)]
    bindings: BTreeMap<String, SlotFile>,
    #[serde(default)]
    texts: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct SlotFile {
    file: PathBuf,
    /// Where in the file the slot starts, as `2s` or `48f`.
    #[serde(default)]
    from: Option<String>,
}

fn run(request: Value, progress: &dyn Fn(&str)) -> Result<TaskDone, String> {
    let request: TaskRequest =
        serde_json::from_value(request).map_err(|error| format!("invalid task: {error}"))?;
    match request {
        TaskRequest::Create(request) => create(request, progress).map(TaskDone::Project),
        TaskRequest::Clone { url, location } => {
            progress("Cloning…");
            let path = git::clone(url.trim(), &location).map_err(|error| error.message)?;
            Ok(TaskDone::Project(Created {
                path,
                ..Created::default()
            }))
        }
        TaskRequest::Tools => Ok(TaskDone::Tools(git::tools())),
    }
}

/// A preset checked against the files chosen for it, before anything is
/// made.
struct Prepared {
    path: PathBuf,
    document: String,
    preset: Preset,
    /// Each chosen file once, in slot order.
    files: Vec<PathBuf>,
    /// Slot -> (index into `files`, where in it the slot starts).
    bindings: BTreeMap<String, (usize, String)>,
    texts: BTreeMap<String, String>,
}

fn create(request: CreateRequest, progress: &dyn Fn(&str)) -> Result<Created, String> {
    let prepared = match &request.preset {
        Some(preset) => {
            progress("Checking the preset and its media…");
            Some(prepare(preset)?)
        }
        None => None,
    };
    let gauged = match prepared {
        Some(_) => Some(gauged_binary(request.gauged.as_deref())?),
        None => None,
    };
    progress("Making the project…");
    let created =
        scaffold::create(&request.project, Catalog::builtin()).map_err(|error| error.message)?;
    let mut warnings = created.warnings.clone();
    if let (Some(prepared), Some(gauged)) = (&prepared, &gauged) {
        let more =
            start_from_preset(&created.path, prepared, gauged, progress).map_err(|error| {
                format!(
                    "{error} (the project folder was made at {})",
                    created.path.display()
                )
            })?;
        warnings.extend(more);
    }
    Ok(Created {
        warnings,
        ..created
    })
}

/// Read the preset and check that every slot has a file long enough, with
/// the streams it needs, from where it starts.
fn prepare(request: &PresetRequest) -> Result<Prepared, String> {
    let (document, preset) = presets::read(&request.path)?;
    for slot in request.bindings.keys() {
        match preset.pattern.media(slot) {
            None => return Err(format!("the preset has no slot `{slot}`")),
            Some(media) if preset::is_made(media) => {
                return Err(preset::made_takes_no_binding(slot))
            }
            Some(_) => {}
        }
    }
    let mut files: Vec<PathBuf> = Vec::new();
    let mut probed: Vec<Media> = Vec::new();
    let mut bindings = BTreeMap::new();
    for slot in preset::slots(&preset.pattern) {
        let binding = request
            .bindings
            .get(slot.id.as_str())
            .ok_or_else(|| format!("choose a file for `{}`", slot.id))?;
        let index = match files.iter().position(|file| *file == binding.file) {
            Some(index) => index,
            None => {
                probed.push(probe(&binding.file)?);
                files.push(binding.file.clone());
                files.len() - 1
            }
        };
        let media = &probed[index];
        let from = binding
            .from
            .as_deref()
            .map(str::trim)
            .filter(|from| !from.is_empty())
            .unwrap_or("0f")
            .to_owned();
        let start = Clock::of_media(media)
            .position(&from)
            .map_err(|error| format!("`{}` from {from}: {error}", slot.id))?;
        let fits = preset::latest_start(slot, media)
            .is_some_and(|latest| !start.is_negative() && start <= latest);
        if !fits {
            return Err(format!(
                "{} cannot fill `{}` from {from}: it needs {:.2} s{}{}",
                binding.file.display(),
                slot.id,
                slot.duration.seconds(),
                if slot.video.is_some() {
                    " of picture"
                } else {
                    ""
                },
                if slot.audio.is_some() {
                    " with sound"
                } else {
                    ""
                },
            ));
        }
        bindings.insert(slot.id.to_string(), (index, from));
    }
    Ok(Prepared {
        path: request.path.clone(),
        document,
        preset,
        files,
        bindings,
        texts: request.texts.clone(),
    })
}

/// The gauged for a task: the one it names, else `GAUGED_BIN`, else the
/// `gauged` beside this program, else one on the `PATH`.
pub(crate) fn gauged_binary(named: Option<&Path>) -> Result<PathBuf, String> {
    gauge_paths::find_gauged(named)
        .ok_or_else(|| "cannot find gauged; set GAUGED_BIN to its path".into())
}

/// Make a new project's first edit from a preset: keep the preset in the
/// library, copy and import the chosen files, and replace the program with
/// the pattern bound to them. A shared project commits that, and pushes it
/// when it has a remote. Returns warnings.
fn start_from_preset(
    directory: &Path,
    prepared: &Prepared,
    gauged: &Path,
    progress: &dyn Fn(&str),
) -> Result<Vec<String>, String> {
    let message = |error: gauge_runtime::RuntimeError| error.message;
    let mut warnings = Vec::new();
    progress("Copying the preset…");
    let library = directory.join(PRESETS_DIR);
    fs::create_dir_all(&library).map_err(|error| error.to_string())?;
    let name = prepared
        .path
        .file_name()
        .ok_or("the preset has no file name")?;
    let kept = library.join(name);
    if !kept.exists() {
        fs::write(&kept, &prepared.document).map_err(|error| error.to_string())?;
    }
    progress("Copying media…");
    let copies = prepared
        .files
        .iter()
        .map(|file| {
            media::copy_into_media(directory, file)
                .map_err(|error| format!("cannot copy {}: {error}", file.display()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    progress("Starting gauged…");
    let client = RuntimeClient::connect_or_spawn(directory, Some(gauged)).map_err(message)?;
    // Imports are minutes apart when the media is large.
    let _lease = client.hold();
    progress("Importing media…");
    let mut imported = Vec::new();
    for copy in &copies {
        let revision = client.get_state().map_err(message)?.revision;
        let (_, media, _) = client
            .import_media_request("system", &key(), copy, revision)
            .map_err(message)?;
        imported.push(media);
    }
    gauge_engine::render::still::install_project_fonts(directory);
    let catalog = gauge_model::Catalog::builtin();
    progress("Applying the preset…");
    let (revision, text) = client.get_document(false).map_err(message)?;
    let project = gauge_runtime::parse_document_with_catalog(&text, catalog).map_err(message)?;
    let target = project
        .sequences
        .first()
        .ok_or("the project has no sequence")?
        .id
        .clone();
    let mut bindings = BTreeMap::new();
    for (slot, (index, from)) in &prepared.bindings {
        let id = &imported[*index];
        let media = project
            .media(id)
            .ok_or_else(|| format!("gauged did not keep the media `{id}`"))?;
        bindings.insert(
            slot.clone(),
            Binding {
                media: media.id.clone(),
                from: Clock::of_media(media).position(from)?,
                beats: Vec::new(),
            },
        );
    }
    let script = preset::instantiate(
        &project,
        catalog,
        &prepared.document,
        &target,
        &bindings,
        &prepared.texts,
    )?;
    client
        .apply_script_request("system", &key(), &script, revision)
        .map_err(message)?;
    if git::is_repository(directory) {
        progress("Committing…");
        git::stage(directory).map_err(|error| error.message)?;
        client
            .with_request_timeout(COMMIT_TIMEOUT)
            .collab_integrate(
                "system",
                &key(),
                Some(&format!(
                    "Start from preset {}",
                    prepared.preset.pattern.name
                )),
            )
            .map_err(message)?;
        if git::remote_name(directory).is_some() {
            progress("Pushing…");
            if let Err(error) = git::push(directory) {
                warnings.push(format!("The project was not pushed: {}", error.message));
            }
        }
    }
    Ok(warnings)
}
