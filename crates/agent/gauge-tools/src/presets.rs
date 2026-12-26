//! File adapters for portable Gauge presets. Applying one still goes through the
//! harness's normal edit proposal, checks, and before/after preview.

use crate::{GaugeMcpRouter, McpCode, McpError};
use gauge_engine::media::derivatives::DerivativeCache;
use gauge_lang::preset::{self, Preset};
use gauge_lang::Clock;
use gauge_model::{Content, Id, Project, Time};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const MAX_PRESET_BYTES: u64 = 32 * 1024 * 1024;
/// Where a project's presets live, the shared library first: `presets/`
/// (which travels with the repository), then `.gauge/presets` and the
/// project folder itself.
pub const PRESET_FOLDERS: [&str; 3] = ["presets", ".gauge/presets", ""];

type PresetScriptOutput = (
    String,
    BTreeMap<String, String>,
    Vec<gauge_runtime::FileChange>,
);

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct BindingInput {
    /// Imported replacement media id.
    media: String,
    /// Source start, including handles; default 0f.
    #[serde(default = "zero")]
    from: String,
    /// Music: move the markers over its clips to its nearest sound onsets, so looks that hit them land on its beats.
    #[serde(default)]
    beats: bool,
}

fn zero() -> String {
    "0f".into()
}
fn invalid(message: impl Into<String>) -> McpError {
    McpError::new(McpCode::InvalidPreset, message)
}
fn io_error(error: std::io::Error) -> McpError {
    McpError::new(McpCode::PresetIo, error.to_string())
}

impl GaugeMcpRouter {
    fn preset_path(&self, file: &str) -> Result<PathBuf, McpError> {
        let path = Path::new(file);
        if path.extension().and_then(|s| s.to_str()) != Some("gpreset") {
            return Err(invalid("preset files must use the .gpreset extension"));
        }
        Ok(if path.is_absolute() {
            path.to_owned()
        } else {
            self.dir.join(path)
        })
    }

    /// The preset's text, read and validated.
    fn read_preset(&self, file: &str) -> Result<(String, Preset), McpError> {
        let mut document = String::new();
        File::open(self.preset_path(file)?)
            .map_err(io_error)?
            .take(MAX_PRESET_BYTES + 1)
            .read_to_string(&mut document)
            .map_err(io_error)?;
        if document.len() as u64 > MAX_PRESET_BYTES {
            return Err(invalid("preset exceeds 32 MiB"));
        }
        let catalog = self.catalog();
        let preset = preset::parse(&document, &catalog).map_err(invalid)?;
        Ok((document, preset))
    }

    /// The project's preset files, the shared `presets/` library first,
    /// each folder in name order.
    pub(super) fn list_presets(&self) -> Result<Value, McpError> {
        let mut files = Vec::new();
        for directory in PRESET_FOLDERS.map(|folder| self.dir.join(folder)) {
            let entries = match fs::read_dir(directory) {
                Ok(entries) => entries,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => return Err(io_error(error)),
            };
            let mut found = Vec::new();
            for entry in entries {
                let path = entry.map_err(io_error)?.path();
                if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("gpreset") {
                    found.push(
                        path.strip_prefix(&self.dir)
                            .unwrap_or(&path)
                            .to_string_lossy()
                            .into_owned(),
                    );
                }
            }
            found.sort();
            files.extend(found);
        }
        let more = files.len() > 100;
        files.truncate(100);
        Ok(json!({"presets": files, "more": more}))
    }

    /// The pattern, its text slots, each media slot with the clips that use
    /// it, the made media whose steps read it, and the project's imported
    /// media that can fill it, and the media the preset makes (`made`),
    /// plus v2 `params`, `kernels`, and embedded CAS `assets`.
    pub(super) fn inspect_preset(
        &self,
        project: &Project,
        file: &str,
    ) -> Result<PresetInspection, McpError> {
        let (document, preset) = self.read_preset(file)?;
        let pattern = &preset.pattern;
        let slots = preset::slots(pattern)
            .map(|slot| InspectedSlot {
                id: slot.id.as_str().to_owned(),
                video: slot.video.is_some(),
                audio: slot.audio.is_some(),
                minimum_duration: Clock::of_media(slot).print_duration(slot.duration),
                seconds: slot.duration.seconds(),
                clips: slot_clips(pattern, &slot.id),
                read_by: read_by(pattern, &slot.path),
                // Judged from imported metadata; applying re-probes the files.
                fits: project
                    .media
                    .iter()
                    .filter_map(|media| {
                        let latest = preset::latest_start(slot, media)?;
                        Some(SlotFit {
                            media: media.id.as_str().to_owned(),
                            latest_frame: media.rate.frames_floor(latest),
                        })
                    })
                    .collect(),
            })
            .collect();
        let params = preset
            .params
            .iter()
            .map(|p| {
                let (min, max, options) = match &p.ty {
                    preset::PresetParamType::Number { min, max } => (*min, *max, Vec::new()),
                    preset::PresetParamType::Enum { options } => (None, None, options.clone()),
                    preset::PresetParamType::Text | preset::PresetParamType::Color => {
                        (None, None, Vec::new())
                    }
                };
                InspectedParam {
                    name: p.name.clone(),
                    kind: p.ty.kind_name().to_owned(),
                    default: p.default.clone(),
                    min,
                    max,
                    options,
                }
            })
            .collect();
        let kernels = preset
            .kernels
            .iter()
            .map(|k| InspectedKernel {
                name: k.name.clone(),
                kind: k.kind.as_str().to_owned(),
                op: k.op.clone(),
            })
            .collect();
        let assets = preset
            .assets
            .iter()
            .map(|a| InspectedAsset {
                id: a.id.clone(),
                path: a.path.clone(),
                sha256: a.sha256.clone(),
                bytes: a.bytes.len(),
            })
            .collect();
        Ok(PresetInspection {
            preset: file.to_owned(),
            version: preset.version,
            name: pattern.name.clone(),
            document,
            sequence: pattern.sequences[0].id.as_str().to_owned(),
            slots,
            made: made_media(pattern),
            text_slots: preset::text_slots(pattern),
            params,
            kernels,
            assets,
        })
    }

    pub(super) fn save_preset(
        &self,
        project: &Project,
        file: &str,
        sequence: Option<&str>,
        name: Option<&str>,
    ) -> Result<Value, McpError> {
        let sequence = match sequence {
            Some(id) => project.sequence(id),
            None => project.sequences.first(),
        }
        .ok_or_else(|| invalid("no sequence to save"))?;
        let name = name.unwrap_or(&sequence.name);
        let catalog = self.catalog();
        let document = preset::export_v2(
            project,
            &catalog,
            &sequence.id,
            name,
            &preset::ExportV2Options {
                params: &[],
                kernels: &[],
                project_dir: Some(&self.dir),
            },
        )
        .map_err(invalid)?;
        // Verify the exported document before writing; an empty sequence is not a preset.
        let preset = preset::parse(&document, &catalog).map_err(invalid)?;
        if document.len() as u64 > MAX_PRESET_BYTES {
            return Err(invalid("preset exceeds 32 MiB"));
        }
        let path = self.preset_path(file)?;
        let parent = path
            .parent()
            .ok_or_else(|| invalid("preset has no parent directory"))?;
        let parent = gauge_paths::canonicalize(parent).map_err(io_error)?;
        if !parent.starts_with(gauge_paths::canonicalize(&self.dir).map_err(io_error)?) {
            return Err(invalid(
                "save presets inside the project; copy the file to share it",
            ));
        }
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(io_error)?;
        if let Err(error) = output
            .write_all(document.as_bytes())
            .and_then(|_| output.sync_all())
        {
            // The write's error is the one to report; this only tidies the half-written file.
            let _ = fs::remove_file(&path);
            return Err(io_error(error));
        }
        Ok(json!({
            "status": "saved",
            "preset": file,
            "version": preset.version,
            "name": name,
            "slots": preset::slots(&preset.pattern).count(),
            "made": preset::made(&preset.pattern).count(),
            "params": preset.params.len(),
            "kernels": preset.kernels.len(),
            "assets": preset.assets.len(),
        }))
    }

    /// The script that applies a preset, the id each thing of its pattern is
    /// given in the project, and any bundled binary assets staged into CAS as
    /// atomic [`gauge_runtime::FileChange`] entries.
    pub(super) fn preset_script(
        &self,
        project: &Project,
        file: &str,
        sequence: Option<&str>,
        inputs: &BTreeMap<String, BindingInput>,
        texts: &BTreeMap<String, String>,
        params: &BTreeMap<String, String>,
    ) -> Result<PresetScriptOutput, McpError> {
        let (document, preset) = self.read_preset(file)?;
        let pattern = &preset.pattern;
        let mut bindings = BTreeMap::new();
        for slot in preset::slots(pattern) {
            if !inputs.contains_key(slot.id.as_str()) {
                return Err(invalid(format!("missing binding for `{}`", slot.id)));
            }
        }
        let mut probes = BTreeMap::new();
        for (slot, input) in inputs {
            let required = pattern
                .media(slot)
                .ok_or_else(|| invalid(format!("unknown slot `{slot}`")))?;
            if preset::is_made(required) {
                return Err(invalid(preset::made_takes_no_binding(slot)));
            }
            let media = project
                .media(&input.media)
                .ok_or_else(|| invalid(format!("no imported media `{}`", input.media)))?;
            let from = Clock::of_media(media)
                .position(&input.from)
                .map_err(invalid)?;
            let path = if Path::new(&media.path).is_absolute() {
                PathBuf::from(&media.path)
            } else {
                self.dir.join(&media.path)
            };
            if !path.is_file() {
                return Err(invalid(format!(
                    "replacement media `{}` is missing",
                    media.id
                )));
            }
            if !probes.contains_key(&input.media) {
                probes.insert(
                    input.media.clone(),
                    gauge_engine::info(&path.to_string_lossy())
                        .map_err(|e| invalid(e.to_string()))?,
                );
            }
            let info = &probes[&input.media];
            // Relink currently changes only a path. Do not trust stale source metadata
            // when deciding that a replacement has enough material or the right streams.
            let actual_duration = info
                .duration
                .ok_or_else(|| invalid(format!("cannot determine duration of `{}`", media.id)))?;
            if from.seconds() + required.duration.seconds() > actual_duration + 0.000001
                || (required.video.is_some() && info.width.is_none())
                || (required.audio.is_some() && info.has_audio != Some(true))
            {
                return Err(invalid(format!("replacement `{}` cannot fill slot `{slot}`; check its actual duration and streams", media.id)));
            }
            let beats = if input.beats {
                let index = gauge_engine::media_index(
                    &path,
                    &DerivativeCache::new(&self.dir),
                    &gauge_engine::CancellationToken::new(),
                )
                .map_err(|e| invalid(e.to_string()))?;
                if index.onsets.is_empty() {
                    return Err(invalid(format!(
                        "`{}` has no sound onsets to place markers on",
                        media.id
                    )));
                }
                index
                    .onsets
                    .iter()
                    .filter_map(|seconds| Time::from_seconds(*seconds))
                    .collect()
            } else {
                Vec::new()
            };
            bindings.insert(
                slot.clone(),
                preset::Binding {
                    media: Id::new(&input.media).map_err(|e| invalid(e.to_string()))?,
                    from,
                    beats,
                },
            );
        }
        let target = match sequence {
            Some(id) => project.sequence(id),
            None => project.sequences.first(),
        }
        .ok_or_else(|| invalid("no target sequence"))?;
        let catalog = self.catalog();
        let instantiated = preset::instantiate_v2(
            project, &catalog, &document, &target.id, &bindings, texts, params,
        )
        .map_err(invalid)?;
        let mut staged_files = Vec::with_capacity(instantiated.assets.len());
        for asset in instantiated.assets {
            let sha256 = gauge_runtime::cas::put(&self.dir, &asset.bytes)
                .map_err(|error| io_error(std::io::Error::other(error.message)))?;
            staged_files.push(gauge_runtime::FileChange {
                path: asset.path,
                sha256: Some(sha256),
                ..gauge_runtime::FileChange::default()
            });
        }
        Ok((instantiated.script, instantiated.ids, staged_files))
    }
}

/// The media the preset makes whose steps read the file at `path`.
fn read_by(pattern: &Project, path: &str) -> Vec<String> {
    preset::made(pattern)
        .filter(|media| {
            media
                .steps
                .iter()
                .flat_map(|step| step.names())
                .any(|(named, name)| named == gauge_model::making::Named::File && name == path)
        })
        .map(|media| media.id.as_str().to_owned())
        .collect()
}

/// The media the preset makes, apart from its slots: they take no binding.
/// Each with its steps as the document writes them, the slot it is of frame
/// for frame where it is (`of`), and the clips that play it.
fn made_media(pattern: &Project) -> Vec<InspectedMade> {
    preset::made(pattern)
        .map(|media| InspectedMade {
            id: media.id.as_str().to_owned(),
            path: media.path.clone(),
            of: preset::footage_of(media).map(|slot| slot.to_string()),
            steps: media.steps.iter().map(gauge_lang::print_step).collect(),
            clips: slot_clips(pattern, &media.id),
        })
        .collect()
}

/// Where a slot appears in the pattern, so a person can tell slots apart.
fn slot_clips(pattern: &Project, slot: &Id) -> Vec<SlotClip> {
    let slot_path = pattern.media(slot.as_str()).map(|m| m.path.as_str());
    let mut clips = Vec::new();
    for sequence in &pattern.sequences {
        let clock = Clock::of_sequence(sequence);
        for track in &sequence.tracks {
            for clip in &track.clips {
                if matches!(&clip.content, Content::Media { media, .. } if media == slot) {
                    clips.push(SlotClip {
                        id: clip.id.as_str().to_owned(),
                        name: clip.name.clone(),
                        sequence: sequence.id.as_str().to_owned(),
                        track: track.id.as_str().to_owned(),
                        at: clock.print_position(clip.start),
                    });
                }
            }
        }
        if let Some(world) = sequence.world.as_ref() {
            if let Some(phys) = world.physics.as_deref() {
                for ms in &phys.media_sources {
                    if ms.media_path == slot.as_str()
                        || slot_path.is_some_and(|p| !p.is_empty() && ms.media_path == p)
                    {
                        clips.push(SlotClip {
                            id: ms.id.clone(),
                            name: None,
                            sequence: sequence.id.as_str().to_owned(),
                            track: "world".to_owned(),
                            at: clock
                                .print_position(gauge_model::Time::from_flicks(ms.start_flicks)),
                        });
                    }
                }
            }
            if let Some(out) = world.output.as_deref() {
                for ov in &out.overlays {
                    if let Some(asset) = ov.asset_path.as_deref()
                        && (asset == slot.as_str()
                            || slot_path.is_some_and(|p| !p.is_empty() && asset == p))
                    {
                        clips.push(SlotClip {
                            id: ov.id.clone(),
                            name: None,
                            sequence: sequence.id.as_str().to_owned(),
                            track: "output".to_owned(),
                            at: clock
                                .print_position(gauge_model::Time::from_flicks(ov.start_flicks)),
                        });
                    }
                }
            }
        }
    }
    clips
}

fn default_preset_version() -> u32 {
    1
}

/// What a preset file holds, as `look` at a `preset` says it: the file as
/// asked, the pattern's name, the document itself and the id of its first
/// sequence; its media slots, the media it makes from steps (`made`), its
/// text slots (each clip's text, by clip id), and v2 `params`, `kernels`, and `assets`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PresetInspection {
    pub preset: String,
    #[serde(default = "default_preset_version")]
    pub version: u32,
    pub name: String,
    pub document: String,
    pub sequence: String,
    pub slots: Vec<InspectedSlot>,
    pub made: Vec<InspectedMade>,
    pub text_slots: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<InspectedParam>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kernels: Vec<InspectedKernel>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assets: Vec<InspectedAsset>,
}

/// A declared `.gpreset` v2 parameter (`param <name>: text|color|number|enum`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct InspectedParam {
    pub name: String,
    pub kind: String,
    pub default: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
}

/// A named reusable kernel bundled inside a `.gpreset` v2 file.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct InspectedKernel {
    pub name: String,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op: Option<String>,
}

/// A binary asset (`.glb`, `.cube`, etc.) bundled inside a `.gpreset` v2 file.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct InspectedAsset {
    pub id: String,
    pub path: String,
    pub sha256: String,
    pub bytes: usize,
}

/// A media slot of a preset: which streams it needs and how long (as a
/// duration at its media's rate, and in seconds), the clips of the pattern
/// that play it, the made media whose steps read its file, and the project's
/// imported media that can fill it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct InspectedSlot {
    pub id: String,
    pub video: bool,
    pub audio: bool,
    pub minimum_duration: String,
    pub seconds: f64,
    pub clips: Vec<SlotClip>,
    pub read_by: Vec<String>,
    pub fits: Vec<SlotFit>,
}

/// A clip of a preset's pattern that plays a slot or a made media: its name
/// where it has one, and where it is (its sequence, its track, and when, as
/// a timecode of the sequence).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SlotClip {
    pub id: String,
    pub name: Option<String>,
    pub sequence: String,
    pub track: String,
    pub at: String,
}

/// Media of the project that can fill a slot, and the latest frame of it the
/// slot can start from.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SlotFit {
    pub media: String,
    pub latest_frame: i64,
}

/// A media a preset makes from the steps under its line: its file, the slot
/// it is of frame for frame where it is one's (else `null`), its steps as the
/// document writes them, and the clips that play it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct InspectedMade {
    pub id: String,
    pub path: String,
    pub of: Option<String>,
    pub steps: Vec<String>,
    pub clips: Vec<SlotClip>,
}
