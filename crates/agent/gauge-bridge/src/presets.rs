//! The project's preset library: `presets/`, which travels with the
//! repository, then `.gauge/presets` and the project folder. Presets are read
//! here without gauged, and the program is saved into the library.

use crate::event::{PresetMade, PresetSlot};
use gauge_lang::preset::{self, Preset};
use gauge_mcp::PRESET_FOLDERS;
use gauge_model::{Catalog, Content, Id, Project};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

const MAX_PRESET_BYTES: u64 = 32 * 1024 * 1024;
/// The most presets a library lists.
const MAX_LISTED: usize = 200;
const EXTENSION: &str = "gpreset";

/// The preset files of the project in `directory`, relative to it: the
/// library folders in order, each in name order.
pub(crate) fn library_files(directory: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for folder in PRESET_FOLDERS {
        let Ok(entries) = fs::read_dir(directory.join(folder)) else {
            continue;
        };
        let mut found: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| {
                path.is_file() && path.extension().and_then(|e| e.to_str()) == Some(EXTENSION)
            })
            .filter_map(|path| path.file_name().map(|name| Path::new(folder).join(name)))
            .collect();
        found.sort();
        files.extend(found);
    }
    files.truncate(MAX_LISTED);
    files
}

/// A preset file's text and what it reads as against [`Catalog::builtin`].
pub(crate) fn read(path: &Path) -> Result<(String, Preset), String> {
    read_with_catalog(path, Catalog::builtin())
}

/// A preset file's text and what it reads as against `catalog`.
pub(crate) fn read_with_catalog(
    path: &Path,
    catalog: &Catalog,
) -> Result<(String, Preset), String> {
    if path.extension().and_then(|e| e.to_str()) != Some(EXTENSION) {
        return Err("preset files must use the .gpreset extension".into());
    }
    let mut document = String::new();
    File::open(path)
        .and_then(|file| {
            file.take(MAX_PRESET_BYTES + 1)
                .read_to_string(&mut document)
        })
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    if document.len() as u64 > MAX_PRESET_BYTES {
        return Err("preset exceeds 32 MiB".into());
    }
    let preset = preset::parse(&document, catalog)?;
    Ok((document, preset))
}

/// A preset's media slots (`{id, seconds, video, audio, clips}`, where
/// `clips` counts the pattern's clips that use it) and its text slots. The
/// media it makes from steps are not slots: nothing binds them.
pub(crate) fn summary(preset: &Preset) -> (Vec<PresetSlot>, BTreeMap<String, String>) {
    let pattern = &preset.pattern;
    let slots = preset::slots(pattern)
        .map(|slot| PresetSlot {
            id: slot.id.as_str().to_owned(),
            seconds: slot.duration.seconds(),
            video: slot.video.is_some(),
            audio: slot.audio.is_some(),
            clips: clips_using(pattern, &slot.id),
        })
        .collect();
    (slots, preset::text_slots(pattern))
}

/// The media a preset makes from the steps under their lines, which applying
/// it adds to the project: `{id, of, steps, clips}`, `of` the slot it is of
/// frame for frame where it is one's, and `steps` as the document writes them.
pub(crate) fn made(preset: &Preset) -> Vec<PresetMade> {
    let pattern = &preset.pattern;
    preset::made(pattern)
        .map(|media| {
            let steps: Vec<String> = media.steps.iter().map(gauge_lang::print_step).collect();
            PresetMade {
                id: media.id.as_str().to_owned(),
                of: preset::footage_of(media).map(|slot| slot.to_string()),
                steps,
                clips: clips_using(pattern, &media.id),
            }
        })
        .collect()
}

fn clips_using(pattern: &Project, slot: &Id) -> usize {
    let slot_path = pattern.media(slot.as_str()).map(|m| m.path.as_str());
    let matches_slot =
        |s: &str| s == slot.as_str() || slot_path.is_some_and(|p| !p.is_empty() && s == p);
    let legacy = pattern
        .sequences
        .iter()
        .flat_map(|sequence| &sequence.tracks)
        .flat_map(|track| &track.clips)
        .filter(|clip| matches!(&clip.content, Content::Media { media, .. } if media == slot))
        .count();
    let world: usize = pattern
        .sequences
        .iter()
        .filter_map(|s| s.world.as_ref())
        .map(|w| {
            let ms = w.physics.as_deref().map_or(0, |p| {
                p.media_sources
                    .iter()
                    .filter(|m| matches_slot(&m.media_path))
                    .count()
            });
            let ov = w.output.as_deref().map_or(0, |o| {
                o.overlays
                    .iter()
                    .filter(|ov| ov.asset_path.as_deref().is_some_and(matches_slot))
                    .count()
            });
            ms + ov
        })
        .sum();
    legacy + world
}
